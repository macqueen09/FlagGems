# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Split stateful reductions into independent, verifiable device launches."""

from math import prod

import torch
import triton

from .arithmetic import mul
from .contraction import _batch, _combine, _zeros
from .execution import check_device
from .rows import _run, packed


def binary_cross_entropy_with_logits(
    self, target, weight=None, pos_weight=None, reduction=1
):
    # torch_npu has its own AutogradPrivateUse1 implementation for this key.
    # Ask the FlagGems differentiable wrapper to own the node during training.
    from flag_gems.ops.binary_cross_entropy_with_logits import (
        binary_cross_entropy_with_logits as training,
    )

    from ..ops.binary_cross_entropy_with_logits import (
        binary_cross_entropy_with_logits as inference,
    )

    needs_grad = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad
        for tensor in (self, target, weight, pos_weight)
    )
    if needs_grad:
        return training(self, target, weight, pos_weight, reduction)
    return inference(self, target, weight, pos_weight, reduction)


def cat(A, dim=0, *, out=None):
    """Concatenate using bounded TLE copies, including inner and strided axes."""
    from flag_gems.ops.cat import _needs_graph_op
    from flag_gems.ops.cat import cat as graph_cat
    from flag_gems.ops.cat import cat_out as graph_cat_out

    from ..ops.cat import _prepare_cat_inputs
    from .rows import output_copy

    inputs = tuple(A)
    if _needs_graph_op(inputs, out):
        if out is None:
            return graph_cat(inputs, dim)
        return graph_cat_out(inputs, dim, out=out)
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        if out is not None:
            raise RuntimeError("cat with an out tensor does not support autograd")
        return graph_cat(inputs, dim)
    if any(x.ndim == 0 for x in inputs):
        raise RuntimeError("zero-dimensional tensor cannot be concatenated")
    if inputs:
        check_device([*inputs] + ([] if out is None else [out]))
    items, axis, device, dtype, shape = _prepare_cat_inputs(inputs, dim)
    if out is None:
        out = torch.empty(shape, dtype=dtype, device=device)
    else:
        if not torch.can_cast(dtype, out.dtype):
            raise RuntimeError(f"cannot cast {dtype} to {out.dtype}")
        if any(torch._C._overlaps(t, out) for t in inputs):
            raise RuntimeError("cat output must not alias an input")
        out.resize_(shape)
    start = 0
    for item in items:
        width = item.shape[axis]
        if item.numel():
            output_copy(item.to(out.dtype), out.narrow(axis, start, width))
        start += width
    return out


def vstack(tensors):
    return cat([x.view(1, -1) if x.ndim < 2 else x for x in tensors], 0)


def bernoulli_(self, p=0.5, *, generator=None):
    """Sample broadcast tensor probabilities before mutating the destination."""
    from ..ops.bernoulli import bernoulli
    from ..ops.bernoulli import bernoulli_ as fill

    if not isinstance(p, torch.Tensor):
        return fill(self, p, generator=generator)
    if p.device != self.device:
        raise RuntimeError("probabilities and destination must be on the same device")
    if any(s > 1 and t == 0 for s, t in zip(self.size(), self.stride())):
        raise RuntimeError("the destination has internal overlap")
    if (
        torch.is_grad_enabled()
        and self.requires_grad
        and (self.is_leaf or self._base is not None and self._base.is_leaf)
    ):
        raise RuntimeError("a leaf requiring grad cannot be modified in-place")
    # The Ascend probability kernel also checks for invalid values. Sampling
    # first handles aliases. copy_ preserves the storage and its version.
    samples = bernoulli(p.expand_as(self).contiguous(), generator=generator)
    return self.copy_(samples)


def soft_margin_loss_backward(grad_output, self_tensor, target, reduction="mean"):
    """The reduced ATen overload supplies one scalar for all examples."""
    from flag_gems.ops.soft_margin_loss_backward import _normalize_reduction
    from flag_gems.ops.soft_margin_loss_backward import (
        soft_margin_loss_backward as apply,
    )

    red = _normalize_reduction(reduction)
    if red and grad_output.numel() == 1 and grad_output.shape != self_tensor.shape:
        grad_output = packed(grad_output.reshape(()).expand_as(self_tensor)).view_as(
            self_tensor
        )
    return apply(grad_output, self_tensor, target, red)


def fused_rms_norm(x, normalized_shape, weight=None, eps=None):
    """ATen keeps the reduced axes on rstd. Preserve the original autograd node."""
    from flag_gems.ops._fused_rms_norm import _fused_rms_norm

    from .rows import _normalized_axes

    dims = _normalized_axes(x, normalized_shape, weight, None)
    if eps is None:
        eps = torch.finfo(torch.float32).eps
    out, inverse = _fused_rms_norm(x, normalized_shape, weight, eps)
    return out, inverse.view(*x.shape[: -len(dims)], *([1] * len(dims)))


def normed_cumsum(inp, dim=-1):
    """Prefix sums divided by a per-row total, with no in-place second pass."""
    from flag_gems.ops.div import true_divide

    if inp.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("normalized scan requires floating-point input")
    worktype = torch.float64 if inp.dtype == torch.float64 else torch.float32
    total = _run(inp, "sum", dim, True, dtype=worktype)
    scan = _run(inp, "cumsum", dim, dtype=worktype)
    return _combine(true_divide(scan, total), dtype=inp.dtype)


def _unbroadcast(value, original):
    dims = (1,) * (value.ndim - original.ndim) + tuple(original.shape)
    axes = tuple(i for i, size in enumerate(dims) if value.shape[i] != size)
    if axes:
        value = _run(value, "sum", axes, keepdim=True)
    return _combine(value.reshape(original.shape), dtype=original.dtype)


def _distance_adjoint(x, y, ratio, operand):
    # sum_j r_ij (x_i - y_j) = x_i sum_j r_ij - (R Y)_i
    weighted = mul(x, _run(ratio, "sum", -1, keepdim=True))
    cross = _batch(ratio, y, accumulate=True)
    return _unbroadcast(_combine(weighted, cross, beta=-1.0), operand)


def euclidean_dist_backward(grad, x1, x2):
    """Keep the original padded distance and lower both adjoints separately."""
    from flag_gems.ops.div import true_divide
    from flag_gems.ops.euclidean_dist_backward import (
        _euclidean_dist_backward_dist_kernel,
    )
    from flag_gems.ops.gt import gt_scalar
    from flag_gems.ops.where import where_inner

    check_device([grad, x1, x2])
    if min(x1.ndim, x2.ndim) < 2 or x1.size(-1) != x2.size(-1):
        raise ValueError("expected two batches of vectors of the same width")
    if (
        x1.dtype != x2.dtype
        or x1.dtype != grad.dtype
        or x1.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise TypeError("expected matching float16, bfloat16 or float32 tensors")
    batch = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
    n, d = x1.shape[-2:]
    m = x2.size(-2)
    if grad.shape != (*batch, n, m):
        raise ValueError("upstream gradient shape does not match pairwise distances")
    if not (grad.numel() and d):
        return _zeros(x1.shape, x1), _zeros(x2.shape, x2)
    b = prod(batch)
    a = packed(x1.expand(*batch, n, d)).view(*batch, n, d)
    c = packed(x2.expand(*batch, m, d)).view(*batch, m, d)
    dist = torch.empty_like(
        grad, dtype=torch.float32, memory_format=torch.contiguous_format
    )
    with torch.npu.device(grad.device):
        _euclidean_dist_backward_dist_kernel[
            (b, triton.cdiv(n, 32), triton.cdiv(m, 32))
        ](dist, a, c, n, m, d, n * d, m * d, n * m, BM=32, BN=32, BK=32, num_warps=4)
    # A coincident pair contributes exactly zero to both gradients.
    ratio = where_inner(
        gt_scalar(dist, 0.0), true_divide(grad, dist), _zeros(dist.shape, dist)
    )
    a = _combine(a, dtype=torch.float32)
    c = _combine(c, dtype=torch.float32)
    return (
        _distance_adjoint(a, c, ratio, x1),
        _distance_adjoint(c, a, ratio.transpose(-1, -2), x2),
    )
