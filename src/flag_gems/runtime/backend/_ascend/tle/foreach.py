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

"""Decompose TensorList overloads before building the physical pointer ABI.

An address fetched from a packed list has no proved GM extent. Keep the
original tensors, perform the same scalar operations with bounded pointers,
and commit in-place writes only after validating every pair in the list.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops import _foreach_binary as binary
from flag_gems.ops._foreach_unary import UNARY_OPS
from flag_gems.utils import pointwise_dynamic

from .execution import check_device, launch, mode, triton_type
from .layout import overlap
from .rows import _run, output_copy, vector_norm


@triton.jit
def _scaled(a, b, alpha):
    return a + b * alpha


@triton.jit
def _lerp(a, b, weight):
    return a + weight * (b - a)


@triton.jit
def _zero(x):
    return tl.full(x.shape, 0, x.dtype)


@triton.jit
def _copy(a, b):
    return b.to(a.dtype)


@lru_cache(maxsize=128)
def _bind(body, tensor_flags, promotion):
    return pointwise_dynamic(
        body, is_tensor=list(tensor_flags), promotion_methods=[promotion]
    )


def _call(body, params, promotion):
    flags = tuple(isinstance(t, torch.Tensor) for t in params)
    return _bind(body, flags, promotion)(*params)


def _one(op, args, alpha, overrides):
    x = args[0]
    if op == "max":
        return _run(x, "max")
    if op == "zero":
        return _call(_zero, (x,), (0, "NO_OPMATH"))
    if op in UNARY_OPS:
        if op in overrides:
            return overrides[op](x)
        spec = UNARY_OPS[op]
        if x.is_complex() or (spec.allowed is not None and x.dtype not in spec.allowed):
            raise TypeError(f"unsupported dtype for foreach {op}")
        promo = "NO_OPMATH" if spec.out_dtype_fn(x.dtype) == x.dtype else "INT_TO_FLOAT"
        return _call(spec.fn, (x,), (0, promo))
    if op == "copy":
        return _call(_copy, args[:2], (0, "NO_OPMATH"))
    if op == "lerp":
        return _call(_lerp, args, (0, 1, "DEFAULT"))
    if op == "rpow":
        return _call(binary._rpow_fn, args, (0, 1, "DEFAULT"))
    spec = binary.BINARY_OPS[op]
    if spec.allowed is not None and x.dtype not in spec.allowed:
        raise TypeError(f"unsupported dtype for foreach {op}")
    if op in ("addcdiv", "addcmul"):
        return _call(spec.fn, args, (0, 1, 2, "DEFAULT"))
    if op in ("add", "sub") and alpha != 1:
        binary._check_alpha(alpha, x.dtype)
        return _call(
            _scaled, (*args, alpha if op == "add" else -alpha), (0, 1, "DEFAULT")
        )
    return _call(spec.fn, args, (0, 1, "INT_TO_FLOAT" if op == "div" else "DEFAULT"))


def _part(arg, i, n):
    if isinstance(arg, (tuple, list)):
        if len(arg) != n:
            raise ValueError("foreach list lengths must agree")
        return arg[i]
    return arg


def _group_copy(dst, src):
    """Pass typed buffers through the original eight-way Ascend selector."""
    if (
        mode() != "agent"
        or not isinstance(src, (tuple, list))
        or len(dst) != 8
        or len(src) != 8
    ):
        return False
    tensors = [*src, *dst]
    n, dtype = dst[0].numel(), dst[0].dtype
    codes = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
    if dtype not in codes or not 0 < n <= 64:
        return False
    for i, x in enumerate(tensors):
        if (
            not isinstance(x, torch.Tensor)
            or x.device != dst[0].device
            or x.dtype != dtype
            or x.shape != dst[0].shape
            or not x.is_contiguous()
            or x.data_ptr() % 32
            or any(overlap(x, t) for t in tensors[:i])
        ):
            return False
    from ..ops.foreach_copy_ import _group_copy_kernel

    pointers = {
        f"{p}{i}": "*" + triton_type(dtype) for p in ("s", "d") for i in range(8)
    }
    width = max(8, triton.next_power_of_2(n))
    constants = dict(n=n, BLOCK=width, IDX64=False, EVEN=n == width, DT=codes[dtype])
    launch(
        (_group_copy_kernel, pointers, constants),
        [x.view(-1) for x in tensors],
        (1, 8),
        partial=True,
    )
    return True


def _apply(op, inplace, overrides):
    def run(self, *other, alpha=1, value=1, dtype=None, ord=2, non_blocking=False):
        if not isinstance(self, (tuple, list)) or not self:
            raise ValueError("expected a non-empty TensorList")
        check_device(self)
        if op == "copy" and inplace and len(other) == 1 and _group_copy(self, other[0]):
            return None
        if op == "norm":
            return [
                vector_norm(x, other[0] if other else ord, dtype=dtype) for x in self
            ]
        n = len(self)
        if op in ("addcmul", "addcdiv"):
            lhs, rhs, *scale = other
            weight = scale[0] if scale else value
            if isinstance(weight, torch.Tensor):
                if weight.shape != (n,):
                    raise ValueError("one coefficient is required per tensor")
                # Device scalar views retain their storage and do not require
                # a synchronizing .item() to form a kernel constant.
                weight = (
                    list(weight.unbind())
                    if weight.device.type == "npu"
                    else weight.tolist()
                )
            other = (lhs, rhs, weight)
        result = []
        for i, x in enumerate(self):
            args = (x, *(_part(v, i, n) for v in other))
            y = _one(op, args, alpha, overrides)
            if inplace and (y.shape != x.shape or y.dtype != x.dtype):
                raise TypeError("foreach in-place result changes shape or dtype")
            result.append(y)
        if not inplace:
            return result
        for src, dst in zip(result, self):
            output_copy(src, dst)
        return None

    return run


def _reverse_power(base, exponent):
    if not exponent:
        raise ValueError("expected a non-empty exponent list")
    check_device(exponent)
    return [_one("rpow", (x, base), 1, {}) for x in exponent]


def implementations(registry, overrides):
    result = {}
    supported = set(UNARY_OPS) | set(binary.BINARY_OPS) | {"norm", "max", "zero"}
    for name in registry:
        if not name.startswith("_foreach_"):
            continue
        stem = name[len("_foreach_") :]
        if stem == "pow_ScalarAndTensor":
            result[name] = _reverse_power
            continue
        for end in ("_ScalarList", "_Tensor", "_Scalar", "_List"):
            if stem.endswith(end):
                stem = stem[: -len(end)]
                break
        op = stem.rstrip("_")
        if op in supported:
            result[name] = _apply(op, stem.endswith("_"), overrides)
    return result
