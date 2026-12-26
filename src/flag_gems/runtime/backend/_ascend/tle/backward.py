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

"""Adjoints for matrix products, indexed reads and simple views.

Repeated indices accumulate in input order. For sparse gather, preserve each
coordinate and value, including duplicates, in the generated COO kernel.
"""

import torch

from .contraction import _zeros, mm
from .indexed import index_add, scatter_add
from .rows import axes, output_copy


class _Roll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, shifts, dims):
        # The public generic dispatcher only enables this kernel family on
        # CUDA. Invoke the same shape-checked body on the opt-in NPU route.
        from flag_gems.ops.roll import MAX_DIMS, _candidate_triton

        ctx.shifts = shifts
        ctx.dims = dims
        if inp.dtype.is_complex:
            raise TypeError("roll requires non-complex data on the Agent route")
        if dims and inp.ndim > MAX_DIMS and len(dims) > 1:
            for move, axis in zip(shifts, dims, strict=True):
                inp = _candidate_triton(inp, (move,), (axis,))
            return inp
        return _candidate_triton(inp, shifts, dims)

    @staticmethod
    def backward(ctx, grad):
        return roll_backward(grad, ctx.shifts, ctx.dims), None, None


def roll(inp, shifts, dims=None):
    from flag_gems.ops.roll import _as_tuple, _is_empty_sequence, validate_inputs

    validate_inputs(inp, shifts, dims)
    axes = None if dims is None or _is_empty_sequence(dims) else tuple(_as_tuple(dims))
    return _Roll.apply(inp, tuple(_as_tuple(shifts)), axes)


def roll_backward(grad, shifts, dims=None):
    from flag_gems.ops.roll import _as_tuple, _is_empty_sequence

    moves = tuple(-s for s in reversed(_as_tuple(shifts)))
    axes = (
        None
        if dims is None or _is_empty_sequence(dims)
        else tuple(reversed(_as_tuple(dims)))
    )
    return roll(grad, moves, axes)


class _NarrowCopy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, start, length):
        # Validate the interval using the native view operation, then write
        # fresh storage even when that view happens to be contiguous.
        view = inp.narrow(dim, start, length)
        ctx.shape, ctx.dim, ctx.start, ctx.length = inp.shape, dim, start, length
        out = torch.empty(view.shape, dtype=inp.dtype, device=inp.device)
        return output_copy(view, out) if view.numel() else out

    @staticmethod
    def backward(ctx, grad):
        base = _zeros(ctx.shape, grad)
        if grad.numel():
            output_copy(grad, base.narrow(ctx.dim, ctx.start, ctx.length))
        return base, None, None, None


def narrow_copy(inp, dim, start, length):
    return _NarrowCopy.apply(inp, dim, start, length)


def gather_backward(grad, self, dim, index, sparse_grad):
    if sparse_grad:
        from flag_gems.ops._gather_sparse_backward import _gather_sparse_backward

        return _gather_sparse_backward(self, dim, index, grad)
    return scatter_add(_zeros(self.shape, grad), dim, index, grad)


def index_select_backward(grad, self_sizes, dim, index):
    return index_add(_zeros(self_sizes, grad), dim, index, grad)


def select_backward(grad_output, input_sizes, dim, index):
    result = _zeros(input_sizes, grad_output)
    output_copy(grad_output, result.select(dim, index))
    return result


def slice_backward(grad_output, input_sizes, dim, start, end, step):
    (axis,) = axes(len(input_sizes), dim)
    if step <= 0:
        raise ValueError("slice_backward requires a positive stride")
    result = _zeros(input_sizes, grad_output)
    view = [slice(None)] * len(input_sizes)
    view[axis] = slice(start, end, step)
    output_copy(grad_output, result[tuple(view)])
    return result


def diagonal_backward(grad_output, input_sizes, offset, dim1, dim2):
    result = _zeros(input_sizes, grad_output)
    output_copy(grad_output, result.diagonal(offset, dim1, dim2))
    return result


def mm_backward(grad_output, a, b, needs_input_grad=(True, True)):
    """Real matrix adjoints for the public Python export on Ascend."""
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[0]
        or grad_output.shape != (a.shape[0], b.shape[1])
        or len(needs_input_grad) != 2
    ):
        raise ValueError("invalid matrix gradient shapes")
    if a.device != b.device or a.device != grad_output.device:
        raise ValueError("matrix gradients require one device")
    if a.dtype != b.dtype or a.dtype != grad_output.dtype or not a.is_floating_point():
        raise TypeError("matrix gradient dtypes must match and be real floating point")
    return (
        mm(grad_output, b.T) if needs_input_grad[0] else None,
        mm(a.T, grad_output) if needs_input_grad[1] else None,
    )


def implementations():
    return dict(
        mm_backward=mm_backward,
        roll=roll,
        roll_backward=roll_backward,
        narrow_copy=narrow_copy,
        gather_backward=gather_backward,
        index_select_backward=index_select_backward,
        select_backward=select_backward,
        slice_backward=slice_backward,
        diagonal_backward=diagonal_backward,
    )
