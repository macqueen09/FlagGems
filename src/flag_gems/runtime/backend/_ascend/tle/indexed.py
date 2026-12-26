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

"""Axis-indexed TLE kernels with explicit address guards and error reporting.

Normalize the operated dimension to the last axis with a view and a TLE
packing kernel. Index payloads remain on device. The host reads only the
per-row invalid-index flag, before committing an in-place or out operation.
"""

from math import prod

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import check_device, launch, triton_type
from .layout import storage
from .rows import axes, output_copy, packed


@triton.jit
def _pull(
    src,
    index,
    out,
    errors,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    SHARED: tl.constexpr,
    NEGATIVE: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    if SHARED:
        target = tle.dsa.load(index + lane, lane < K, 0)
    else:
        target = tle.dsa.load(index + row * K + lane, lane < K, 0)
    if NEGATIVE:
        target = tl.where(target < 0, target + N, target)
    valid = (target >= 0) & (target < N)
    value = tle.dsa.load(src + row * N + target, valid & (lane < K), 0)
    tle.dsa.store(out + row * K + lane, value, lane < K)
    invalid = ((lane < K) & ~valid).to(tl.int32)
    tle.dsa.store(errors + row, tl.sum(invalid, 0))


@triton.jit
def _push(
    src,
    index,
    updates,
    out,
    errors,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    SHARED: tl.constexpr,
    REDUCE: tl.constexpr,
    KEEP: tl.constexpr,
    FILL: tl.constexpr,
    ALPHA: tl.constexpr,
    NEGATIVE: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    ptr = row * N + lane
    # The loop yields a computed tensor in the default memory space. Pinning
    # its initial value to UB makes scf.for bufferization inconsistent on
    # CANN 9. Keep the masked TLE writeback after the recurrence.
    initial = tl.load(src + ptr, lane < N, 0)
    if initial.dtype == tl.float16 or initial.dtype == tl.bfloat16:
        value = initial.to(tl.float32)
    else:
        value = initial
    count = tl.full((B,), 0, tl.int32)
    bad = tl.full((), 0, tl.int32)
    # Iterate on the source dimension in order. Every lane owns one
    # destination, so repeated indices need no racy non-atomic GM stores.
    for i in range(0, K):
        if SHARED:
            target = tle.dsa.load(index + i)
        else:
            target = tle.dsa.load(index + row * K + i)
        if NEGATIVE:
            target = tl.where(target < 0, target + N, target)
        valid = (target >= 0) & (target < N)
        bad = bad + (~valid).to(tl.int32)
        if FILL:
            update = tle.dsa.load(updates)
        else:
            update = tle.dsa.load(updates + row * K + i)
        update = update.to(value.dtype)
        if ALPHA != 1:
            update = (update * ALPHA).to(value.dtype)
        hit = (lane == target) & valid
        if REDUCE == "assign":
            changed = update
        else:
            if REDUCE == "sum" or REDUCE == "mean":
                changed = value + update
            elif REDUCE == "prod":
                changed = value * update
            elif REDUCE == "amax":
                changed = tl.maximum(value, update, propagate_nan=tl.PropagateNan.ALL)
            else:
                changed = tl.minimum(value, update, propagate_nan=tl.PropagateNan.ALL)
            if not KEEP:
                changed = tl.where(count == 0, update, changed)
        value = tl.where(hit, changed, value).to(value.dtype)
        count = count + hit.to(tl.int32)
    if REDUCE == "mean":
        divisor = tl.maximum(count + tl.constexpr(int(KEEP)), 1)
        if value.dtype.is_floating():
            value = value / divisor
        else:
            q = value // divisor
            value = tl.where((value < 0) & (value % divisor != 0), q - 1, q)
    tle.dsa.store(out + ptr, value, lane < N)
    tle.dsa.store(errors + row, bad)


def _order(rank, axis):
    return tuple(i for i in range(rank) if i != axis) + (axis,)


def _flat(x, order):
    return packed(x, order) if order != tuple(range(x.ndim)) else packed(x)


def _slice(x, start, rows, pitch):
    return x.narrow(0, start * pitch, rows * pitch)


def _check_errors(errors):
    if any(errors.tolist()):
        raise IndexError("index out of bounds on selected axis")


def _normal(x, index, dim, shared):
    check_device([x, index])
    if index.dtype not in (torch.int32, torch.int64):
        raise TypeError("expected int32 or int64 indices")
    (axis,) = axes(x.ndim, dim)
    if x.ndim == 0:
        x = x.view(1)
    if shared:
        if index.ndim > 1:
            raise ValueError("expected a scalar or vector index")
        index = index.view(-1)
    elif index.ndim != x.ndim:
        raise ValueError("expected an index with the same rank as the input")
    n = x.size(axis)
    k = index.numel() if shared else index.size(axis)
    order = _order(x.ndim, axis)
    sizes = tuple((x if shared else index).size(j) for j in order[:-1])
    if any(length > x.size(i) for length, i in zip(sizes, order[:-1])):
        raise ValueError("index exceeds a non-indexed input dimension")
    slices = tuple(
        slice(None) if i == axis or shared else slice(0, index.size(i))
        for i in range(x.ndim)
    )
    return x, index, n, k, order, sizes, slices


def _pull_rows(x, dim, index, *, shared=False, negative=False):
    scalar = x.ndim == 0
    if scalar and not shared and index.ndim == 0:
        index = index.view(1)
    x, index, n, k, order, sizes, slices = _normal(x, index, dim, shared)
    if scalar and k != 1:
        raise IndexError("a scalar input accepts exactly one index")
    rows = prod(sizes)
    result = torch.empty((*sizes, k), dtype=x.dtype, device=x.device)
    if rows and k:
        if not n:
            raise IndexError("cannot index an empty dimension")
        src = _flat(x[slices], order)
        indices = packed(index) if shared else _flat(index, order)
        dst = storage(result).view(-1)
        errors = torch.empty(rows, dtype=torch.int32, device=x.device)
        ty = "*" + triton_type(src.dtype)
        sig = dict(
            src=ty, index="*" + triton_type(indices.dtype), out=ty, errors="*i32"
        )
        cfg = dict(
            N=n, K=k, B=triton.next_power_of_2(k), SHARED=shared, NEGATIVE=negative
        )
        for start in range(0, rows, 32):
            r = min(rows - start, 32)
            operands = (
                _slice(src, start, r, n),
                indices if shared else _slice(indices, start, r, k),
                _slice(dst, start, r, k),
                _slice(errors, start, r, 1),
            )
            launch((_pull, sig, cfg), operands, r)
        _check_errors(errors)
    if scalar:
        return result.view(())
    return result.permute(tuple(order.index(i) for i in range(x.ndim)))


def gather(self, dim, index, *, sparse_grad=False, out=None):
    return output_copy(_pull_rows(self, dim, index), out)


def index_select(self, dim, index, *, out=None):
    return output_copy(_pull_rows(self, dim, index, shared=True), out)


def take(self, index, *, out=None):
    flat = packed(self)
    ids = packed(index)
    value = _pull_rows(flat, 0, ids, shared=True, negative=True).view(index.shape)
    if self.dtype == torch.bool:
        value = value.view(torch.bool)
    return output_copy(value, out)


def take_along_dim(self, indices, dim=None, *, out=None):
    if dim is None:
        x, idx = packed(self), packed(indices)
        value = _pull_rows(x, 0, idx, shared=True)
        if self.dtype == torch.bool:
            value = value.view(torch.bool)
    else:
        (axis,) = axes(self.ndim, dim)
        if indices.ndim != self.ndim:
            raise ValueError("indices and input must have equal rank")
        xshape, ishape = list(self.shape), list(indices.shape)
        for i in range(self.ndim):
            if i != axis:
                (size,) = torch.broadcast_shapes((xshape[i],), (ishape[i],))
                xshape[i] = ishape[i] = size
        value = _pull_rows(self.expand(xshape), axis, indices.expand(ishape))
    return output_copy(value, out)


def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    if weight.ndim != 2:
        raise ValueError("expected a two-dimensional embedding table")
    value = index_select(weight, 0, packed(indices))
    return value.view(*indices.shape, weight.size(1))


def _push_rows(
    x, dim, index, source, reduce, *, shared=False, keep=True, alpha=1, fill=False
):
    if reduce not in ("assign", "sum", "mean", "amax", "amin", "prod"):
        raise ValueError("unsupported scatter reduction")
    if type(alpha) not in (float, int):
        raise TypeError("unsupported update multiplier")
    if not x.is_floating_point() and isinstance(alpha, float):
        raise TypeError("integral updates require an integral alpha")
    scalar = x.ndim == 0
    if scalar and index.ndim == 0:
        index = index.view(1)
    x, index, n, k, order, sizes, slices = _normal(x, index, dim, shared)
    if fill:
        if not isinstance(source, torch.Tensor):
            source = torch.tensor([source], dtype=x.dtype, device=x.device)
        if source.numel() != 1:
            raise ValueError("index_fill requires a scalar value")
        src_values = packed(source.view(1))
    else:
        if scalar and source.ndim == 0:
            source = source.view(1)
        if source.ndim != x.ndim:
            raise ValueError("expected source of same rank as destination")
        if shared:
            if source.size(dim) != k or any(
                source.size(i) != x.size(i) for i in order[:-1]
            ):
                raise ValueError("index length or update shape does not match input")
        else:
            if any(a < b for a, b in zip(source.shape, index.shape)):
                raise ValueError("source must cover index shape")
            source = source[tuple(slice(0, length) for length in index.shape)]
        src_values = _flat(source, order)
    check_device([x, source])
    if x.dtype != source.dtype:
        raise TypeError("input and updates must have the same dtype")
    rows = prod(sizes)
    if not rows or not k:
        result = torch.empty_like(x)
        output_copy(x, result)
        return result.view(()) if scalar else result
    if not n:
        raise IndexError("cannot index an empty dimension")
    src = _flat(x[slices], order)
    ids = packed(index) if shared else _flat(index, order)
    dst = torch.empty_like(src)
    errors = torch.empty(rows, dtype=torch.int32, device=x.device)
    ty = "*" + triton_type(src.dtype)
    sig = dict(
        src=ty, index="*" + triton_type(ids.dtype), updates=ty, out=ty, errors="*i32"
    )
    cfg = dict(
        N=n,
        K=k,
        B=triton.next_power_of_2(n),
        SHARED=shared,
        NEGATIVE=fill,
        REDUCE=reduce,
        KEEP=keep,
        FILL=fill,
        ALPHA=alpha,
    )
    for start in range(0, rows, 32):
        r = min(rows - start, 32)
        args = (
            _slice(src, start, r, n),
            ids if shared else _slice(ids, start, r, k),
            src_values if fill else _slice(src_values, start, r, k),
            _slice(dst, start, r, n),
            _slice(errors, start, r, 1),
        )
        launch((_push, sig, cfg), args, r)
    _check_errors(errors)
    if x.dtype == torch.bool:
        dst = dst.view(torch.bool)
    result = dst.view(*sizes, n).permute(tuple(order.index(i) for i in range(x.ndim)))
    if result.shape != x.shape:
        complete = torch.empty_like(x)
        output_copy(x, complete)
        output_copy(result, complete[slices])
        result = complete
    return result.view(()) if scalar else result


def scatter(self, dim, index, src, *, reduce=None, out=None):
    kind = {None: "assign", "add": "sum", "multiply": "prod"}.get(reduce)
    if kind is None:
        raise ValueError("expected 'add' or 'multiply' for scatter")
    return output_copy(_push_rows(self, dim, index, src, kind), out)


def scatter_add(self, dim, index, src, *, out=None):
    return output_copy(_push_rows(self, dim, index, src, "sum"), out)


def scatter_reduce(self, dim, index, src, reduce, *, include_self=True, out=None):
    if reduce not in ("sum", "mean", "amax", "amin", "prod"):
        raise ValueError("unsupported scatter_reduce mode")
    value = _push_rows(self, dim, index, src, reduce, keep=include_self)
    return output_copy(value, out)


def index_add(self, dim, index, source, *, alpha=1, out=None):
    value = _push_rows(self, dim, index, source, "sum", shared=True, alpha=alpha)
    return output_copy(value, out)


def index_copy(self, dim, index, source, *, out=None):
    return output_copy(_push_rows(self, dim, index, source, "assign", shared=True), out)


def index_fill(self, dim, index, value, *, out=None):
    return output_copy(
        _push_rows(self, dim, index, value, "assign", shared=True, fill=True), out
    )


def _inplace(op):
    def invoke(self, *args, **kwargs):
        return op(self, *args, **kwargs, out=self)

    return invoke


def implementations():
    result = dict(
        gather=gather,
        index_select=index_select,
        take=take,
        take_out=take,
        take_along_dim=take_along_dim,
        take_along_dim_out=take_along_dim,
        embedding=embedding,
    )
    for op in (scatter, scatter_add, scatter_reduce, index_add, index_copy, index_fill):
        result[op.__name__] = op
        result[op.__name__ + "_"] = _inplace(op)
        result[op.__name__ + "_out"] = op
    return result
