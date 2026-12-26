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

"""Stable value/index selection with a common TLE sorting network."""

from math import prod

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import check_device, launch, mode, triton_type
from .layout import storage
from .rows import axes, output_copy, packed

_RUN = 64


@triton.jit
def _key(x):
    if tl.constexpr(x.dtype.is_floating()):
        return x.to(tl.float32)
    elif tl.constexpr(x.dtype == tl.int64):
        return x
    else:
        return x.to(tl.int32)


@triton.jit
def _earlier(a, ia, b, ib, DESC: tl.constexpr):
    # Equal values are ordered by the original index. Invalid lanes use
    # index -1 and always come after real data, even NaNs and infinities.
    if DESC:
        before = (a > b) | ((a != a) & (b == b))
    else:
        before = (a < b) | ((a == a) & (b != b))
    equal = (a == b) | ((a != a) & (b != b))
    return (ia >= 0) & ((ib < 0) | before | (equal & (ia < ib)))


@triton.jit
def _pair(
    a,
    ia,
    b,
    ib,
    lo,
    ilo,
    hi,
    ihi,
    SHIFT: tl.constexpr,
    B: tl.constexpr,
    DESC: tl.constexpr,
):
    lane = tl.arange(0, B)
    left = tl.program_id(0) * B + lane
    if SHIFT:
        right = (tl.num_programs(0) * B - 1) - left
    else:
        right = left
    x = _key(tle.dsa.load(a + left))
    y = _key(tle.dsa.load(b + right))
    i = tle.dsa.load(ia + left)
    j = tle.dsa.load(ib + right)
    if SHIFT:
        j = tl.where(j >= 0, j + SHIFT, j)
    keep = _earlier(x, i, y, j, DESC)
    tle.dsa.store(lo + left, tl.where(keep, x, y))
    tle.dsa.store(ilo + left, tl.where(keep, i, j))
    tle.dsa.store(hi + left, tl.where(keep, y, x))
    tle.dsa.store(ihi + left, tl.where(keep, j, i))


@triton.jit
def _finish(a, ia, out, idx, B: tl.constexpr, DESC: tl.constexpr):
    lane = tl.arange(0, B)
    pos = tl.program_id(0) * B + lane
    x = _key(tle.dsa.load(a + pos))
    i = tle.dsa.load(ia + pos)
    for depth in tl.static_range(tl.standard._log2(B)):
        peer = lane ^ (B >> (depth + 1))
        y = tl.gather(x, peer, axis=0)
        j = tl.gather(i, peer, axis=0)
        keep = _earlier(x, i, y, j, DESC) == (lane < peer)
        x = tl.where(keep, x, y)
        i = tl.where(keep, i, j)
    tle.dsa.store(out + pos, x)
    tle.dsa.store(idx + pos, i)


@triton.jit
def _order(
    src,
    values,
    indices,
    N: tl.constexpr,
    B: tl.constexpr,
    K: tl.constexpr,
    DESC: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    x = tle.dsa.load(src + row * N + lane, lane < N, 0)
    val, idx = tle.dsa.sort_pairs(_key(x), N, DESC)
    if K > N:
        idx = tl.where(idx < N, idx, -1)
    tle.dsa.store(values + row * K + lane, val, lane < K)
    tle.dsa.store(indices + row * K + lane, idx.to(tl.int64), lane < K)


@triton.jit
def _pad(values, indices, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    tle.dsa.store(values + pos, tl.full((B,), 0, tl.int32))
    tle.dsa.store(indices + pos, tl.full((B,), -1, tl.int64))


def _packed_row(source, output, index, descending):
    """Keep packed proposals within one final tile. All four runs are full."""
    from ..ops._sort_tle import _sort_runs, _sort_stream

    n = source.numel()
    if n not in (32, 64) or source.dtype != torch.float32 or output.numel() != n:
        raise ValueError("expected one complete packed float32 row")
    proposals = torch.empty(2 * n, device=source.device, dtype=torch.float32)
    first = dict(X="*fp32", Packed="*fp32")
    cfg = dict(N=n, TILES=4, B=n // 4, DESC=descending)
    launch((_sort_runs, first, cfg), [source, proposals], 4, partial=True)
    last = dict(X="*fp32", Src="*fp32", Y="*i32", I="*i64")
    cfg = dict(
        Dst=None,
        N=n,
        RUN=n // 4,
        GROUPS=1,
        W=n,
        FINAL=True,
        DESC=descending,
        TILE_FINAL=True,
    )
    launch(
        (_sort_stream, last, cfg),
        [source, proposals, output.view(torch.int32), index],
        1,
        partial=True,
    )


def _merge_row(source, output, index, descending):
    """Merge tile-sized sorted runs. Bound each launch independently of row length."""
    n = source.numel()
    pitch = triton.next_power_of_2(n)
    tile = _RUN
    key = "*" + triton_type(source.dtype)
    tags = "*i64"
    params = dict(B=tile, DESC=descending)

    def buffers():
        return (
            torch.empty(pitch, dtype=source.dtype, device=source.device),
            torch.empty(pitch, dtype=torch.int64, device=source.device),
        )

    def span(pair, offset, count):
        return tuple(t.narrow(0, offset, count) for t in pair)

    def slices(length):
        for start in range(0, length, 8 * tile):
            yield start, min(8 * tile, length - start)

    runs, tmp = buffers(), buffers()
    full = n // tile * tile
    specs = dict(src=key, values=key, indices=tags)
    # Compile one run once. Reuse it on all complete tiles. The unrolled
    # network already contains log2(tile)*(log2(tile)+1)/2 full-width passes.
    for pos in range(0, full, tile):
        args = (source.narrow(0, pos, tile), *span(runs, pos, tile))
        launch((_order, specs, dict(N=tile, K=tile, **params)), args, 1)
    if n != full:
        args = (source.narrow(0, full, n - full), *span(runs, full, tile))
        launch((_order, specs, dict(N=n - full, K=tile, **params)), args, 1)
        full += tile
    for pos, count in slices(pitch - full):
        launch(
            (_pad, dict(values=key, indices=tags), dict(B=tile)),
            span(runs, full + pos, count),
            count // tile,
        )

    width = tile
    pairs = dict(a=key, ia=tags, b=key, ib=tags, lo=key, ilo=tags, hi=key, ihi=tags)
    while width < pitch:
        # Mirror the right half once, then compare equal lanes in each
        # successively shorter interval. Tags are relative to the run.
        gap = width
        while gap >= tile:
            shift = width if gap == width else 0
            for base in range(0, pitch, 2 * gap):
                for pos, count in slices(gap):
                    right = gap - pos - count if shift else pos
                    args = (
                        *span(runs, base + pos, count),
                        *span(runs, base + gap + right, count),
                        *span(tmp, base + pos, count),
                        *span(tmp, base + gap + pos, count),
                    )
                    launch(
                        (_pair, pairs, dict(SHIFT=shift, **params)), args, count // tile
                    )
            runs, tmp = tmp, runs
            gap //= 2
        for pos, count in slices(pitch):
            args = (*span(runs, pos, count), *span(tmp, pos, count))
            launch(
                (_finish, dict(a=key, ia=tags, out=key, idx=tags), params),
                args,
                count // tile,
            )
        runs, tmp = tmp, runs
        width *= 2
    output_copy(runs[0].narrow(0, 0, output.numel()), output)
    output_copy(runs[1].narrow(0, 0, index.numel()), index)


def _select(x, dim, descending, k):
    check_device([x])
    if x.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
        torch.bool,
    ):
        raise TypeError("unsupported stable selection keys")
    (axis,) = axes(x.ndim, dim)
    scalar = x.ndim == 0
    if scalar:
        x = x.view(1)
    order = tuple(i for i in range(x.ndim) if i != axis) + (axis,)
    shape = tuple(x.shape[i] for i in order)
    rows = prod(shape[:-1])
    n = shape[-1]
    if k is None:
        k = n
    if not 0 <= k <= n:
        raise ValueError("k outside the selected dimension")
    values = torch.empty(rows * k, dtype=x.dtype, device=x.device)
    indices = torch.empty(rows * k, dtype=torch.int64, device=x.device)
    if rows and k:
        src = storage(packed(x, order))
        ty = "*" + triton_type(src.dtype)
        sig = dict(src=ty, values=ty, indices="*i64")
        kw = dict(N=n, B=max(32, triton.next_power_of_2(n)), K=k, DESC=bool(descending))
        if mode() == "agent" and x.dtype == torch.float32 and k == n and n in (32, 64):
            for row in range(rows):
                _packed_row(
                    src.narrow(0, row * n, n),
                    values.narrow(0, row * n, n),
                    indices.narrow(0, row * n, n),
                    bool(descending),
                )
        elif n > _RUN:
            for row in range(rows):
                _merge_row(
                    packed(src.narrow(0, row * n, n)),
                    storage(values).narrow(0, row * k, k),
                    indices.narrow(0, row * k, k),
                    bool(descending),
                )
        else:
            batch = 1 if n > 32 else min(4, rows)
            for start in range(0, rows, batch):
                count = min(rows - start, batch)
                x0 = packed(src.narrow(0, start * n, count * n))
                dest = [
                    t.narrow(0, start * k, count * k)
                    for t in (storage(values), indices)
                ]
                buffers = [
                    torch.empty_like(t) if t.data_ptr() % 32 else t for t in dest
                ]
                launch((_order, sig, kw), [x0, *buffers], count)
                for data, target in zip(buffers, dest):
                    if data is not target:
                        output_copy(data, target)
    inverse = tuple(order.index(i) for i in range(x.ndim))
    if scalar and k:
        return values.view(()), indices.view(())
    return tuple(t.view(shape[:-1] + (k,)).permute(inverse) for t in (values, indices))


def sort(inp, dim=-1, descending=False):
    return torch.return_types.sort(_select(inp, dim, descending, None))


def sort_stable(inp, *, stable, dim=-1, descending=False):
    return sort(inp, dim, descending)


def topk(x, k, dim=-1, largest=True, sorted=True):
    return torch.return_types.topk(_select(x, dim, largest, k))


def argsort(inp, dim=-1, descending=False):
    return _select(inp, dim, descending, None)[1]


def msort(inp):
    return _select(inp, 0, False, None)[0]


def msort_out(inp, *, out):
    return output_copy(msort(inp), out)


def _rank(inp, dim, keepdim, position):
    (axis,) = axes(inp.ndim, dim)
    n = inp.size(axis) if inp.ndim else 1
    if not 0 <= position < n:
        raise IndexError("rank outside the selected dimension")
    result = _select(inp, axis, False, position + 1)
    if not inp.ndim:
        return result
    return tuple(
        t.narrow(axis, position, 1) if keepdim else t.select(axis, position)
        for t in result
    )


def kthvalue(inp, k, dim=-1, keepdim=False):
    return torch.return_types.kthvalue(_rank(inp, dim, keepdim, k - 1))


@triton.jit
def _median_index(
    x,
    prev,
    out,
    IGNORE: tl.constexpr,
    N: tl.constexpr,
    FULL: tl.constexpr,
    LAST: tl.constexpr,
    B: tl.constexpr,
):
    lane = tl.arange(0, B)
    v = tle.dsa.load(x + lane, lane < N, 0).to(tl.float32)
    count = tl.sum(((v == v) & (lane < N)).to(tl.int64), 0)
    if prev is not None:
        count = count + tle.dsa.load(prev)
    if LAST:
        if IGNORE:
            # For an all-NaN slice the first NaN is selected.
            pos = (tl.maximum(count, 1) - 1) // 2
        else:
            pos = tl.where(count == FULL, (FULL - 1) // 2, count)
        tle.dsa.store(out, pos)
    else:
        tle.dsa.store(out, count)


def _middle(inp, dim, keepdim, ignore):
    from .indexed import gather

    check_device([inp])
    (axis,) = axes(inp.ndim, dim)
    n = inp.size(axis) if inp.ndim else 1
    if n == 0:
        raise IndexError("median cannot reduce an empty dimension")
    if not inp.is_floating_point() or not inp.ndim:
        return _rank(inp, dim, keepdim, (n - 1) // 2)
    order = tuple(i for i in range(inp.ndim) if i != axis) + (axis,)
    x = inp.permute(order)
    shape = (*x.shape[:-1], 1)
    values, tags = _select(x, -1, False, None)
    src = packed(values)
    rows = prod(shape)
    positions = torch.empty(rows, dtype=torch.int64, device=inp.device)
    tile = 256
    for row in range(rows):
        prev = None
        data = packed(src.narrow(0, row * n, n))
        for start in range(0, n, tile):
            size = min(tile, n - start)
            last = start + size == n
            dst = torch.empty_like(positions[:1])
            spec = dict(x="*" + triton_type(src.dtype))
            args = [data.narrow(0, start, size)]
            meta = dict(N=size, FULL=n, LAST=last, IGNORE=ignore, B=tile)
            if prev is not None:
                spec["prev"] = "*i64"
                args.append(prev)
            else:
                meta["prev"] = None
            spec["out"] = "*i64"
            launch((_median_index, spec, meta), [*args, dst], 1)
            prev = dst
        output_copy(prev, positions.narrow(0, row, 1))
    idx = positions.view(shape)
    pair = tuple(gather(t, -1, idx) for t in (values, tags))
    if keepdim:
        return tuple(t.movedim(-1, axis) for t in pair)
    return tuple(t.squeeze(-1) for t in pair)


def _all(inp, ignore):
    check_device([inp])
    if not inp.numel():
        from .row_stream import empty

        result = torch.empty(1, device=inp.device, dtype=inp.dtype)
        if not inp.is_floating_point():
            raise IndexError("median of empty integral storage")
        empty("mean", result, None, None)
        return result.view(())
    return _middle(packed(inp).view(inp.dtype), 0, False, ignore)[0]


def median(inp):
    return _all(inp, False)


def nanmedian(inp):
    return _all(inp, True)


def median_dim(inp, dim=-1, keepdim=False):
    return torch.return_types.median(_middle(inp, dim, keepdim, False))


def nanmedian_dim(inp, dim=-1, keepdim=False):
    return torch.return_types.nanmedian(_middle(inp, dim, keepdim, True))


def median_out(inp, *, out):
    return output_copy(median(inp), out)


def nanmedian_out(inp, *, out):
    return output_copy(nanmedian(inp), out)


def median_dim_values(inp, dim=-1, keepdim=False, *, values, indices):
    v, i = median_dim(inp, dim, keepdim)
    return output_copy(v, values), output_copy(i, indices)


def nanmedian_dim_values(inp, dim=-1, keepdim=False, *, values, indices):
    v, i = nanmedian_dim(inp, dim, keepdim)
    return output_copy(v, values), output_copy(i, indices)


def implementations():
    return {
        fn.__name__: fn
        for fn in (
            sort,
            sort_stable,
            topk,
            argsort,
            msort,
            msort_out,
            kthvalue,
            median,
            median_out,
            median_dim,
            median_dim_values,
            nanmedian,
            nanmedian_out,
            nanmedian_dim,
            nanmedian_dim_values,
        )
    }
