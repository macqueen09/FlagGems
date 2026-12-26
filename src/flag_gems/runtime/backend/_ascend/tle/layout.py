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

"""Explicit layout conversion for pointwise tile operands."""

from math import prod

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import chunks, launch, triton_type


@triton.jit
def _transfer(x, y, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tle.dsa.load(x + i, i < N, 0)
    tle.dsa.store(y + i, v, i < N)


@triton.jit
def _layout(
    x,
    y,
    N: tl.constexpr,
    B: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    OFFSET: tl.constexpr,
    PACK: tl.constexpr,
):
    lane = tl.arange(0, B)
    left = lane
    offset = tl.full((B,), OFFSET, tl.int32)
    for j in tl.static_range(len(SHAPE)):
        offset = offset + (left % SHAPE[-1 - j]) * STRIDES[-1 - j]
        left = left // SHAPE[-1 - j]
    if PACK:
        v = tle.dsa.load(x + offset, lane < N, 0)
        tle.dsa.store(y + lane, v, lane < N)
    else:
        v = tle.dsa.load(x + lane, lane < N, 0)
        tle.dsa.store(y + offset, v, lane < N)


@triton.jit
def _window(
    x,
    y,
    N: tl.constexpr,
    B: tl.constexpr,
    DIMS: tl.constexpr,
    SX: tl.constexpr,
    SY: tl.constexpr,
    OX: tl.constexpr,
    OY: tl.constexpr,
):
    lane = tl.arange(0, B)
    left = lane
    ix = tl.full((B,), OX, tl.int32)
    iy = tl.full((B,), OY, tl.int32)
    for j in tl.static_range(len(DIMS)):
        digit = left % DIMS[-1 - j]
        ix = ix + digit * SX[-1 - j]
        iy = iy + digit * SY[-1 - j]
        left = left // DIMS[-1 - j]
    data = tle.dsa.load(x + ix, lane < N, 0)
    tle.dsa.store(y + iy, data, lane < N)


def _move(backing, scratch, shape, strides, offset, write):
    from .windows import contiguous_strides, partitions

    dense = contiguous_strides(shape)
    ty = "*" + triton_type(backing.dtype)
    for dims, physical_window, dense_window in partitions(
        shape, strides, offset, backing.element_size()
    ):
        a, b = (backing, physical_window, strides), (scratch, dense_window, dense)
        if write:
            a, b = b, a
        src, (i, sx, ox), steps_in = a
        dst, (j, sy, oy), steps_out = b
        buffers = (src.narrow(0, i, sx), dst.narrow(0, j, sy))
        count = prod(dims)
        constants = dict(
            N=count,
            B=max(32, triton.next_power_of_2(count)),
            DIMS=dims,
            SX=steps_in,
            SY=steps_out,
            OX=ox,
            OY=oy,
        )
        # Neighboring windows can share alignment padding. Launch them in
        # stream order and preserve every destination byte outside the tile.
        launch(
            (_window, dict(x=ty, y=ty), constants),
            buffers,
            1,
            partial=sy != count or oy != 0,
        )


def copy_flat(src, dst, block=128):
    if src.numel() != dst.numel() or src.dtype != dst.dtype:
        raise ValueError("device copy type or extent mismatch")
    ty = "*" + triton_type(src.dtype)
    for start, count, blocks in chunks(src.numel(), block):
        data = [x.narrow(0, start, count) for x in (src, dst)]
        launch((_transfer, dict(x=ty, y=ty), dict(N=count, B=block)), data, blocks)


def _contiguous(shape, strides):
    pitch = 1
    for n, stride in zip(reversed(shape), reversed(strides)):
        if n > 1 and stride != pitch:
            return False
        pitch *= n
    return True


def storage(tensor):
    """Interpret torch.bool via the existing 1-byte ATen storage ABI."""
    return tensor.view(torch.int8) if tensor.dtype == torch.bool else tensor


def physical(view):
    tensor = storage(view.unwrap())
    if view.dtype != view.unwrap().dtype:
        raise TypeError("reinterpretation requires an explicit storage conversion")
    shape = tuple(view.shape)
    strides = tuple(view.stride())
    offsets = [(n - 1) * s for n, s in zip(shape, strides)]
    lo = sum(min(k, 0) for k in offsets)
    hi = sum(max(k, 0) for k in offsets)
    offset = tensor.storage_offset() + view.offset + lo
    prefix = offset % (32 // tensor.element_size())
    span = prefix + hi - lo + 1
    if min(offset, span) < 0 or span > 2**31 - 1:
        raise ValueError("invalid physical extent")
    backing = tensor.as_strided((span,), (1,), storage_offset=offset - prefix)
    return backing, shape, strides, prefix - lo


def materialize(view, write=False):
    """Return a compact logical tensor and a device write-back when needed."""
    if not view.numel():
        raw = storage(view.unwrap())
        return torch.empty(0, dtype=raw.dtype, device=raw.device), None
    data, shape, strides, offset = physical(view)
    n = prod(shape)
    if offset == 0 and _contiguous(shape, strides):
        return data, None
    if write:
        # Cover the stride span in increasing order. Each new outer step
        # must start past the entire preceding slab, including holes.
        span = 1
        for stride, extent in sorted(
            (abs(s), k) for k, s in zip(shape, strides) if k > 1
        ):
            if stride < span:
                raise ValueError("write-back requires a non-overlapping output")
            span += (extent - 1) * stride
    buf = torch.empty(n, device=data.device, dtype=data.dtype)
    if n == 1 and data.numel() == 1:
        return data, None
    if n > 2048 or (data.numel() + n) * data.element_size() > 32768:
        if write:
            return buf, lambda: _move(data, buf, shape, strides, offset, True)
        _move(data, buf, shape, strides, offset, False)
        return buf, None
    width = max(32, triton.next_power_of_2(n))
    ty = "*" + triton_type(data.dtype)
    constants = dict(
        N=n, B=width, SHAPE=shape, STRIDES=strides, OFFSET=offset, PACK=not write
    )
    spec = (_layout, dict(x=ty, y=ty), constants)
    if write:
        partial = data.numel() != n or offset != 0
        return buf, lambda: launch(spec, (buf, data), 1, partial=partial)
    launch(spec, (data, buf), 1)
    return buf, None


def overlap(a, b):
    return a.data_ptr() < b.data_ptr() + b.numel() * b.element_size() and (
        b.data_ptr() < a.data_ptr() + a.numel() * a.element_size()
    )
