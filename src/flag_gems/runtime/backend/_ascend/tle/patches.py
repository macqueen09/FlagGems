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

"""Patch extraction and its adjoint for Ascend TLE.

Tile over flattened positions. Each output lane has one owner, including
overlapping windows in the adjoint. All number crunching happens on device.
"""

from math import prod

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import check_device, launch, triton_type
from .geometry import windows
from .rows import packed


@triton.jit
def _extract(
    x,
    out,
    IMAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    OUTPUT: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    DILATION: tl.constexpr,
    RANK: tl.constexpr,
    I: tl.constexpr,
    Q: tl.constexpr,
    V: tl.constexpr,
    START: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    position = lane + START
    cell = position % Q
    tap = position // Q % V
    index = position // (Q * V) * I
    valid = lane < N
    pitch = 1
    for axis in tl.static_range(RANK - 1, -1, -1):
        q = cell % OUTPUT[axis]
        k = tap % WINDOW[axis]
        coord = q * STRIDE[axis] + k * DILATION[axis] - PAD[axis]
        valid = valid & (coord >= 0) & (coord < IMAGE[axis])
        index += coord * pitch
        pitch = pitch * IMAGE[axis]
        cell = cell // OUTPUT[axis]
        tap = tap // WINDOW[axis]
    value = tle.dsa.load(x + index, valid, 0)
    tle.dsa.store(out + lane, value, lane < N)


@triton.jit
def _assemble(
    x,
    out,
    IMAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    OUTPUT: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    DILATION: tl.constexpr,
    RANK: tl.constexpr,
    I: tl.constexpr,
    Q: tl.constexpr,
    V: tl.constexpr,
    START: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    OFFSET: tl.constexpr,
    TAPS: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pixel = lane + START
    address = pixel[:, None] % I
    tap = OFFSET + tl.arange(0, TAPS)[None, :]
    index = ((pixel[:, None] // I) * V + tap) * Q
    valid = (lane[:, None] < N) & (tap < V)
    pitch = 1
    for axis in tl.static_range(RANK - 1, -1, -1):
        i = address % IMAGE[axis]
        k = tap % WINDOW[axis]
        first = i + PAD[axis] - k * DILATION[axis]
        q = first // STRIDE[axis]
        valid = valid & (first >= 0) & (first % STRIDE[axis] == 0) & (q < OUTPUT[axis])
        index += q * pitch
        pitch = pitch * OUTPUT[axis]
        address = address // IMAGE[axis]
        tap = tap // WINDOW[axis]
    data = tle.dsa.load(x + index, valid, 0)
    value = tl.sum(data.to(tl.float32), 1)
    tle.dsa.store(out + lane, value, lane < N)


def _groups(size, block):
    for start in range(0, size, 32 * block):
        n = min(size - start, 32 * block)
        yield start, n, (n + block - 1) // block


def patches(x, geometry, *, reverse=False, dtype=None):
    """Apply a single image's extraction (C, ...) or adjoint (C*V, Q)."""
    from .contraction import _combine

    check_device([x])
    if x.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise TypeError("expected half, bfloat16 or float image")
    v, q = geometry.volume, prod(geometry.output)
    if reverse:
        if x.ndim != 2 or x.shape[0] % v or x.shape[1] != q:
            raise ValueError("inconsistent patch matrix")
        shape = (x.shape[0] // v, *geometry.image)
    else:
        if tuple(x.shape[1:]) != geometry.image:
            raise ValueError("inconsistent image geometry")
        shape = (x.shape[0] * v, q)
    n = prod(shape)
    if max(n, x.numel()) > 2**31 - 256:
        raise OverflowError("patch matrix offsets exceed int32")
    data = packed(x)
    dtype = dtype or x.dtype
    block = 16 if reverse else 64
    taps = min(64, max(2, triton.next_power_of_2(v)))
    worktype = torch.float32 if reverse and taps < v else dtype
    spec = dict(x="*" + triton_type(data.dtype), out="*" + triton_type(worktype))
    total = None
    for offset in range(0, v if reverse else 1, taps):
        part = torch.empty(n, device=x.device, dtype=worktype)
        cfg = geometry.constants()
        if reverse:
            cfg.update(OFFSET=offset, TAPS=taps)
        for start, count, blocks in _groups(n, block):
            params = dict(cfg, START=start, N=count, BLOCK=block)
            dst = part.narrow(0, start, count)
            launch(
                (_assemble if reverse else _extract, spec, params),
                [data, dst],
                blocks,
                partial=True,
            )
        total = part if total is None else _combine(total, part)
    return _combine(total, dtype=dtype).view(shape)


def _apply(x, geometry, axis, reverse):
    from .rows import output_copy

    if x.ndim == axis:
        return patches(x, geometry, reverse=reverse)
    if x.ndim != axis + 1:
        raise ValueError("unexpected input rank")
    if reverse:
        shape = (x.size(0), x.size(1) // geometry.volume, *geometry.image)
    else:
        shape = (x.size(0), x.size(1) * geometry.volume, prod(geometry.output))
    result = torch.empty(shape, device=x.device, dtype=x.dtype)
    for batch in range(x.size(0)):
        output_copy(patches(x[batch], geometry, reverse=reverse), result[batch])
    return result


def im2col(x, kernel_size, dilation, padding, stride):
    geometry = windows(x.shape[-2:], kernel_size, stride, padding, dilation)
    return _apply(x, geometry, 3, False)


def col2im(x, output_size, kernel_size, dilation, padding, stride):
    geometry = windows(output_size, kernel_size, stride, padding, dilation)
    return _apply(x, geometry, 2, True)
