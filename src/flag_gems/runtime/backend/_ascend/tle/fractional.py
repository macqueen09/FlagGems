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

"""Fractional pooling, its gradient and 2-D/3-D max unpooling for Ascend."""

from math import prod

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import check_device, launch, triton_type
from .geometry import vector
from .indexed import _check_errors, _push_rows
from .patches import _groups
from .pooling import _merge_max
from .rows import packed


@triton.jit
def _fractional(
    x,
    samples,
    out,
    indices,
    errors,
    RANK: tl.constexpr,
    IMAGE: tl.constexpr,
    KERNEL: tl.constexpr,
    OUTPUT: tl.constexpr,
    COVER: tl.constexpr,
    V: tl.constexpr,
    I: tl.constexpr,
    START: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    OFFSET: tl.constexpr,
    TAPS: tl.constexpr,
    Q: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pid = (lane + START) // Q
    cell = (lane + START) % Q
    candidate = tl.arange(0, TAPS)[None, :] + OFFSET
    use = (lane[:, None] < N) & (candidate < V)
    valid = lane < N
    pitch = 1
    loc = 0
    for axis in tl.static_range(RANK - 1, -1, -1):
        q = cell % OUTPUT[axis]
        cell = cell // OUTPUT[axis]
        # ATen stores random samples as W,H for 2-D and D,H,W for 3-D.
        comp = 1 - axis if RANK == 2 else axis
        r = tle.dsa.load(samples + pid * RANK + comp, lane < N, 0).to(tl.float32)
        valid = valid & (r >= 0) & (r < 1)
        end = IMAGE[axis] - KERNEL[axis]
        if OUTPUT[axis] <= 2:
            start = tl.where(q == OUTPUT[axis] - 1, end, 0)
            origin = start
        else:
            scale = end / (OUTPUT[axis] - 1)
            lo = ((q.to(tl.float32) + r) * scale).to(tl.int32) - (r * scale).to(
                tl.int32
            )
            start = tl.where(q == OUTPUT[axis] - 1, end, lo)
            if COVER[axis] == IMAGE[axis]:
                origin = q * 0
            else:
                origin = q * end // (OUTPUT[axis] - 1) - 1
            # Check the interval rather than assuming a rounding error
            # bound for arithmetic close to an integer boundary.
            valid = valid & (start >= 0) & (start <= end)
            valid = (
                valid
                & (origin <= start)
                & (start + KERNEL[axis] <= origin + COVER[axis])
            )
        coord = origin[:, None] + candidate % COVER[axis]
        candidate = candidate // COVER[axis]
        use = use & (coord >= 0) & (coord < IMAGE[axis])
        use = use & (coord >= start[:, None]) & (coord < start[:, None] + KERNEL[axis])
        loc += coord * pitch
        pitch = pitch * IMAGE[axis]
    # Only the membership test depends on samples. Clamp speculative
    # accesses so every lane has a valid static address, including tails.
    plane = tl.where(lane < N, pid, 0)
    address = plane[:, None] * I + tl.minimum(tl.maximum(loc, 0), I - 1)
    values = tle.dsa.load(x + address).to(tl.float32)
    best = tl.max(tl.where(use & (values == values), values, -float("inf")), 1)
    first = tl.min(tl.where(use & (values == best[:, None]), loc, I), 1)
    nan = tl.max(tl.where(use & (values != values), loc, -1), 1)
    winner = tl.where(nan >= 0, nan, first)
    selected = tl.where(use & (loc == winner[:, None]), values, -float("inf"))
    result = tl.where(nan >= 0, float("nan"), tl.max(selected, 1))
    tle.dsa.store(out + lane, result, lane < N)
    tle.dsa.store(indices + lane, winner, lane < N)
    tle.dsa.store(errors + lane, (~valid).to(tl.int32), lane < N)


def _shape(x, rank, size):
    if x.ndim not in (rank + 1, rank + 2) or any(k <= 0 for k in x.shape[-rank - 1 :]):
        raise ValueError("expected a nonempty channel and spatial plane")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("expected float16, bfloat16 or float32")
    shape = (*x.shape[:-rank], *vector(size, rank, minimum=1))
    if max(x.numel(), prod(shape)) > 2**31 - 256:
        raise OverflowError("spatial address exceeds int32")
    return shape


def _window(x, rank, kernel_size, output_size):
    shape = _shape(x, rank, output_size)
    image = tuple(x.shape[-rank:])
    kernel = vector(kernel_size, rank, minimum=1)
    output = shape[-rank:]
    for extent, width, n in zip(image, kernel, output):
        if width + n > extent + 1:
            raise ValueError("fractional pooling window cannot fit")
        if n * extent > 2**31 - 1:
            raise OverflowError("fractional pooling coordinate exceeds int32")
    return shape, image, kernel, output


def _forward(rank):
    def apply(x, kernel_size, output_size, random_samples):
        check_device([x, random_samples])
        shape, image, kernel, output = _window(x, rank, kernel_size, output_size)
        batch = x.size(0) if x.ndim == rank + 2 else 1
        if (
            random_samples.dtype != x.dtype
            or random_samples.ndim != 3
            or random_samples.size(0) < batch
            or random_samples.shape[1:] != (x.size(-rank - 1), rank)
        ):
            raise ValueError(
                "samples must match input type, batch, channels and spatial rank"
            )
        # In exact arithmetic the start is floor(q * scale) or its successor.
        # Cover one more cell on either side, checking the range in the kernel.
        cover = tuple(
            k if n <= 2 else min(i, k + 3) for i, k, n in zip(image, kernel, output)
        )
        volume = prod(cover)
        taps = min(32, max(2, triton.next_power_of_2(volume)))
        block = min(8, 128 // taps)
        size = prod(shape)
        ty = "*" + triton_type(x.dtype)
        spec = dict(x=ty, samples=ty, out=ty, indices="*i64", errors="*i32")
        cfg = dict(
            RANK=rank,
            IMAGE=image,
            KERNEL=kernel,
            OUTPUT=output,
            COVER=cover,
            V=volume,
            BLOCK=block,
            I=prod(image),
            TAPS=taps,
            Q=prod(output),
        )
        data, samples = packed(x), packed(random_samples[:batch])
        acc = None
        for offset in range(0, volume, taps):
            out = torch.empty(size, dtype=x.dtype, device=x.device)
            indices = torch.empty_like(out, dtype=torch.int64)
            errors = torch.empty_like(out, dtype=torch.int32)
            for start, count, blocks in _groups(size, block):
                args = [
                    data,
                    samples,
                    *(v.narrow(0, start, count) for v in (out, indices, errors)),
                ]
                constants = dict(cfg, START=start, N=count, OFFSET=offset)
                launch((_fractional, spec, constants), args, blocks, partial=True)
            _check_errors(errors)
            acc = (out, indices) if acc is None else _merge_max(acc, (out, indices))
        return tuple(a.view(shape) for a in acc)

    return apply


def _scatter(x, indices, shape, rank, operation):
    check_device([x, indices])
    if indices.dtype != torch.int64 or indices.shape != x.shape:
        raise ValueError(
            "indices must be int64 with the same shape as the pooled values"
        )
    planes = prod(shape[:-rank])
    zeros = torch.zeros((planes, prod(shape[-rank:])), dtype=x.dtype, device=x.device)
    src = prod(x.shape[-rank:])
    result = _push_rows(
        zeros,
        1,
        packed(indices).view(planes, src),
        packed(x).view(planes, src),
        operation,
    )
    return result.view(shape)


def _backward(rank):
    def apply(grad, x, kernel_size, output_size, indices):
        check_device([grad, x, indices])
        shape, _, _, _ = _window(x, rank, kernel_size, output_size)
        if grad.shape != shape or grad.dtype != x.dtype:
            raise ValueError("inconsistent fractional pooling gradient")
        return _scatter(grad, indices, x.shape, rank, "sum")

    return apply


def _unpool(rank):
    def apply(x, indices, output_size, stride=None, padding=None):
        shape = _shape(x, rank, output_size)
        if rank == 3:
            vector(stride, rank, minimum=1)
            vector(padding, rank)
        return _scatter(x, indices, shape, rank, "assign")

    return apply


def implementations():
    table = {}
    for rank in (2, 3):
        name = f"fractional_max_pool{rank}d"
        table[name] = _forward(rank)
        table[name + "_backward"] = _backward(rank)
        table[f"max_unpool{rank}d"] = _unpool(rank)
    return table
