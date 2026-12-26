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

"""Output-owned TLE pooling and its adjoint.

For an overlapping window, each backward lane enumerates all incident
windows. No atomic updates or duplicate writers are needed. Saved indices
are in flattened spatial coordinates relative to a single channel.
"""

from math import prod
from operator import index

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import check_device, launch, triton_type
from .geometry import adaptive, windows
from .patches import _groups
from .rows import output_copy, packed


@triton.jit
def _pool(
    src,
    indices,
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
    MAXIMUM: tl.constexpr,
    ADAPT: tl.constexpr,
    BACK: tl.constexpr,
    INCLUDE: tl.constexpr,
    DIVISOR: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    position = lane + START
    tap = OFFSET + tl.arange(0, TAPS)[None, :]
    valid = (lane[:, None] < N) & (tap < V)
    remaining = position[:, None]
    spatial = 0
    pitch = 1
    count = 1
    for axis in tl.static_range(RANK - 1, -1, -1):
        k = tap % WINDOW[axis]
        tap = tap // WINDOW[axis]
        if BACK:
            i = remaining % IMAGE[axis]
            remaining = remaining // IMAGE[axis]
            if ADAPT:
                q = i * OUTPUT[axis] // IMAGE[axis] + k
                valid = valid & (q * IMAGE[axis] < (i + 1) * OUTPUT[axis])
            else:
                first = i + PAD[axis] - k * DILATION[axis]
                q = first // STRIDE[axis]
                valid = valid & (first >= 0) & (first % STRIDE[axis] == 0)
            valid = valid & (q < OUTPUT[axis])
            spatial += q * pitch
            pitch = pitch * OUTPUT[axis]
        else:
            q = remaining % OUTPUT[axis]
            remaining = remaining // OUTPUT[axis]
        if ADAPT:
            lo = q * IMAGE[axis] // OUTPUT[axis]
            hi = ((q + 1) * IMAGE[axis] + OUTPUT[axis] - 1) // OUTPUT[axis]
            width = hi - lo
            if not BACK:
                i = lo + k
                valid = valid & (i < hi)
        else:
            lo = q * STRIDE[axis] - PAD[axis]
            if not MAXIMUM:
                bound = PAD[axis] if INCLUDE else 0
                width = tl.minimum(lo + WINDOW[axis], IMAGE[axis] + bound) - tl.maximum(
                    lo, -bound
                )
            if not BACK:
                i = lo + k * DILATION[axis]
                valid = valid & (i >= 0) & (i < IMAGE[axis])
        if not BACK:
            spatial += i * pitch
            pitch = pitch * IMAGE[axis]
        if not MAXIMUM and DIVISOR == 0:
            count = count * width

    offset = remaining * pitch + spatial
    x = tle.dsa.load(src + offset, valid, 0).to(tl.float32)
    if MAXIMUM:
        if BACK:
            saved = tle.dsa.load(indices + offset, valid, -1)
            grad = tl.where(saved == position[:, None] % I, x, 0.0)
            value = tl.sum(grad, 1)
        else:
            best = tl.max(tl.where(valid & (x == x), x, -float("inf")), 1)
            first = tl.min(tl.where(valid & (x == best[:, None]), spatial, I), 1)
            last_nan = tl.max(tl.where(valid & (x != x), spatial, -1), 1)
            winner = tl.where(last_nan >= 0, last_nan, first)
            # Preserve the sign of zero and explicitly propagate NaNs.
            selected = tl.where(valid & (spatial == winner[:, None]), x, -float("inf"))
            value = tl.where(last_nan >= 0, float("nan"), tl.max(selected, 1))
            tle.dsa.store(indices + lane, winner, lane < N)
    else:
        if DIVISOR != 0:
            value = tl.sum(x, 1) / DIVISOR
        elif BACK:
            value = tl.sum(x / tl.maximum(count, 1), 1)
        else:
            value = tl.sum(x, 1) / tl.max(tl.maximum(count, 1), 1)
    tle.dsa.store(out + lane, value, lane < N)


@triton.jit
def _merge(a, ai, b, bi, out, oi, N: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pos < N
    x = tle.dsa.load(a + pos, mask, 0)
    ix = tle.dsa.load(ai + pos, mask, 0)
    y = tle.dsa.load(b + pos, mask, 0)
    iy = tle.dsa.load(bi + pos, mask, 0)
    use_y = (y != y) | (y > x) | ((y == x) & (iy < ix))
    tle.dsa.store(out + pos, tl.where(use_y, y, x), mask)
    tle.dsa.store(oi + pos, tl.where(use_y, iy, ix), mask)


def _merge_max(left, right):
    a, ai = left
    b, bi = right
    result = torch.empty_like(a)
    positions = torch.empty_like(ai)
    ty = "*" + triton_type(a.dtype)
    spec = dict(a=ty, ai="*i64", b=ty, bi="*i64", out=ty, oi="*i64")
    for start, count, blocks in _groups(a.numel(), 32):
        args = [t.narrow(0, start, count) for t in (a, ai, b, bi, result, positions)]
        launch((_merge, spec, dict(N=count, BLOCK=32)), args, blocks, partial=True)
    return result, positions


def _apply(
    x,
    geometry,
    *,
    maximum=False,
    adapt=False,
    include=True,
    divisor=None,
    grad=None,
    saved=None,
):
    from .contraction import _combine

    back = grad is not None
    rank = len(geometry.image)
    check_device([a for a in (x, grad, saved) if a is not None])
    if x.ndim not in (rank + 1, rank + 2) or not x.size(-rank - 1):
        raise ValueError("expected a channel dimension and an optional batch")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("expected a floating-point pooling input")
    shape = (*x.shape[:-rank], *geometry.output)
    if back and (grad.shape != shape or grad.dtype != x.dtype):
        raise ValueError("inconsistent pooling gradient")
    if (
        maximum
        and back
        and (saved is None or saved.dtype != torch.int64 or saved.shape != shape)
    ):
        raise ValueError("pooling backward requires matching long indices")
    if divisor is not None and index(divisor) == 0:
        raise ValueError("pooling divisor cannot be zero")
    if max(prod(shape), x.numel()) > 2**31 - 256:
        raise OverflowError("pooling offset exceeds int32")
    params = geometry.constants()
    if adapt and back:
        inverse = adaptive(geometry.output, geometry.image)
        params.update(WINDOW=inverse.kernel, V=inverse.volume)
    taps = min(32, max(2, triton.next_power_of_2(params["V"])))
    block = min(16, 128 // taps)
    params.update(
        BLOCK=block,
        TAPS=taps,
        MAXIMUM=maximum,
        ADAPT=adapt,
        BACK=back,
        INCLUDE=bool(include),
        DIVISOR=0 if divisor is None else index(divisor),
    )
    size = x.numel() if back else prod(shape)
    work = torch.float32 if params["V"] > taps and (back or not maximum) else x.dtype
    data = packed(grad if back else x)
    sig = dict(src="*" + triton_type(x.dtype))
    if maximum:
        sig["indices"] = "*i64"
        if back:
            saved = packed(saved)
    else:
        params["indices"] = None
    sig["out"] = "*" + triton_type(work)
    result = None
    for offset in range(0, params["V"], taps):
        part = torch.empty(size, dtype=work, device=x.device)
        positions = (
            torch.empty_like(part, dtype=torch.int64) if maximum and not back else None
        )
        for start, n, blocks in _groups(size, block):
            args = [data]
            if maximum:
                args.append(saved if back else positions.narrow(0, start, n))
            args.append(part.narrow(0, start, n))
            config = dict(params, OFFSET=offset, START=start, N=n)
            launch((_pool, sig, config), args, blocks, partial=True)
        if result is None:
            result = part, positions
        elif maximum and not back:
            result = _merge_max(result, (part, positions))
        else:
            result = _combine(result[0], part), None
    out, positions = result
    if maximum and not back:
        return out.view(shape), positions.view(shape)
    return _combine(out, dtype=x.dtype).view(x.shape if back else shape)


def _adaptive(rank, maximum, backward):
    def forward(x, output_size, *, out=None):
        g = adaptive(x.shape[-rank:], output_size)
        result = _apply(x, g, maximum=maximum, adapt=True)
        return result if maximum else output_copy(result, out)

    def adjoint(grad_output, x, indices=None, *, grad_input=None):
        g = adaptive(x.shape[-rank:], grad_output.shape[-rank:])
        result = _apply(
            x, g, maximum=maximum, adapt=True, grad=grad_output, saved=indices
        )
        return output_copy(result, grad_input)

    return adjoint if backward else forward


def _average(rank, backward):
    def run(
        x,
        kernel_size,
        stride=(),
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
        divisor_override=None,
        *,
        grad=None,
    ):
        g = windows(
            x.shape[-rank:],
            kernel_size,
            stride,
            padding,
            pooling=True,
            ceil_mode=ceil_mode,
        )
        return _apply(
            x, g, include=count_include_pad, divisor=divisor_override, grad=grad
        )

    def adjoint(grad_output, *args, **kwargs):
        return run(*args, grad=grad_output, **kwargs)

    return adjoint if backward else run


def _maximum(rank, backward, with_indices):
    def geometry(x, kernel, stride, padding, dilation, ceil_mode):
        return windows(
            x.shape[-rank:],
            kernel,
            stride,
            padding,
            dilation,
            pooling=True,
            ceil_mode=ceil_mode,
        )

    def forward(x, kernel_size, stride=(), padding=0, dilation=1, ceil_mode=False):
        g = geometry(x, kernel_size, stride, padding, dilation, ceil_mode)
        values, indices = _apply(x, g, maximum=True)
        return (values, indices) if with_indices else values

    def adjoint(
        grad_output,
        x,
        kernel_size,
        stride=(),
        padding=0,
        dilation=1,
        ceil_mode=False,
        indices=None,
    ):
        g = geometry(x, kernel_size, stride, padding, dilation, ceil_mode)
        if not with_indices:
            _, indices = _apply(x, g, maximum=True)
        return _apply(x, g, maximum=True, grad=grad_output, saved=indices)

    return adjoint if backward else forward


def implementations():
    table = {}
    for rank in (1, 2, 3):
        for back in (False, True):
            suffix = f"{rank}d" + ("_backward" if back else "")
            table["adaptive_avg_pool" + suffix] = _adaptive(rank, False, back)
            table["_adaptive_avg_pool" + suffix] = _adaptive(rank, False, back)
            table["adaptive_max_pool" + suffix] = _adaptive(rank, True, back)
            table["avg_pool" + suffix] = _average(rank, back)
            table["max_pool" + suffix] = _maximum(rank, back, False)
            name = f"max_pool{rank}d_with_indices" + ("_backward" if back else "")
            table[name] = _maximum(rank, back, True)
    table["adaptive_avg_pool2d_out"] = _adaptive(2, False, False)
    table["adaptive_avg_pool3d_out"] = _adaptive(3, False, False)
    table["adaptive_avg_pool3d_backward_grad_input"] = _adaptive(3, False, True)
    return table
