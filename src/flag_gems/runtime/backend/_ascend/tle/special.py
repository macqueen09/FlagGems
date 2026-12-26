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

"""Bounded launch geometry for scalar recurrences with a tensor accumulator."""

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.utils import tl_extra_shim

from .execution import check_device, launch, mode, triton_type
from .rows import independent, output_copy, packed


def igamma_(self, other):
    from flag_gems.ops.igamma_ import igamma_ as generic
    from flag_gems.ops.igamma_ import igamma_kernel_

    if mode() != "agent" or self.dtype not in (
        torch.float16,
        torch.float32,
        torch.bfloat16,
    ):
        return generic(self, other)
    check_device([self, other])
    shape = torch.broadcast_shapes(self.shape, other.shape)
    if shape != self.shape:
        raise ValueError("in-place igamma cannot expand the destination")
    if not self.numel():
        return self
    if other.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise TypeError("expected a real floating point argument")
    a = packed(self)
    x = independent(packed(other.expand(shape)), [a])
    result = torch.empty_like(a)
    # Each continued fraction executes 60 steps. Bound each individual
    # schedule while maintaining 32-byte alignment of each GM slice.
    block = 32 // min(a.element_size(), x.element_size())
    for start in range(0, a.numel(), block):
        count = min(block, a.numel() - start)
        operands = [v.narrow(0, start, count) for v in (a, x, result)]
        igamma_kernel_[(1,)](*operands, count, BLOCK_SIZE=block)
    return output_copy(result.view(shape), self)


@triton.jit
def _upper(a, x, out, N: tl.constexpr, B: tl.constexpr):
    lane = tl.arange(0, B)
    arg = tle.dsa.load(a + lane, lane < N, 1.0).to(tl.float32)
    pos = tle.dsa.load(x + lane, lane < N, 1.0).to(tl.float32)
    valid = (arg > 0.0) & (arg < float("inf")) & (pos > 0.0) & (pos < float("inf"))
    shape = tl.where(valid, arg, 1.0)
    z = tl.where(valid, pos, 1.0)
    # For a >= 8 evaluate the log density as one expression. This avoids
    # overflow in Gamma(a) and cancellation between two O(a log a) terms.
    moderate = tl.minimum(shape, 8.0)
    near = moderate * tl.log(z) - z - tl_extra_shim.lgamma(moderate)
    large = tl.maximum(shape, 8.0)
    inv = 1.0 / large
    corr = inv * (1.0 / 12.0 - inv * inv * (1.0 / 360.0 - inv * inv / 1260.0))
    far = large * tl.log(z / large) - (z - large) + 0.5 * tl.log(large)
    factor = tl.exp(tl.where(shape < 8.0, near, far - 0.9189385332046727 - corr))
    small = z < shape + 1.0

    # Only the lower tail uses a series. Keep the unselected lanes
    # bounded when x is large enough to overflow a term of that series.
    u = tl.where(small, z, 0.0)
    term = 1.0 / shape
    total = term
    ap = shape
    for i in range(60):
        ap += 1.0
        term = term * u / ap
        total += term

    # Modified Lentz recurrence for Q directly. Computing 1 - P here
    # would lose all significant bits when the upper tail is tiny.
    b = tl.where(small, 1.0, z + 1.0 - shape)
    c = b * 0.0 + 1.0e30
    d = 1.0 / b
    h = d
    n = 1.0
    for i in range(60):
        an = n * (shape - n)
        b += 2.0
        d = an * d + b
        d = tl.where(tl.abs(d) < 1.0e-30, 1.0e-30, d)
        c = b + an / c
        c = tl.where(tl.abs(c) < 1.0e-30, 1.0e-30, c)
        d = 1.0 / d
        h = h * (c * d)
        n += 1.0
    value = tl.where(small, 1.0 - factor * total, factor * h)
    value = tl.minimum(1.0, tl.maximum(value, 0.0))
    # Match ATen on the two axes and at both infinite endpoints.
    edge = tl.where((arg == 0.0) & (pos > 0.0), 0.0, float("nan"))
    edge = tl.where((arg != 0.0) & (pos == 0.0), 1.0, edge)
    edge = tl.where((arg == float("inf")) & (pos != float("inf")), 1.0, edge)
    edge = tl.where((arg != float("inf")) & (pos == float("inf")), 0.0, edge)
    edge = tl.where((arg < 0.0) | (pos < 0.0), float("nan"), edge)
    tle.dsa.store(out + lane, tl.where(valid, value, edge), lane < N)


def special_gammaincc(self, other, *, out=None):
    if mode() != "agent":
        from flag_gems.ops.igammac_ import igammac_func

        return igammac_func(self, other, out0=out)
    values = [self, other] + ([] if out is None else [out])
    check_device(values)
    if any(
        t.dtype not in (torch.float16, torch.bfloat16, torch.float32) for t in values
    ):
        raise TypeError("expected real FP16, BF16 or FP32 arguments")
    shape = torch.broadcast_shapes(self.shape, other.shape)
    if out is not None and out.shape != shape:
        raise ValueError("igammac cannot expand the destination")
    a = packed(self.expand(shape))
    x = independent(packed(other.expand(shape)), [a])
    dtype = torch.result_type(self, other) if out is None else out.dtype
    result = torch.empty(a.numel(), device=self.device, dtype=dtype)
    signature = {
        key: "*" + triton_type(t.dtype)
        for key, t in zip(("a", "x", "out"), (a, x, result))
    }
    block = 32 // min(v.element_size() for v in (a, x, result))
    for start in range(0, a.numel(), block):
        count = min(block, a.numel() - start)
        operands = [v.narrow(0, start, count) for v in (a, x, result)]
        launch((_upper, signature, dict(N=count, B=block)), operands, 1)
    value = result.view(shape)
    return value if out is None else output_copy(value, out)


def igammac_(self, other):
    return special_gammaincc(self, other, out=self)


def igammac_out(a, x, out):
    return special_gammaincc(a, x, out=out)
