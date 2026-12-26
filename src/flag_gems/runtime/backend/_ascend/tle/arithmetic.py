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

"""Pointwise multiplication for hardware overrides that bypass the scalar body."""

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.utils import pointwise_dynamic

from .execution import launch, triton_type
from .rows import packed


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _tensor(x, y):
    return x * y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _scalar(x, y):
    return x * y


def mul(A, B, *, out=None):
    if not isinstance(A, torch.Tensor):
        if not isinstance(B, torch.Tensor):
            raise TypeError("multiplication needs a tensor operand")
        A, B = B, A
    op = _tensor if isinstance(B, torch.Tensor) else _scalar
    if A.is_complex() or (isinstance(B, torch.Tensor) and B.is_complex()):
        raise TypeError("complex multiplication needs a real/imaginary decomposition")
    if out is not None:
        if not torch.can_cast(torch.result_type(A, B), out.dtype):
            raise TypeError("multiplication result is not castable to output")
        return op(A, B, out0=out)
    return op(A, B)


def mul_(A, B):
    return mul(A, B, out=A)


@triton.jit
def _zip(real, imag, out, N: tl.constexpr, B: tl.constexpr):
    lane = tl.arange(0, 2 * B)
    pos = lane // 2
    r = tle.dsa.load(real + pos, pos < N, 0)
    j = tle.dsa.load(imag + pos, pos < N, 0)
    # A join followed by reshape can lose the UB address space in CANN 9.0.
    tle.dsa.store(out + lane, tl.where((lane & 1) == 0, r, j), lane < 2 * N)


def polar(abs, angle):
    from flag_gems.ops.polar import polar_kernel

    if abs.dtype != angle.dtype or abs.dtype not in (torch.float16, torch.float32):
        raise TypeError("polar requires matching real floating-point operands")
    real, imag = polar_kernel(abs, angle)
    data = torch.empty((*real.shape, 2), dtype=real.dtype, device=real.device)
    if real.numel():
        r, j = packed(real), packed(imag)
        ty = "*" + triton_type(r.dtype)
        flat = data.view(-1)
        for start in range(0, r.numel(), 256):
            count = min(256, r.numel() - start)
            cfg = dict(N=count, B=max(32, triton.next_power_of_2(count)))
            items = (
                r.narrow(0, start, count),
                j.narrow(0, start, count),
                flat.narrow(0, start * 2, count * 2),
            )
            launch((_zip, dict(real=ty, imag=ty, out=ty), cfg), items, 1)
    return torch.view_as_complex(data)


@triton.jit
def _euclid(x, y, MULTIPLE: tl.constexpr):
    # Magnitudes are unsigned so the smallest signed value is representable.
    # Consecutive Fibonacci numbers give the worst case for Euclid's algorithm.
    # F(48) > 2**32 and F(94) > 2**64. One spare turn covers x < y.
    if x.dtype == tl.int64 or y.dtype == tl.int64:
        ty: tl.constexpr = tl.uint64
        steps: tl.constexpr = 95
    else:
        ty: tl.constexpr = tl.uint32
        steps: tl.constexpr = 49
    ax = x.to(ty)
    ay = y.to(ty)
    ux = tl.where(x < 0, tl.full(x.shape, 0, ty) - ax, ax)
    uy = tl.where(y < 0, tl.full(y.shape, 0, ty) - ay, ay)
    a = ux
    b = uy
    for _ in range(steps):
        live = b != 0
        divisor = tl.where(live, b, tl.full(y.shape, 1, ty))
        r = a % divisor
        a = tl.where(live, b, a)
        b = tl.where(live, r, b)
    if MULTIPLE:
        return (ux // tl.where(a == 0, tl.full(x.shape, 1, ty), a)) * uy
    else:
        return a


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _gcd(x, y):
    return _euclid(x, y, False)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _lcm(x, y):
    return _euclid(x, y, True)


def _integer(fn):
    def run(self, other, *, out=None):
        supported = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        if self.dtype not in supported or other.dtype not in supported:
            raise TypeError("gcd and lcm require integer operands")
        if out is None:
            return fn(self, other)
        if not torch.can_cast(torch.result_type(self, other), out.dtype):
            raise TypeError("integer result is not castable to output")
        return fn(self, other, out0=out)

    return run


def integer_ops():
    gcd = _integer(_gcd)
    lcm = _integer(_lcm)
    return dict(
        gcd=gcd,
        gcd_out=gcd,
        gcd_=lambda self, other: gcd(self, other, out=self),
        lcm=lcm,
        lcm_=lambda self, other: lcm(self, other, out=self),
    )
