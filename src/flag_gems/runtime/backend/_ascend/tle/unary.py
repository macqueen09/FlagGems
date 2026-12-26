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

"""Shared real-domain TLE kernels for the inverse circular functions.

The Ascend handwritten in-place variants and the original scalar bodies
use different low-order polynomials. Use the same range reduction for the
functional, out, and in-place schemas to keep their error bounds consistent.
"""

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic


@triton.jit
def _arcsine(x, COSINE: tl.constexpr):
    v = x.to(tl.float32)
    a = tl.abs(v)
    # For |x| > 1/2 use the half-angle identity so t <= 1/2. The first
    # omitted term in the resulting odd series is less than 5e-10.
    high = a > 0.5
    t = tl.where(high, tl.sqrt((1.0 - a) * 0.5), a)
    z = t * t
    value = t
    term = t
    for k in tl.static_range(1, 12):
        term = term * z * ((2 * k - 1) * (2 * k - 1) / (2 * k * (2 * k + 1)))
        value = value + term
    if COSINE:
        angle = tl.where(high, 2.0 * value, 1.5707963267948966 - value)
        return tl.where(v < 0.0, 3.141592653589793 - angle, angle)
    else:
        angle = tl.where(high, 1.5707963267948966 - 2.0 * value, value)
        return tl.where(v == 0.0, v, tl.where(v < 0.0, -angle, angle))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def _asin(x):
    return _arcsine(x, False)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def _acos(x):
    return _arcsine(x, True)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def _atan(x):
    value = x.to(tl.float32)
    a = tl.abs(value)
    inverted = a > 1.0
    t = tl.where(inverted, 1.0 / tl.where(inverted, a, 1.0), a)
    rotate = t > 0.4142135623730951
    u = tl.where(rotate, (t - 1.0) / (t + 1.0), t)
    term = u
    total = u
    for k in tl.static_range(1, 11):
        term = term * (-u * u)
        total += term / (2 * k + 1)
    shifted = tl.where(rotate, total + 0.7853981633974483, total)
    angle = tl.where(inverted, 1.5707963267948966 - shifted, shifted)
    return tl.where(value == 0.0, value, tl.where(value < 0.0, -angle, angle))


def _apply(fn, inplace):
    def run(input, *, out=None):
        if input.is_complex() or input.dtype == torch.float64:
            raise TypeError(
                "inverse circular kernels require real inputs of at most single precision"
            )
        if inplace:
            out = input
        if out is not None:
            if not out.is_floating_point():
                raise TypeError(
                    "inverse circular functions require floating point output"
                )
            return fn(input, out0=out)
        return fn(input)

    return run


def implementations():
    result = {}
    for stem, op in (("sin", _asin), ("cos", _acos), ("tan", _atan)):
        for name in ("a" + stem, "arc" + stem):
            result[name] = result[name + "_out"] = _apply(op, False)
            result[name + "_"] = _apply(op, True)
    return result
