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

"""Pointwise formulas for parameterized activations and special functions."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic


@pointwise_dynamic(
    is_tensor=[True, False, False, False], promotion_methods=[(0, "DEFAULT")]
)
@triton.jit
def _elu(x, alpha, scale, input_scale):
    v = x.to(tl.float32)
    # input_scale applies only on the exponential branch.
    return scale * tl.where(v > 0.0, v, alpha * (tl.exp(v * input_scale) - 1.0))


@pointwise_dynamic(
    is_tensor=[True, False, False, False, False, True],
    promotion_methods=[(0, 5, "DEFAULT")],
)
@triton.jit
def _elu_grad(dy, alpha, scale, input_scale, is_result, x):
    v = x.to(tl.float32)
    negative = tl.where(
        is_result, v + alpha * scale, alpha * scale * tl.exp(v * input_scale)
    )
    return dy.to(tl.float32) * tl.where(v > 0.0, scale, input_scale * negative)


def elu(self, alpha=1.0, scale=1.0, input_scale=1.0):
    return _elu(self, alpha, scale, input_scale)


def elu_(self, alpha=1.0, scale=1.0, input_scale=1.0):
    return _elu(self, alpha, scale, input_scale, out0=self)


def elu_backward(
    grad_output,
    alpha,
    scale,
    input_scale,
    is_result,
    self_or_result,
    *,
    grad_input=None,
):
    args = (grad_output, alpha, scale, input_scale, is_result, self_or_result)
    return _elu_grad(*args) if grad_input is None else _elu_grad(*args, out0=grad_input)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def _bessel_k1(value):
    x = value.to(tl.float32)
    # K1 has a simple pole and a logarithmic power series at zero. Limit
    # the series to a short interval to avoid cancellation as x increases.
    t = tl.where((x > 0.0) & (x <= 1.25), x, 1.0)
    half = t * 0.5
    z = half * half
    log_term = tl.log(t) - 0.11593151565841245
    term = half
    series = 1.0 / t
    harmonic = 0.0
    for k in tl.static_range(9):
        series = series + term * (log_term - harmonic - 0.5 / (k + 1))
        term = term * z / ((k + 1) * (k + 2))
        harmonic += 1.0 / (k + 1)
    # For the tail, K1(x) = sqrt(pi/(2x)) exp(-x) E[sqrt(1+T/(2x))]
    # for T ~ Gamma(3/2, 1). Eight generalized Gauss-Laguerre nodes
    # (divided by two) and normalized weights integrate the smooth factor.
    u = tl.where(x > 1.25, x, 1.0)
    inv = 1.0 / u
    avg = (
        0.2562993240545 * tl.sqrt(1.0 + 0.1413168240583 * inv)
        + 0.4441238823821 * tl.sqrt(1.0 + 0.5699369007908 * inv)
        + 0.2402420472143 * tl.sqrt(1.0 + 1.300762421703 * inv)
        + 0.0540239546194 * tl.sqrt(1.0 + 2.3620572687639 * inv)
        + 0.0051256820847 * tl.sqrt(1.0 + 3.8026281496158 * inv)
        + 0.0001832539675 * tl.sqrt(1.0 + 5.7085910382729 * inv)
        + 0.0000018532245 * tl.sqrt(1.0 + 8.2497053988279 * inv)
        + 0.000000002453 * tl.sqrt(1.0 + 11.8650019979674 * inv)
    )
    tail = 1.2533141373155 * tl.sqrt(inv) * tl.exp(-u) * avg
    v = tl.where(x > 1.25, tail, series)
    v = tl.where(x > 0, v, float("nan"))
    return tl.where(x == 0.0, float("inf"), v)


def special_modified_bessel_k1(self, *, out=None):
    if self.dtype == torch.float64 or self.is_complex():
        raise TypeError("K1 expects real inputs of at most single precision")
    if out is None:
        return _bessel_k1(self)
    if out.device != self.device or not out.is_floating_point():
        raise TypeError("K1 requires a floating point output on the input device")
    return _bessel_k1(self, out0=out)


@triton.jit
def _chebyshev(x, n, SECOND: tl.constexpr):
    # Consume the nonnegative order from the high bit down. Maintain U_j
    # and U_{j-1}, or T_j and T_{j+1}. No inverse trigonometric operations
    # or hard-coded low-degree cutoff is required.
    order = n.to(tl.int32)
    a = tl.full(x.shape, 1.0, tl.float32)
    if SECOND:
        b = tl.full(x.shape, 0.0, tl.float32)
    else:
        b = x
    for k in tl.static_range(31):
        digit = ((order >> (30 - k)) & 1) != 0
        if SECOND:
            even = (a - b) * (a + b)
            odd = 2.0 * a * (x * a - b)
            previous = 2.0 * b * (a - x * b)
            next_b = tl.where(digit, even, previous)
        else:
            even = 2.0 * a * a - 1.0
            odd = 2.0 * a * b - x
            next_b = tl.where(digit, 2.0 * b * b - 1.0, odd)
        a = tl.where(digit, odd, even)
        b = next_b
    return tl.where(order < 0, 0.0, tl.where(order == 0, 1.0, a))


@pointwise_dynamic(promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def _second_kind(x, n):
    return _chebyshev(x.to(tl.float32), n, True)


@pointwise_dynamic(promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def _shifted_first_kind(x, n):
    return _chebyshev(2.0 * x.to(tl.float32) - 1.0, n, False)


def _polynomial(fn):
    def run(x, n):
        if x.dtype == torch.float64 or x.is_complex():
            raise TypeError("expected real inputs of at most single precision")
        if not isinstance(n, torch.Tensor):
            n = torch.tensor(int(n), dtype=torch.int32, device=x.device)
        return fn(x, n)

    return run


def implementations():
    return dict(
        elu=elu,
        elu_=elu_,
        elu_backward=elu_backward,
        elu_backward_out=elu_backward,
        special_modified_bessel_k1=special_modified_bessel_k1,
        special_modified_bessel_k1_out=special_modified_bessel_k1,
        special_chebyshev_polynomial_u=_polynomial(_second_kind),
        special_shifted_chebyshev_polynomial_t=_polynomial(_shifted_first_kind),
    )
