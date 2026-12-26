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

"""Specialize reductions, scans and normalizations on a contiguous row axis."""

from math import prod

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.utils.tensor_wrapper import StridedBuffer

from .execution import check_device, launch, triton_type
from .layout import copy_flat, materialize, overlap, storage


@triton.jit
def _multiply(a, b):
    return a * b


@triton.jit
def _rows(
    x,
    w,
    bias,
    grad,
    out,
    stats,
    scales,
    N: tl.constexpr,
    B: tl.constexpr,
    OP: tl.constexpr,
    EPS: tl.constexpr,
    INTEGRAL: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    live = lane < N
    pos = row * N + lane
    values = tle.dsa.load(x + pos, live, 0)
    if INTEGRAL:
        v = values.to(tl.int64)
    else:
        v = values.to(tl.float32)
    if OP == "sum":
        tle.dsa.store(out + row, tl.sum(v, 0))
    elif OP == "nansum":
        tle.dsa.store(out + row, tl.sum(tl.where(v == v, v, 0.0), 0))
    elif OP == "mean":
        tle.dsa.store(out + row, tl.sum(v, 0) / N)
    elif OP == "prod":
        u = tl.where(live, v, 1)
        tle.dsa.store(out + row, tl.reduce(u, 0, _multiply))
    elif OP == "any" or OP == "all":
        flags = (v != 0).to(tl.int32)
        if OP == "any":
            flag = tl.max(flags, 0)
        else:
            flag = tl.min(tl.where(live, flags, 1), 0)
        tle.dsa.store(out + row, flag.to(tl.int8))
    elif (
        OP == "min"
        or OP == "argmin"
        or OP == "max"
        or OP == "argmax"
        or OP == "aminmax"
    ):
        # A NaN takes precedence and the first occurrence wins ties.
        if INTEGRAL:
            bottom = -9223372036854775807 - 1
            top = 9223372036854775807
        else:
            bottom = -float("inf")
            top = float("inf")
        if OP == "min" or OP == "argmin" or OP == "aminmax":
            low = tl.min(tl.where(live, v, top), 0)
        if OP == "max" or OP == "argmax" or OP == "aminmax":
            high = tl.max(tl.where(live, v, bottom), 0)
        if OP == "aminmax":
            if INTEGRAL:
                tle.dsa.store(out + row, low)
                tle.dsa.store(stats + row, high)
            else:
                has_nan = tl.max((v != v).to(tl.int32), 0) != 0
                tle.dsa.store(out + row, tl.where(has_nan, float("nan"), low))
                tle.dsa.store(stats + row, tl.where(has_nan, float("nan"), high))
        else:
            if OP == "min" or OP == "argmin":
                selected = low
            else:
                selected = high
            idx = tl.min(tl.where(live & (v == selected), lane, N), 0)
            if not INTEGRAL:
                first_nan = tl.min(tl.where(v != v, lane, N), 0)
                idx = tl.minimum(idx, N)
                idx = tl.where(first_nan < N, first_nan, idx)
                selected = tl.where(first_nan < N, float("nan"), selected)
            if OP == "argmin" or OP == "argmax":
                tle.dsa.store(out + row, idx.to(tl.int64))
            else:
                tle.dsa.store(out + row, selected)
                if stats is not None:
                    tle.dsa.store(stats + row, idx.to(tl.int64))
    elif OP == "cumsum":
        tle.dsa.store(out + pos, tl.cumsum(v, 0), live)
    elif OP == "cumprod":
        tle.dsa.store(out + pos, tl.cumprod(v, 0), live)
    elif OP == "softmax_grad" or OP == "log_softmax_grad":
        g = tle.dsa.load(grad + pos, live, 0).to(tl.float32)
        if OP == "softmax_grad":
            result = (g - tl.sum(g * v, 0)) * v
        else:
            result = g - tl.exp(v) * tl.sum(g, 0)
        tle.dsa.store(out + pos, result, live)
    elif OP == "softmax" or OP == "log_softmax" or OP == "logsumexp":
        padded = tl.where(live, v, -float("inf"))
        mx = tl.max(padded, 0)
        if OP == "logsumexp":
            mx = tl.where(tl.abs(mx) == float("inf"), 0.0, mx)
        shifted = padded - mx
        numerator = tl.exp(shifted)
        denom = tl.sum(numerator, 0)
        if OP == "logsumexp":
            tle.dsa.store(out + row, mx + tl.log(denom))
        elif OP == "softmax":
            tle.dsa.store(out + pos, numerator / denom, live)
        else:
            tle.dsa.store(out + pos, shifted - tl.log(denom), live)
    elif OP == "norm_2":
        tle.dsa.store(out + row, tl.sqrt(tl.sum(v * v, 0)))
    elif OP == "norm_1":
        tle.dsa.store(out + row, tl.sum(tl.abs(v), 0))
    elif OP == "norm_0":
        tle.dsa.store(out + row, tl.sum((v != 0).to(tl.float32), 0))
    elif OP == "norm_inf" or OP == "norm_ninf":
        if OP == "norm_inf":
            r = tl.max(tl.abs(v), 0)
        else:
            r = tl.min(tl.where(live, tl.abs(v), float("inf")), 0)
        nan = tl.max((v != v).to(tl.int32), 0) != 0
        tle.dsa.store(out + row, tl.where(nan, float("nan"), r))
    elif OP == "rms_norm" or OP == "layer_norm":
        if OP == "layer_norm":
            mu = tl.sum(v, 0) / N
            centered = tl.where(live, v - mu, 0.0)
            tle.dsa.store(stats + row, mu)
        else:
            centered = v
        inv = 1.0 / tl.sqrt(tl.sum(centered * centered, 0) / N + EPS)
        scale = centered * inv
        if w is not None:
            scale = scale * tle.dsa.load(w + lane, live, 0).to(tl.float32)
        if bias is not None:
            scale = scale + tle.dsa.load(bias + lane, live, 0).to(tl.float32)
        tle.dsa.store(scales + row, inv)
        tle.dsa.store(out + pos, scale, live)
    elif OP == "var" or OP == "std" or OP == "var_mean" or OP == "std_mean":
        mu = tl.sum(v, 0) / N
        centered = tl.where(live, v - mu, 0.0)
        variance = tl.sum(centered * centered, 0) / (N - EPS)
        if OP == "std" or OP == "std_mean":
            variance = tl.sqrt(variance)
        tle.dsa.store(out + row, variance)
        if stats is not None:
            tle.dsa.store(stats + row, mu)
    else:
        tl.static_assert(False, "unknown collective")


_TRANSFORMS = {
    "softmax",
    "log_softmax",
    "softmax_grad",
    "log_softmax_grad",
    "cumsum",
    "cumprod",
    "rms_norm",
    "layer_norm",
}
_INTEGRAL = {
    "sum",
    "prod",
    "any",
    "all",
    "min",
    "max",
    "aminmax",
    "argmin",
    "argmax",
    "cumsum",
    "cumprod",
}


def axes(rank, dim):
    rank = max(rank, 1)
    if dim is None or dim == () or dim == []:
        return tuple(range(rank))
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    if any(type(d) is not int or not -rank <= d < rank for d in dims):
        raise IndexError(f"dimensions {dims} out of range for rank {rank}")
    if len({d % rank for d in dims}) != len(dims):
        raise ValueError("duplicate reduction axis")
    return tuple(sorted(d % rank for d in dims))


def packed(tensor, order=None):
    if order is not None:
        tensor = tensor.permute(order)
    return materialize(StridedBuffer(tensor))[0]


def independent(tensor, previous):
    if any(overlap(tensor, v) for v in previous):
        clone = torch.empty_like(tensor)
        copy_flat(tensor, clone)
        return clone
    return tensor


def output_copy(result, out):
    if out is None:
        return result
    if (
        out.dtype != result.dtype
        or out.shape != result.shape
        or out.device != result.device
    ):
        raise ValueError(
            "explicit output must match the result shape, device and dtype"
        )
    dst, commit = materialize(StridedBuffer(out), write=True)
    copy_flat(packed(result), dst)
    if commit is not None:
        commit()
    return out


def _run(
    x,
    op,
    dim=None,
    keepdim=False,
    *,
    dtype=None,
    indices=False,
    w=None,
    bias=None,
    grad=None,
    eps=0.0,
):
    check_device([arg for arg in (x, w, bias, grad) if arg is not None])
    original = x.shape
    if x.ndim == 0:
        x = x.view(1)
    dims = axes(x.ndim, dim)
    outer = tuple(i for i in range(x.ndim) if i not in dims)
    order = outer + dims
    rows = prod(x.size(i) for i in outer)
    n = prod(x.size(i) for i in dims)
    integral = not (dtype or x.dtype).is_floating_point
    if integral and op == "nansum":
        op = "sum"
    if integral and op not in _INTEGRAL:
        raise TypeError(f"{op} requires a floating-point input or dtype")
    if op in {"argmin", "argmax"} or (
        integral and op in {"sum", "prod", "cumsum", "cumprod"} and dtype is None
    ):
        dtype = torch.int64
    if op in {"any", "all"}:
        dtype = torch.uint8 if x.dtype == torch.uint8 else torch.bool
    if grad is not None and grad.shape != x.shape:
        raise ValueError("gradient shape does not match the forward output")
    from . import row_stream

    transform = op in _TRANSFORMS
    split = n > row_stream.WIDTH or (
        op in {"std", "var", "std_mean", "var_mean"} and eps >= n
    )
    shape = tuple(
        x.size(i) if i not in dims else 1
        for i in range(x.ndim)
        if keepdim or i not in dims
    )
    flat = lambda count, ty: torch.empty(count, device=x.device, dtype=ty)
    out = flat(rows * (n if transform else 1), dtype or x.dtype)
    stats = scales = None
    if indices:
        stats = flat(rows, torch.int64)
    elif op in {"layer_norm", "std_mean", "var_mean", "aminmax"}:
        stats = flat(rows, x.dtype)
    if op in {"layer_norm", "rms_norm"}:
        scales = flat(rows, x.dtype if op == "layer_norm" else torch.float32)

    if not n:
        row_stream.empty(op, out, stats, scales)
    elif rows:
        src = packed(x, order)
        fixed = {}
        for name, tensor in (("w", w), ("bias", bias)):
            if tensor is not None:
                if tensor.numel() != n:
                    raise ValueError(f"{name} must have exactly {n} values")
                fixed[name] = independent(packed(tensor), (src, *fixed.values()))
        g = (
            independent(packed(grad, order), (src, *fixed.values()))
            if grad is not None
            else None
        )
        if split:
            row_stream.run(
                src, op, n, rows, integral, out, stats, scales, fixed, g, eps
            )
        else:
            for start in range(0, rows, 32):
                r = min(rows - start, 32)
                kw = dict(
                    N=n,
                    B=max(32, triton.next_power_of_2(n)),
                    OP=op,
                    EPS=float(eps),
                    INTEGRAL=integral,
                )
                sig, operands = {}, []

                def add(key, tensor, width):
                    if tensor is None:
                        kw[key] = None
                        return
                    sig[key] = "*" + triton_type(storage(tensor).dtype)
                    operands.append(
                        storage(tensor).narrow(0, start * width, r * width)
                        if width
                        else tensor
                    )

                add("x", src, n)
                add("w", fixed.get("w"), 0)
                add("bias", fixed.get("bias"), 0)
                add("grad", g, n)
                add("out", out, n if transform else 1)
                add("stats", stats, 1)
                add("scales", scales, 1)
                launch((_rows, sig, kw), operands, r)

    if transform:
        inverse = tuple(order.index(i) for i in range(x.ndim))
        result = out.view(tuple(x.size(i) for i in order)).permute(inverse)
        if not original:
            result = result.view(())
    else:
        result = out.view(shape if original else ())
    if scales is not None:
        return (result, stats, scales) if stats is not None else (result, scales)
    if stats is not None:
        return result, stats.view(result.shape)
    return result


def _collective(op, *, indices=False):
    def invoke(inp, dim=None, keepdim=False, *, dtype=None, out=None):
        value = _run(inp, op, dim, keepdim, dtype=dtype, indices=indices)
        if isinstance(value, tuple) and out is not None:
            return tuple(output_copy(x, y) for x, y in zip(value, out, strict=True))
        return output_copy(value, out)

    return invoke


def _variance(op):
    def invoke(x, dim=None, *, correction=None, keepdim=False, unbiased=None):
        if isinstance(dim, bool):
            if unbiased is not None:
                raise TypeError("unbiased specified twice")
            unbiased, dim = dim, None
        if unbiased is not None:
            if correction is not None:
                raise TypeError("cannot specify both unbiased and correction")
            correction = int(unbiased)
        return _run(x, op, dim, keepdim, eps=1 if correction is None else correction)

    return invoke


def _softmax(op):
    def invoke(self, dim, half_to_float=False, *, out=None):
        value = _run(
            self, op, dim, dtype=torch.float32 if half_to_float else self.dtype
        )
        return output_copy(value, out)

    return invoke


def _backward(op):
    def invoke(grad_output, output, dim, input_dtype, *, grad_input=None, out=None):
        value = _run(output, op, dim, dtype=input_dtype, grad=grad_output)
        return output_copy(value, grad_input if grad_input is not None else out)

    return invoke


def _normalized_axes(x, shape, weight, bias):
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if not shape or tuple(x.shape[-len(shape) :]) != shape:
        raise ValueError("invalid normalized shape")
    if any(tuple(t.shape) != shape for t in (weight, bias) if t is not None):
        raise ValueError("normalization parameters must match the normalized shape")
    return tuple(range(x.ndim - len(shape), x.ndim))


def rms_norm_forward(x, normalized_shape, weight=None, eps=1e-5):
    dim = _normalized_axes(x, normalized_shape, weight, None)
    return _run(x, "rms_norm", dim, w=weight, eps=eps)


def rms_norm(x, normalized_shape, weight=None, eps=1e-5):
    return rms_norm_forward(x, normalized_shape, weight, eps)[0]


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    dim = _normalized_axes(input, normalized_shape, weight, bias)
    return _run(input, "layer_norm", dim, w=weight, bias=bias, eps=eps)


def native_layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    y, mean, rstd = layer_norm(input, normalized_shape, weight, bias, eps)
    n = 1 if isinstance(normalized_shape, int) else len(normalized_shape)
    shape = input.shape[:-n] + (1,) * n
    return y, mean.view(shape), rstd.view(shape)


def vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    ops = {
        2: "norm_2",
        1: "norm_1",
        0: "norm_0",
        float("inf"): "norm_inf",
        -float("inf"): "norm_ninf",
    }
    if ord not in ops:
        raise ValueError(f"unsupported norm order {ord}")
    return _run(x, ops[ord], dim, keepdim, dtype=dtype)


def _scan(op, *, inplace=False):
    def invoke(inp, dim=1, *, dtype=None, out=None):
        result = _run(inp, op, dim, dtype=dtype)
        return output_copy(result, inp if inplace else out)

    return invoke


def implementations():
    public = {}
    for op in (
        "sum",
        "nansum",
        "prod",
        "mean",
        "any",
        "all",
        "min",
        "max",
        "argmin",
        "argmax",
        "aminmax",
        "logsumexp",
    ):
        public[op] = _collective(op)
    for op in ("sum", "prod", "mean", "any", "all", "min", "max"):
        public[op + "_dim"] = _collective(op, indices=op in ("min", "max"))
    public.update(
        amin=public["min"],
        amax=public["max"],
        any_dims=public["any"],
        all_dims=public["all"],
        sum_out=public["sum"],
        sum_dim_out=public["sum_dim"],
        nansum_out=public["nansum"],
        layer_norm=layer_norm,
        native_layer_norm=native_layer_norm,
        rms_norm=rms_norm,
        rms_norm_forward=rms_norm_forward,
        linalg_vector_norm=vector_norm,
        vector_norm=vector_norm,
    )
    for op in ("var", "std", "var_mean", "std_mean_correction", "var_correction"):
        public[op] = _variance(op.removesuffix("_correction"))
    for op in ("cumsum", "cumprod"):
        public[op] = public[op + "_out"] = _scan(op)
        public[op + "_"] = _scan(op, inplace=True)
    for op in ("softmax", "log_softmax"):
        public[op] = public[op + "_out"] = _softmax(op)
        public[op + "_backward"] = public[op + "_backward_out"] = _backward(
            op + "_grad"
        )
    return public
