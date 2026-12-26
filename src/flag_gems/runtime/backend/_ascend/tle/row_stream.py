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

"""Bounded-memory row collectives for Ascend TLE.

Every intermediate, including prefix carry and the winning global index, is
a device tensor. No host reads are required to pick the next chunk. A final
cast follows accumulation, including across low precision chunk boundaries.
"""

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import chunks, launch, triton_type
from .layout import storage

WIDTH = 256


@triton.jit
def _product(a, b):
    return a * b


@triton.jit
def _fold(
    x,
    grad,
    ref,
    prev,
    tags,
    state,
    indices,
    scan,
    MODE: tl.constexpr,
    WIDE: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
):
    lane = tl.arange(0, B)
    live = lane < N
    raw = tle.dsa.load(x + lane, live, 0)
    if WIDE:
        v = raw.to(tl.int64)
    else:
        v = raw.to(tl.float32)
    if MODE == "min" or MODE == "max" or MODE == "norm_inf" or MODE == "norm_ninf":
        if MODE == "norm_inf" or MODE == "norm_ninf":
            v = tl.abs(v)
        if WIDE:
            bottom = -9223372036854775807 - 1
            top = 9223372036854775807
        else:
            bottom = -float("inf")
            top = float("inf")
        if MODE == "min" or MODE == "norm_ninf":
            value = tl.min(tl.where(live, v, top), 0)
        else:
            value = tl.max(tl.where(live, v, bottom), 0)
        first = tl.min(tl.where(live & (v == value), lane, N), 0)
        if not WIDE:
            first_nan = tl.min(tl.where(v != v, lane, N), 0)
            value = tl.where(first_nan < N, float("nan"), value)
            first = tl.where(first_nan < N, first_nan, first)
        if prev is not None:
            old = tle.dsa.load(prev)
            old_index = tle.dsa.load(tags)
            offset = tle.dsa.load(tags + 1)
            if MODE == "min" or MODE == "norm_ninf":
                win = value < old
            else:
                win = value > old
            if not WIDE:
                win = win | ((value != value) & (old == old))
            best = tl.where(win, value, old)
            index = tl.where(win, offset + first, old_index)
            count = offset + N
        else:
            best = value
            index = first.to(tl.int64)
            count = tl.full((), N, tl.int64)
        tle.dsa.store(state, best)
        tle.dsa.store(indices, index)
        tle.dsa.store(indices + 1, count)
    elif MODE == "prod" or MODE == "cumprod":
        u = tl.where(live, v, 1)
        if MODE == "cumprod":
            running = tl.cumprod(u, 0)
            if prev is not None:
                running = running * tle.dsa.load(prev)
            tle.dsa.store(scan + lane, running, live)
            carry = tle.dsa.extract_element(running, [N - 1])
        else:
            carry = tl.reduce(u, 0, _product)
            if prev is not None:
                carry = carry * tle.dsa.load(prev)
        tle.dsa.store(state, carry)
    elif MODE == "any" or MODE == "all":
        flags = (v != 0).to(tl.int32)
        if MODE == "all":
            flag = tl.min(tl.where(live, flags, 1), 0)
            if prev is not None:
                flag = flag & tle.dsa.load(prev).to(tl.int32)
        else:
            flag = tl.max(flags, 0)
            if prev is not None:
                flag = flag | tle.dsa.load(prev).to(tl.int32)
        tle.dsa.store(state, flag)
    elif MODE == "cumsum":
        running = tl.cumsum(v, axis=0)
        if prev is not None:
            running = running + tle.dsa.load(prev)
        tle.dsa.store(scan + lane, running, live)
        tle.dsa.store(state, tle.dsa.extract_element(running, [N - 1]))
    else:
        if MODE == "nansum":
            term = tl.where(v == v, v, 0.0)
        elif MODE == "square":
            term = v * v
        elif MODE == "absolute":
            term = tl.abs(v)
        elif MODE == "nonzero":
            term = (v != 0).to(tl.float32)
        elif MODE == "centered":
            d = tl.where(live, v - tle.dsa.load(ref), 0.0)
            term = d * d
        elif MODE == "exp" or MODE == "lse":
            maximum = tle.dsa.load(ref)
            if MODE == "lse":
                maximum = tl.where(tl.abs(maximum) == float("inf"), 0.0, maximum)
            term = tl.where(live, tl.exp(v - maximum), 0.0)
        elif MODE == "dot":
            term = v * tle.dsa.load(grad + lane, live, 0).to(tl.float32)
        else:
            tl.static_assert(MODE == "sum")
            term = v
        total = tl.sum(term, 0)
        if prev is not None:
            total = total + tle.dsa.load(prev)
        tle.dsa.store(state, total)


@triton.jit
def _scalar(x, extra, out, OP: tl.constexpr, N: tl.constexpr, EPS: tl.constexpr):
    v = tle.dsa.load(x)
    if OP == "mean":
        result = v / N
    elif OP == "var" or OP == "std":
        if EPS >= N:
            result = tl.where(v > 0.0, float("inf"), float("nan"))
        else:
            result = v / (N - EPS)
        if OP == "std":
            result = tl.sqrt(result)
    elif OP == "inv":
        result = 1.0 / tl.sqrt(v / N + EPS)
    elif OP == "norm_2":
        result = tl.sqrt(v)
    elif OP == "logsumexp":
        mx = tle.dsa.load(extra)
        result = tl.log(v) + tl.where(tl.abs(mx) == float("inf"), 0.0, mx)
    else:
        tl.static_assert(OP == "cast")
        result = v
    tle.dsa.store(out, result)


@triton.jit
def _apply(
    x,
    first,
    second,
    grad,
    w,
    bias,
    out,
    OP: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
):
    lane = tl.arange(0, B)
    live = lane < N
    v = tle.dsa.load(x + lane, live, 0).to(tl.float32)
    a = tle.dsa.load(first)
    if OP == "softmax" or OP == "log_softmax":
        shifted = v - a
        denom = tle.dsa.load(second)
        if OP == "softmax":
            result = tl.exp(shifted) / denom
        else:
            result = shifted - tl.log(denom)
    elif OP == "softmax_grad" or OP == "log_softmax_grad":
        dy = tle.dsa.load(grad + lane, live, 0).to(tl.float32)
        if OP == "softmax_grad":
            result = (dy - a) * v
        else:
            result = dy - tl.exp(v) * a
    else:
        if OP == "layer_norm":
            result = (v - a) * tle.dsa.load(second)
        else:
            tl.static_assert(OP == "rms_norm")
            result = v * a
        if w is not None:
            result *= tle.dsa.load(w + lane, live, 0).to(tl.float32)
        if bias is not None:
            result += tle.dsa.load(bias + lane, live, 0).to(tl.float32)
    tle.dsa.store(out + lane, result, live)


@triton.jit
def _empty(out, VALUE: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    off = tl.program_id(0) * B + tl.arange(0, B)
    tle.dsa.store(out + off, tl.full((B,), VALUE, out.dtype.element_ty), off < N)


def empty(op, out, stats, scales):
    """Implement the identity or undefined scalar for a zero-sized axis."""
    if op in {"min", "max", "argmin", "argmax", "aminmax", "norm_inf", "norm_ninf"}:
        raise IndexError("cannot reduce an empty axis without an identity")

    def fill(tensor, value):
        if tensor is None:
            return
        target = storage(tensor)
        for start, count, blocks in chunks(target.numel(), 128):
            spec = (
                _empty,
                dict(out="*" + triton_type(target.dtype)),
                dict(VALUE=value, N=count, B=128),
            )
            launch(spec, [target.narrow(0, start, count)], blocks)

    values = dict(prod=1, all=1, mean=float("nan"), logsumexp=-float("inf"))
    value = float("nan") if op.startswith(("var", "std")) else values.get(op, 0)
    fill(out, value)
    fill(stats, float("nan"))
    fill(scales, float("nan"))


def _invoke(kernel, tensors, **meta):
    signature = {}
    args = []
    for key, tensor in tensors.items():
        if tensor is None:
            meta[key] = None
        else:
            arg = storage(tensor)
            signature[key] = "*" + triton_type(arg.dtype)
            args.append(arg)
    launch((kernel, signature, meta), args, 1)


def run(x, op, n, rows, integral, out, stats, scales, fixed, grad, eps):
    from .rows import output_copy, packed

    device = x.device
    acc_type = torch.int64 if integral else torch.float32
    if op in ("any", "all"):
        acc_type = torch.int32

    def temp(dtype=acc_type, count=1):
        return torch.empty(count, device=device, dtype=dtype)

    def scalar(source, mode, extra=None, dtype=acc_type):
        value = temp(dtype)
        _invoke(
            _scalar,
            dict(x=source, extra=extra, out=value),
            OP=mode,
            N=n,
            EPS=float(eps),
        )
        return value

    def put(source, destination):
        if source.dtype != destination.dtype:
            source = scalar(source, "cast", dtype=destination.dtype)
        output_copy(source, destination)

    def tiles():
        for start in range(0, n, WIDTH):
            yield start, min(WIDTH, n - start)

    def part(v, start, length):
        return None if v is None else v.narrow(0, start, length)

    for r in range(rows):
        src = packed(x.narrow(0, r * n, n))
        g = None if grad is None else packed(grad.narrow(0, r * n, n))
        result = (
            out.narrow(0, r * n, n) if out.numel() == rows * n else out.narrow(0, r, 1)
        )

        def reduce_row(mode, ref=None):
            state = labels = None
            for start, length in tiles():
                previous, prior = state, labels
                state = temp()
                if mode in ("min", "max", "norm_inf", "norm_ninf"):
                    labels = temp(torch.int64, 2)
                scan = (
                    temp(out.dtype, length) if mode in ("cumsum", "cumprod") else None
                )
                source = g if mode == "sum" and op == "log_softmax_grad" else src
                _invoke(
                    _fold,
                    dict(
                        x=part(source, start, length),
                        grad=part(g, start, length) if mode == "dot" else None,
                        ref=ref,
                        prev=previous,
                        tags=prior,
                        state=state,
                        indices=labels,
                        scan=scan,
                    ),
                    MODE=mode,
                    WIDE=integral,
                    N=length,
                    B=WIDTH,
                )
                if scan is not None:
                    output_copy(scan, part(result, start, length))
            return state, labels

        def fold(mode, ref=None):
            return reduce_row(mode, ref)[0]

        def apply(first, second=None):
            for start, length in tiles():
                tile = temp(out.dtype, length)
                _invoke(
                    _apply,
                    dict(
                        x=part(src, start, length),
                        first=first,
                        second=second,
                        grad=part(g, start, length),
                        w=part(fixed.get("w"), start, length),
                        bias=part(fixed.get("bias"), start, length),
                        out=tile,
                    ),
                    OP=op,
                    N=length,
                    B=WIDTH,
                )
                output_copy(tile, part(result, start, length))

        if op in ("cumsum", "cumprod"):
            fold(op)
        elif op in ("min", "max", "argmin", "argmax", "aminmax"):
            value, labels = reduce_row(
                "min" if op in ("min", "argmin", "aminmax") else "max"
            )
            if op in ("argmin", "argmax"):
                put(labels[:1], result)
            else:
                put(value, result)
                if stats is not None:
                    put(
                        fold("max") if op == "aminmax" else labels[:1], stats[r : r + 1]
                    )
        elif op in ("softmax", "log_softmax", "logsumexp"):
            maximum = fold("max")
            denom = fold("lse" if op == "logsumexp" else "exp", maximum)
            if op == "logsumexp":
                put(scalar(denom, "logsumexp", maximum), result)
            else:
                apply(maximum, denom)
        elif op in ("softmax_grad", "log_softmax_grad"):
            apply(fold("dot" if op == "softmax_grad" else "sum"))
        elif op in ("var", "std", "var_mean", "std_mean", "rms_norm", "layer_norm"):
            mean = scalar(fold("sum"), "mean") if op != "rms_norm" else None
            variance = fold("centered", mean) if mean is not None else fold("square")
            if stats is not None:
                put(mean, stats[r : r + 1])
            if scales is not None:
                inv = scalar(variance, "inv")
                put(inv, scales[r : r + 1])
                if mean is None:
                    apply(inv)
                else:
                    apply(mean, inv)
            else:
                put(scalar(variance, op.partition("_")[0]), result)
        elif op in ("mean", "norm_2"):
            put(scalar(fold("square" if op == "norm_2" else "sum"), op), result)
        else:
            put(fold({"norm_1": "absolute", "norm_0": "nonzero"}.get(op, op)), result)
