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

"""Multi-tile and ABI checks for the opt-in TLE backend on one isolated NPU."""

import argparse
import json
from pathlib import Path

import torch

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle import stats, use
from flag_gems.runtime.backend._ascend.tle.rows import output_copy, packed


def _layout(seed):
    # Read, write back and compare every byte of the physical allocation,
    # including internal holes and alignment prefixes at window boundaries.
    for shape, strides, offset in (
        ((33, 65), (1, 33), 3),
        ((11, 207), (429, 2), 1),
        ((7, 3), (4256, 2), 4),
        ((65, 129), (1, 0), 1),
    ):
        length = sum((n - 1) * s for n, s in zip(shape, strides)) + offset + 65
        expected = torch.arange(length, dtype=torch.float32) / 13 - seed
        actual = expected.npu()
        view = expected.as_strided(shape, strides, offset)
        device_view = actual.as_strided(shape, strides, offset)
        flat = packed(device_view)
        torch.testing.assert_close(flat.cpu(), view.flatten(), atol=0, rtol=0)
        if all(strides):
            value = -view.clone() + 123
            view.copy_(value)
            returned = output_copy(value.npu(), device_view)
            if device_view.data_ptr() != returned.data_ptr():
                raise AssertionError("output pointer changed")
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        yield dict(shape=shape, strides=strides, base=offset, physical=length)


def _arith(seed):
    gen = torch.Generator().manual_seed(seed)
    for dtype in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
        info = torch.iinfo(dtype)
        x = torch.randint(max(info.min, -100), 100, (67,), dtype=dtype, generator=gen)
        y = torch.randint(max(info.min, -100), 100, (67,), dtype=dtype, generator=gen)
        x[:5] = torch.tensor([0, 0, info.min, info.min, info.max], dtype=dtype)
        y[:5] = torch.tensor([0, info.max, 1, info.min, 2], dtype=dtype)
        if dtype == torch.int64:
            x[5] = 7540113804746346429
            y[5] = 4660046610375530309
        for op in ("gcd", "lcm"):
            # The CPU int64 implementation may trap for MIN / -1. Exact
            # integer arithmetic also avoids relying on signed C overflow.
            import math

            mod = 1 << info.bits
            gold = [
                ((getattr(math, op)(int(a), int(b)) - info.min) % mod) + info.min
                for a, b in zip(x, y)
            ]
            expected = torch.tensor(gold, dtype=dtype)
            actual = getattr(fg, op)(x.npu(), y.npu())
            torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
            yield dict(op=op, dtype=str(dtype), elements=x.numel())


def _panels(seed):
    gen = torch.Generator().manual_seed(seed)
    for m, k, n, dtype in (
        (3, 67, 35, torch.float32),
        (5, 257, 7, torch.float32),
        (3, 65, 33, torch.float16),
        (3, 65, 33, torch.bfloat16),
        (3, 65, 33, torch.int8),
        (16, 64, 64, torch.float16),
    ):
        # Exactly representable operands isolate layout, accumulation and
        # final-cast behavior from differences in library reduction order.
        a = torch.randint(-7, 8, (k, m), generator=gen).T.to(dtype)
        b = torch.randint(-7, 8, (k, n), generator=gen).to(dtype)
        if dtype == torch.int8:
            expected = a.int() @ b.int()
            actual = fg.int_mm(a.npu(), b.npu())
        else:
            a /= 8
            b /= 8
            expected = (a.float() @ b.float()).to(dtype)
            actual = fg.mm(a.npu(), b.npu())
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        yield dict(shape=[m, k, n], dtype=str(dtype))


def _stream(seed):
    from flag_gems.runtime.backend._ascend.tle.rows import _run

    gen = torch.Generator().manual_seed(seed)
    raw = torch.randint(-4, 5, (2, 513), generator=gen)
    x = raw.to(torch.float32) / 8
    x[0, 255] = x[0, 256] = 7.0
    x[1, 512] = -3.0
    device = x.npu()
    gradient = torch.randn(x.shape, generator=gen) / 8.0
    weight = torch.rand((513,), generator=gen)
    bias = torch.rand((513,), generator=gen)
    for op in (
        "sum",
        "mean",
        "nansum",
        "min",
        "max",
        "argmin",
        "argmax",
        "cumsum",
        "any",
        "all",
        "log_softmax",
        "softmax",
        "logsumexp",
        "norm_0",
        "norm_1",
        "norm_2",
        "norm_inf",
        "norm_ninf",
        "layer_norm",
        "rms_norm",
        "var_mean",
        "std",
        "softmax_grad",
        "log_softmax_grad",
    ):
        options = {}
        source = device
        if op in ("min", "max"):
            options["indices"] = True
            expected = getattr(torch, op)(x, dim=1)
        elif op.startswith("norm_"):
            order = dict(
                norm_0=0,
                norm_1=1,
                norm_2=2,
                norm_inf=float("inf"),
                norm_ninf=-float("inf"),
            )
            expected = torch.linalg.vector_norm(x, ord=order[op], dim=1)
        elif op in ("softmax_grad", "log_softmax_grad"):
            y = x.detach().requires_grad_()
            z = getattr(torch, op[:-5])(y, dim=1)
            (expected,) = torch.autograd.grad(z, y, gradient)
            options["grad"] = gradient.npu()
            source = z.detach().npu()
        elif op in ("layer_norm", "rms_norm"):
            options.update(w=weight.npu(), eps=1e-5)
            if op == "layer_norm":
                options.update(bias=bias.npu())
                y, mean, rstd = torch.native_layer_norm(x, (513,), weight, bias, 1e-5)
                expected = y, mean.flatten(), rstd.flatten()
            else:
                inv = torch.rsqrt((x * x).mean(dim=1) + 1e-5)
                expected = x * inv[:, None] * weight, inv
        elif op in ("var_mean", "std"):
            options["eps"] = 1.0
            expected = getattr(torch, op)(x, dim=1, correction=1)
        else:
            expected = getattr(torch, op)(x, dim=1)
        actual = _run(source, op, 1, **options)
        for got, want in zip(_as_tuple(actual), _as_tuple(expected), strict=True):
            torch.testing.assert_close(
                got.cpu(), want, atol=5e-6, rtol=5e-5, equal_nan=True
            )
        yield dict(op=op, shape=list(x.shape))

    ints = torch.ones(517, dtype=torch.int32)
    ints[[1, 252, 255, 256, 515]] = -2
    for op in ("prod", "cumprod", "cumsum", "aminmax"):
        expected = getattr(torch, op)(ints, dim=0)
        actual = _run(ints.npu(), op, 0)
        for got, want in zip(_as_tuple(actual), _as_tuple(expected), strict=True):
            torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)
        yield dict(op=op, dtype="i32", shape=[517])

    nan = x.clone()
    nan[0, 255:257] = float("nan")
    nan[1, 512] = float("nan")
    for op in ("argmin", "argmax", "nansum"):
        expected = getattr(torch, op)(nan, dim=1)
        actual = _run(nan.npu(), op, 1)
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        yield dict(op=op, special="NaN", shape=list(nan.shape))

    large = torch.randint(-4, 5, (16385,), generator=gen, dtype=torch.int32)
    torch.testing.assert_close(
        _run(large.npu(), "sum", 0).cpu(), large.sum(), atol=0, rtol=0
    )
    yield dict(op="sum", dtype="i32", shape=[16385])


def _selection(seed):
    gen = torch.Generator().manual_seed(seed)
    for n, dtype, desc, axis in (
        (1031, torch.float32, True, -1),
        (137, torch.int64, False, 0),
        (73, torch.int32, True, -1),
        (31, torch.int16, False, 0),
        (5, torch.uint8, True, -1),
    ):
        x = torch.randint(-7, 8, (2, n), generator=gen)
        if dtype == torch.int64:
            x = (x << 51) + torch.randint(0, 5, x.shape, generator=gen)
            x[:, 1:3] = torch.tensor([-(1 << 63), (1 << 63) - 1])
        elif dtype == torch.int32:
            x = (x << 27) + torch.randint(0, 3, x.shape, generator=gen)
        x = x.to(dtype)
        if x.is_floating_point():
            x[:, ::87] = float("nan")
            x[:, 1::43] = float("inf")
            x[:, 2::37] = float("-inf")
            x[:, 63:65] = -0.0
        if axis == 0:
            x = x.T
        expected = torch.sort(x, dim=axis, descending=desc, stable=True)
        actual = fg.sort_stable(x.npu(), dim=axis, descending=desc, stable=True)
        for ref, got in zip(expected, actual, strict=True):
            torch.testing.assert_close(got.cpu(), ref, rtol=0, atol=0, equal_nan=True)
        yield dict(
            op="sort.stable",
            shape=list(x.shape),
            dtype=str(dtype),
            dim=axis,
            descending=desc,
        )
        if dtype == torch.float32:
            actual = fg.topk(x.npu(), 67, -1, True, True)
            for ref, got in zip(expected, actual, strict=True):
                torch.testing.assert_close(
                    got.cpu(), ref[:, :67], rtol=0, atol=0, equal_nan=True
                )
            yield dict(op="topk", shape=list(x.shape), k=67)


def _as_tuple(obj):
    return (obj,) if isinstance(obj, torch.Tensor) else tuple(obj)


def _empty_reductions(seed):
    from flag_gems.runtime.backend._ascend.tle.rows import _run

    x = torch.empty(seed % 5 + 2, 0)
    for op in ("any", "all", "sum", "prod", "nansum", "mean", "logsumexp", "norm_2"):
        expected = (
            torch.linalg.vector_norm(x, dim=1)
            if op == "norm_2"
            else getattr(torch, op)(x, dim=1)
        )
        actual = _run(x.npu(), op, 1)
        torch.testing.assert_close(
            actual.cpu(), expected, atol=0, rtol=0, equal_nan=True
        )
        yield dict(op=op, shape=list(x.shape))


def run(args):
    if torch.npu.device_count() != 1 or fg.vendor_name != "ascend":
        raise RuntimeError("requires a single visible Ascend device")
    cases = dict(
        layout=_layout,
        arith=_arith,
        panels=_panels,
        stream=_stream,
        empty=_empty_reductions,
        selection=_selection,
    )
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    rows = []
    ok = True
    for label in args.cases:
        for seed in args.seeds:
            before = stats().get("agent_launch", 0)
            try:
                with use("agent"):
                    for case in cases[label](seed):
                        after = stats().get("agent_launch", 0)
                        if after <= before:
                            raise AssertionError("no Agent launch")
                        rows.append(
                            dict(
                                suite=label, seed=seed, launches=after - before, **case
                            )
                        )
                        print("passed", rows[-1], flush=True)
                        before = after
                        (path / "results.json").write_text(json.dumps(rows, indent=2))
            except Exception as exc:
                import traceback

                ok = False
                print(label, seed, str(exc)[-250:], flush=True)
                (path / f"{label}-{seed}.err").write_text(traceback.format_exc())
                if "5070" in str(exc):
                    raise
                break
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", default=["layout", "arith", "panels"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[824, 53])
    if not run(parser.parse_args()):
        raise SystemExit(1)
