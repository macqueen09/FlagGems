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

"""Check public Python functions that have no distinct ATen registration.

Invoke the export itself, outside Torch dispatch replacement. Keep receipts
separate from the ATen suite even if both routes reach the same JIT body.
"""

import argparse
import json
import os
import traceback
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from device_public import _limit, _timed, _to_npu, _tuple
from gradient_samples import GRADIENTS, gradient_case
from launch_evidence import receipts

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle import stats, use
from flag_gems.runtime.backend._ascend.tle.execution import observe_launches

CACHE_OUTPUTS = {"concat_and_cache_mla": (2,), "reshape_and_cache_flash": (2, 3)}

CASES = (
    "moe_load_balance_loss",
    "rwkv_ka_fusion",
    "rwkv_mm_sparsity",
    "concat_and_cache_mla",
    "reshape_and_cache_flash",
    "topk_backward",
    "index_backward",
    "add_rms_norm",
    "rms_norm",
    "cumsum_backward",
    "deg2rad_backward",
    "dgeglu",
    "dreglu",
    "dswiglu",
    "reglu",
    "geglu",
    "swiglu",
    "erf_backward",
    "erfc_backward",
    "digamma_backward",
    "dot_backward",
    "outer",
    "log_sigmoid",
    "scaled_softmax_forward",
    "scaled_softmax_backward",
    "fused_dropout_backward",
    "matmul_bias_activation",
    "gelu_and_mul",
    "euclidean_dist_backward",
    "diag_embed_backward",
    "grouped_mm_backward",
    "post_layer_norm_residual",
    "topk",
    "cdist",
    "copysign_backward",
    "erfinv_backward",
    "fused_add_rms_norm",
    "matmuladd",
    "weight_norm",
    "zero",
    "flip",
    "cross_entropy_loss",
    "normed_cumsum",
) + GRADIENTS


def case(name, seed):
    if name in GRADIENTS:
        return gradient_case(name, seed)
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=rng) * 0.25

    x, y, dy = draw(2, 16), draw(2, 16), draw(2, 16)
    if name == "moe_load_balance_loss":
        logits = draw(7, 8)
        valid = torch.tensor([1, 0, 1, 1, 0, 1, 0], dtype=torch.int32)
        active = logits[valid.bool()]
        top = active.topk(2, dim=1).indices
        frequencies = F.one_hot(top, num_classes=8).sum(1).float().mean(0)
        loss = 8 * (frequencies * active.softmax(1).mean(0)).sum()
        return (logits, 2, valid), loss
    if name == "rwkv_ka_fusion":
        kk, ka = draw(16), draw(16)
        length = (x * kk).reshape(-1, 2, 8)
        unit = (
            length / (length.square().sum(-1, keepdim=True) + 1.0e-12).sqrt()
        ).reshape_as(x)
        return (x, kk, y, ka, 2, 8), (x * (1 + (y - 1) * ka), unit, unit * y)
    if name == "rwkv_mm_sparsity":
        size = 8 if seed == 23 else 13
        k, v = draw(size), draw(size, 11)
        k[::3] = 0
        return (k, v), k @ v
    if name in CACHE_OUTPUTS:
        slots = torch.tensor(
            [3, -1, 0] if seed == 23 else [1, 2, -1], dtype=torch.int32
        )
        active = slots >= 0
        scale = torch.tensor(1.0)
        if name == "concat_and_cache_mla":
            compressed, pe = draw(3, 8), draw(3, 4)
            cache = draw(2, 2, 12)
            expected = cache.clone()
            expected.view(4, 12)[slots[active].long()] = torch.cat([compressed, pe], 1)[
                active
            ]
            return (compressed, pe, cache, slots, "auto", scale), expected
        keys, values = draw(3, 2, 4), draw(3, 2, 4)
        caches = (draw(2, 2, 2, 4), draw(2, 2, 2, 4))
        expected = tuple(v.clone() for v in caches)
        for src, dst in zip((keys, values), expected, strict=True):
            dst.view(4, 2, 4)[slots[active].long()] = src[active]
        return (keys, values, *caches, slots, "auto", scale, scale.clone()), expected
    if name == "topk":
        scores = draw(2, 19)
        args = (scores, 5, -1, seed == 23, True)
        return args, torch.topk(*args)
    if name == "cdist":
        other = draw(3, 16)
        return (x, other), torch.cdist(x, other)
    if name == "copysign_backward":
        x.requires_grad_()
        grad = torch.autograd.grad(torch.copysign(x, y), x, dy)[0]
        return (dy, x.detach(), y), grad
    if name == "erfinv_backward":
        x = x.clamp(-0.75, 0.75).requires_grad_()
        return (dy, x.detach()), torch.autograd.grad(torch.erfinv(x), x, dy)[0]
    if name == "fused_add_rms_norm":
        weight = draw(16)
        residual = x + y
        norm = (
            weight
            * residual
            * torch.rsqrt(residual.square().mean(-1, keepdim=True) + 1e-5)
        )
        return (x, y, (16,), weight), (norm, residual)
    if name == "matmuladd":
        weight = draw(16, 16)
        return (x, weight, y[0]), x @ weight + y[0]
    if name == "weight_norm":
        g = draw(2, 1)
        return (x, g), g * F.normalize(x, dim=1)
    if name == "zero":
        return (x,), torch.zeros_like(x)
    if name == "flip":
        dims = [-1] if seed == 23 else [0, 1]
        return (x, dims), x.flip(dims)
    if name == "cross_entropy_loss":
        target = torch.tensor([2, 7])
        return (x, target), F.cross_entropy(x, target)
    if name == "normed_cumsum":
        data = x.abs() + 0.25
        return (data,), data.cumsum(-1) / data.sum(-1, keepdim=True)
    if name == "topk_backward":
        ids = torch.topk(x, 3, dim=1).indices
        gradient = draw(2, 3)
        return (gradient, ids, tuple(x.shape), 1), torch.zeros_like(x).scatter_(
            1, ids, gradient
        )
    if name == "index_backward":
        ids = torch.tensor([2, 0, 2], dtype=torch.int64)
        gradient = draw(3, 8)
        return (gradient, [ids], (4, 8)), torch.zeros(4, 8).index_add_(0, ids, gradient)
    if name in ("rms_norm", "add_rms_norm"):
        weight = draw(16)
        pair = (x, y) if name == "add_rms_norm" else (x,)
        value = x + y if len(pair) == 2 else x
        reference = (
            value * torch.rsqrt((value * value).mean(-1, keepdim=True) + 1e-5) * weight
        )
        return (*pair, (16,), weight, 1e-5), reference
    if name == "post_layer_norm_residual":
        weight, bias = draw(16), draw(16)
        return (x, y, (16,), weight, bias), F.layer_norm(x, (16,), weight, bias) + y
    if name == "cumsum_backward":
        return (dy, x, -1), dy.flip(-1).cumsum(-1).flip(-1)
    if name == "deg2rad_backward":
        return (dy, x), torch.deg2rad(dy)
    if name in ("geglu", "reglu", "swiglu", "dgeglu", "dreglu", "dswiglu"):
        pair = torch.cat([x, y], dim=1).requires_grad_()
        a, b = pair.chunk(2, dim=1)
        if name.endswith("geglu"):
            activation = F.gelu(a, approximate="tanh")
        elif name.endswith("reglu"):
            activation = F.relu(a)
        else:
            activation = F.silu(a)
        output = activation * b
        if name.startswith("d"):
            return (dy, pair.detach()), torch.autograd.grad(output, pair, dy)[0]
        return (pair.detach(),), output.detach()
    if name in ("erf_backward", "erfc_backward", "digamma_backward"):
        if name == "digamma_backward":
            x = x.abs() + 1
        x.requires_grad_()
        value = getattr(torch, name.split("_")[0])(x)
        return (dy, x.detach()), torch.autograd.grad(value, x, dy)[0]
    if name == "dot_backward":
        grad = torch.tensor(-0.375)
        return (grad, x[0], y[0]), (grad * y[0], grad * x[0])
    if name == "outer":
        return (x[0], y[0]), torch.outer(x[0], y[0])
    if name == "log_sigmoid":
        return (x,), F.logsigmoid(x)
    if name.startswith("scaled_softmax_"):
        scores = x.reshape(1, 1, 2, 16).half()
        scale = 0.5
        out = (scores.float() * scale).softmax(-1).half()
        if name == "scaled_softmax_forward":
            return (scores, scale), out
        grad = dy.reshape_as(scores).half()
        g, p = grad.float(), out.float()
        return (grad, out, scale), (
            scale * p * (g - (g * p).sum(-1, keepdim=True))
        ).half()
    if name == "fused_dropout_backward":
        mask = x > 0
        return (dy, mask, 0.5), dy * mask * 2
    if name == "matmul_bias_activation":
        w = draw(16, 16)
        return (x, w, y[0]), F.relu(x @ w + y[0])
    if name == "gelu_and_mul":
        return (x, y), F.gelu(x) * y
    if name == "euclidean_dist_backward":
        x.requires_grad_()
        other = draw(3, 16).requires_grad_()
        grad = draw(2, 3)
        result = torch.autograd.grad(torch.cdist(x, other), (x, other), grad)
        return (grad, x.detach(), other.detach()), result
    if name == "diag_embed_backward":
        grad = draw(2, 16, 16)
        return (grad, x), grad.diagonal(dim1=-2, dim2=-1)
    if name == "grouped_mm_backward":
        # The original public API accepts BF16 only. Use exactly representable
        # values so both directional gradients can be checked after rounding.
        a, b, grad = [
            (torch.randint(-8, 9, shape, generator=rng) / 16).bfloat16()
            for shape in ((2, 4, 8), (2, 8, 4), (2, 4, 4))
        ]
        return (grad, a, b), (
            (grad.float() @ b.mT.float()).bfloat16(),
            (a.mT.float() @ grad.float()).bfloat16(),
        )
    raise KeyError(name)


def _to_device(x):
    if isinstance(x, torch.Tensor):
        return _to_npu(x)
    if isinstance(x, list):
        return [_to_device(item) for item in x]
    if isinstance(x, tuple):
        return tuple(_to_device(item) for item in x)
    return x


def trial(name, seed):
    args, expected = case(name, seed)
    args = _to_device(args)
    fn = getattr(fg, name)
    before = stats()
    with observe_launches() as events, use("agent"):
        result = fn(*args)
        if name in CACHE_OUTPUTS:
            if result is not None:
                raise AssertionError("unexpected KV cache return")
            result = tuple(args[i] for i in CACHE_OUTPUTS[name])
        selections = []
        if name == "mm_backward":
            for mask in ((True, False), (False, True), (False, False)):
                selected = fn(*args, needs_input_grad=mask)
                for include, got, ref in zip(mask, selected, expected, strict=True):
                    if include:
                        if got.device.type != "npu":
                            raise AssertionError("unexpected adjoint placement")
                        torch.testing.assert_close(got.cpu(), ref, rtol=5e-5, atol=3e-6)
                    elif got is not None:
                        raise AssertionError("inactive adjoint was materialized")
                selections.append(list(mask))
        torch.npu.synchronize()
    count = stats().get("agent_launch", 0) - before.get("agent_launch", 0)
    if name == "fused_add_rms_norm":
        if any(
            out.data_ptr() != src.data_ptr()
            for out, src in zip(result, args[:2], strict=True)
        ):
            raise AssertionError("in-place normalization lost its output aliases")
    evidence = receipts(events, count)
    checks = []
    for value, ref in zip(_tuple(result), _tuple(expected), strict=True):
        if value.device.type != "npu":
            raise AssertionError("unexpected result placement")
        observed = value.cpu()
        tol = (2e-3, 5e-4) if ref.dtype == torch.float16 else (5e-5, 3e-6)
        if not ref.is_floating_point():
            tol = (0.0, 0.0)
        torch.testing.assert_close(observed, ref, rtol=tol[0], atol=tol[1])
        checks.append(
            dict(
                shape=list(ref.shape),
                dtype=str(ref.dtype),
                count=ref.numel(),
                rtol=tol[0],
                atol=tol[1],
                max_abs=float((ref - observed).abs().max()),
            )
        )
    if not checks:
        raise AssertionError("no output to compare")
    record = dict(seed=seed, checks=checks, launches=count, receipts=evidence)
    if selections:
        record["needs_input_grad"] = selections
    return record


def benchmark(name, seed, count):
    prepared = [(_to_device(case(name, seed)[0]), {}) for _ in range(count)]
    torch.npu.synchronize()
    with use("agent"):
        return _timed(
            getattr(fg, name),
            prepared,
            seed,
            "agent",
            name not in ("fused_add_rms_norm", "zero") and name not in CACHE_OUTPUTS,
        )


def run(args):
    if torch.npu.device_count() != 1 or os.getenv("FLAGGEMS_TLE_ROUTE") != "agent":
        raise RuntimeError("select one NPU and set FLAGGEMS_TLE_ROUTE=agent")
    if any(len(set(keys)) != len(keys) for keys in (args.select, args.seeds)):
        raise ValueError("duplicate selections")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for name in args.select:
        row = dict(export=name, phase="running", trials=[])
        results.append(row)
        try:
            for seed in args.seeds:
                with _limit(args.case_timeout):
                    row["trials"].append(trial(name, seed))
            row["phase"] = (
                "passed" if all(t["launches"] for t in row["trials"]) else "no_launch"
            )
            if args.benchmark and row["phase"] == "passed":
                with _limit(args.case_timeout):
                    row["timing"] = benchmark(name, args.seeds[-1], args.benchmark)
        except Exception as exc:
            row.update(phase="failed", error=str(exc)[-480:])
            (args.output / f"{name}.err").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            if "5070" in str(exc):
                raise
        (args.output / "results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        print(name, row["phase"], row.get("error", "")[-95:], flush=True)
    counts = Counter(r["phase"] for r in results)
    print(counts)
    return counts["passed"] == len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--benchmark", type=int, default=0)
    parser.add_argument("--case-timeout", type=int, default=480)
    parser.add_argument("--select", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[23, 819])
    if not run(parser.parse_args()):
        raise SystemExit(1)
