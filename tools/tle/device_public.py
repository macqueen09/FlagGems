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

"""Check real FlagGems ATen registration, numeric results and route counters.

Set FLAGGEMS_TLE_ROUTE before importing flag_gems. Use a dedicated device.
Each CPU reference runs outside the dispatch scope. A matching result with
no verified TLE/Agent launch is recorded as a separate outcome.
"""

import argparse
import json
import os
import signal
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from launch_evidence import receipts
from public_samples import _case, _schema
from spatial_samples import spatial_reference

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle import stats, use
from flag_gems.runtime.backend._ascend.tle.execution import observe_launches


def _backing(value):
    size = value.untyped_storage().nbytes() // value.element_size()
    return value.as_strided((size,), (1,), 0)


def _to_npu(value):
    if value.storage_offset() and not value.is_contiguous():
        return (
            _backing(value)
            .npu()
            .as_strided(value.shape, value.stride(), value.storage_offset())
        )
    if str(value.dtype).startswith("torch.float8_"):
        return value.view(torch.uint8).npu().view(value.dtype)
    return value.npu()


def _map_tensors(obj, fn):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, (tuple, list)):
        return [_map_tensors(x, fn) for x in obj]
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    return obj


def _tuple(value):
    return (value,) if isinstance(value, torch.Tensor) else tuple(value)


def _matrix_reference(key, args, kwargs):
    # The CPU build can lack the out_dtype overload. Convert the two
    # already rounded input matrices before computing an FP32 reference.
    if key == "_scaled_grouped_mm":
        a, b, rows, columns, ends, bias = args
        if ends is None:
            product = torch.bmm(a.float(), b.float())
            values = product * rows[:, :, None] * columns[:, None, :] + bias[:, None, :]
        else:
            lengths = torch.diff(ends, prepend=ends.new_zeros(1)).tolist()
            values = torch.cat(
                [
                    (x @ y) * scale[:, None] * col + z
                    for x, y, scale, col, z in zip(
                        a.float().split(lengths),
                        b.float(),
                        rows.split(lengths),
                        columns,
                        bias,
                        strict=True,
                    )
                ]
            )
        return values.to(kwargs["out_dtype"])
    if key == "_grouped_mm":
        a, b, *offs = args
        if not offs:
            return torch.bmm(a.float(), b.float()).to(a.dtype)
        sizes = torch.diff(offs[0], prepend=offs[0].new_zeros(1)).tolist()
        rows = [x.float() @ y.float() for x, y in zip(a.split(sizes), b, strict=True)]
        return torch.cat(rows).to(a.dtype)
    if key not in ("addmm.dtype", "addmm.dtype_out"):
        return None
    bias, left, right, out_type = args
    return torch.addmm(
        bias.to(out_type),
        left.to(out_type),
        right.to(out_type),
        alpha=kwargs["alpha"],
        beta=kwargs["beta"],
    )


def _outputs(key, args, kwargs, names):
    packet = getattr(torch.ops.aten, key.partition(".")[0])
    functional = packet.dim if key.endswith(".dim_values") else packet
    expected = _matrix_reference(key, args, kwargs)
    if expected is None:
        expected = spatial_reference(key.partition(".")[0], args)
    if expected is None:
        expected = functional(*args, **kwargs)
    return {
        k: torch.empty_like(v)
        for k, v in zip(
            _tuple(names) if not isinstance(names, str) else (names,),
            _tuple(expected),
            strict=True,
        )
    }


def _set_generator(key, seed, args, kwargs):
    """Reproduce the same input state for every timed in-place draw."""
    if key in ("bernoulli", "bernoulli_.float", "bernoulli_.Tensor"):
        kwargs["generator"] = torch.Generator(device=args[0].device).manual_seed(seed)


def benchmark(key, fn, seed, route, count):
    """Measure a warm public dispatch. Keep input setup outside all timestamps."""
    call = _schema(key)
    prepared = []
    for _ in range(count):
        args, kwargs, out = _case(key, seed)
        if out:
            kwargs.update(_outputs(key, args, kwargs, out))
        args = _map_tensors(args, _to_npu)
        kwargs = _map_tensors(kwargs, _to_npu)
        if "device" in kwargs:
            kwargs["device"] = torch.device("npu")
        _set_generator(key, seed, args, kwargs)
        prepared.append((args, kwargs))
    torch.npu.synchronize()
    with use(route), fg.use_gems(include=[fn.__name__]):
        return _timed(call, prepared, seed, route, not call._schema.is_mutable)


def _timed(call, prepared, seed, route, repeatable):
    """Synchronize each sample. Replay only functions with read-only inputs."""
    from statistics import median

    count = len(prepared)
    if not count:
        raise ValueError("expected at least one timing sample")
    before = stats()
    # In-place calls must always see identical, unmodified inputs.
    events = [
        (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
        for _ in range(count)
    ]
    wall = []
    launches = []
    for (start, stop), (args, kwargs) in zip(events, prepared, strict=True):
        prior = stats().get(route + "_launch", 0)
        start.record()
        tick = time.perf_counter()
        result = call(*args, **kwargs)
        stop.record()
        torch.npu.synchronize()
        wall.append((time.perf_counter() - tick) * 1e3)
        launches.append(stats().get(route + "_launch", 0) - prior)
        del result
    after = stats()
    times = [a.elapsed_time(b) for a, b in events]
    if min(launches) < 1 or sum(launches) != after.get(
        route + "_launch", 0
    ) - before.get(route + "_launch", 0):
        raise AssertionError("missing timed dispatch")
    if after.get("agent_build", 0) != before.get("agent_build", 0):
        raise AssertionError("benchmark included a cold specialization")
    data = dict(
        seed=seed,
        repetitions=count,
        event_median_ms=median(times),
        wall_median_ms=median(wall),
        event_ms=times,
        wall_ms=wall,
        timed_launches=launches,
    )
    if any(isinstance(kw.get("generator"), torch.Generator) for _, kw in prepared):
        data["fixed_generator_state"] = True
        repeatable = False
    if repeatable:
        from triton.testing import do_bench

        # Triton clears its own cache before timing a non-mutating call.
        # Only the tested public operator is included in GEMs dispatch.
        data["triton_median_ms"] = float(
            do_bench(
                lambda: call(*args, **kwargs), warmup=2, rep=8, return_mode="median"
            )
        )
    return data


def _check_nan_indices(data, dim, keepdim, got, expected):
    """Check locations as well as values when an entire slice is NaN.

    CPU selection can return a different NaN among identical choices. The
    Ascend path promises the first index for that slice. Test this extra
    constraint explicitly. All other indices must equal the reference.
    """
    all_nan = torch.isnan(data).all(dim=dim, keepdim=keepdim)
    if expected.shape != got.shape or expected.dtype != got.dtype:
        raise AssertionError("invalid index result")
    torch.testing.assert_close(got[~all_nan], expected[~all_nan], rtol=0, atol=0)
    if torch.any(got[all_nan] != 0):
        raise AssertionError("expected the first index of an all-NaN slice")
    index = got if keepdim else got.unsqueeze(dim)
    selected = torch.gather(data, dim, index)
    return (selected if keepdim else selected.squeeze(dim)), int(
        (got != expected).sum()
    )


def trial(key, fn, seed, route, sample=_case):
    args, kwargs, out = sample(key, seed)
    fresh = _to_npu
    dev = _map_tensors(args, fresh)
    options = _map_tensors(kwargs, fresh)
    _set_generator(key, seed, dev, options)
    if "device" in options:
        options["device"] = torch.device("npu")
    if out:
        # Let the dispatcher choose the functional overload. For div the
        # default overload accepts scalars only, the out overload takes tensors.
        outputs = _outputs(key, args, kwargs, out)
        kwargs.update(outputs)
        options.update(
            {k: torch.empty_like(v, device="npu") for k, v in outputs.items()}
        )
    spatial = spatial_reference(key.partition(".")[0], args)
    if spatial is not None:
        expected = spatial
    elif key in ("_grouped_mm", "_scaled_grouped_mm", "addmm.dtype", "addmm.dtype_out"):
        expected = _matrix_reference(key, args, kwargs)
    elif key == "_masked_scale":
        # The installed PyTorch has no CPU kernel for this internal ATen op.
        value, mask, scale = args
        expected = torch.where(mask, value * scale, 0.0)
    elif key == "_fused_rms_norm_backward":
        # The CPU build lacks this backward overload. Differentiate the CPU
        # formula independently of the supplied saved-state tensor.
        grad, x, _, _, w, _ = args
        x, w = x.requires_grad_(), w.requires_grad_()
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        expected = torch.autograd.grad(normalized * w, (x, w), grad)
    elif key == "linear_backward":
        # CPU ATen has no native linear_backward entry. Differentiate the
        # standard CPU forward for a reference independent of the kernels.
        x, dy, weight, _ = args
        params = (
            x.requires_grad_(),
            weight.requires_grad_(),
            torch.zeros(weight.size(0), requires_grad=True),
        )
        expected = torch.autograd.grad(torch.nn.functional.linear(*params), params, dy)
    elif key.startswith("_int_mm"):
        expected = args[0].int() @ args[1].int()
    else:
        expected = _schema(key)(*args, **kwargs)
    before = stats()
    with observe_launches() as events, use(route), fg.use_gems(include=[fn.__name__]):
        keys = fg.all_registered_keys()
        if key not in keys:
            raise RuntimeError(
                f"{key} was absent from the selected dispatch table: {keys}"
            )
        start = time.perf_counter()
        actual = _schema(key)(*dev, **options)
        torch.npu.synchronize()
        elapsed = time.perf_counter() - start
    after = stats()
    counter = route + "_launch"
    delta = after.get(counter, 0) - before.get(counter, 0)
    if out:
        for name, value in zip(outputs, _tuple(actual), strict=True):
            if value.data_ptr() != options[name].data_ptr():
                raise AssertionError(
                    "returned storage differs from the explicit output"
                )
    if key in ("rrelu_with_noise", "rrelu_with_noise_", "_sobol_engine_scramble_"):
        # Check the auxiliary tensor as well as the returned data. In
        # inference mode the supplied noise buffer must remain untouched.
        torch.testing.assert_close(dev[1].cpu(), args[1], rtol=0, atol=0)
    if key in ("bernoulli", "bernoulli_.float", "bernoulli_.Tensor"):
        if options["generator"].get_offset() != 12:
            raise AssertionError("unexpected Bernoulli generator advance")
    if key in ("select_scatter", "slice_scatter"):
        if (actual.stride(), actual.storage_offset()) != (
            expected.stride(),
            expected.storage_offset(),
        ):
            raise AssertionError("storage layout was not preserved")
        torch.testing.assert_close(
            _backing(actual).cpu(), _backing(expected), rtol=0, atol=0
        )
        torch.testing.assert_close(
            _backing(dev[0]).cpu(), _backing(args[0]), rtol=0, atol=0
        )
    if key.partition(".")[0] in ("_fused_sgd_", "_fused_adamw_"):
        if expected is not None or actual is not None:
            raise AssertionError("unexpected fused optimizer return")
        actual = [x for group in dev for x in group]
        expected = [x for group in args for x in group]
    elif key.startswith("_foreach_") and key.partition(".")[0].endswith("_"):
        if expected is not None or actual is not None:
            raise AssertionError("unexpected return from foreach in-place overload")
        actual, expected = dev[0], args[0]
    elif not out and _schema(key)._schema.is_mutable:
        # Double-underscore spelling does not imply mutability. Consult the
        # schema and check every returned, writable alias of the first input.
        schema = _schema(key)._schema
        first = schema.arguments[0].alias_info
        if first is not None and first.is_write:
            for ret, value in zip(schema.returns, _tuple(actual), strict=True):
                alias = ret.alias_info
                if (
                    alias is not None
                    and first.after_set & alias.after_set
                    and value.data_ptr() != dev[0].data_ptr()
                ):
                    raise AssertionError(
                        "in-place operation changed the storage pointer"
                    )
    errors = []
    ties = 0
    for pos, (got, ref) in enumerate(
        zip(_tuple(actual), _tuple(expected), strict=True)
    ):
        if ref.layout == torch.sparse_coo:
            if got.layout != ref.layout or got.shape != ref.shape:
                raise AssertionError("wrong sparse layout or shape")
            # Compare unsorted coordinates and values separately. Densifying
            # would silently merge duplicate entries of an uncoalesced tensor.
            torch.testing.assert_close(
                got._indices().cpu(), ref._indices(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                got._values().cpu(), ref._values(), rtol=0, atol=0
            )
            errors.append(0.0)
            continue
        value = got.cpu()
        if pos == 1 and key in ("linalg_eigh", "_linalg_eigh"):
            eye = torch.eye(value.shape[-1], dtype=value.dtype)
            torch.testing.assert_close(value.T @ value, eye, rtol=3e-5, atol=3e-6)
            torch.testing.assert_close(
                args[0] @ value, value * actual[0].cpu(), rtol=3e-5, atol=3e-6
            )
            # A real eigenvector and its negative define the same basis line.
            value = value * torch.sign((ref * value).sum(dim=0))
        if pos == 1 and key in ("nanmedian.dim", "nanmedian.dim_values"):
            selected, ties = _check_nan_indices(args[0], args[1], args[2], value, ref)
            torch.testing.assert_close(
                selected, actual[0].cpu(), rtol=0, atol=0, equal_nan=True
            )
            errors.append((value - ref).abs().max().item())
            continue
        if value.dtype == torch.float64:
            tolerance = (2e-12, 2e-14)
        elif value.dtype in (torch.float32, torch.complex64):
            tolerance = (3e-5, 3e-6)
        else:
            tolerance = (0.0, 0.0)
        torch.testing.assert_close(
            value, ref, rtol=tolerance[0], atol=tolerance[1], equal_nan=True
        )
        delta_abs = (value - ref).abs() if value.dtype != torch.bool else None
        if delta_abs is None or not value.numel():
            errors.append(0)
        elif value.is_floating_point() or value.is_complex():
            valid = torch.isfinite(value) & torch.isfinite(ref)
            errors.append(delta_abs[valid].max().item() if valid.any() else 0)
        else:
            errors.append(delta_abs.max().item())
    return dict(
        seed=seed,
        launches=delta,
        receipts=receipts(events, delta) if route == "agent" else [],
        seconds=elapsed,
        max_abs=errors,
        nan_tie_indices=ties,
        cache_hits=after.get("agent_cache_hit", 0) - before.get("agent_cache_hit", 0),
    )


@contextmanager
def _limit(seconds):
    if not seconds:
        yield
        return

    def timeout(*_):
        raise TimeoutError(f"case exceeded {seconds}s")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def run(args):
    if fg.vendor_name != "ascend" or torch.npu.device_count() != 1:
        raise RuntimeError("isolate a single Ascend device")
    if os.getenv("FLAGGEMS_TLE_ROUTE") not in ("agent", "tle"):
        raise RuntimeError("set FLAGGEMS_TLE_ROUTE before Python startup")
    keys = {row[0]: row[1] for row in fg._FULL_CONFIG}
    if not args.select:
        raise ValueError("select exact ATen keys")
    args.output.mkdir(exist_ok=False, parents=True)
    results = []
    for key in args.select:
        for route in args.routes:
            item = dict(key=key, route=route, phase="running", trials=[])
            results.append(item)
            try:
                for seed in args.seeds:
                    with _limit(args.case_timeout):
                        if args.prime_native:
                            before = stats()
                            trial(key, keys[key], seed, "off")
                            after = stats()
                            for event in (
                                "agent_launch",
                                "tle_launch",
                                "tle_jit_requested",
                            ):
                                if after.get(event, 0) != before.get(event, 0):
                                    raise AssertionError(
                                        "custom launcher escaped into the native route"
                                    )
                            item.setdefault("native_seeds", []).append(seed)
                        item["trials"].append(trial(key, keys[key], seed, route))
                item["phase"] = (
                    "passed"
                    if all(t["launches"] for t in item["trials"])
                    else "no_launch"
                )
                if args.benchmark and item["phase"] == "passed":
                    item["timing"] = benchmark(
                        key, keys[key], args.seeds[-1], route, args.benchmark
                    )
            except Exception as exc:
                item.update(phase="failed", error=str(exc)[-440:])
                (args.output / f"{key}-{route}.err").write_text(
                    traceback.format_exc(), encoding="utf-8"
                )
                if "5070" in str(exc):
                    raise
            (args.output / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
            print(key, route, item["phase"], item.get("error", "")[-110:], flush=True)
    counts = Counter(x["phase"] for x in results)
    print(counts, stats())
    return counts["passed"] == len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--case-timeout", type=int, default=0, help="Linux per-seed timeout in seconds"
    )
    parser.add_argument("--select", nargs="+", required=True)
    parser.add_argument(
        "--prime-native",
        action="store_true",
        help="run and verify the ordinary implementation before every scoped trial",
    )
    parser.add_argument(
        "--routes", choices=("agent", "tle"), nargs="+", default=["agent"]
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        choices=range(0, 33),
        help="number of synchronized warm calls, 0 disables timing",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[23, 819])
    if not run(parser.parse_args()):
        raise SystemExit(1)
