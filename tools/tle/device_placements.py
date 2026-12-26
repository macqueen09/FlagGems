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

"""Check strided diagonal gradients and scrambled Sobol views on a single NPU."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from launch_evidence import receipts
from public_samples import _schema

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle import stats, use
from flag_gems.runtime.backend._ascend.tle.execution import observe_launches


def trace(call, minimum):
    before = stats().get("agent_launch", 0)
    with observe_launches() as events:
        result = call()
        torch.npu.synchronize()
    count = stats().get("agent_launch", 0) - before
    if count < minimum:
        raise AssertionError(f"expected at least {minimum} launches, got {count}")
    return result, dict(launches=count, receipts=receipts(events, count))


def dispatch(key, *args):
    function = {k: f for k, f, *_ in fg._FULL_CONFIG}[key]
    with fg.use_gems(include=[function.__name__]):
        if key not in fg.all_registered_keys():
            raise AssertionError(f"missing dispatch key {key}")
        return _schema(key)(*args)


def exact(value, expected):
    torch.testing.assert_close(value.cpu(), expected, rtol=0, atol=0, equal_nan=True)


def diagonal(offset, shape, dtype):
    base = torch.arange(shape[0] * shape[1]).reshape(shape).to(dtype)
    source = base.t()
    expected = torch.diagflat(source, offset)
    device = base.npu().t().requires_grad_(source.is_floating_point())
    actual, forward = trace(
        lambda: dispatch("diagflat", device, offset), int(expected.numel() > 0)
    )
    exact(actual, expected)
    exact(device, source)
    backward = None
    if device.requires_grad:
        # A transposed tangent with a nonzero storage offset tests both
        # orientation and the origin of the backward gather.
        n = len(expected)
        full = torch.arange((n + 2) ** 2, dtype=dtype).reshape(n + 2, n + 2)
        dy = full[1:-1, 1:-1].t()
        tangent = full.npu()[1:-1, 1:-1].t()
        reference = dy.diagonal(offset).reshape_as(source)
        with torch.autograd.set_multithreading_enabled(False):
            grad, backward = trace(
                lambda: torch.autograd.grad(actual, device, tangent)[0],
                int(source.numel() > 1),
            )
        exact(grad, reference)
    return dict(
        key="diagflat",
        offset=offset,
        shape=shape,
        dtype=str(dtype),
        forward=forward,
        backward=backward,
    )


def scramble(dimension):
    key = "_sobol_engine_scramble_"
    rng = torch.Generator().manual_seed(781)
    source = torch.quasirandom.SobolEngine(dimension).sobolstate.clone()
    matrix = torch.randint(2, (dimension, 30, 30), generator=rng).tril()
    original = matrix.clone()
    # Use the contiguous CPU operation as the independent value reference.
    reference = _schema(key)(source.clone(), matrix.clone(), dimension)
    backing = torch.full((dimension, 63), -99, dtype=torch.int64)
    backing[:, 1:61:2] = source
    raw = backing.npu()
    view = raw[:, 1:61:2]
    layout = matrix.transpose(1, 2).contiguous().npu().transpose(1, 2)
    expected = backing.clone()
    expected[:, 1:61:2] = reference
    actual, proof = trace(
        lambda: dispatch(key, view, layout, dimension), 2 * ((dimension + 3) // 4)
    )
    if actual.data_ptr() != view.data_ptr() or actual.stride() != view.stride():
        raise AssertionError("in-place view or stride changed")
    exact(raw, expected)
    exact(actual, reference)
    exact(layout, original)
    return dict(
        key=key,
        dimension=dimension,
        untouched=expected.numel() - reference.numel(),
        forward=proof,
    )


def run(output):
    tests = [
        ("diagflat", lambda: diagonal(2, (3, 5), torch.float32)),
        ("diagflat", lambda: diagonal(-3, (4, 3), torch.float32)),
        ("diagflat", lambda: diagonal(0, (3, 3), torch.bool)),
        ("diagflat", lambda: diagonal(2, (0, 3), torch.float32)),
        ("diagflat", lambda: diagonal(0, (3, 0), torch.float32)),
        ("_sobol_engine_scramble_", lambda: scramble(5)),
    ]
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate a single NPU")
    output.mkdir(exist_ok=False, parents=True)
    rows = []
    with use("agent"):
        for key, test in tests:
            try:
                row = dict(phase="passed", **test())
            except (
                AssertionError,
                RuntimeError,
                ValueError,
                TypeError,
                IndexError,
            ) as exc:
                row = dict(key=key, phase="failed", error=str(exc)[:1024])
            print(key, row["phase"], row.get("error", ""), flush=True)
            rows.append(row)
            (output / "results.json").write_text(json.dumps(rows, indent=2))
    return int(any(r["phase"] != "passed" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    raise SystemExit(run(parser.parse_args().output))
