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

"""Guarded tests of public Ascend FP8 TopK, including hierarchical merges."""

import argparse
import json
import time
import traceback
from importlib import import_module
from math import ceil
from pathlib import Path

import torch

import flag_gems
from flag_gems.runtime.backend._ascend.tle import mode, stats


def trial(case, seed):
    n, k, group, largest, encoding, kind, rows, noncontiguous = case
    fmt = getattr(torch, "float8_" + encoding)
    dtype = getattr(torch, kind)
    ng = ceil(n / group)
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, n), generator=rng) * 16
    x[:, ::31] = -0.0
    if rows > 1:
        x[1].fill_(1.5)
    payload = x.to(fmt)
    scale = torch.randint(-8, 9, (rows, ng), generator=rng).half() / 4
    scale[0, 0] = -1.5 if largest else 1.25
    if rows > 1:
        scale[1, 0] = 0.5
    exact = payload.float() * scale.float()[:, torch.arange(n) // group]
    want = torch.topk(exact, k, dim=-1, largest=largest).values.to(dtype)
    stride = 2 if noncontiguous else 1
    image = torch.full((128 + rows * n * stride,), 221, dtype=torch.uint8)
    image[64:-64:stride].copy_(payload.view(torch.uint8).reshape(-1))
    raw = image.npu()
    q = raw[64:-64:stride].view(rows, n).view(fmt)
    scales = scale.npu()
    kernel = import_module(
        "flag_gems.runtime.backend._ascend.ops.topk_w8a16_fp8"
    ).topk_w8a16_fp8
    native = stats().get("agent_launch", 0)
    times = []
    for _ in range(2):
        torch.npu.synchronize()
        start = time.perf_counter()
        values, ids = kernel(
            q, scales, k, group_size=group, largest=largest, out_dtype=dtype
        )
        torch.npu.synchronize()
        times.append(time.perf_counter() - start)
        if values.dtype != dtype or ids.dtype != torch.int64:
            raise AssertionError("invalid output type")
        values, ids = values.cpu(), ids.cpu()
        torch.testing.assert_close(values, want, atol=0, rtol=0)
        torch.testing.assert_close(
            exact.gather(-1, ids).to(dtype), values, atol=0, rtol=0
        )
        if any(torch.unique(row).numel() != k for row in ids):
            raise AssertionError("duplicate TopK index")
        torch.testing.assert_close(raw.cpu(), image, atol=0, rtol=0)
        torch.testing.assert_close(scales.cpu(), scale, atol=0, rtol=0)
    launched = stats().get("agent_launch", 0) - native
    if launched < 2:
        raise AssertionError("no Agent launch")
    return dict(launches=launched, first=times[0], warm=times[1], checked=2 * k * rows)


def run(root, subset):
    if (
        torch.npu.device_count() != 1
        or flag_gems.vendor_name != "ascend"
        or mode() != "agent"
    ):
        raise RuntimeError("requires FLAGGEMS_TLE_ROUTE=agent and one isolated NPU")
    cases = [
        (37, 5, 7, True, "e4m3fn", "float16", 2, True),
        (65, 12, 16, False, "e5m2", "bfloat16", 1, False),
        (291, 11, 35, True, "e4m3fn", "bfloat16", 1, False),
        (32, 8, 32, True, "e4m3fn", "float16", 2, False),
        (128, 8, 128, True, "e4m3fn", "float16", 1, False),
        (4096, 8, 4096, True, "e4m3fn", "float16", 1, False),
        (96, 8, 96, False, "e5m2", "bfloat16", 1, True),
        (64, 16, 128, True, "e5m2", "float16", 1, False),
    ]
    report = []
    root.mkdir(parents=True, exist_ok=False)
    for i in subset or range(len(cases)):
        entry = dict(i=i, case=cases[i], seed=801 + i)
        try:
            entry.update(phase="passed", **trial(cases[i], entry["seed"]))
        except Exception as exc:
            entry.update(phase="failed", error=str(exc)[-700:])
            traceback.print_exc()
        print(entry, flush=True)
        report.append(entry)
        (root / "results.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    if not all(row["phase"] == "passed" for row in report):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--select", type=int, nargs="+")
    options = parser.parse_args()
    run(options.output, options.select)
