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

"""Supplement exact ATen trials with targeted dispatch and generated-kernel cases.

Keys in this report name test scenarios. Use audit_launches.py to attribute
them, independently of the per-registration counts in audit_coverage.py.
"""

import argparse
import json
import os
import traceback
from pathlib import Path

import torch
from device_public import _limit, trial
from device_quantized import trial as quantized_trial
from launch_evidence import receipts

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle import stats
from flag_gems.runtime.backend._ascend.tle.execution import observe_launches


def sample(key, seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    if key == "mm":
        args = [rand(3, 0), rand(0, 7)]
    elif key == "mode":
        # Exercise both the wide candidate tiles and the longer histogram
        # path. Distinct words make the winning index unambiguous.
        n = 513 if seed == 23 else 1025
        row = torch.randperm(n, generator=rng).to(torch.int16) - n // 2
        args = [row.reshape(1, n), -1, seed == 819]
    elif key == "prod":
        args = [1 + rand(259) * 0.005]
    elif key == "mean":
        args = [rand(66, 33)[1:, :].t()]
    elif key == "_softmax":
        args = [rand(1, 259), -1, False]
    elif key == "sum.dim_IntList":
        args = [rand(2, 0), [1], False]
    elif key == "max_pool2d_with_indices":
        args = [rand(1, 1, 10, 10), [7, 7], [2, 2], [0, 0], [1, 1], False]
    elif key == "sort":
        args = [rand(1, 137), -1, seed == 819]
    elif key == "_unsafe_index_put":
        indices = torch.tensor([2, 0, 4])
        if seed == 819:
            indices[1] = 2
        args = [rand(5, 67), [indices], rand(3, 67), seed == 819]
    else:
        raise ValueError(key)
    return args, {}, ()


def check(key, fn, seed):
    if key == "topk_w8a16_fp8":
        # This reference also validates FP8 byte storage and the selected indices.
        with observe_launches() as events:
            values = quantized_trial(
                (37, 5, 7, True, "e4m3fn", "float16", 2, True), seed
            )
        return dict(
            seed=seed,
            receipts=receipts(events, values["launches"]),
            max_abs=[0.0],
            **values,
        )
    outcome = trial(key, fn, seed, "agent", sample)
    if key == "_unsafe_index_put":
        before = stats().get("agent_build", 0)
        replay = trial(key, fn, seed, "agent", sample)
        if stats().get("agent_build", 0) != before:
            raise AssertionError("LibEntry replay compiled a different specialization")
        if outcome["receipts"] != replay["receipts"]:
            raise AssertionError("LibEntry replay used different artifacts")
        for event in outcome["receipts"]:
            event["count"] *= 2
        outcome["launches"] += replay["launches"]
    return outcome


def run(output, selected):
    if (
        torch.npu.device_count() != 1
        or fg.vendor_name != "ascend"
        or os.getenv("FLAGGEMS_TLE_ROUTE") != "agent"
    ):
        raise RuntimeError("requires FLAGGEMS_TLE_ROUTE=agent and one isolated NPU")
    output.mkdir(parents=True, exist_ok=False)
    functions = {row[0]: row[1] for row in fg._FULL_CONFIG}
    results = []
    for key in selected:
        item = dict(key=key + "/boundary", route="agent", trials=[], phase="running")
        results.append(item)
        try:
            for seed in (23, 819):
                with _limit(600):
                    record = check(key, functions.get(key), seed)
                    if not record["launches"]:
                        raise AssertionError("no Agent launch")
                    item["trials"].append(record)
            item["phase"] = "passed"
        except Exception as exc:
            item.update(phase="failed", error=str(exc)[-440:])
            (output / f"{key}.err").write_text(traceback.format_exc(), encoding="utf-8")
            if "5070" in str(exc):
                raise
        (output / "results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        print(key, item["phase"], item.get("error", "")[-120:], flush=True)
    return all(x["phase"] == "passed" for x in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--select",
        nargs="+",
        default=[
            "_unsafe_index_put",
            "mm",
            "prod",
            "_softmax",
            "sum.dim_IntList",
            "max_pool2d_with_indices",
            "sort",
            "topk_w8a16_fp8",
            "mean",
            "mode",
        ],
    )
    args = parser.parse_args()
    raise SystemExit(0 if run(args.output, args.select) else 1)
