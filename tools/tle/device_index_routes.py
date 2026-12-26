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

"""Compare Ascend stock dispatch, explicit TLE and Agent on the same indices.

Run in separate processes with FLAGGEMS_TLE_ROUTE=off and =agent. Include
index_copy_ to exercise loop-carried updates with the native CANN compiler.
Observe completed calls to the native launcher, including cached JIT calls
that need not increment a compilation request counter.
"""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from device_public import trial
from triton.backends.ascend.driver import NPULauncher

import flag_gems as fg
from flag_gems.runtime.backend._ascend import tensorview
from flag_gems.runtime.backend._ascend.tle import stats

CASES = (
    "index_copy_",
    "index_put",
    "index_put_",
    "index_select",
    "scatter_add",
    "scatter_reduce.two",
    "index_fill.int_Scalar",
)


@contextmanager
def observe_native():
    events = []
    original = NPULauncher.__call__

    def observe(self, *args, **kwargs):
        if self.compile_only:
            raise AssertionError("native execution disabled")
        result = original(self, *args, **kwargs)
        events.append(
            dict(
                symbol=self.metadata.kernel_name,
                staged=getattr(self.metadata, "tle_stage_memory", False),
            )
        )
        return result

    NPULauncher.__call__ = observe
    try:
        yield events
    finally:
        NPULauncher.__call__ = original


def run(out, cases):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate one idle Ascend device")
    mode = os.getenv("FLAGGEMS_TLE_ROUTE", "off")
    if mode not in ("off", "agent"):
        raise ValueError(
            "set FLAGGEMS_TLE_ROUTE to off or agent before importing FlagGems"
        )
    routes = ("off",) if mode == "off" else ("agent", "tle")
    keys = {key: fn for key, fn, *_ in fg._FULL_CONFIG}
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate test")
    out.mkdir(exist_ok=False)
    rows = []
    for name in cases:
        fn = keys[name]
        for route in routes:
            for seed in (23, 819):
                before = stats()
                with observe_native() as native:
                    result = trial(name, fn, seed, route)
                after = stats()
                counts = {
                    k: after.get(k, 0) - before.get(k, 0)
                    for k in ("tle_launch", "agent_launch", "tle_jit_requested")
                }
                if route == "off" and (any(counts.values()) or not native):
                    raise AssertionError(
                        f"unexpected stock execution {counts} {native}"
                    )
                if route == "agent" and not result["launches"]:
                    raise AssertionError("missing Agent launch")
                if route == "tle" and (not native or counts["agent_launch"]):
                    raise AssertionError(
                        "missing native launch or unexpected Agent fallback"
                    )
                if (
                    name == "index_copy_"
                    and route == "tle"
                    and not any(t["symbol"] == "_push" for t in native)
                ):
                    raise AssertionError("missed the indexed TLE update kernel")
                rows.append(
                    dict(
                        phase="passed",
                        key=name,
                        route=route,
                        import_route=mode,
                        tensorview=tensorview.HAS_TENSORVIEW,
                        implementation=fn.__module__ + "." + fn.__name__,
                        counters=counts,
                        native=native,
                        **result,
                    )
                )
                print(name, route, seed, "passed", flush=True)
                (out / "results.json").write_text(
                    json.dumps(rows, indent=2), encoding="utf8"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--select", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    run(args.output, args.select)
