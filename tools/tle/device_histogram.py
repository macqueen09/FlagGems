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

"""Exercise the entire 16-bit key space and original first-occurrence contract."""

import argparse
import json
from itertools import chain
from pathlib import Path
from time import perf_counter

import torch
import torch_npu  # noqa: F401

import flag_gems
from flag_gems.runtime.backend._ascend.tle import stats, use
from flag_gems.runtime.backend._ascend.tle.histogram import mode_row


def inputs(dtype):
    if dtype == torch.int16:
        for n in (32, 256, 257, 273, 512):
            row = torch.arange(n, dtype=dtype)
            row[1:5] = 32767
            row[n - 7 : n - 3] = -32768
            yield "tied_extrema", row, -32768, n - 7
        row = torch.arange(256, dtype=dtype)
        row[141:147] = 32767
        yield "last_bin", row, 32767, 141
        row = torch.arange(273, dtype=dtype)
        row[7:10] = -1
        row[267:272] = 0
        yield "padding_zero", row, 0, 0
    else:
        row = torch.arange(256, dtype=dtype)
        row[0] = -8.0
        row[7:11] = float("inf")
        row[131:137] = float("-inf")
        yield "infinities", row.clone(), float("-inf"), 131
        row[131:137] = float("nan")
        yield "nan_singles", row.clone(), float("inf"), 7
        row[48:51] = -0.0
        row[181:184] = 0.0
        yield "signed_zero", row.clone(), 0.0, 48
        for n in (32, 257):
            yield "all_nan", torch.full((n,), float("nan"), dtype=dtype), float(
                "nan"
            ), 0
        row = torch.full((512,), -2.0, dtype=dtype)
        row[1::2] = 0.0
        yield "tied_partition", row, -2.0, 0
        raw = torch.arange(1, 258, dtype=torch.int16)
        raw[127:131] = 1
        yield "subnormal", raw.view(dtype), raw[:1].view(dtype).item(), 0
        yield "smallest_tied", torch.tensor(
            [1.0, -2.0, 1.0, -2.0, 5.0], dtype=dtype
        ), -2.0, 1


def wide_inputs(dtype):
    if dtype == torch.int16:
        for n in (513, 1024, 1025):
            row = torch.arange(n, dtype=dtype)
            row[3:7] = 32767
            row[n - 8 : n - 4] = -32768
            yield "wide_tied_extrema", row, -32768, n - 8
    else:
        for n in (883 if dtype == torch.bfloat16 else 1023, 1024):
            # Two halves contain both signs of zero. Check the reported
            # first index as well as the canonical sign of the result.
            row = torch.ones(n, dtype=dtype)
            row[7:513] = -0.0
            row[513:660] = 0.0
            row[665:723] = float("nan")
            yield "signed_zero", row, 0.0, 7
            row = torch.full((n,), float("nan"), dtype=dtype)
            yield "all_nan", row, float("nan"), 0


def exercise(dtype, partitioned=False, wide_only=False):
    cases = wide_inputs(dtype)
    if not wide_only:
        cases = chain(inputs(dtype), cases)
    for tag, row, val, index in cases:
        raw = row.npu()
        before = stats()
        torch.npu.synchronize()
        start = perf_counter()
        public = len(row) >= 256 and not partitioned
        if public:
            with flag_gems.use_gems(include=["mode"]):
                if "mode" not in flag_gems.all_registered_keys():
                    raise RuntimeError("mode not registered")
                result, location = torch.ops.aten.mode.default(raw, -1, False)
        else:
            result, location = mode_row(raw)
        torch.npu.synchronize()
        elapsed = perf_counter() - start
        launched = stats()["agent_launch"] - before.get("agent_launch", 0)
        expected = ((len(row) + 31) // 32 + 1) * 512
        if public and len(row) <= 1024:
            width = 1 << (len(row) - 1).bit_length()
            budget = 32 if width > 512 else width // 64
            if not budget <= launched <= budget + 6:
                raise AssertionError(f"short row used {launched} launches")
        elif launched < expected:
            raise AssertionError(f"incomplete partition sweep {launched}/{expected}")
        torch.testing.assert_close(raw.cpu(), row, equal_nan=True, rtol=0, atol=0)
        torch.testing.assert_close(
            result.cpu().view(()),
            torch.tensor(val, dtype=dtype),
            equal_nan=True,
            rtol=0,
            atol=0,
        )
        if location.item() != index or location.dtype != torch.int64:
            raise AssertionError(f"first index was {location.item()}, expected {index}")
        if tag == "signed_zero" and result.cpu().signbit().item():
            raise AssertionError("expected canonical positive zero")
        yield dict(
            test=tag,
            dtype=str(dtype),
            size=len(row),
            seconds=elapsed,
            first=index,
            value=str(val),
            public=public,
            keys=65536,
            launches=launched,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--types", nargs="+", default=["int16", "float16", "bfloat16"])
    parser.add_argument(
        "--partitioned",
        action="store_true",
        help="always run the reference histogram path",
    )
    parser.add_argument("--wide-only", action="store_true")
    args = parser.parse_args()
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate a single device")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with use("agent"):
        for name in args.types:
            try:
                for record in exercise(
                    getattr(torch, name), args.partitioned, args.wide_only
                ):
                    rows.append(dict(phase="passed", **record))
                    print(record, flush=True)
                    (args.output / "results.json").write_text(
                        json.dumps(rows, indent=2)
                    )
            except (
                RuntimeError,
                ValueError,
                AssertionError,
                TypeError,
                IndexError,
            ) as exc:
                rows.append(dict(phase="failed", error=str(exc)[:1024], dtype=name))
                print(name, repr(exc)[:500], flush=True)
                (args.output / "results.json").write_text(json.dumps(rows, indent=2))
    raise SystemExit(int(any(x["phase"] != "passed" for x in rows)))
