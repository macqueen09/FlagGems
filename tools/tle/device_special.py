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

"""ATen differential checks for the incomplete gamma tails on one isolated NPU."""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle import stats, use


def examples():
    values = torch.tensor([-1.0, 0.0, 0.125, 1.0, float("inf"), float("nan")])
    yield "endpoints", values[:, None], values
    yield "tails", torch.tensor(
        [0.125, 1.0, 4.5, 8.0, 16.0, 28.0, 35.0, 0.9]
    ), torch.tensor([8.0, 40.0, 12.0, 16.0, 22.0, 40.0, 55.0, 68.0])
    for dtype in (torch.float16, torch.float32, torch.bfloat16):
        a = torch.linspace(0.125, 12.0, 35, dtype=dtype).view(5, 7).T
        yield "boundary", a, torch.tensor([0.0, 1.0, 1.5, 7.0, 12.0], dtype=dtype)


def check(folder):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate exactly one NPU")
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, a, x in examples():
        expected = torch.special.gammaincc(a.float(), x.float()).to(a.dtype)
        aa, xx = a.npu(), x.npu()
        before = stats().get("agent_launch", 0)
        with use("agent"), fg.use_gems(include=["special_gammaincc"]):
            if "special_gammaincc" not in fg.all_registered_keys():
                raise AssertionError("missing public ATen registration")
            actual = torch.ops.aten.special_gammaincc.default(aa, xx)
        actual = actual.cpu()
        count = stats().get("agent_launch", 0) - before
        if count < 1:
            raise AssertionError("no Agent kernel was launched")
        atol = 0.0 if label == "tails" else 3e-6
        rtol = 6e-5 if a.dtype == torch.float32 else 0.008
        torch.testing.assert_close(
            actual, expected, equal_nan=True, rtol=rtol, atol=atol
        )
        torch.testing.assert_close(aa.cpu(), a, equal_nan=True, rtol=0, atol=0)
        torch.testing.assert_close(xx.cpu(), x, equal_nan=True, rtol=0, atol=0)
        diff = (expected.float() - actual.float()).abs().nan_to_num()
        error = diff / torch.where(expected == 0, 1, expected.float().abs())
        rows.append(
            dict(
                case=label,
                dtype=str(a.dtype),
                elements=actual.numel(),
                max_abs=float(diff.max()),
                max_rel=float(error.nan_to_num().max()),
                launches=count,
            )
        )
        print(rows[-1], flush=True)
        (folder / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
