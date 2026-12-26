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

"""Check pointer selection on eight-way copies and four-way in-place tan."""

import argparse
import json
import time
from importlib import import_module
from pathlib import Path

import torch

import flag_gems
from flag_gems.runtime.backend._ascend.tle import mode, stats


def check_copy(width, dtype):
    gen = torch.Generator().manual_seed(72)
    src = [torch.randn(width + 128, generator=gen).to(dtype) for _ in range(8)]
    dst = [torch.full_like(replica, -771) for replica in src]
    values = [x.npu() for x in src]
    results = [x.npu() for x in dst]
    times = []
    registered = dict((r[0], r[1]) for r in flag_gems._FULL_CONFIG)
    with flag_gems.use_gems(include=[registered["_foreach_copy_"].__name__]):
        if "_foreach_copy_" not in flag_gems.all_registered_keys():
            raise AssertionError("missing ATen registration")
        for _ in range(3):
            inputs = [x[64:-64] for x in values]
            outputs = [x[64:-64] for x in results]
            before = stats().get("agent_launch", 0)
            torch.npu.synchronize()
            start = time.perf_counter()
            torch.ops.aten._foreach_copy_.default(outputs, inputs)
            torch.npu.synchronize()
            times.append(time.perf_counter() - start)
            if stats().get("agent_launch", 0) - before != 1:
                raise AssertionError("expected a single grouped kernel")
            for x, y, s, d in zip(src, dst, values, results, strict=True):
                y[64:-64].copy_(x[64:-64])
                torch.testing.assert_close(s.cpu(), x, atol=0, rtol=0)
                torch.testing.assert_close(d.cpu(), y, atol=0, rtol=0)
    return dict(
        phase="passed",
        width=width,
        dtype=str(dtype),
        slots=8,
        guard=64,
        op="_foreach_copy_",
        launches=len(times),
        first=times[0],
        warm=times[1:],
    )


def check_tan():
    kernel = import_module(
        "flag_gems.runtime.backend._ascend.ops.foreach_tan_"
    )._tan_fused4
    import triton.language as tl

    gen = torch.Generator().manual_seed(23)
    lengths = (8, 7, 6, 5)
    for _ in range(4):
        src = [torch.rand(136, generator=gen) * 2 - 1 for _ in lengths]
        values = [x.npu() for x in src]
        before = stats().get("agent_launch", 0)
        kernel[(4, 1)](*[x[64:-64] for x in values], *lengths, tl.float32, 8)
        torch.npu.synchronize()
        if stats().get("agent_launch", 0) - before != 1:
            raise AssertionError("expected a single group launch")
        for image, actual, n in zip(src, values, lengths, strict=True):
            x = actual.cpu()
            torch.testing.assert_close(x[:64], image[:64], atol=0, rtol=0)
            torch.testing.assert_close(x[64 + n :], image[64 + n :], atol=0, rtol=0)
            torch.testing.assert_close(
                x[64 : 64 + n], image[64 : 64 + n].tan(), atol=3e-6, rtol=3e-5
            )
    return dict(
        phase="passed", op="tan", slots=4, guard=64, lengths=lengths, launches=4
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if (
        torch.npu.device_count() != 1
        or flag_gems.vendor_name != "ascend"
        or mode() != "agent"
    ):
        raise RuntimeError("requires FLAGGEMS_TLE_ROUTE=agent and one isolated NPU")
    reports = []
    for task in (
        lambda: check_copy(8, torch.float32),
        lambda: check_copy(13, torch.float16),
        lambda: check_copy(31, torch.bfloat16),
        check_tan,
    ):
        reports.append(task())
        print(reports[-1], flush=True)
        args.output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
