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

"""Check grouped ATen dispatch and both FlagGems input gradients on one NPU."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle import stats, use


def examples():
    def matrix(*shape):
        return torch.randn(*shape).bfloat16()

    for parts in ([2, 0, 5], [0, 4, 3], [3, 4, 0]):
        ends = torch.tensor(parts).cumsum(0, dtype=torch.int32)
        a, b = matrix(7, 5), matrix(3, 4, 5).transpose(-1, -2)
        yield "rows", a, b, ends, parts
        yield "columns", b.transpose(-1, -2), a.T, ends, parts
        yield "contract", a.T, matrix(7, 4), ends, parts
    yield "batch", matrix(3, 4, 5), matrix(3, 5, 4), None, None


def reference(tag, a, b, parts):
    if tag == "batch":
        return torch.bmm(a, b)
    if tag == "contract":
        left = a.split(parts, dim=1)
        right = b.split(parts, dim=0)
        return torch.stack([x @ y for x, y in zip(left, right, strict=True)])
    if tag == "columns":
        return torch.cat(
            [x @ y for x, y in zip(a, b.split(parts, dim=1), strict=True)], 1
        )
    return torch.cat([x @ y for x, y in zip(a.split(parts), b, strict=True)], 0)


def trial(tag, left, right, ends, parts):
    a, b = [t.float().requires_grad_() for t in (left, right)]
    result = reference(tag, a, b, parts)
    dev = [left.npu(), right.npu(), None if ends is None else ends.npu()]
    start = stats().get("agent_launch", 0)
    with fg.use_gems(include=["group_mm"]):
        if "_grouped_mm" not in fg.all_registered_keys():
            raise RuntimeError("grouped_mm is absent from the dispatch table")
        got = torch.ops.aten._grouped_mm.default(*dev)
    torch.testing.assert_close(got.cpu(), result.bfloat16(), rtol=0, atol=0)
    count = stats().get("agent_launch", 0) - start
    if not count:
        raise AssertionError("no grouped launches")
    grad_count = 0
    if tag in ("rows", "batch"):
        dy = torch.randn(result.shape).bfloat16()
        expected = torch.autograd.grad(result, (a, b), dy.float())
        grads = fg.grouped_mm_backward(dy.npu(), *dev)
        for actual, ref in zip(grads, expected, strict=True):
            torch.testing.assert_close(actual.cpu(), ref.bfloat16(), rtol=0, atol=0)
        grad_count = stats()["agent_launch"] - count - start
        if not grad_count:
            raise AssertionError("no gradient launches")
    for t, other in zip(dev, (left, right, ends), strict=True):
        if t is not None:
            torch.testing.assert_close(t.cpu(), other, rtol=0, atol=0)
    return dict(tag=tag, parts=parts, forward=count, backward=grad_count)


def malformed():
    a = torch.empty(7, 5, dtype=torch.bfloat16, device="npu")
    b = torch.empty(3, 5, 4, dtype=a.dtype, device=a.device)
    invalid = [
        None,
        torch.tensor([1, 4, 7]),
        torch.tensor([4, 3, 7], dtype=torch.int32),
        torch.tensor([2, 6], dtype=torch.int32),
        torch.tensor([1, 6, 8], dtype=torch.int32),
        torch.tensor([-1, 3, 7], dtype=torch.int32),
        torch.tensor([[0, 4, 7]], dtype=torch.int32),
    ]
    for v in invalid:
        candidate = None if v is None else v.npu()
        before = stats().get("agent_launch", 0)
        try:
            fg.group_mm(a, b, candidate)
        except (ValueError, TypeError):
            if stats().get("agent_launch", 0) != before:
                raise AssertionError("invalid offsets reached launch")
        else:
            raise AssertionError("malformed offsets accepted")
    return len(invalid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if fg.vendor_name != "ascend" or torch.npu.device_count() != 1:
        raise RuntimeError("isolate one Ascend device")
    args.output.mkdir(exist_ok=False, parents=True)
    rows = []
    with use("agent"):
        for seed in (23, 819):
            torch.manual_seed(seed)
            for sample in examples():
                row = dict(seed=seed, **trial(*sample))
                rows.append(row)
                print(row, flush=True)
                (args.output / "results.json").write_text(json.dumps(rows, indent=2))
        rejected = malformed()
        (args.output / "invalid.json").write_text(json.dumps(dict(rejected=rejected)))
        print("rejected", rejected, flush=True)
