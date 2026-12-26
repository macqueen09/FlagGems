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

"""Check non-contiguous writes, misaligned slices and preserved surrounding bytes."""

import torch

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle import stats, use
from flag_gems.runtime.backend._ascend.tle.rows import output_copy


def run():
    if torch.npu.device_count() != 1 or fg.vendor_name != "ascend":
        raise RuntimeError("requires a single visible Ascend device")
    views = [
        lambda x: x[3:24].view(3, 7),
        lambda x: x[3:45:2].view(3, 7),
        lambda x: x[7:31].view(4, 6).T,
        lambda x: x[16:48].view(4, 8)[:, 2:6],
        lambda x: x[49:50],
    ]
    for index, view in enumerate(views):
        expected = torch.arange(65, dtype=torch.float32)
        raw = expected.npu()
        ref = view(expected)
        target = view(raw)
        src = torch.arange(ref.numel(), dtype=ref.dtype).view_as(ref) - 125
        ref.copy_(src)
        old = stats().get("agent_launch", 0)
        with use("agent"):
            actual = output_copy(src.npu(), target)
        torch.npu.synchronize()
        torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)
        assert stats().get("agent_launch", 0) > old
        assert actual.data_ptr() == target.data_ptr()
        print(
            "preserved",
            index,
            tuple(target.shape),
            target.storage_offset(),
            tuple(target.stride()),
        )
    with use("agent"):
        try:
            output_copy(
                torch.ones(4, device="npu"), torch.empty(1, device="npu").expand(4)
            )
        except ValueError as exc:
            if "non-overlapping" not in str(exc):
                raise
        else:
            raise AssertionError("overlapping output accepted")
    print("layout checks passed", stats())


if __name__ == "__main__":
    run()
