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

"""Exercise the exact StridedBuffer-to-Agent ABI on a single Ascend device."""

import argparse
import json
from pathlib import Path

import torch

from flag_gems.runtime.backend._ascend.tle.jit import _arguments
from flag_gems.utils.tensor_wrapper import StridedBuffer


def run(output):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate one Ascend NPU")
    output.mkdir(parents=True, exist_ok=False)
    results = []
    host = torch.arange(64, dtype=torch.int64) * ((1 << 32) + 7)
    data = host.npu()
    for offset, width, stride in [(0, 8, 1), (9, 4, 3), (10, 5, -2), (3, 6, 0)]:
        for dtype, sig in ((torch.int32, "*i32"), (torch.int64, "*i64")):
            base = data[2:50]
            view = StridedBuffer(base, (width,), (stride,), dtype=dtype, offset=offset)
            scalars, (span,), starts = _arguments({"x": sig}, {"x": view}, ())
            (start,) = starts or (0,)
            if (
                scalars
                or span.dtype != dtype
                or span.data_ptr() % 32
                or not span.is_contiguous()
            ):
                raise AssertionError("invalid storage binding")
            if span.data_ptr() + start * dtype.itemsize != view.data_ptr():
                raise AssertionError("changed origin")
            idx = torch.arange(width) * stride
            expected = host[2:].view(dtype)[offset + idx]
            torch.testing.assert_close(
                span.cpu()[start + idx], expected, rtol=0, atol=0
            )
            results.append(
                dict(
                    dtype=sig, offset=offset, width=width, stride=stride, phase="passed"
                )
            )
    for offset, stride in [(2, -2), (127, 1)]:
        view = StridedBuffer(data, (4,), (stride,), dtype=torch.int32, offset=offset)
        try:
            _arguments({"x": "*i32"}, {"x": view}, ())
        except ValueError as error:
            if "outside storage" not in str(error):
                raise
            results.append(
                dict(offset=offset, stride=stride, rejected=True, phase="passed")
            )
        else:
            raise AssertionError("out-of-range view accepted")
    torch.testing.assert_close(data.cpu(), host, rtol=0, atol=0)
    (output / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(len(results), "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
