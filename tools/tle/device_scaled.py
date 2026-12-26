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

"""Check FP8 encodings, the original FP8 dot, and scaled grouped dispatch."""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from device_public import _to_npu

import flag_gems as fg
from flag_gems.ops.bmm_w8a8_fp8 import bmm_w8a8_fp8_kernel
from flag_gems.runtime.backend._ascend.tle import stats, use
from flag_gems.runtime.backend._ascend.tle.scaled import _widen


def dot(dtype, m, n, k):
    a, b = (torch.randn(*s).to(dtype) for s in ((m, k), (k, n)))
    z = torch.full((m, n), -75.0, dtype=torch.float16)
    scales = [torch.tensor([v], dtype=torch.float32) for v in (0.25, -2.5)]
    expected = ((a.float() @ b.float()) * scales[0] * scales[1]).half()
    inputs = [a, b, *scales]
    dev = [_to_npu(t) for t in inputs]
    out = z.npu()
    bmm_w8a8_fp8_kernel[(1, 1, 1)](
        *dev,
        out,
        M=m,
        N=n,
        K=k,
        NUM_K_TILES=1,
        BLOCK_M=4,
        BLOCK_K=4,
        BLOCK_N=4,
        stride_ab=m * k,
        stride_am=k,
        stride_ak=1,
        stride_bb=k * n,
        stride_bk=n,
        stride_bn=1,
        stride_asb=1,
        stride_asm=1,
        stride_ask=1,
        stride_bsb=1,
        stride_bsk=1,
        stride_bsn=1,
        stride_ob=m * n,
        stride_om=n,
        stride_on=1,
        TILE_M=4,
        TILE_N=4,
        TILE_K=4,
        GROUP_M=1,
    )
    actual = out.cpu()
    for d, h in zip(dev, inputs, strict=True):
        torch.testing.assert_close(
            d.view(torch.uint8).cpu(), h.view(torch.uint8), rtol=0, atol=0
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return actual.numel()


def codes(dtype):
    raw = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    reference = raw.view(dtype).float()
    value = _widen(raw.npu().view(dtype)).cpu().float()
    torch.testing.assert_close(value, reference, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(
        value.signbit()[reference == 0], reference.signbit()[reference == 0]
    )
    return value.numel()


def case(tag, dtype, out_type):
    def matrix(*s):
        return torch.randn(*s).to(dtype)

    m, n, k, g = 5, 4, 6, 3
    a = matrix(m, k) if tag in ("rows", "contract") else matrix(g, m, k)
    b = (
        matrix(n, k).T
        if tag in ("columns", "contract")
        else matrix(g, n, k).transpose(-2, -1)
    )
    sizes = [1, 0, {"rows": m, "columns": n, "contract": k}.get(tag, k) - 1]
    ends = None if tag == "batch" else torch.tensor(sizes).cumsum(0, dtype=torch.int32)
    sa = torch.randn(m) if tag == "rows" else torch.randn(g, m)
    sb = torch.randn(n) if tag == "columns" else torch.randn(g, n)
    bias = torch.randn(n) if tag in ("columns", "batch") else torch.randn(g, n)
    aa, bb = a.float(), b.float()
    if tag == "batch":
        ref = torch.bmm(aa, bb) * sa[:, :, None] * sb[:, None, :] + bias
    elif tag == "rows":
        parts = zip(aa.split(sizes, 0), bb, sa.split(sizes), sb, bias, strict=True)
        ref = torch.cat(
            [(x @ y) * l[:, None] * r + z for x, y, l, r, z in parts], dim=0
        )
    elif tag == "columns":
        parts = zip(
            aa, bb.split(sizes, 1), sa, sb.split(sizes), bias.split(sizes), strict=True
        )
        ref = torch.cat(
            [(x @ y) * l[:, None] * r + z for x, y, l, r, z in parts], dim=1
        )
    else:
        parts = zip(aa.split(sizes, 1), bb.split(sizes, 0), sa, sb, bias, strict=True)
        ref = torch.stack([(x @ y) * l[:, None] * r + z for x, y, l, r, z in parts])
        sa, sb = sa.flatten(), sb.flatten()
    dev = [None if t is None else _to_npu(t) for t in (a, b, sa, sb, ends, bias)]
    with fg.use_gems(include=["scaled_grouped_mm"]):
        if "_scaled_grouped_mm" not in fg.all_registered_keys():
            raise AssertionError("expected scaled grouped dispatch")
        got = torch.ops.aten._scaled_grouped_mm.default(*dev, out_dtype=out_type)
    expected = ref.to(out_type)
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-5, atol=3e-6)
    return expected.numel()


def check(folder):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate one Ascend device")
    folder.mkdir(exist_ok=True, parents=True)
    rows = []

    def record(tag, dtype, test):
        before = stats().get("agent_launch", 0)
        elements = test()
        calls = stats().get("agent_launch", 0) - before
        if calls <= 0:
            raise AssertionError("missing Agent execution")
        rows.append(dict(case=tag, dtype=str(dtype), elements=elements, launches=calls))
        print(rows[-1], flush=True)
        (folder / "results.json").write_text(json.dumps(rows, indent=2))

    torch.manual_seed(203)
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        for shape in ((4, 4, 4), (3, 2, 4)):
            record("dot", dtype, lambda: dot(dtype, *shape))
    for dtype in (
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ):
        record("codes", dtype, lambda: codes(dtype))
        for tag in ("batch", "rows", "columns", "contract"):
            record(tag, dtype, lambda: case(tag, dtype, torch.float32))
    for dtype in (torch.float16, torch.float32, torch.bfloat16):
        for tag in ("batch", "rows", "columns", "contract"):
            record(tag, dtype, lambda: case(tag, dtype, dtype))


if __name__ == "__main__":
    with use("agent"):
        check(Path(sys.argv[1]))
