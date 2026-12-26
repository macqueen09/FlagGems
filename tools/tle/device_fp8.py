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

"""Public fused FP8 paths with exact byte, scale and top-k checks."""

import argparse
import json
from pathlib import Path

import torch

import flag_gems
from flag_gems.fused.act_quant import act_quant_triton
from flag_gems.fused.stage_deepseek_v4_mega_moe_inputs import (
    stage_deepseek_v4_mega_moe_inputs,
)
from flag_gems.runtime.backend._ascend.tle import mode, stats


def reference(x, group, rounded):
    view = x.float().reshape(x.size(0), -1, group)
    scale = view.abs().amax(-1).clamp_min(1.0e-4) / 448.0
    if rounded:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    data = (view / scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return data.view(torch.int8).reshape(x.shape), scale


def guarded(shape, dtype):
    buf = torch.full((shape[0] * shape[1] + 128,), 51, dtype=dtype).npu()
    return buf, buf[64:-64].view(shape)


def one(seed, op):
    rng = torch.Generator().manual_seed(seed)
    rows = 3
    width = 128 if op == "moe" else 32
    x = torch.randn(rows, width, generator=rng)
    x[1] = 0.0
    x[2] *= 128.0
    if op == "moe":
        x = x.bfloat16()
    src = x.npu()
    before = stats().get("agent_launch", 0)
    if op == "moe":
        ids = torch.randint(0, 151, (rows, 5), generator=rng, dtype=torch.int32)
        weights = torch.rand(rows, 5, generator=rng)
        outputs = [
            guarded(x.shape, torch.int8),
            guarded((rows, 1), torch.int32),
            guarded(ids.shape, torch.int64),
            guarded(weights.shape, torch.float32),
        ]
        packed, scales, indices, w = [v for _, v in outputs]
        stage_deepseek_v4_mega_moe_inputs(
            src,
            weights.npu(),
            ids.npu(),
            packed.view(torch.float8_e4m3fn),
            scales,
            indices,
            w,
        )
        ref, scale = reference(x, 32, True)
        exponent = (scale.view(torch.int32) >> 23).to(torch.uint8)
        expected = (ref, exponent.contiguous().view(torch.int32), ids.long(), weights)
        for (storage, _), want in zip(outputs, expected, strict=True):
            cpu = torch.nn.functional.pad(want.flatten(), (64, 64), value=51)
            torch.testing.assert_close(storage.cpu(), cpu, rtol=0, atol=0)
    else:
        rounded = op == "pow2"
        data, scale = act_quant_triton(src, 16, "ue8m0" if rounded else None)
        ref, expected = reference(x, 16, rounded)
        torch.testing.assert_close(data.view(torch.int8).cpu(), ref, rtol=0, atol=0)
        torch.testing.assert_close(
            scale.cpu(), expected, rtol=0 if rounded else 2.0e-7, atol=0
        )
    torch.npu.synchronize()
    torch.testing.assert_close(src.cpu(), x, rtol=0, atol=0)
    calls = stats().get("agent_launch", 0) - before
    if calls != 1:
        raise AssertionError(f"expected a single Agent IR launch, observed {calls}")
    return dict(op=op, seed=seed, launches=calls, elements=x.numel(), phase="passed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--select", nargs="+", default=["moe", "pow2", "linear"])
    args = cli.parse_args()
    if (
        flag_gems.vendor_name != "ascend"
        or mode() != "agent"
        or torch.npu.device_count() != 1
    ):
        raise ValueError("select the Agent IR route with one Ascend device")
    args.output.mkdir(exist_ok=False, parents=True)
    results = []
    for key in args.select:
        for seed in (347, 912, 1821):
            results.append(one(seed, key))
            print(results[-1], flush=True)
            (args.output / "results.json").write_text(json.dumps(results, indent=2))
