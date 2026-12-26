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

"""Run original Ascend sort, proposal merge and unpack JITs as one chain."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
from triton.experimental.tle.agent.front import compile_agent

import flag_gems


def compile_cases(folder, captures):
    cases = json.loads((captures / "data.json").read_bytes())
    modules = {
        "sort_kernel": (32, 64),
        "generic_merge_unpack_kernel": (128, 8, 8),
        "core_local_nocopy_merge_kernel": (64, 128, 16),
        "final_merge_unpack_kernel": (128, 8, 8),
        "_up_ne3d_bwd_kernel": (64, 8),
    }
    for name, sizes in modules.items():
        (sample,) = [r for r in cases if r["fn"] == name and r["phase"] == "captured"]
        profile = sample["profile"]
        op = sample["module"].removesuffix(".py").replace("/", ".")
        kernel = getattr(import_module("flag_gems." + op), name)
        constants = dict(profile["constants"])
        blocks = 1
        if name == "sort_kernel":
            # Produce all four consecutive input runs in one launch.
            blocks = 4
            constants.update(
                N_COLS=32, NUM_SEG=4, NUM_SEG_PER_ROW=4, ROW_WORDS=64, NUM_CORES_C=4
            )
        elif "merge" in name:
            assert constants["MAX_STREAM_ITERS"] == 12
        program = compile_agent(
            kernel,
            profile["signature"],
            constants,
            shapes=[(s,) for s in sizes],
            blocks=blocks,
            folder=folder / name,
            stage_memory=True,
            checked_indices=True,
            scalars={int(k): v for k, v in profile["scalars"].items()},
        )
        yield name, program


def packed(values, indices):
    return torch.stack([values, indices.int().view(torch.float32)], dim=-1).reshape(-1)


def guarded(n, dtype=torch.float32):
    return torch.full((n + 128,), -777, dtype=dtype)


def check_result(device, host):
    for result, expected in zip(device, host, strict=True):
        actual = result.cpu()
        if expected.dtype == torch.float32:
            actual, expected = actual.view(torch.int32), expected.view(torch.int32)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def launch(program, inputs):
    program.bind([inputs[i][64:-64] for i in program.argument_indices])()


def run(root, captures):
    if torch.npu.device_count() != 1 or flag_gems.vendor_name != "ascend":
        raise RuntimeError("requires one isolated Ascend NPU")
    root.mkdir(parents=True, exist_ok=False)
    checks = []
    samples = {}
    for seed in (11, 77, 149, 501, 912):
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(32, generator=gen)
        if seed == 149:
            x = torch.ones_like(x)
        elif seed == 501:
            x = torch.arange(32).float()
        elif seed == 912:
            x = 1 + torch.randint(6, (32,), generator=gen).float()
        samples[seed] = x, gen
    starts = {}
    for name, program in compile_cases(root, captures):
        for seed, (x, gen) in samples.items():
            if name == "sort_kernel":
                host = [guarded(32), guarded(64)]
                host[0][64:-64].copy_(x)
                device = [v.npu() for v in host]
                launch(program, device)
                scores, indices = torch.sort(x.view(4, 8), descending=True, stable=True)
                runs = packed(scores, indices + torch.arange(4)[:, None] * 8)
                host[1][64:-64].copy_(runs)
                starts[seed] = device[1]
            elif name == "_up_ne3d_bwd_kernel":
                host = [guarded(64), guarded(8)]
                grad = torch.randint(-128, 128, (64,), generator=gen).float()
                host[0][64:-64].copy_(grad)
                device = [v.npu() for v in host]
                launch(program, device)
                ref = torch.ops.aten._upsample_nearest_exact3d_backward.default(
                    grad.view(1, 1, 2, 4, 8), [2, 4, 8], [1, 1, 1, 2, 4]
                )
                host[1][64:-64].copy_(ref.flatten())
            else:
                core = name == "core_local_nocopy_merge_kernel"
                host = (
                    [guarded(64), guarded(128), guarded(16)]
                    if core
                    else [guarded(128), guarded(8), guarded(8, torch.int64)]
                )
                device = [v.npu() for v in host]
                # Reuse the actual packed run output. Check scratch space too.
                device[0][64:128].copy_(starts[seed][64:-64])
                host[0][64:128].copy_(starts[seed][64:-64].cpu())
                launch(program, device)
                scores, indices = torch.sort(x, descending=True, stable=True)
                top = packed(scores[:8], indices[:8])
                host[int(core)][128:144].copy_(top)
                if core:
                    host[2][64:-64].copy_(top)
                else:
                    host[1][64:-64].copy_(scores[:8])
                    host[2][64:-64].copy_(indices[:8])
            check_result(device, host)
            checks.append(dict(kernel=name, seed=seed, phase="passed", guard=64))
            (root / "results.json").write_text(
                json.dumps(checks, indent=2), encoding="utf-8"
            )
            print(name, seed, "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("captures", type=Path)
    args = parser.parse_args()
    run(args.output, args.captures)
