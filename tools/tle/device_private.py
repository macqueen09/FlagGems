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

"""Run the original CTA-local triangular solve on a single Ascend device."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
from triton.experimental.tle.agent.front import compile_agent

import flag_gems


def run(root):
    if torch.npu.device_count() != 1 or flag_gems.vendor_name != "ascend":
        raise RuntimeError("requires one isolated Ascend NPU")
    solve = import_module(
        "flag_gems.ops.linalg_solve_triangular"
    )._kslice_trsm_kernel.fn
    root.mkdir(parents=True, exist_ok=False)
    results = []
    for index, (n, k, upper, unit) in enumerate(
        (
            (4, 4, True, True),
            (4, 4, False, False),
            (3, 2, True, False),
            (3, 3, False, True),
        )
    ):
        case = root / str(index)
        args = dict(
            A_ptr="*fp16",
            B_ptr="*fp16",
            N="i32",
            K="i32",
            stride_a_n="i32",
            stride_b_k="i32",
        )
        cfg = dict(BLOCK_SIZE=4, K_SLICE=4, BM=4, IS_FP64=False, UPPER=upper, UNIT=unit)
        program = compile_agent(
            solve,
            args,
            cfg,
            shapes=[(n * n,), (n * k,)],
            blocks=1,
            folder=case,
            stage_memory=True,
            scalars={2: n, 3: k, 4: n, 5: k},
            checked_indices=True,
        )
        trace = json.loads((case / "trace.json").read_bytes())
        ops = {x["op"] for x in trace}
        if (
            not {
                "ttg.local_alloc",
                "tle.local_pointers",
                "agent.local_load",
                "agent.local_store",
            }
            <= ops
        ):
            raise AssertionError("missing local memory operations")
        for seed in (41, 51, 62, 911):
            rng = torch.Generator().manual_seed(seed)
            a = torch.randint(-3, 4, (n, n), generator=rng).float() / 4
            a.diagonal().fill_(2.0)
            b = torch.randint(-8, 9, (n, k), generator=rng).float() / 4
            expected = torch.linalg.solve_triangular(
                a, b, upper=upper, unitriangular=unit
            ).half()
            host = [
                torch.full((128 + t.numel(),), -7.0, dtype=torch.float16)
                for t in (a, b)
            ]
            for dest, src in zip(host, (a, b), strict=True):
                dest[64:-64].copy_(src.flatten())
            device = [x.npu() for x in host]
            program.bind([device[i][64:-64] for i in program.argument_indices])()
            host[1][64:-64].copy_(expected.flatten())
            for got, want in zip(device, host, strict=True):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            results.append(
                dict(
                    kernel=solve.__name__,
                    phase="passed",
                    n=n,
                    k=k,
                    seed=seed,
                    upper=upper,
                    unit=unit,
                    guard=64,
                    role="AIV",
                )
            )
            (root / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
        print(index, n, k, upper, unit, len(results), "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
