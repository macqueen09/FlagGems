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

"""Bind the two upstream FlagGems block-pointer matrix kernels on one AIC."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
from triton.experimental.tle.agent.front import compile_agent

import flag_gems


def _cases():
    root = "flag_gems.runtime.backend._ascend.ops."
    exact = import_module(root + "linalg_multi_dot")._mm_exact_kernel
    padded = import_module(root + "linalg_multi_dot_out")._gemm_kernel
    for k in (16, 32):
        yield (
            exact,
            dict(
                a_ptr="*fp16", b_ptr="*fp16", c_ptr="*fp16", M="i32", N="i32", K="i32"
            ),
            dict(BM=16, BN=16, BK=16),
            {3: 16, 4: 16, 5: k},
        )
        yield (
            padded,
            dict(
                A="*fp16",
                B="*fp16",
                C="*fp16",
                M="i32",
                N="i32",
                K="i32",
                stride_cm="i32",
                stride_cn="i32",
            ),
            dict(BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, PADDED=True),
            {3: 16, 4: 16, 5: k, 6: 16, 7: 1},
        )


def run(path):
    if torch.npu.device_count() != 1 or flag_gems.vendor_name != "ascend":
        raise RuntimeError("requires a single visible Ascend device")
    path.mkdir(exist_ok=False, parents=True)
    results = []
    for i, (fn, sig, meta, scalars) in enumerate(_cases()):
        folder = path / str(i)
        k = scalars[5]
        sizes = (16 * k, k * 16, 16 * 16)
        job = compile_agent(
            fn,
            sig,
            meta,
            shapes=[(n,) for n in sizes],
            blocks=1,
            folder=folder,
            scalars=scalars,
            stage_memory=True,
            checked_indices=True,
        )
        trace = json.loads((folder / "trace.json").read_bytes())
        if (
            not trace[0].get("panel_shapes")
            or sum(row["op"] == "tt.dot" for row in trace) != k // 16
        ):
            raise AssertionError("missing AIC panel proof")
        for seed in (74, 239, 531, 634):
            gen = torch.Generator().manual_seed(seed)
            a = torch.randint(-7, 8, (16, k), generator=gen).float() / 4
            b = torch.randint(-7, 8, (k, 16), generator=gen).float() / 4
            host = [torch.full((n + 128,), 37, dtype=torch.float16) for n in sizes]
            host[0][64:-64].copy_(a.flatten())
            host[1][64:-64].copy_(b.flatten())
            actual = [x.npu() for x in host]
            job.bind([actual[j][64:-64] for j in job.argument_indices])()
            host[2][64:-64].copy_((a @ b).flatten())
            for ref, got in zip(host, actual, strict=True):
                torch.testing.assert_close(got.cpu(), ref, atol=0, rtol=0)
            results.append(
                dict(
                    kernel=fn.__name__,
                    seed=seed,
                    role="AIC",
                    k=k,
                    guard=64,
                    phase="passed",
                )
            )
            (path / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
        print(fn.__name__, k, len(results), "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
