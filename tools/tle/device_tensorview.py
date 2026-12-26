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

"""Exercise the original six Ascend TensorView kernels through the installed JIT hook."""

import argparse
import json
import traceback
from importlib import import_module
from pathlib import Path

import torch

import flag_gems
from flag_gems.runtime.backend._ascend.tensorview import HAS_TENSORVIEW
from flag_gems.runtime.backend._ascend.tle import stats, use


def _examples(seed):
    gen = torch.Generator().manual_seed(seed)

    def data(*shape):
        return torch.randint(-31, 32, shape, generator=gen).float() / 16

    x = data(6, 5)
    idx = torch.tensor([5, 0, 3] if seed % 2 else [2, 1, 4], dtype=torch.int32)
    out = torch.full((3, 5), -9.0)
    tiles = dict(BLOCK_M=4, BLOCK_WIDTH=8, WIDTH=5)
    yield (
        "embedding",
        "embedding_tv_kernel",
        [out, idx, x],
        [3, 6],
        dict(BLOCK_M=4, DIM=5, BLOCK_DIM=8),
        [x[idx]],
    )
    yield "index_select", "index_select_tv_kernel", [out, x, idx], [3, 6], tiles, [
        x[idx]
    ]
    values = data(3, 5)
    cfg = dict(BLOCK_T=4, BLOCK_WIDTH=8, WIDTH=5)
    usual = x.clone()
    usual[idx] = values
    yield "index_copy_", "index_copy_tv_kernel", [x, values, idx], [3, 6], cfg, [usual]
    idx = idx.clone()
    idx[0] -= 6
    yield "index_put", "index_put_tv_kernel", [x, values, idx], [3, 6], cfg, [usual]
    accumulated = x.clone()
    accumulated[idx] += values
    yield "index_put", "index_put_accumulate_tv_kernel", [x, values, idx], [
        3,
        6,
    ], cfg, [accumulated]
    scale = data(5)
    inv = torch.rsqrt(x.square().mean(dim=1) + 1e-5)
    yield (
        "rms_norm",
        "rms_norm_tv_kernel",
        [torch.zeros_like(x), torch.zeros_like(inv), x, scale],
        [6, 1e-5],
        tiles,
        [x * inv[:, None] * scale, inv],
    )


def run(path):
    if (
        torch.npu.device_count() != 1
        or flag_gems.vendor_name != "ascend"
        or not HAS_TENSORVIEW
    ):
        raise RuntimeError(
            "isolate a single Ascend NPU and enable the portable TensorView API"
        )
    path.mkdir(exist_ok=False, parents=True)
    results = []
    failed = set()
    for seed in (217, 482, 176, 93):
        for mod, name, operands, scalars, cfg, expected in _examples(seed):
            if name in failed:
                continue
            try:
                module = import_module("flag_gems.runtime.backend._ascend.ops." + mod)
                kernel = getattr(module, name)
                padded, inputs = [], []
                for t in operands:
                    host = torch.full((t.numel() + 128,), 42, dtype=t.dtype)
                    host[64:-64].copy_(t.flatten())
                    padded.append(host)
                    inputs.append(host.npu())
                before = stats().get("agent_launch", 0)
                with use("agent"):
                    kernel[(1,)](*[x[64:-64] for x in inputs], *scalars, **cfg)
                torch.npu.synchronize()
                if stats().get("agent_launch", 0) != before + 1:
                    raise RuntimeError("expected exactly one Agent launch")
                for i, (ref, dev) in enumerate(zip(padded, inputs, strict=True)):
                    got = dev.cpu()
                    torch.testing.assert_close(got[:64], ref[:64], atol=0, rtol=0)
                    torch.testing.assert_close(got[-64:], ref[-64:], atol=0, rtol=0)
                    if i >= len(expected):
                        torch.testing.assert_close(
                            got[64:-64], ref[64:-64], atol=0, rtol=0
                        )
                    else:
                        tol = (3e-5, 3e-6) if mod == "rms_norm" else (0, 0)
                        torch.testing.assert_close(
                            got[64:-64], expected[i].flatten(), rtol=tol[0], atol=tol[1]
                        )
                results.append(dict(kernel=name, seed=seed, phase="passed", guard=64))
            except Exception as error:
                failed.add(name)
                (path / (name + ".err")).write_text(
                    traceback.format_exc(), encoding="utf-8"
                )
                results.append(
                    dict(
                        kernel=name, seed=seed, phase="failed", error=str(error)[-350:]
                    )
                )
                if "5070" in str(error):
                    raise
            print(results[-1], flush=True)
            (path / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
    return not failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    if not run(parser.parse_args().output):
        raise SystemExit(1)
