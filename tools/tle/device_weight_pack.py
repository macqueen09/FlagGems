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

"""Check an original 5x5 filter pack with a 200 KiB aggregate GM footprint."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
from triton.experimental.tle.agent.front import compile_agent

import flag_gems


def reference(w):
    # Each eight-output group contributes a fifth column. The other
    # columns are pairs, arranged in groups of four output channels.
    first = w[:, :, :, :4].reshape(16, 4, 32, 5, 2, 2).permute(3, 4, 0, 1, 5, 2)
    last = w[:, :, :, 4].reshape(8, 8, 32, 5).permute(3, 0, 1, 2)
    return first.reshape(-1), last.reshape(-1)


def run(root):
    if torch.npu.device_count() != 1 or flag_gems.vendor_name != "ascend":
        raise RuntimeError("requires one isolated Ascend NPU")
    kernel = import_module(
        "flag_gems.runtime.backend._ascend.ops.conv2d"
    ).raw_pack_weights_k64_64_32
    shapes = [(51200,), (40960,), (10240,)]
    spec = dict(W="*fp16", WP64="*fp16", WP32="*fp16")
    root.mkdir(exist_ok=False, parents=True)
    compiled = compile_agent(
        kernel,
        spec,
        dict(CG=32, CO=64),
        shapes=shapes,
        blocks=20,
        folder=root / "pack",
        stage_memory=True,
        checked_indices=True,
        scalars={},
    )
    trace = json.loads((root / "pack" / "trace.json").read_bytes())
    if not any(row.get("streamed_outputs") == [1, 2] for row in trace):
        raise AssertionError("expected two streamed outputs")
    checks = []
    for seed in (23, 819, 41, 93):
        rng = torch.Generator().manual_seed(seed)
        host = [torch.randn(128 + n, generator=rng).half() for n, in shapes]
        device = [v.npu() for v in host]
        compiled.bind([device[i][64:-64] for i in compiled.argument_indices])()
        for target, ref in zip(
            host[1:], reference(host[0][64:-64].view(64, 32, 5, 5)), strict=True
        ):
            target[64:-64].copy_(ref)
        for actual, expected in zip(device, host, strict=True):
            torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        checks.append(
            dict(
                seed=seed,
                kernel=kernel.__name__,
                phase="passed",
                output_elements=51200,
                guard=64,
            )
        )
        (root / "results.json").write_text(
            json.dumps(checks, indent=2), encoding="utf-8"
        )
        print("5x5 weight pack", seed, "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
