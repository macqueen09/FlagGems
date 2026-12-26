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

"""Test real Ascend FlagGems kernels using bounded copies and UB subviews."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent

import flag_gems
from flag_gems.runtime.backend._ascend.ops._avg_pool3d_backward_fast import (
    _store_stride_two_row,
)


@triton.jit
def _stitch(even, odd, output):
    index = tl.arange(0, 16)
    u = tl.reshape(tl.load(even + index), (4, 4))
    v = tl.reshape(tl.load(odd + index), (4, 4))
    c = tl.arange(0, 4)
    live = tl.full((8, 4), True, tl.int1)
    _store_stride_two_row(output, c, 0, 0, u, v, live, 4, 1, 1, 8, 4, True, 4, 4)


def _launch(program, host):
    device = [x.npu() for x in host]
    program.bind([device[i][64:-64] for i in program.argument_indices])()
    return device


def _random(n, rng):
    return torch.randint(1, 8, (128 + n,), generator=rng).float()


def run(root):
    if torch.npu.device_count() != 1 or flag_gems.vendor_name != "ascend":
        raise RuntimeError("requires one isolated Ascend NPU")
    root.mkdir(exist_ok=False, parents=True)
    results = []
    seeds = (101, 231, 2351, 1183)
    op = import_module("flag_gems.runtime.backend._ascend.ops.addcdiv_")._addcdiv_kernel
    spec = dict(
        inp_ptr="*fp32",
        out_ptr="*fp32",
        t1_ptr="*fp32",
        t2_ptr="*fp32",
        n_elements="i32",
        alpha="fp32",
    )
    for n in (13, 16, 29):
        program = compile_agent(
            op,
            spec,
            dict(BLOCK=16),
            shapes=[(n,)] * 4,
            blocks=1,
            folder=root / f"addcdiv-{n}",
            stage_memory=True,
            checked_indices=True,
            aliases=(0, 0, 2, 3),
            scalars={4: n, 5: 0.5},
        )
        if sorted(program.argument_indices) != [0, 2, 3]:
            raise AssertionError("expected an exact input/output alias")
        for seed in seeds:
            rng = torch.Generator().manual_seed(seed)
            a, b, c = (_random(n, rng) for _ in range(3))
            if seed in (231, 1183):
                # Distinguish an inactive padded lane from a genuine zero
                # denominator. Active values must be +Inf, -Inf and NaN.
                b[64:67] = torch.tensor([1.0, 1.0, 0.0])
                c[64:67] = torch.tensor([0.0, -0.0, 0.0])
            host = [a, a, b, c]
            device = _launch(program, host)
            a[64:-64].addcdiv_(b[64:-64], c[64:-64], value=0.5)
            for pos in (0, 2, 3):
                got = device[pos].cpu()
                torch.testing.assert_close(got[:64], host[pos][:64], rtol=0, atol=0)
                torch.testing.assert_close(got[-64:], host[pos][-64:], rtol=0, atol=0)
                eps = 1e-6 if pos == 0 else 0
                torch.testing.assert_close(
                    got, host[pos], rtol=eps, atol=eps, equal_nan=True
                )
            results.append(
                dict(seed=seed, kernel=op.__name__, phase="passed", guard=64, n=n)
            )
            (root / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
        print("addcdiv", n, "passed", flush=True)

    full = import_module("flag_gems.runtime.backend._ascend.ops.add_relu_")._full
    spec = dict(x_ptr="*fp32", y_ptr="*fp32", alpha="fp32")
    for blocks in (2, 3, 5):
        n = 8 * (blocks - 1)
        program = compile_agent(
            full,
            spec,
            dict(BLOCK=8),
            shapes=[(n,), (n,)],
            blocks=blocks,
            folder=root / f"guarded-{n}",
            stage_memory=True,
            checked_indices=True,
            scalars={2: 0.5},
        )
        for seed in seeds:
            rng = torch.Generator().manual_seed(seed)
            host = [_random(n, rng) - 4 for _ in range(2)]
            device = _launch(program, host)
            host[0][64:-64].add_(host[1][64:-64], alpha=0.5).relu_()
            for got, expected in zip(device, host, strict=True):
                torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)
            results.append(
                dict(
                    seed=seed,
                    kernel="guarded_add_relu",
                    phase="passed",
                    blocks=blocks,
                    guard=64,
                )
            )
            (root / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
        print("predicate and DMA", blocks, "passed", flush=True)

    spec = dict(even="*fp32", odd="*fp32", output="*fp32")
    program = compile_agent(
        _stitch,
        spec,
        {},
        shapes=[(16,), (16,), (32,)],
        blocks=1,
        folder=root / "stitch",
        stage_memory=True,
        scalars={},
    )
    for seed in seeds:
        rng = torch.Generator().manual_seed(seed)
        host = [_random(n, rng) for n in (16, 16, 32)]
        device = _launch(program, host)
        for i in (0, 1):
            host[-1][64:-64].view(8, 4)[i::2].copy_(host[i][64:-64].view(4, 4))
        for got, expected in zip(device, host, strict=True):
            torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)
        results.append(
            dict(seed=seed, kernel="_store_stride_two_row", phase="passed", guard=64)
        )
        (root / "results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
    print("interleaved UB views passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
