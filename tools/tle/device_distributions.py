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

"""Exercise Ascend RNG transforms with a scalar, full-product CPU reference.

Use one device and fixed independent seed/offset pairs. The CPU reference
uses Python integers for both halves of each product and libm for the
normal transform. The production kernels use limb multiplication and a
polynomial approximation. This checks their prescribed sample sequence,
including the four lanes per counter and the final masked tail.
"""

import argparse
import json
import math
import statistics
import struct
import time
from pathlib import Path


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def counter_words(seed, offset):
    mask = (1 << 32) - 1
    a, b, c, d = offset & mask, (offset >> 32) & mask, 0, 0
    lo, hi = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        x, y = a * 0xD2511F53, c * 0xCD9E8D57
        a, b, c, d = (y >> 32) ^ b ^ lo, y & mask, (x >> 32) ^ d ^ hi, x & mask
        lo = (lo + 0x9E3779B9) & mask
        hi = (hi + 0xBB67AE85) & mask
    return a, b, c, d


def uniforms(seed, offset):
    mask = (1 << 32) - 1
    return [
        fp32(fp32(min(v, mask - v)) * fp32(4.6566127342e-10))
        for v in counter_words(seed, offset)
    ]


def fast_pair(angle):
    # Reconstruct the source polynomial directly as Taylor coefficients,
    # independent of the JIT's Horner sequence and the SDK math library.
    x = angle - 2 * math.pi * math.floor(angle / (2 * math.pi) + 0.5)
    return tuple(
        math.fsum(
            (-1) ** i * x ** (2 * i + j) / math.factorial(2 * i + j) for i in range(6)
        )
        for j in (0, 1)
    )


def reference(kind, seed, offset, n, block, scale, shift, *, source=False):
    samples = []
    for row in range((n + block * 4 - 1) // (block * 4)):
        group = []
        for lane in range(block):
            u = uniforms(seed, offset + row * block + lane)
            if kind == "exponential":
                group.append(
                    [
                        (
                            -math.log(max(v, 2.0**-126))
                            if v < 1.0 - shift / 2
                            else shift / 2
                        )
                        / scale
                        for v in u
                    ]
                )
            else:
                values = []
                for i in (0, 2):
                    angle = 2 * math.pi * u[i + 1]
                    radius = math.sqrt(-2 * math.log(max(1e-7, u[i])))
                    trig = (
                        fast_pair(angle)
                        if source
                        else (math.cos(angle), math.sin(angle))
                    )
                    for v in trig:
                        values.append(math.exp(radius * v * shift + scale))
                group.append(values)
        samples.extend(x for words in zip(*group, strict=True) for x in words)
    return samples[:n]


def run(root, cache):
    import torch
    import torch_npu  # noqa: F401
    from triton.experimental.tle.agent.front import compile_agent

    from flag_gems.runtime.backend._ascend.ops.exponential import (
        fused_exponential_kernel,
    )
    from flag_gems.runtime.backend._ascend.ops.log_normal import log_normal_kernel

    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate one NPU")
    root.mkdir(parents=True, exist_ok=False)
    records = []
    block = 8
    for kind, op, names, scale, shift in (
        ("exponential", fused_exponential_kernel, ("lambd", "eps"), 1.25, 2**-23),
        ("log_normal", log_normal_kernel, ("mean", "std"), 0.125, 0.5),
    ):
        for seed, offset, n in ((171, 12, 32), (2**34 + 829, 2**33 + 16, 29)):
            item = dict(
                kind=kind, seed=seed, offset=offset, size=n, block=block, guard=64
            )
            folder = cache / f"{kind}-{seed}"
            signature = dict(
                out_ptr="*fp32",
                N="i32",
                **{k: "fp32" for k in names},
                philox_seed="i64",
                philox_offset="i64",
                UNROLL="i32",
            )
            scalars = {1: n, 2: scale, 3: shift, 4: seed, 5: offset, 6: 4}
            program = compile_agent(
                op.fn,
                signature,
                dict(BLOCK=block),
                shapes=[(n,)],
                blocks=1,
                folder=folder,
                stage_memory=True,
                scalars=scalars,
                checked_indices=True,
            )
            expected = torch.tensor(
                reference(kind, seed, offset, n, block, scale, shift, source=True),
                dtype=torch.float32,
            )
            standard = torch.tensor(
                reference(kind, seed, offset, n, block, scale, shift),
                dtype=torch.float32,
            )
            storage = torch.full((128 + n,), -91.0, device="npu")
            launch = program.bind([storage[64:-64]])
            times = []
            for _ in range(4):
                torch.npu.synchronize()
                start = time.perf_counter()
                launch()
                torch.npu.synchronize()
                times.append(time.perf_counter() - start)
            got = storage.cpu()
            if (got[:64] != -91).any() or (got[-64:] != -91).any():
                raise AssertionError("damaged output guard")
            got = got[64:-64]
            item.update(
                median_s=statistics.median(times[1:]),
                max_abs=float((got - expected).abs().max()),
                mathematical_max_abs=float((got - standard).abs().max()),
                source_math_max_abs=float((expected - standard).abs().max()),
                mathematical_mismatch=int(
                    (~torch.isclose(got, standard, rtol=2e-5, atol=2e-6)).sum()
                ),
                observed=got.tolist(),
                reference=expected.tolist(),
                standard=standard.tolist(),
                arch=program.arch,
                symbol=program.symbol,
            )
            records.append(item)
            (root / "results.json").write_text(json.dumps(records, indent=2))
            torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-5)
            print(kind, seed, n, item["max_abs"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.cache)
