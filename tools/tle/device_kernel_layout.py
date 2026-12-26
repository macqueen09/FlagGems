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

"""Compare layout-sensitive source kernels to independent CPU references."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from triton.experimental.tle.agent.front import compile_agent
from triton.experimental.tle.agent.runtime import LoopLimitExceeded

from flag_gems.ops._sparse_semi_structured_tile import _ssst_kernel
from flag_gems.ops.special_chebyshev_polynomial_w import _w_strided_kernel


def sparse_reference(x, absolute):
    """Greedy two-per-row and two-per-column selection on independent 4x4 tiles."""
    n = x.size(0)
    mask = torch.full(((n + 7) // 8, (n + 7) // 8, 8), 245, dtype=torch.uint8)
    selected = torch.zeros_like(x, dtype=torch.bool)
    for r in range(0, n, 4):
        for c in range(0, n, 4):
            tile = x[r : r + 4, c : c + 4].flatten()
            keys = tile.abs() if absolute else tile
            if keys.unique().numel() != 16:
                raise ValueError("this reference requires distinct sort keys")
            rows, cols = [0] * 4, [0] * 4
            word = 0
            for idx in keys.argsort(descending=True).tolist():
                i, j = divmod(idx, 4)
                if rows[i] < 2 and cols[j] < 2:
                    rows[i] += 1
                    cols[j] += 1
                    selected[r + i, c + j] = True
                    word |= 1 << idx
            s = (r // 4 % 2) * 4 + (c // 4 % 2) * 2
            mask[r // 8, c // 8, s] = word & 255
            mask[r // 8, c // 8, s + 1] = word >> 8

    def compress(data, chosen):
        packed = torch.zeros((n, n // 2), dtype=x.dtype)
        quads = torch.zeros((n, n // 4), dtype=torch.int16)
        for row in range(n):
            for col in range(0, n, 4):
                indices = [i for i in range(4) if chosen[row, col + i]]
                if len(indices) == 1:
                    i = indices[0]
                    indices = [i, i ^ 1] if i < 2 else [i ^ 1, i]
                for slot, i in enumerate(indices):
                    if chosen[row, col + i]:
                        packed[row, col // 2 + slot] = data[row, col + i]
                    quads[row, col // 4] |= i << (2 * slot)
        return packed.flatten(), quads.flatten()

    p, q = compress(x, selected)
    pt, qt = compress(x.T, selected.T)
    return [p, pt, q, qt, mask.flatten().view(torch.int8)]


def compare(program, inputs, expected, *, trip=False, bad_index=False, order=None):
    original = inputs + [torch.full_like(x, -11) for x in expected]
    storage = [torch.nn.functional.pad(x, (64, 64), value=73).npu() for x in original]
    order = order or list(range(len(storage)))
    call = program.bind([storage[order[i]][64:-64] for i in program.argument_indices])
    invalid = trip or bad_index
    timings = []
    for _ in range(1 if invalid else 4):
        torch.npu.synchronize()
        start = time.perf_counter()
        try:
            call()
        except LoopLimitExceeded:
            if not trip:
                raise
        except IndexError as exc:
            if not bad_index or "outside tensor" not in str(exc):
                raise
        else:
            if invalid:
                raise AssertionError("missing index or loop bound check")
        torch.npu.synchronize()
        timings.append(time.perf_counter() - start)
    reference = original if invalid else inputs + expected
    for pos, (actual, ref) in enumerate(zip(storage, reference, strict=True)):
        actual = actual.cpu()
        if not bool((actual[:64] == 73).all() and (actual[-64:] == 73).all()):
            raise AssertionError(f"canary corrupted for operand {pos}")
        atol = (
            2e-6
            if not invalid and pos >= len(inputs) and ref.dtype == torch.float32
            else 0
        )
        torch.testing.assert_close(actual[64:-64], ref, atol=atol, rtol=atol)
    return dict(
        arch=program.arch,
        symbol=program.symbol,
        restored=invalid,
        guard=64,
        outputs=[x.numel() for x in expected],
        median_s=statistics.median(timings[1:] or timings),
    )


def polynomial(root):
    dims = [1] * 6 + [2, 4]
    xs = [0] * 6 + [1, 2]
    ns = [0] * 6 + [4, 1]
    signature = dict(X="*fp32", N="*fp32", OUT="*fp32", numel="i32", degree="i32")
    for prefix in ("d", "xs", "ns"):
        signature.update({f"{prefix}{i}": "i32" for i in range(8)})
    scalar = dict(enumerate([8, 0, *dims, *xs, *ns], 3))
    runner = compile_agent(
        _w_strided_kernel,
        signature,
        dict(N_MODE=2, BLOCK=8),
        shapes=[(8,)] * 3,
        blocks=1,
        folder=root / "w",
        stage_memory=True,
        scalars=scalar,
        checked_indices=True,
    )
    for seed in (87, 195, 907):
        rng = torch.Generator().manual_seed(seed)
        x = torch.rand(8, generator=rng) * 1.5 - 0.75
        order = torch.arange(-1, 7, dtype=torch.float32)
        expected = torch.special.chebyshev_polynomial_w(
            x.reshape(4, 2).T, order.reshape(2, 4)
        ).flatten()
        yield dict(
            kind="chebyshev_w", seed=seed, **compare(runner, [x, order], [expected])
        )
        order.fill_(15)
        yield dict(
            kind="chebyshev_w_limit",
            seed=seed,
            **compare(runner, [x, order], [expected], trip=True),
        )


def sparse(root, side=4, patch=1):
    signature = dict(
        x_ptr="*fp16",
        ld="i32",
        rows="i32",
        cols="i32",
        packed_ptr="*fp16",
        spm="i32",
        packed_t_ptr="*fp16",
        rows_t="i32",
        width_t="i32",
        qbuf_ptr="*i16",
        qb_stride="i32",
        qbuf_t_ptr="*i16",
        qbt_stride="i32",
        masks_ptr="*u8",
        sm0="i32",
        sm1="i32",
    )
    for absolute in (False, True):
        pitch = side // 2
        q = side // 4
        scalars = {
            1: side,
            2: side,
            3: side,
            5: pitch,
            7: side,
            8: pitch,
            10: q,
            12: q,
            14: 8,
            15: 8,
        }
        sizes = (side * side, side * pitch, side * pitch, side * q, side * q, 8)
        where = root / f"{side}_{patch}" / ("abs" if absolute else "value")
        blocks = side // (4 * patch)
        runner = compile_agent(
            _ssst_kernel.fn,
            signature,
            dict(IS_ABS=absolute, PATCH=patch),
            shapes=[(n,) for n in sizes],
            blocks=(blocks, blocks, 1),
            folder=where,
            stage_memory=True,
            scalars=scalars,
            checked_indices=True,
        )
        for seed in (42, 176, 881):
            rng = torch.Generator().manual_seed(seed)
            signs = torch.randint(0, 2, (side, side), generator=rng) * 2 - 1
            x = (
                (torch.randperm(side * side, generator=rng).view(side, side) + 1)
                * signs
            ).half()
            ref = sparse_reference(x, absolute)
            yield dict(
                kind="ssst",
                seed=seed,
                absolute=absolute,
                side=side,
                patch=patch,
                **compare(runner, [x.flatten()], ref),
            )


def grouped(root, backward):
    from flag_gems.ops.group_gemm import grouped_mm_kernel
    from flag_gems.ops.grouped_mm_backward import _dmat2_kernel

    if backward:
        kernel = _dmat2_kernel
        signature = dict(
            m1_ptr="*fp16", go_ptr="*fp16", d2_ptr="*fp16", offs_ptr="*i32"
        )
        scalar_keys = "M N K G stride_m1m stride_m1k stride_gm stride_gn stride_og stride_ok stride_on".split()
        signature.update(dict.fromkeys(scalar_keys, "i32"))
        scalar = dict(enumerate([4, 4, 4, 1, 4, 1, 4, 1, 16, 4, 1], 4))
        params = dict(BK=16, BN=16, BM=16, EVEN_K=False, EVEN_N=False)
        n = 4
        tag = "dmat2"
    else:
        kernel = grouped_mm_kernel.jit_function
        signature = dict(A="*fp16", B="*fp16", C="*fp16", offs="*i32", M="i32")
        scalar = {4: 4}
        n = 4
        params = dict(
            num_groups=1,
            N=n,
            K=4,
            stride_am=4,
            stride_ak=1,
            stride_bk=n,
            stride_bn=1,
            stride_cm=n,
            stride_cn=1,
            BLOCK_M=16,
            BLOCK_N=16,
            BLOCK_K=16,
            GROUP_M=1,
        )
        tag = "grouped_mm"
    runner = compile_agent(
        kernel,
        signature,
        params,
        shapes=[(16,), (4 * n,), (4 * n,), (1,)],
        blocks=1,
        folder=root / tag,
        stage_memory=True,
        scalars=scalar,
        checked_indices=True,
        dynamic_iterations=1,
    )
    for seed, end in enumerate([0, 1, 3, 4, 5, 19], 171):
        rng = torch.Generator().manual_seed(seed)
        a = torch.randint(-9, 10, (4, 4), generator=rng).half() / 8
        b = torch.randint(-9, 10, (4, n), generator=rng).half() / 4
        ends = torch.tensor([end], dtype=torch.int32)
        if backward:
            ref = (a[:end].float().T @ b[:end].float()).half()
        else:
            ref = (a.float() @ b.float()).half()
            ref[end:] = -11
        yield dict(
            kind=tag,
            seed=seed,
            rows=end,
            **compare(
                runner,
                [a.flatten(), b.flatten(), ends],
                [ref.flatten()],
                order=[0, 1, 3, 2],
                bad_index=end > 4,
                trip=end > 16,
            ),
        )


def jacobi(root):
    from flag_gems.ops.svd import _gram_jacobi_sym_kernel

    signature = dict(GRAM="*fp32", EVECS="*fp32", EVALS="*fp32", K="i32", SWEEPS="i32")
    runner = compile_agent(
        _gram_jacobi_sym_kernel.fn,
        signature,
        dict(BLOCK_K=2),
        shapes=[(4,), (4,), (2,)],
        blocks=1,
        folder=root / "jacobi",
        stage_memory=True,
        scalars={3: 2, 4: 1},
        checked_indices=True,
    )
    for seed, (p, q, d) in enumerate(
        [
            (4.0, 9.0, 2.0),
            (3.0, 3.0, 1.0),
            (8.0, 3.0, -2.0),
            (1.0, 1.0, 0.0),
            (4.0, 0.0, 0.0),
        ],
        89,
    ):
        g = torch.tensor([[p, d], [d, q]])
        # eigh returns sorted eigenvalues. Match the kernel's Jacobi convention,
        # including a 45 degree rotation for equal diagonals with nonzero coupling.
        if p == q:
            vec = (
                torch.eye(2)
                if d == 0
                else torch.tensor([[1.0, 1.0], [-1.0, 1.0]]) / 2**0.5
            )
            val = torch.tensor([p - d, q + d])
        else:
            val, vec = torch.linalg.eigh(g)
            if p > q:
                val, vec = val.flip(0), vec.flip(1)
            vec = vec * vec.diagonal().sign()
        torch.testing.assert_close(vec @ torch.diag(val) @ vec.T, g)
        yield dict(
            kind="jacobi",
            seed=seed,
            **compare(runner, [g.flatten()], [vec.flatten(), val]),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument(
        "--select",
        choices=(
            "sparse",
            "sparse8",
            "quadrants",
            "polynomial",
            "grouped",
            "dmat2",
            "jacobi",
        ),
        nargs="+",
        default=["polynomial", "sparse"],
    )
    args = cli.parse_args()
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate one NPU")
    args.output.mkdir(exist_ok=False, parents=True)
    checks = []
    for task in args.select:
        runs = dict(
            grouped=grouped(args.cache, False),
            dmat2=grouped(args.cache, True),
            jacobi=jacobi(args.cache),
            sparse=sparse(args.cache),
            sparse8=sparse(args.cache, 8, 2),
            quadrants=sparse(args.cache, 8, 1),
            polynomial=polynomial(args.cache),
        )
        for result in runs[task]:
            checks.append(result)
            (args.output / "results.json").write_text(json.dumps(checks, indent=2))
            print(task, result["seed"], result["median_s"], flush=True)
