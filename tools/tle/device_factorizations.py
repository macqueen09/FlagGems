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

"""Numerical tests for bounded QR, rank and Householder specializations."""

import argparse
from pathlib import Path

import torch
from device_specializations import compare, load_op, run


def rank_op(name):
    return load_op("linalg_matrix_rank", name)


def gram(seed, mem, wide):
    x = torch.randn((16, 16), generator=torch.Generator().manual_seed(seed))
    if wide:
        x[11:] = 0
    else:
        x[:, 10:] = 0
    dst = mem(torch.full_like(x, -17.0))
    op = rank_op("_matrix_rank_gram_kernel")
    op[(1,)](mem(x), dst, 16, 16, not wide, 16, TILE=16)
    a = x.double()
    target = a @ a.T if wide else a.T @ a
    return dict(max_abs=compare(dst, target.float(), 1e-5), launches=1)


def orthogonal(v, tau):
    v = v.cpu().double()
    tau = tau.cpu().double()
    eye = torch.eye(v.size(1), dtype=torch.float64)
    result = eye.clone()
    for i in range(2):
        result = result @ (eye - tau[i] * torch.outer(v[i], v[i]))
    compare(result.T @ result, eye, 6e-5)
    return result


def qr(seed, mem, zero):
    x = torch.randn((2, 4), generator=torch.Generator().manual_seed(seed))
    if zero:
        x[0].zero_()
    work = mem(x)
    v = mem(torch.zeros_like(x))
    tau = mem(torch.full((2,), -92.0))
    r = mem(torch.full((2, 2), -92.0))
    op = load_op("linalg_qr", "_panel_kernel")
    op[(1,)](work, v, tau, r, 4, 0, 2, 4, 8, 8, 2, 1, 4, 2, 1, 4, 2, True, R_TILE=4)
    actual = r.cpu().double()
    compare(actual.tril(-1), torch.zeros_like(actual))
    q = orthogonal(v, tau)
    diff = compare(q[:, :2] @ actual, x.double().T, 5e-5)
    return dict(max_abs=diff, launches=1)


def reg(seed, mem, zero):
    x = torch.randn((8, 8), generator=torch.Generator().manual_seed(seed))
    if zero:
        x[0].zero_()
    work = mem(x)
    v = mem(torch.zeros_like(x))
    piv = mem(torch.full((4,), -72.0))
    tau = mem(torch.full((4,), -71.0))
    op = rank_op("_mr_rrqr_panel_reg_kernel")
    op[(1,)](work, v, piv, tau, 0, 2, 4, 8, 64, 1, TILE=8)
    q = orthogonal(v, tau)
    expected = q.T @ x[:2].double().T
    compare(expected.tril(-1), torch.zeros_like(expected), 5e-5)
    compare(piv.cpu()[:2].double(), expected.diagonal(), 5e-5)
    compare(piv.cpu()[2:], torch.full((2,), -72.0))
    compare(tau.cpu()[2:], torch.full((2,), -71.0))
    compare(v.cpu()[2:], torch.zeros((6, 8)))
    # W only owns the strict upper triangle. The diagonal lives in PIV.
    # Exercise the real consumer across this ABI rather than copying it.
    upper = mem(torch.full((4, 4), -77.0))
    rank_op("_mr_extract_upper_kernel")[(1,)](work, piv, upper, 4, 8, 64, 4)
    diff = compare(upper.cpu()[:2, :2].double(), expected[:2].triu(), 5e-5)
    compare(upper.cpu().tril(-1), torch.zeros(4, 4))
    compare(work.cpu()[2:], x[2:])
    return dict(max_abs=diff, launches=2)


def count(seed, mem, power):
    # The smaller pivot lies strictly between the spectral and Frobenius
    # thresholds when power is true, forcing the iterative refinement.
    diag = torch.tensor([8.0, -4.0, 2.1, 0.125])
    r = torch.zeros(8, 8)
    r[:4, :4] = torch.diag(diag)
    x = mem(torch.full((8,), -75.0))
    y = mem(torch.full((8,), -75.0))
    out = mem(torch.tensor([-71], dtype=torch.int64))
    op = rank_op("_mr_rrqr_count_kernel")
    rel = 0.25 if power else 0.125
    one = lambda v: mem(torch.tensor([v], dtype=torch.float32))
    op[(1,)](
        mem(r),
        mem(diag),
        one(0.0),
        one(rel),
        one(float(diag.square().sum())),
        out,
        x,
        y,
        4,
        8,
        64,
        8,
        3,
        TILE=8,
    )
    ref = torch.linalg.matrix_rank(r[:4, :4].double(), rtol=rel).reshape(1)
    compare(out, ref)
    if power:
        state = torch.tensor([0.5] * 4 + [0.0] * 4, dtype=torch.float64)
        for _ in range(3):
            tmp = r.double() @ state
            state = r.double().T @ tmp
            state /= torch.linalg.vector_norm(state)
        diff = compare(x.cpu().double(), state, 3e-5)
        compare(y.cpu().double(), tmp, 3e-5)
    else:
        compare(y, torch.full((8,), -75.0))
        diff = compare(x, torch.full((8,), -75.0))
    return dict(max_abs=diff, launches=1, expected_rank=int(ref), power=power)


def apply(seed, mem, zero, *, tri):
    rand = torch.Generator().manual_seed(seed)
    rs = 32 if tri else 16
    x = torch.randn(32, rs, generator=rand)
    v = torch.randn(32, rs, generator=rand)
    tau = torch.full((12,), 0.0 if zero else 0.375)
    acc = torch.randn(32, generator=rand)
    work = mem(x)
    expected = x.double()
    w = acc[1:17].double() * tau[0]
    if tri:
        c = 0.125
        vec = v[0, 1:17].double()
        w = w - 0.5 * c * tau[0] ** 2 * vec
        expected[1:17, 1:17] -= torch.outer(vec, w) + torch.outer(w, vec)
        op = rank_op("_mr_tridiag_apply_kernel")
        op[(1, 1)](
            work,
            mem(v),
            mem(tau),
            mem(acc),
            mem(torch.tensor([c])),
            0,
            12,
            32,
            1024,
            32,
            1,
            TILE=16,
        )
    else:
        expected[1:17] -= torch.outer(w, v[0].double())
        op = rank_op("_mr_bidiag_lapply_kernel")
        op[(1, 1)](work, mem(v), mem(tau), mem(acc), 0, 12, 16, 512, 32, 1, 0, TILE=16)
    return dict(max_abs=compare(work, expected.float(), 2e-6), launches=1)


TESTS = dict(
    qr=qr,
    reg=reg,
    count=count,
    bidiag=lambda *args: apply(*args, tri=False),
    tridiag=lambda *args: apply(*args, tri=True),
    gram=gram,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--select", nargs="+", choices=tuple(TESTS), default=list(TESTS)
    )
    args = parser.parse_args()
    run(args.output, args.select, registry=TESTS)
