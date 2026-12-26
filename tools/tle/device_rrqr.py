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

"""Check reflector, compact-WY and downdate on an Ascend NPU."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from flag_gems.runtime.backend._ascend.ops.linalg_matrix_rank import (
    _mr_rrqr_panel_kernel,
    _mr_rrqr_update_kernel,
    _mr_rrqr_vtv_kernel,
)
from flag_gems.runtime.backend._ascend.tle import stats, use


def check(seed, route, zero):
    native = route == "off"
    tile, b, rs = (64, 64, 128) if native else (16, 2, 16)
    k = tile + b
    m = rs - 2
    pitch = rs * 2 * tile
    x = torch.randn((k, m), generator=torch.Generator().manual_seed(seed))
    if zero:
        x[0].zero_()
    w = torch.zeros(2 * tile, rs)
    w[:k, :m] = x
    start = w.clone().double()
    args = [
        w,
        torch.zeros_like(w),
        w.square().sum(1)[:k],
        torch.full((k,), -51.0),
        torch.full((k,), -51.0),
        torch.empty(tile, tile),
        torch.empty(tile, tile),
    ]
    storage = [
        torch.nn.functional.pad(t.flatten(), (32, 32), value=-91.0).npu() for t in args
    ]
    vals = [v[32:-32] for v in storage]
    work, v, norm, piv, tau, t, scr = vals
    before = stats().get("agent_launch", 0)
    opt = (
        dict(num_stages=1, num_warps=8, multibuffer=False)
        if native
        else dict(TILE=tile)
    )
    dims = (0, b, k, rs, pitch)
    _mr_rrqr_panel_kernel[(1,)](work, v, norm, piv, tau, *dims, **opt)
    _mr_rrqr_vtv_kernel[(1,)](v, tau, t, *dims, **opt)
    _mr_rrqr_update_kernel[(1, 1)](work, v, t, scr, norm, *dims, tile * tile, **opt)
    torch.npu.synchronize()
    count = stats().get("agent_launch", 0) - before
    if count != (0 if native else 3):
        raise AssertionError(f"unexpected Agent IR launch count {count}")
    if not all(
        (v.cpu()[:32] == -91).all() and (v.cpu()[-32:] == -91).all() for v in storage
    ):
        raise AssertionError("modified a workspace guard")
    work, v, norm, piv, tau, t, scr = [a.cpu().double() for a in vals]
    work = work.view_as(start)
    v = v.view_as(start)
    t = t.view(tile, tile)
    scr = scr.view(tile, tile)
    eye = torch.eye(rs, dtype=torch.float64)
    q = eye.clone()
    for i in range(b):
        q = q @ (eye - tau[i] * torch.outer(v[i], v[i]))
    wy = eye - v[:tile].T @ t @ v[:tile]
    trailing = start[b:k]
    # Compare to direct application of the reflectors, independent of T.
    expected = start[:k] @ q
    triangular = expected[:b].T.tril(-1)
    diag = expected[:b, :b].diagonal()
    changes = expected[b:, :b].square().sum(1)
    expected_norm = trailing.square().sum(1) - changes
    gaps = {}
    for name, left, right, tol in (
        ("orthogonality", q.T @ q, eye, 4e-5),
        ("triangular", triangular, torch.zeros_like(triangular), 6e-5),
        ("pivots", piv[:b], diag, 6e-5),
        ("compact_wy", wy, q, 6e-5),
        ("trailing", work[b:k], expected[b:], 1e-4),
        ("norm", norm[b:k], expected_norm, 2e-4),
        ("scratch", scr, t.T @ (v[:tile] @ trailing.T), 1e-4),
    ):
        torch.testing.assert_close(left, right, rtol=tol, atol=tol)
        gaps[name] = (left - right).abs().max().item()
    torch.testing.assert_close(tau[b:], args[4][b:].double(), rtol=0, atol=0)
    torch.testing.assert_close(piv[b:], args[3][b:].double(), rtol=0, atol=0)
    return dict(
        seed=seed,
        route=route,
        tile=tile,
        reflectors=b,
        zero=zero,
        agent_launches=count,
        max_abs=gaps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route", choices=("off", "agent"), default="agent")
    args = parser.parse_args()
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate one NPU")
    args.output.mkdir(exist_ok=False, parents=True)
    results = []
    with use(args.route):
        for seed, degenerate in ((16, False), (65, False), (79, True)):
            row = check(seed, args.route, degenerate)
            results.append(row)
            print(row, flush=True)
            (args.output / "results.json").write_text(json.dumps(results, indent=2))
