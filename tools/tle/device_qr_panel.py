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

"""Check QR phases using Q orthogonality, reconstruction and guard words."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torch_npu  # noqa: F401

from flag_gems.runtime.backend._ascend.ops.linalg_qr import _run_mcta_panel
from flag_gems.runtime.backend._ascend.tle import stats, use


def check(seed, base, degenerate=False):
    # Two row bands. The last physical row is outside the input.
    m, n, pitch, bands = 7, 2, 8, 2
    source = torch.randn((m, n), generator=torch.Generator().manual_seed(seed))
    if degenerate:
        source[1:, 0] = 0
    mat = torch.full((n, pitch), -13.0)
    mat[:, :m] = source.T
    args = [
        mat.flatten(),
        torch.full_like(mat, -13.0).flatten(),
        torch.empty(n),
        torch.empty(n * bands),
        torch.empty(n * bands),
        torch.empty(n * bands * n),
        torch.tensor([base], dtype=torch.int32),
    ]
    storage = [torch.nn.functional.pad(t, (32, 32), value=-93).npu() for t in args]
    data = [t[32:-32] for t in storage]
    prior = stats()
    start = perf_counter()
    _run_mcta_panel(
        (1, bands),
        *data,
        m,
        0,
        n,
        base,
        bands,
        pitch,
        pitch * n,
        pitch * n,
        n,
        1,
        RM=4,
        PW=n,
    )
    torch.npu.synchronize()
    seconds = perf_counter() - start
    calls = stats().get("agent_launch", 0) - prior.get("agent_launch", 0)
    if calls != 3 * n:
        raise AssertionError(f"expected three launches per reflector, received {calls}")
    if not all(
        (v.cpu()[:32] == -93).all() and (v.cpu()[-32:] == -93).all() for v in storage
    ):
        raise AssertionError("overwritten guard word")
    w, v, t, abuf, xbuf, wbuf, counter = [x.cpu() for x in data]
    if counter.item() != base + 3 * bands * n:
        raise AssertionError(f"wrong phase count {counter.item()}")
    for raw in (w, v):
        torch.testing.assert_close(
            raw.view(n, pitch)[:, m:], mat[:, m:], atol=0, rtol=0
        )
    vectors = v.view(n, pitch)[:, :m].double()
    r = w.view(n, pitch)[:, :m].T.double().triu()
    eye = torch.eye(m, dtype=torch.float64)
    q = eye.clone()
    for tau, col in zip(t, vectors):
        q = q @ (eye - tau * torch.outer(col, col))
    # Validate the first reduction on each band independently of QR.
    for j in range(bands):
        tail = source[j * 4 : (j + 1) * 4, 0].clone()
        if j == 0:
            tail[0] = 0.0
        torch.testing.assert_close(xbuf[j], tail.square().sum())
        torch.testing.assert_close(
            abuf[j], source[0, 0] if j == 0 else torch.tensor(0.0)
        )
    if not bool(torch.isfinite(wbuf).all()):
        raise AssertionError("nonfinite partial")
    torch.testing.assert_close(q.T @ q, eye, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(q @ r, source.double(), atol=2e-5, rtol=2e-5)
    return dict(
        seed=seed,
        base=base,
        degenerate=degenerate,
        final=counter.item(),
        launches=calls,
        seconds=seconds,
        orthogonality=(q.T @ q - eye).abs().max().item(),
        reconstruction=(q @ r - source.double()).abs().max().item(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if torch.npu.device_count() != 1:
        raise RuntimeError("expected one NPU")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with use("agent"):
        for params in ((132, 0), (221, 17), (481, 3, True)):
            entry = check(*params)
            results.append(entry)
            print(entry, flush=True)
            (args.output / "results.json").write_text(json.dumps(results, indent=2))
