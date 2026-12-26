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

"""Count the candidates in a short row without traversing the 16-bit key space."""

import triton
import triton.language as tl


@triton.jit
def _pad(X, Y, N: tl.constexpr, B: tl.constexpr, NORMALIZE: tl.constexpr):
    lane = tl.program_id(0) * B + tl.arange(0, B)
    word = tl.load(X + lane, lane < N, other=0)
    if NORMALIZE:
        word = tl.where(word == -32768, 0, word)
    tl.store(Y + lane, word)


@triton.jit
def _score(X, Q, S, WIDTH: tl.constexpr, CAND: tl.constexpr, INF: tl.constexpr):
    # X holds the original words. A float or BF16 comparison on converted
    # data can collapse subnormals. Use bit equality after canonicalizing zero.
    lane = tl.arange(0, WIDTH)
    row = tl.load(X + lane).to(tl.int32) & 65535
    i = tl.program_id(0) * CAND + tl.arange(0, CAND)
    value = tl.load(Q + i).to(tl.int32) & 65535
    if INF and WIDTH <= 512:
        row = tl.where((row & 32767) == 0, 0, row)
        value = tl.where((value & 32767) == 0, 0, value)
    equal = value[:, None] == row[None, :]
    count = tl.sum(tl.where(equal, 1, 0), 1)
    key = value ^ 32768
    if INF:
        count = tl.where((value & 32767) > INF, 1, count)
        key = tl.where(value >= 32768, 65535 - value, key)
    # Ascending score orders by descending count and then ascending key.
    tl.store(S + i, (WIDTH - count) * 65536 + key)


@triton.jit
def _winner(S, V, INDEX, N: tl.constexpr, WIDTH: tl.constexpr, INF: tl.constexpr):
    lane = tl.arange(0, WIDTH)
    scores = tl.load(S + lane)
    if N < WIDTH:
        # Only the zero key saw the padding. Restore its true count before
        # selecting the winner. A maximum score cannot exceed 1024 * 65536.
        scores += tl.where((scores & 65535) == 32768, (WIDTH - N) * 65536, 0)
        scores = tl.where(lane < N, scores, 2147483647)
    best = tl.min(scores, 0)
    key = best & 65535
    hits = scores == best
    bits = key ^ 32768
    if INF:
        bits = tl.where(key < 32768, 65535 - key, bits)
        # The histogram path treats NaNs as singletons, and then chooses
        # the first NaN position regardless of sign or payload.
        keys = scores & 65535
        all_bits = tl.where(keys < 32768, 65535 - keys, keys ^ 32768)
        hits = tl.where((bits & 32767) > INF, (all_bits & 32767) > INF, hits)
    first = tl.min(tl.where(hits & (lane < N), lane, N), 0)
    tl.store(V, bits.to(tl.int16))
    tl.store(INDEX, first.to(tl.int64))


def short_row(row):
    """Score 16-bit candidates for a 256..1024-element aligned contiguous row."""
    import torch

    from .execution import launch

    n = row.numel()
    if row.ndim != 1 or not row.is_contiguous() or not 256 <= n <= 1024:
        raise ValueError("expected a contiguous short mode row")
    inf = {torch.int16: 0, torch.float16: 31744, torch.bfloat16: 32640}[row.dtype]
    x = row.view(torch.int16)
    width = triton.next_power_of_2(n)
    # Normalize signed zero once for wide floating-point rows. Repeating
    # the select in every 1024-lane reduction can exhaust verifier budgets.
    normalize = width > 512 and bool(inf)
    if n < width or normalize:
        temp = torch.empty((width,), device=row.device, dtype=torch.int16)
        spec = (_pad, dict(X="*i16", Y="*i16"), dict(N=n, B=128, NORMALIZE=normalize))
        launch(spec, [x, temp], width // 128, partial=True)
        x = temp
    scores = torch.empty((width,), device=row.device, dtype=torch.int32)
    value = torch.empty((1,), device=row.device, dtype=torch.int16)
    index = torch.empty((1,), device=row.device, dtype=torch.int64)
    # Aligned subviews give each launch disjoint output words. Both input
    # views are read-only. Cap each score program at 1024 comparisons.
    candidates = 1 if width > 512 else 2
    batch = 32 * candidates
    for start in range(0, width, batch):
        pos = slice(start, start + batch)
        spec = (
            _score,
            dict(X="*i16", Q="*i16", S="*i32"),
            dict(WIDTH=width, CAND=candidates, INF=inf),
        )
        launch(spec, [x, x[pos], scores[pos]], 32, partial=True)
    spec = (
        _winner,
        dict(S="*i32", V="*i16", INDEX="*i64"),
        dict(N=n, WIDTH=width, INF=inf),
    )
    launch(spec, [scores, value, index], 1, partial=True)
    return value.view(row.dtype), index
