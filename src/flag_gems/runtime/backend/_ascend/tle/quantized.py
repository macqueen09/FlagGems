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

"""Finite FP8 TopK using bounded TLE proposal tiles on Ascend."""

from importlib import import_module

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import check_device, chunks, launch, triton_type
from .rows import output_copy, packed
from .selection import topk


def _uniform_row(module, raw, scale, output, index, ids, k, descending, e5):
    """Select K out of 32, then merge groups of at most 32 candidates.

    The local key already incorporates both the sign of the row scale
    and the desired order. Retain the original column tags. A discarded
    key has at least K predecessors within its own tile, so it cannot be
    required in the final K. Only the last stage decodes the FP8 payload.
    """
    tiles = raw.numel() // 32
    s_ty = "*" + triton_type(scale.dtype)
    out_ty = "*" + triton_type(output.dtype)

    def buffers(count):
        return (
            torch.empty(count * k, device=raw.device, dtype=torch.float32),
            torch.empty(count * k, device=raw.device, dtype=torch.int32),
        )

    def span(pair, start, count):
        return [t.narrow(0, start * k, count * k) for t in pair]

    partial = buffers(tiles)
    select = dict(Q="*u8", Index="*i16", S=s_ty, V="*fp32", Indices="*i32")
    constants = dict(N=32, K=k, M=1, C=1, DESC=descending)
    for i in range(tiles):
        data = [raw.narrow(0, i * 32, 32), ids.narrow(0, i * 32, 32), scale]
        launch(
            (module._row_select.fn, select, constants),
            [*data, *span(partial, i, 1)],
            1,
            partial=True,
        )
    merge = dict(V="*fp32", Indices="*i32", Output="*fp32", J="*i32")
    fan_in = 32 // k
    while tiles > 1:
        groups = triton.cdiv(tiles, fan_in)
        merged = buffers(groups)
        for i in range(groups):
            count = min(fan_in, tiles - i * fan_in)
            config = dict(K=k, P=count, B=32, DESC=True, M=1, CORES=1)
            args = span(partial, i * fan_in, count) + span(merged, i, 1)
            launch((module._merge.fn, merge, config), args, 1, partial=True)
        partial, tiles = merged, groups
    finish = dict(V="*fp32", Indices="*i32", S=s_ty, Output=out_ty, J="*i64")
    cfg = dict(K=k, B=32, M=1, C=1, DESC=descending, E5=e5)
    launch(
        (module._row_finish.fn, finish, cfg),
        [*partial, scale, output, index],
        1,
        partial=True,
    )


@triton.jit
def _decode_rows(
    raw,
    scales,
    out,
    G: tl.constexpr,
    SHIFT: tl.constexpr,
    E5: tl.constexpr,
    B: tl.constexpr,
    COUNT: tl.constexpr,
):
    # Keep the integer encoding until the half word is formed. Decode
    # before ranking because two groups can have different scale signs.
    pos = tl.program_id(0) * B + tl.arange(0, B)
    valid = pos < COUNT
    q = tle.dsa.load(raw + pos, valid, 0).to(tl.uint16)
    if E5:
        word = q << 8
    else:
        word = (q + (q & 128)) << 7
    value = word.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    if not E5:
        value *= 256.0
    group = (pos + SHIFT) // G
    scale = tle.dsa.load(scales + group, valid, 0.0).to(tl.float32)
    tle.dsa.store(out + pos, value * scale, valid)


@triton.jit
def _convert(src, dst, N: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    val = tle.dsa.load(src + pos, pos < N, 0.0)
    tle.dsa.store(dst + pos, val.to(dst.dtype.element_ty), pos < N)


def fp8_topk(x, scales, k, descending, group, out, indices):
    """Parameter validation, allocation and zero sizes stay with the public wrapper."""
    check_device([x, scales, out, indices])
    n = x.shape[-1]
    rows = x.numel() // n
    raw, flat_s = packed(x.view(torch.uint8)), packed(scales)
    e5 = x.dtype == torch.float8_e5m2
    if group >= n and n % 32 == 0 and n <= 16384 and k in (8, 16):
        module = import_module("flag_gems.runtime.backend._ascend.ops.topk_w8a16_fp8")
        module._prepare()
        ids = module._indices(n, x.device)
        for row in range(rows):
            scale = packed(flat_s.narrow(0, row, 1))
            result = torch.empty(k, device=x.device, dtype=out.dtype)
            _uniform_row(
                module,
                raw.narrow(0, row * n, n),
                scale,
                result,
                indices.view(-1).narrow(0, row * k, k),
                ids,
                k,
                descending,
                e5,
            )
            target = out.view(-1).narrow(0, row * k, k)
            output_copy(result, target)
    else:
        # Per-group scales can reverse the order independently. Limit a
        # specialization to an aligned span of raw bytes and scale values.
        ng = triton.cdiv(n, group)
        data = torch.empty(rows * n, dtype=torch.float32, device=x.device)
        signature = dict(raw="*u8", scales="*" + triton_type(scales.dtype), out="*fp32")
        for row in range(rows):
            scale_row = flat_s.narrow(0, row * ng, ng)
            for start in range(0, n, 256):
                count = min(256, n - start)
                lo = start // group
                hi = (start + count - 1) // group
                q = packed(raw.narrow(0, row * n + start, count))
                scale = packed(scale_row.narrow(0, lo, hi - lo + 1))
                segment = torch.empty(count, device=x.device, dtype=torch.float32)
                size = max(32, triton.next_power_of_2(count))
                config = dict(
                    G=min(group, n), SHIFT=start % group, E5=e5, B=size, COUNT=count
                )
                launch(
                    (_decode_rows, signature, config),
                    [q, scale, segment],
                    1,
                    partial=True,
                )
                output_copy(segment, data.narrow(0, row * n + start, count))
        values, ranks = topk(data.view(rows, n), k, largest=descending)
        output_copy(ranks, indices.view(rows, k))
        signature = dict(src="*fp32", dst="*" + triton_type(out.dtype))
        for pos, count, blocks in chunks(rows * k, 64):
            arrays = [t.view(-1).narrow(0, pos, count) for t in (values, out)]
            launch((_convert, signature, dict(N=count, B=64)), arrays, blocks)
    return out, indices
