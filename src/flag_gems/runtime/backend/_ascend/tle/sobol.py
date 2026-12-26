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

"""Apply the 30-bit Sobol scrambling matrix to stored direction numbers."""

import torch
import triton
import triton.language as tl

from .execution import check_device, launch
from .rows import output_copy, packed


@triton.jit
def _sobol_rows(L, Mask, D: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    shift = 29 - tl.minimum(lane, 29)
    for d in tl.static_range(D):
        index = d * 30 + row
        bit = tl.load(L + index * 30 + lane, lane < 30, other=0).to(tl.int32)
        # ATen uses a unit diagonal, even for zero diagonal entries in L.
        bit = tl.where(lane == row, 1, bit)
        tl.store(Mask + index, tl.sum((bit & 1) << shift, 0))


@triton.jit
def _sobol_apply(State, Mask, Result, D: tl.constexpr):
    col = tl.program_id(0)
    lane = tl.arange(0, 32)
    shift = 29 - tl.minimum(lane, 29)
    for d in tl.static_range(D):
        index = d * 30 + col
        word = tl.load(State + index).to(tl.int32)
        rows = tl.load(Mask + d * 30 + lane, lane < 30, other=0)
        # Each of the thirty independent parity bits occupies a distinct
        # position in the result, so the final integer addition is exact.
        parity = rows & word
        parity ^= parity >> 16
        parity ^= parity >> 8
        parity ^= parity >> 4
        parity ^= parity >> 2
        parity ^= parity >> 1
        result = tl.sum((parity & 1) << shift, 0)
        tl.store(Result + index, result.to(tl.int64))


def _sobol_engine_scramble_(sobolstate, ltm, dimension):
    """Scramble in place, preserving both the matrix and the original view."""
    check_device([sobolstate, ltm])
    if sobolstate.dtype != torch.int64 or ltm.dtype != torch.int64:
        raise TypeError("expected 64-bit Sobol directions and binary matrix")
    if sobolstate.shape != (dimension, 30) or ltm.shape != (dimension, 30, 30):
        raise ValueError("expected 30 bits in each Sobol dimension")
    if dimension == 0:
        return sobolstate
    # Four dimensions span 960 bytes of directions and 480 bytes of
    # masks. All slices therefore begin at a 32-byte boundary, even
    # for a final group containing just one dimension. Each launch
    # stays at 30 programs, below the 48-program physical grid limit.
    count = dimension * 30
    state = packed(sobolstate).view(-1)
    matrix = packed(ltm).view(-1)
    out = torch.empty(count, device=state.device, dtype=torch.int64)
    mask = torch.empty(count, device=state.device, dtype=torch.int32)
    for start in range(0, dimension, 4):
        width = min(4, dimension - start)
        i, j = start * 30, (start + width) * 30
        make = (_sobol_rows, dict(L="*i64", Mask="*i32"), dict(D=width))
        apply = (
            _sobol_apply,
            dict(State="*i64", Mask="*i32", Result="*i64"),
            dict(D=width),
        )
        launch(make, [matrix[i * 30 : j * 30], mask[i:j]], 30, partial=True)
        launch(apply, [state[i:j], mask[i:j], out[i:j]], 30, partial=True)
    return output_copy(out.view(dimension, 30), sobolstate)
