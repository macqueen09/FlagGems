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

"""Split a strided view into aligned, independently bounded transfers."""

from math import prod


def contiguous_strides(shape):
    pitch = 1
    strides = []
    for n in reversed(shape):
        strides.append(pitch)
        pitch *= n
    return tuple(reversed(strides))


def _range(base, dims, strides, alignment):
    lo = hi = base
    for n, step in zip(dims, strides):
        offset = (n - 1) * step
        lo += min(0, offset)
        hi += max(0, offset)
    if lo < 0:
        raise ValueError("transfer outside the physical buffer")
    aligned = lo - lo % alignment
    return aligned, hi - aligned + 1, base - aligned


def partitions(shape, strides, offset, element_size, *, tile=2048, budget=32768):
    """Return logical shape and aligned physical/dense windows for each tile.

    A window is a triple (first element, span, offset of its logical origin).
    Both the user view and dense scratch use the same base alignment. Split
    the axis contributing the largest stride span, avoiding a per-element
    transfer for ordinary transposes, broadcasts and strided slices.
    """
    if (
        element_size not in (1, 2, 4, 8)
        or len(strides) != len(shape)
        or any(n <= 0 for n in shape)
        or tile < 1
        or budget < 64
    ):
        raise ValueError("invalid tile geometry")
    alignment = 32 // element_size
    dense = contiguous_strides(shape)
    pending = [(tuple(shape), offset, 0)]
    while pending:
        dims, pos, target = pending.pop()
        source = _range(pos, dims, strides, alignment)
        scratch = _range(target, dims, dense, alignment)
        if prod(dims) <= tile and (source[1] + scratch[1]) * element_size <= budget:
            yield dims, source, scratch
            continue
        axis = max(
            range(len(dims)),
            key=lambda j: (dims[j] - 1) * max(abs(strides[j]), dense[j]),
        )
        if dims[axis] < 2:
            raise ValueError("an aligned element exceeds the transfer budget")
        step = dims[axis] // 2
        if step >= 2 * alignment:
            step -= step % alignment
        first = dims[:axis] + (step,) + dims[axis + 1 :]
        rest = dims[:axis] + (dims[axis] - step,) + dims[axis + 1 :]
        pending.append((rest, pos + strides[axis] * step, target + dense[axis] * step))
        pending.append((first, pos, target))
