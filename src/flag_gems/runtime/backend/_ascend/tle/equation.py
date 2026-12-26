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

"""Resolve einsum labels, broadcasting and repeated-index views without device work."""

from collections import Counter
from dataclasses import dataclass
from string import ascii_letters


@dataclass(frozen=True)
class Equation:
    inputs: tuple
    output: tuple
    sizes: dict


def _labels(raw):
    if isinstance(raw, str):
        items = raw.replace("...", "@")
        if any(c not in ascii_letters + "@" for c in items) or "@" in raw:
            raise ValueError("invalid einsum label")
        return tuple(Ellipsis if c == "@" else c for c in items)
    if any(i is not Ellipsis and (type(i) is not int or not 0 <= i < 52) for i in raw):
        raise ValueError("integer subscripts must be in [0, 52)")
    return tuple(raw)


def parse(equation, shapes):
    if isinstance(equation, str):
        lhs, arrow, rhs = "".join(equation.split()).partition("->")
        inputs = list(map(_labels, lhs.split(",")))
        output = _labels(rhs) if arrow else None
    else:
        operands, result = equation
        inputs = list(map(_labels, operands))
        output = _labels(result) if result is not None else None
    if not shapes or len(shapes) != len(inputs):
        raise ValueError("equation and operand count disagree")
    widths = []
    for labels, shape in zip(inputs, shapes):
        width = len(shape) - len(labels) + labels.count(Ellipsis)
        if labels.count(Ellipsis) > 1 or width < 0 or width and Ellipsis not in labels:
            raise ValueError("einsum rank mismatch")
        widths.append(width)

    # Negative integers are reserved for right-aligned ellipsis dimensions.
    def expand(labels, width):
        result = []
        for label in labels:
            if label is Ellipsis:
                result.extend(range(-width, 0))
            else:
                result.append(label)
        return tuple(result)

    inputs = tuple(expand(labels, w) for labels, w in zip(inputs, widths))
    counts = Counter(i for item in inputs for i in item)
    if output is None:
        singles = [
            k
            for k, v in counts.items()
            if v == 1 and not (isinstance(k, int) and k < 0)
        ]
        output = tuple(range(-max(widths), 0)) + tuple(sorted(singles))
    else:
        if output.count(Ellipsis) > 1:
            raise ValueError("repeated output ellipsis")
        output = expand(output, max(widths))
    if len(set(output)) != len(output) or not set(output) <= counts.keys():
        raise ValueError("output must contain unique labels from the inputs")
    sizes = {}
    for labels, shape in zip(inputs, shapes):
        local = {}
        for label, size in zip(labels, shape):
            if label in local and local[label] != size:
                raise ValueError("diagonal dimensions must agree")
            local[label] = size
            previous = sizes.get(label, 1)
            if previous != size and 1 not in (size, previous):
                raise ValueError("einsum operands do not broadcast")
            if size != 1 or label not in sizes:
                sizes[label] = size
    return Equation(inputs, output, sizes)


def diagonal(labels, shape, strides):
    """Collapse a repeated label to one index without copying tensor data."""
    dims, steps = {}, {}
    for label, size, stride in zip(labels, shape, strides):
        dims[label] = size
        steps[label] = steps.get(label, 0) + stride
    return tuple(dims), tuple(dims.values()), tuple(steps.values())


def pair(left, right, required):
    """Return visible batch, row, column, contracted and one-sided reduction labels."""
    common = set(left) & set(right)
    return (
        tuple(k for k in left if k in common and k in required),
        tuple(k for k in left if k not in common and k in required),
        tuple(k for k in right if k not in common and k in required),
        tuple(k for k in left if k in common and k not in required),
        tuple(k for k in left if k not in common and k not in required),
        tuple(k for k in right if k not in common and k not in required),
    )


def pairs(count, path):
    """Validate an optional flattened ATen contraction path before any launch."""
    if path is None:
        return [(0, 1)] * (count - 1)
    if len(path) != 2 * (count - 1):
        raise ValueError("expected two indices for every pair contraction")
    result = []
    for pos in range(0, len(path), 2):
        i, j = path[pos : pos + 2]
        if (
            type(i) is not int
            or type(j) is not int
            or not (0 <= i < count and 0 <= j < count and i != j)
        ):
            raise ValueError("invalid einsum contraction path")
        result.append((i, j))
        count -= 1
    return result
