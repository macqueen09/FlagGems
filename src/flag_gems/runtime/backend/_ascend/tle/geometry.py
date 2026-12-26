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

"""Validate spatial shapes without any tensor operations.

The patch matrix has rows (channel, kernel position) and columns (output
position). Transposed convolution is the adjoint of patch extraction. Keep
the original spatial sizes, including asymmetry from "same" padding.
"""

from dataclasses import dataclass
from math import prod
from operator import index


def vector(value, rank, *, minimum=0, default=None):
    if isinstance(value, (tuple, list)):
        if not value and default is not None:
            return default
        seq = tuple(map(index, value))
        if len(seq) == 1:
            seq = seq * rank
    else:
        seq = (index(value),) * rank
    if len(seq) != rank or any(x < minimum for x in seq):
        raise ValueError(f"expected {rank} dimensions >= {minimum}, got {seq}")
    return seq


@dataclass(frozen=True)
class Windows:
    image: tuple
    kernel: tuple
    output: tuple
    stride: tuple
    pad: tuple
    dilation: tuple

    def __post_init__(self):
        if len(self.image) not in (1, 2, 3) or any(
            len(t) != len(self.image)
            for t in (self.kernel, self.output, self.stride, self.pad, self.dilation)
        ):
            raise ValueError("expected one, two or three spatial axes")
        if min(self.image + self.output + self.kernel) <= 0:
            raise ValueError("spatial dimensions must be positive")
        if prod(self.image) >= 2**31 or prod(self.output) * prod(self.kernel) >= 2**31:
            raise OverflowError("spatial offset exceeds the int32 indexing domain")
        for n, m, k, s, p, d in zip(
            self.image,
            self.output,
            self.kernel,
            self.stride,
            self.pad,
            self.dilation,
            strict=True,
        ):
            if min(s, d) <= 0 or p < 0:
                raise ValueError("bad stride, dilation or padding")
            if max((m - 1) * s + (k - 1) * d + p, n + p + s) >= 2**31:
                raise OverflowError("spatial coordinates exceed int32")

    @property
    def volume(self):
        return prod(self.kernel)

    def constants(self):
        return dict(
            IMAGE=self.image,
            WINDOW=self.kernel,
            OUTPUT=self.output,
            STRIDE=self.stride,
            PAD=self.pad,
            DILATION=self.dilation,
            RANK=len(self.image),
            I=prod(self.image),
            Q=prod(self.output),
            V=self.volume,
        )


def windows(
    image,
    kernel,
    stride=1,
    padding=0,
    dilation=1,
    *,
    transpose=False,
    output_padding=0,
    ceil_mode=False,
    pooling=False,
):
    """Compute forward dimensions, or recover the image size for transpose."""
    rank = len(image)
    kernel = vector(kernel, rank, minimum=1)
    stride = vector(stride, rank, minimum=1, default=kernel if pooling else None)
    dilation = vector(dilation, rank, minimum=1)
    extra = vector(output_padding, rank)
    total = tuple((k - 1) * d for k, d in zip(kernel, dilation, strict=True))
    if isinstance(padding, str):
        if (
            padding == "same"
            and not transpose
            and not pooling
            and all(s == 1 for s in stride)
        ):
            return Windows(
                tuple(image),
                kernel,
                tuple(image),
                stride,
                tuple(t // 2 for t in total),
                dilation,
            )
        if padding != "valid":
            raise ValueError("unsupported convolution padding mode/stride combination")
        padding = 0
    pad = vector(padding, rank)
    result = []
    for n, k, s, p, d, span, op in zip(
        image, kernel, stride, pad, dilation, total, extra, strict=True
    ):
        if pooling and p > k // 2:
            raise ValueError("pooling padding is larger than half the kernel")
        if transpose:
            if op >= max(s, d):
                raise ValueError(
                    "output padding must be smaller than stride or dilation"
                )
            result.append((n - 1) * s - 2 * p + span + 1 + op)
        else:
            if op:
                raise ValueError("output_padding requires a transposed convolution")
            count = (n + 2 * p - span - 1 + (s - 1 if ceil_mode else 0)) // s + 1
            # A ceil-mode window may run past the end, but may not start
            # entirely inside the right padding region.
            if ceil_mode and (count - 1) * s >= n + p:
                count -= 1
            result.append(count)
    x, y = tuple(image), tuple(result)
    return Windows(
        y if transpose else x, kernel, x if transpose else y, stride, pad, dilation
    )


def adaptive(image, output_size):
    rank = len(image)
    output = vector(output_size, rank, minimum=1)
    if any(n * m + max(n, m) >= 2**31 for n, m in zip(image, output, strict=True)):
        raise OverflowError("adaptive coordinates exceed int32")
    unit = (1,) * rank
    # ceil((q+1) * n/m) - floor(q * n/m) <= ceil(n/m) + 1.
    kernel = tuple(
        (n + m - 1) // m + int(n % m != 0) for n, m in zip(image, output, strict=True)
    )
    return Windows(tuple(image), kernel, output, unit, (0,) * rank, unit)
