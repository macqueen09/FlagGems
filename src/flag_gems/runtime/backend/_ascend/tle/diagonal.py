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

"""Build the diagonal through bounded zero-fill and strided TLE copies."""

import torch

from .contraction import _zeros
from .execution import check_device
from .rows import output_copy, packed


def _words(tensor):
    # Diagonal placement is a byte-preserving copy, including NaN payloads.
    dtype = {torch.bool: torch.int8, torch.float64: torch.int64}.get(tensor.dtype)
    return tensor if dtype is None else tensor.view(dtype)


def _diagonal(tensor, count, offset):
    # A diagonal starts to the right of, or below, the first matrix entry.
    pos = tensor.storage_offset()
    if count:
        pos += max(offset, 0) * tensor.stride(1) + max(-offset, 0) * tensor.stride(0)
    return tensor.as_strided((count,), (sum(tensor.stride()),), pos)


class _Diagflat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, offset):
        ctx.shape = tuple(input.shape)
        ctx.count, ctx.offset = input.numel(), offset
        extent = ctx.count + abs(offset)
        words = _words(input)
        out = _zeros((extent, extent), words)
        if ctx.count:
            output_copy(packed(words), _diagonal(out, ctx.count, offset))
        return out if words.dtype == input.dtype else out.view(input.dtype)

    @staticmethod
    def backward(ctx, grad):
        words = _words(grad)
        selected = packed(_diagonal(words, ctx.count, ctx.offset))
        if words.dtype != grad.dtype:
            selected = selected.view(grad.dtype)
        return selected.view(ctx.shape), None


def diagflat(self, offset=0):
    if not isinstance(self, torch.Tensor):
        raise TypeError("expected a tensor")
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError("expected an integer offset")
    check_device([self])
    return _Diagflat.apply(self, offset)
