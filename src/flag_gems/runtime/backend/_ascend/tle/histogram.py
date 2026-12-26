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

"""Conserve UB space by traversing all 16-bit mode keys in ascending windows."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.mode import ModeFunction

from .execution import _count, bind
from .execution import mode as route
from .execution import specialization, triton_type
from .rows import output_copy, packed
from .short_mode import short_row


@triton.jit
def _first(X, V, POSITION, WIDTH: tl.constexpr, B: tl.constexpr):
    """Carry the first global occurrence over independent input tiles."""
    i = tl.arange(0, B)
    x = tl.load(X + i, i < WIDTH, other=0)
    v = tl.load(V)
    if X.dtype.element_ty.is_floating():
        x = x.to(tl.float32)
        v = v.to(tl.float32)
        eq = (x == v) | ((x != x) & (v != v))
    else:
        eq = x == v
    first = tl.min(tl.where(eq & (i < WIDTH), i, WIDTH), 0)
    old = tl.load(POSITION)
    base = tl.load(POSITION + 1)
    found = tl.where(first < WIDTH, base + first, old)
    tl.store(POSITION, tl.minimum(old, found))
    tl.store(POSITION + 1, base + WIDTH)


def _prepare(kernel, signature, const, args):
    compiled = specialization(kernel, signature, const, args, (1, 1, 1), scalars={})
    invoke = bind(compiled, [args[i] for i in compiled.argument_indices])

    def counted():
        invoke()
        _count("agent_launch")

    return counted


def mode_row(x, bins=128, width=32):
    """Process one nonempty contiguous 1-D row. All kernels use the same stream."""
    from ..ops.mode import _mode_histogram16, _mode_histogram16_select

    if (
        route() != "agent"
        or x.ndim != 1
        or not x.is_contiguous()
        or not 0 < x.numel() < 2**31
    ):
        raise ValueError("expected a nonempty contiguous row on the Agent IR route")
    if x.data_ptr() % 32:
        x = packed(x).view(-1)
    if x.dtype not in (torch.float16, torch.int16, torch.bfloat16):
        raise TypeError("expected a supported 16-bit mode dtype")
    if not 0 < bins < 65536 or 65536 % bins or width < 16 or width & (width - 1):
        raise ValueError("invalid histogram tiling")
    result = torch.empty((1,), device=x.device, dtype=x.dtype)
    pos = torch.tensor([x.numel(), 0], device=x.device, dtype=torch.int64)
    state = torch.zeros((3,), device=x.device, dtype=torch.int32)
    counts = torch.zeros((bins,), device=x.device, dtype=torch.int32)
    ty = "*" + triton_type(x.dtype)
    update = []
    locate = []
    for block in x.split(width):
        # Keep the true length for the last block and mask only the tail.
        n = block.numel()
        update.append(
            _prepare(
                _mode_histogram16.fn,
                dict(X=ty, H="*i32", STATE="*i32"),
                dict(M=1, N=n, B=width, BINS=bins),
                [block, counts, state],
            )
        )
        locate.append(
            _prepare(
                _first,
                dict(X=ty, V=ty, POSITION="*i64"),
                dict(WIDTH=n, B=width),
                [block, result, pos],
            )
        )
    select = _prepare(
        _mode_histogram16_select.fn,
        dict(H="*i32", V=ty, STATE="*i32"),
        dict(M=1, B=bins, BINS=bins),
        [counts, result, state],
    )
    # The winning value is carried in state. The selector also clears
    # the histogram, so later slices cannot inherit earlier counts.
    for _ in range(65536 // bins):
        for call in update:
            call()
        select()
    for call in locate:
        call()
    return result, pos[:1]


def mode(inp, dim=-1, keepdim=False):
    from ..ops.mode import ModeOut
    from ..ops.mode import mode as default

    if (
        route() != "agent"
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.int16)
        or inp.ndim == 0
        or inp.size(dim) < 256
    ):
        return default(inp, dim, keepdim)
    if torch.is_grad_enabled() and inp.requires_grad:
        return ModeOut(*_Mode.apply(inp, dim, keepdim))
    dim %= inp.ndim
    rows = inp.movedim(dim, -1)
    n = rows.shape[-1]
    values = torch.empty(rows.shape[:-1], device=inp.device, dtype=inp.dtype)
    indices = torch.empty_like(values, dtype=torch.int64)
    choose = short_row if n <= 1024 else mode_row
    for i, row in enumerate(rows.reshape(-1, n)):
        value, index = choose(packed(row).view(-1))
        output_copy(value, values.view(-1)[i : i + 1])
        output_copy(index, indices.view(-1)[i : i + 1])
    if keepdim:
        values = values.unsqueeze(dim)
        indices = indices.unsqueeze(dim)
    return ModeOut(values, indices)


class _Mode(ModeFunction):
    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        values, indices = mode(inp, dim, keepdim)
        ctx.save_for_backward(indices)
        ctx.dim = dim
        ctx.keepdim = keepdim
        ctx.sizes = tuple(inp.shape)
        ctx.mark_non_differentiable(indices)
        return values, indices
