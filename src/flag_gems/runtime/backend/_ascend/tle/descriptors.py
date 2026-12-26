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

"""Bind the tensor objects backing a pointer table, before device address packing."""

from itertools import accumulate

import torch
import triton

from .execution import _count, bind, check_device, mode, specialization, triton_type


def run_row(kernel, signature, constants, grid, inputs, scalars, *, index, row, fields):
    """Bind one list element using its original grid coordinates.

    inputs contains the normal pointer operands in signature order. Replace
    the table by the first named field and append other named fields in
    order. Each launch compiles from the original FlagGems kernel. No raw
    address or pointer array is accepted as a descriptor value.
    """
    if mode() != "agent":
        raise RuntimeError("direct descriptors require the Agent IR route")
    descriptor = dict(index=index, row=list(row), fields=list(fields))
    if any(not t.is_contiguous() for t in inputs):
        raise ValueError("descriptor operands need contiguous backing storage")
    flat = [t.view(-1) for t in inputs]
    compiled = specialization(
        kernel, signature, constants, flat, grid, scalars=scalars, descriptor=descriptor
    )
    bind(compiled, [flat[i] for i in compiled.argument_indices])()
    _count("agent_launch")
    _count("descriptor_row")


def block_diag(*tensors):
    """Split the list axis before passing the actual tensors to the launcher."""
    from ..ops.block_diag import _uniform_copy_kernel, _varlen_copy_kernel
    from ..ops.block_diag import block_diag as ordinary
    from .foreach import _call, _zero
    from .rows import output_copy, packed

    if mode() != "agent":
        return ordinary(*tensors)
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tuple(tensors[0])
    if not tensors:
        return ordinary(*tensors)
    check_device(tensors)
    shapes = []
    target = tensors[0].dtype
    for x in tensors:
        if x.ndim > 2:
            raise ValueError("block_diag expects tensors of rank at most two")
        shapes.append((1,) * (2 - x.ndim) + tuple(x.shape))
        target = torch.promote_types(target, x.dtype)
    m, n = map(sum, zip(*shapes))
    empty = torch.empty((m, n), device=tensors[0].device, dtype=target)
    if not empty.numel():
        return empty
    result = _call(_zero, (empty,), (0, "NO_OPMATH"))
    same = len(set(shapes)) == 1
    # The descriptor projects just the address table. Other loads keep
    # pid_blk, so metadata vectors must retain their complete row extent.
    metadata = []
    stage = result.numel() <= 256 and len(tensors) <= 64
    if not same and stage:
        heights, widths = zip(*shapes)
        offsets = [list(accumulate(axis, initial=0))[:-1] for axis in (heights, widths)]
        metadata = [
            torch.tensor(axis, dtype=torch.int32, device=result.device)
            for axis in (*offsets, heights, widths)
        ]
    ty = "*" + triton_type(target)
    row_offset = col_offset = 0
    for i, (x, (rows, cols)) in enumerate(zip(tensors, shapes)):
        size = rows * cols
        if size:
            value = packed(x.to(target)).view(rows, cols)
            if not stage or size > 32:
                # Avoid staging a large destination once per list entry.
                output_copy(
                    value,
                    result[
                        row_offset : row_offset + rows, col_offset : col_offset + cols
                    ],
                )
            else:
                common = dict(out_ptr=ty, ptrs="*i64")
                if same:
                    fn = _uniform_copy_kernel
                    common.update(
                        dict.fromkeys(
                            ["total_cols", "block_rows", "block_cols", "block_numel"],
                            "i32",
                        )
                    )
                    scalar = {2: n, 3: rows, 4: cols, 5: size}
                else:
                    fn = _varlen_copy_kernel
                    common.update(
                        dict.fromkeys(
                            ["row_off_ptr", "col_off_ptr", "rows_ptr", "cols_ptr"],
                            "*i32",
                        )
                    )
                    common.update(total_cols="i32")
                    scalar = {6: n}
                table = [None] * len(tensors)
                table[i] = "source"
                run_row(
                    fn,
                    common,
                    dict(BLOCK=triton.next_power_of_2(size)),
                    (1, 1, 1),
                    [result, value, *metadata],
                    scalar,
                    index=1,
                    row=(1, i, len(tensors)),
                    fields=table,
                )
        row_offset += rows
        col_offset += cols
    return result
