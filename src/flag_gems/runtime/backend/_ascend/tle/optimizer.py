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

"""Bind fused optimizer rows to actual, independently bounded tensor storage."""

import torch
import triton
import triton.language as tl

from .execution import _count, bind, check_device, mode, specialization, triton_type
from .rows import output_copy, packed


def _pieces(values, tile):
    length = values[0].numel()
    flat = [x.view(-1) for x in values]
    for offset in range(0, length, tile):
        size = min(tile, length - offset)
        yield [v.narrow(0, offset, size) for v in flat]


def _unique(tensors):
    spans = sorted(
        (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
        for t in tensors
        if t.numel()
    )
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError(
            "SGD requires distinct parameter, gradient and momentum storage"
        )


def step(
    kernel,
    params,
    grads,
    momentum_buffers,
    lr,
    grad_scale,
    found_inf,
    weight_decay,
    momentum,
    dampening,
    nesterov,
    maximize,
    first,
):
    """Specialize all shapes before committing the first optimizer update."""
    if mode() != "agent":
        return False
    use_lr = isinstance(lr, torch.Tensor)
    scalars = [
        x for x in (grad_scale, found_inf, lr if use_lr else None) if x is not None
    ]
    if any(x.numel() != 1 or not x.is_floating_point() for x in scalars):
        raise ValueError("expected scalar learning rate and AMP arguments")
    buffers = list(momentum_buffers) if momentum > 0 else []
    data = [*params, *grads, *buffers]
    check_device(data + scalars)
    _unique(data)
    dtype = params[0].dtype
    elem = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
        torch.float64: tl.float64,
    }[dtype]
    tile = 64 if dtype == torch.float64 else 512
    extras = [
        packed(x) if x is not None else None
        for x in (grad_scale, found_inf, lr if use_lr else None)
    ]
    jobs = []
    copies = []
    for i, param in enumerate(params):
        if not param.numel():
            continue
        values = [param, grads[i]]
        if buffers:
            values.append(buffers[i])
        dense = [packed(x) for x in values]
        for j, (tmp, original) in enumerate(zip(dense, values, strict=True)):
            if tmp.data_ptr() != original.data_ptr() and (
                j != 1 or grad_scale is not None
            ):
                copies.append((tmp.view(original.shape), original))
        for chunk in _pieces(dense, tile):
            x, grad = chunk[:2]
            buf = chunk[2] if buffers else x
            scale, flag, rate = (item if item is not None else x for item in extras)
            tensors = [x, grad, buf, scale, flag, rate]
            n = x.numel()
            ty = "*" + triton_type(dtype)
            signature = dict(
                param_ptrs=ty,
                grad_ptrs=ty,
                momentum_ptrs=ty,
                block_offset="i32",
                numel="i32",
                grad_scale_ptr="*" + triton_type(scale.dtype),
                found_inf_ptr="*" + triton_type(flag.dtype),
                lr_ptr="*" + triton_type(rate.dtype),
                n_tensors="i32",
                lr_scalar="fp64",
            )
            constants = dict(
                BLOCK_SIZE=max(16, triton.next_power_of_2(n)),
                ACC_DTYPE=tl.float64 if dtype == torch.float64 else tl.float32,
                OUT_DTYPE=elem,
                LR_IS_TENSOR=use_lr,
                weight_decay=weight_decay,
                momentum=momentum,
                dampening=dampening,
                nesterov=nesterov,
                maximize=maximize,
                is_first_step=first,
                has_grad_scale=grad_scale is not None,
                has_found_inf=found_inf is not None,
                DIRECT_TENSOR=True,
            )
            compiled = specialization(
                kernel,
                signature,
                constants,
                tensors,
                1,
                scalars={3: 0, 4: n, 8: 1, 9: 0.0 if use_lr else lr},
            )
            jobs.append(bind(compiled, [tensors[j] for j in compiled.argument_indices]))
    for job in jobs:
        job()
        _count("agent_launch")
    for tmp, out in copies:
        output_copy(tmp, out)
    return True
