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

"""One TLE adapter for PointwiseDynamicFunction bodies, including tuple results.

Every kernel calls the original JIT body with the original argument order.
All non-pointer inputs are compile-time specializations. Outputs follow the
input pointers so the same body can be lowered with a flat pointer ABI.
"""

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from .execution import check_device, chunks, launch, mode, triton_type
from .layout import copy_flat, materialize, overlap


@tl.core.builtin
def _bind_constants(args, cfg, positions, _semantic=None):
    # Assignment to a Triton tuple tensorizes scalars, including bool flags.
    # Restore only declared constexpr parameters at the callee boundary.
    positions = tl.core._unwrap_if_constexpr(positions)
    cfg = tl.core._unwrap_if_constexpr(cfg)
    values = list(args.values)
    for pos in positions:
        values[pos] = tl.constexpr(cfg[pos][1])
    return tuple(values)


@triton.jit
def pointwise_kernel(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    z0,
    z1,
    z2,
    N: tl.constexpr,
    B: tl.constexpr,
    BODY: tl.constexpr,
    CFG: tl.constexpr,
    RESULTS: tl.constexpr,
    STATIC: tl.constexpr,
    PREDICATES: tl.constexpr,
):
    lanes = tl.program_id(0) * B + tl.arange(0, B)
    pointers = (p0, p1, p2, p3, p4, p5, p6, p7, p8, p9)
    args = ()
    for pos in tl.static_range(len(CFG)):
        if tl.constexpr(CFG[pos][0]):
            data = tle.dsa.load(pointers[CFG[pos][1]] + lanes, lanes < N, 0)
            if tl.constexpr(CFG[pos][2]):
                args += (data != 0,)
            else:
                args += (data,)
        else:
            args += (tl.constexpr(CFG[pos][1]),)
    result = BODY(*_bind_constants(args, CFG, STATIC))
    if RESULTS == 1:
        if tl.constexpr(PREDICATES[0]):
            tle.dsa.store(z0 + lanes, (result != 0).to(tl.int8), mask=lanes < N)
        else:
            tle.dsa.store(z0 + lanes, result, mask=lanes < N)
    else:
        outputs = (z0, z1, z2)
        for j in tl.static_range(RESULTS):
            if tl.constexpr(PREDICATES[j]):
                tle.dsa.store(
                    outputs[j] + lanes, (result[j] != 0).to(tl.int8), mask=lanes < N
                )
            else:
                tle.dsa.store(outputs[j] + lanes, result[j], mask=lanes < N)


def specialize(body, inputs, outputs, count, width):
    """Build the exact ASTSource specialization used for native and Agent paths.

    Each input is (pointer, triton_dtype) or (scalar, value). Scalar dtypes
    are determined by the original JIT body. The ABI contains pointers only.
    """
    if not 1 <= len(outputs) <= 3:
        raise ValueError("expected 1 to 3 pointwise outputs")
    cfg = []
    signature = {}
    for is_tensor, arg in inputs:
        if is_tensor:
            cfg.append((True, len(signature), arg == "bool"))
            signature[f"p{len(signature)}"] = "*i8" if arg == "bool" else "*" + arg
        else:
            cfg.append((False, arg, False))
    if len(signature) > 10:
        raise ValueError("too many pointwise tensor operands")
    constants = {f"p{i}": None for i in range(len(signature), 10)}
    signature.update(
        {f"z{i}": "*i8" if t == "bool" else "*" + t for i, t in enumerate(outputs)}
    )
    constants.update({f"z{i}": None for i in range(len(outputs), 3)})
    constants.update(
        N=count,
        B=width,
        BODY=body,
        CFG=tuple(cfg),
        RESULTS=len(outputs),
        STATIC=tuple(body.constexprs),
        PREDICATES=tuple(t == "bool" for t in outputs),
    )
    return pointwise_kernel, signature, constants


def _name(view):
    return "bool" if view.dtype == torch.bool else triton_type(view.dtype)


def _select_body(op, results):
    if mode() == "agent" and "fp64" in results:
        # The generic Hermite wrapper selects a recurrence from the native
        # device capability. Preserve its input validation and promotion,
        # but select the double body when using software binary64.
        from flag_gems.ops.special_hermite_polynomial_he import (
            hermite_he_func,
            hermite_he_func_fp64,
            hermite_he_func_scalar_n,
            hermite_he_func_scalar_n_fp64,
            hermite_he_func_scalar_x,
            hermite_he_func_scalar_x_fp64,
        )

        for native, wide in (
            (hermite_he_func, hermite_he_func_fp64),
            (hermite_he_func_scalar_n, hermite_he_func_scalar_n_fp64),
            (hermite_he_func_scalar_x, hermite_he_func_scalar_x_fp64),
        ):
            if op is native:
                return wide._scalar_fn
    return op._scalar_fn


def execute(op, args, kwargs):
    """Consume the buffers prepared by the real FlagGems promotion and stride code."""
    if mode() == "off":
        return NotImplemented
    outputs = tuple(kwargs[f"out{i}"] for i in range(op.fx.num_outputs()))
    result = outputs[0] if len(outputs) == 1 else outputs
    check_device(
        [v.unwrap() for v in outputs]
        + [a.unwrap() for i, a in enumerate(args) if op.fx.is_tensor(i)]
    )
    n = outputs[0].numel()
    if n == 0:
        return result
    signature = []
    tensors = []
    for i, arg in enumerate(args):
        if op.fx.is_tensor(i):
            signature.append((True, _name(arg)))
            value, _ = materialize(arg)
            if any(overlap(value, other) for other in tensors):
                clone = torch.empty_like(value)
                copy_flat(value, clone)
                value = clone
            tensors.append(value)
        else:
            if type(arg) not in (int, float, bool, type(None)):
                raise TypeError(f"non-scalar argument {i} in pointwise specialization")
            signature.append((False, arg))
    dest, writeback = [], []
    for view in outputs:
        value, post = materialize(view, write=True)
        if any(overlap(value, other) for other in dest):
            raise ValueError("pointwise results cannot overlap")
        if any(overlap(value, other) for other in tensors):
            tmp = torch.empty_like(value)
            writeback.append(lambda tmp=tmp, value=value: copy_flat(tmp, value))
            value = tmp
        dest.append(value)
        if post is not None:
            writeback.append(post)
    if any(t.numel() != n for t in tensors + dest):
        raise ValueError("pointwise buffer extent mismatch")
    types = tuple(_name(v) for v in outputs)
    body = _select_body(op, types)
    width = 64
    for start, count, blocks in chunks(n, width):
        operands = [t.narrow(0, start, count) for t in tensors + dest]
        spec = specialize(body, signature, types, count, width)
        launch(spec, operands, blocks)
    for commit in writeback:
        commit()
    return result
