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

"""TLE matrix and einsum decompositions for the Ascend backend.

Use the Cube schedule only for eligible, aligned matrix panels. The AIV
kernel keeps FP32 products and partial sums for FP32 and ragged operands.
All indexing, output writes and arithmetic beyond views are performed on the NPU.
"""

from itertools import product
from math import prod

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from . import equation
from .execution import check_device, launch, triton_type
from .rows import _run, output_copy, packed

_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


@triton.jit
def _contract(
    a,
    b,
    c,
    K: tl.constexpr,
    N: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    INTEGER: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BN)
    if K == 1:
        x = tle.dsa.load(a + row)
        y = tle.dsa.load(b + col, col < N, 0)
        if INTEGER:
            value = x.to(tl.int32) * y.to(tl.int32)
        else:
            value = x.to(tl.float32) * y.to(tl.float32)
    else:
        k = tl.arange(0, BK)
        # Materialize the singleton dimension before UB staging. Expanding
        # tile.to_tensor afterwards loses its address space in CANN 9.0.
        x = tle.dsa.load(a + row * K + k[:, None], k[:, None] < K, 0)
        offset = k[:, None] * N + col[None, :]
        y = tle.dsa.load(b + offset, (k[:, None] < K) & (col[None, :] < N), 0)
        if INTEGER:
            value = tl.sum(x.to(tl.int32) * y.to(tl.int32), axis=0)
        else:
            value = tl.sum(x.to(tl.float32) * y.to(tl.float32), axis=0)
    tle.dsa.store(c + row * N + col, value, col < N)


@triton.jit
def _zero(out, N: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0) * B + tl.arange(0, B)
    tle.dsa.store(out + index, tl.full((B,), 0, out.dtype.element_ty), index < N)


def _zeros(shape, like, dtype=None):
    from .execution import chunks

    result = torch.empty(shape, dtype=dtype or like.dtype, device=like.device)
    for start, length, blocks in chunks(result.numel(), 128):
        spec = (_zero, {"out": "*" + triton_type(result.dtype)}, dict(N=length, B=128))
        launch(spec, [result.view(-1).narrow(0, start, length)], blocks)
    return result


def _cube_eligible(dtype, m, k, n):
    if dtype not in (torch.float16, torch.bfloat16, torch.int8):
        return False
    unit = 32 if dtype == torch.int8 else 16
    if min(m, n) < 16 or k < unit or n % unit or any(v & (v - 1) for v in (m, k, n)):
        return False
    return max(m, n) * k * dtype.itemsize <= 64 * 1024 and m * n * 4 <= 128 * 1024


@triton.jit
def _epilogue(
    x,
    y,
    out,
    N: tl.constexpr,
    B: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    ACTIVATION: tl.constexpr,
    INTEGER: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N
    data = tle.dsa.load(x + i, valid, 0)
    if INTEGER:
        value = data
        if y is not None:
            value += tle.dsa.load(y + i, valid, 0)
    else:
        if ALPHA == 0:
            value = tl.full((B,), 0.0, tl.float32)
        else:
            value = data.to(tl.float32) * ALPHA
        if y is not None:
            value += tle.dsa.load(y + i, valid, 0).to(tl.float32) * BETA
        if ACTIVATION == "relu":
            value = tl.where(value < 0.0, 0.0, value)
        elif ACTIVATION == "gelu":
            value = 0.5 * value * (1.0 + tl.erf(value * 0.7071067811865476))
    tle.dsa.store(out + i, value, valid)


def _combine(x, y=None, *, alpha=1.0, beta=1.0, dtype=None, activation=""):
    from .execution import chunks
    from .rows import independent

    # A zero beta must not read an uninitialised bias or propagate its NaNs.
    check_device([x] if y is None else [x, y])
    if y is not None:
        y = y.expand(x.shape)
    if beta == 0:
        y = None
    if activation not in ("", "relu", "gelu"):
        raise ValueError("unsupported matrix epilogue")
    dtype = dtype or x.dtype
    if y is None and alpha == 1 and dtype == x.dtype and not activation:
        return x
    result = torch.empty(x.numel(), device=x.device, dtype=dtype)
    signature = dict(x="*" + triton_type(x.dtype))
    buffers = [packed(x)]
    constants = dict(
        ALPHA=float(alpha),
        BETA=float(beta),
        ACTIVATION=activation,
        INTEGER=dtype == torch.int32,
    )
    if y is None:
        constants["y"] = None
    else:
        buffers.append(independent(packed(y), buffers))
        signature["y"] = "*" + triton_type(y.dtype)
    signature["out"] = "*" + triton_type(dtype)
    buffers.append(result)
    for start, length, blocks in chunks(result.numel(), 128):
        operands = [v.narrow(0, start, length) for v in buffers]
        launch(
            (_epilogue, signature, dict(constants, N=length, B=128)), operands, blocks
        )
    return result.view(x.shape)


def _panels(left, right, dtype):
    """Tile both contraction axes. Round low-precision outputs once, after K."""
    m, k = left.shape
    n = right.size(1)
    scratch = torch.int32 if dtype == torch.int32 else torch.float32
    result = torch.empty((m, n), device=left.device, dtype=dtype)
    for col in range(0, n, 32):
        width = min(32, n - col)
        # Favor panel widths for which the right operand fits in one tile.
        depth = min(256, 2048 // max(8, triton.next_power_of_2(width)))
        total = None
        for base in range(0, k, depth):
            a = left[:, base : base + depth]
            b = right[base : base + depth, col : col + width]
            part = _multiply(a, b, scratch)
            total = part if total is None else _combine(total, part)
        output_copy(_combine(total, dtype=dtype), result[:, col : col + width])
    return result


def _multiply(left, right, dtype):
    m, k = left.shape
    _, n = right.shape
    ty = "*" + triton_type(left.dtype)
    signature = dict(a=ty, b=ty, c="*" + triton_type(dtype))
    if not (m and n and k):
        return _zeros((m, n), left, dtype)
    cube_ok = _cube_eligible(left.dtype, m, k, n)
    bk = triton.next_power_of_2(k)
    bn = max(8, triton.next_power_of_2(n))
    if not cube_ok and bk * bn > 2048:
        return _panels(left, right, dtype)
    a, b = packed(left), packed(right)
    result = torch.empty((m, n), device=left.device, dtype=dtype)
    if cube_ok:
        from triton.experimental.tle.agent.kernels import matmul as cube

        cfg = dict(M=m, N=n, K=k, BK=min(k, 64))
        launch((cube, signature, cfg), (a.view(m, k), b.view(k, n), result), 1)
        return result
    cfg = dict(K=k, N=n, BK=bk, BN=bn, INTEGER=left.dtype == torch.int8)
    # Use a multiple of 32 rows so every sublaunch is aligned, including INT8.
    for start in range(0, m, 32):
        r = min(m - start, 32)
        operands = (
            a.narrow(0, start * k, r * k),
            b,
            result.narrow(0, start, r).view(-1),
        )
        launch((_contract, signature, cfg), operands, r)
    return result


def _batch(left, right, *, integer=False, accumulate=False):
    check_device([left, right])
    if left.dtype != right.dtype or left.dtype not in (
        (torch.int8,) if integer else _FLOATS
    ):
        raise TypeError("matrix operand types must agree")
    if min(left.ndim, right.ndim) < 2 or left.shape[-1] != right.shape[-2]:
        raise ValueError("incompatible matrix dimensions")
    dtype = torch.int32 if integer else torch.float32 if accumulate else left.dtype
    batch = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    m, k = left.shape[-2:]
    n = right.shape[-1]
    if not batch:
        return _multiply(left, right, dtype)
    left = left.expand(*batch, m, k)
    right = right.expand(*batch, k, n)
    out = torch.empty((*batch, m, n), device=left.device, dtype=dtype)
    for idx in product(*(range(s) for s in batch)):
        output_copy(_multiply(left[idx], right[idx], dtype), out[idx])
    return out


def mm(a, b):
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("mm requires two matrices")
    return _batch(a, b)


def int_mm(self, mat2):
    if self.ndim != 2 or mat2.ndim != 2 or mat2.shape[0] == 0:
        raise ValueError("int_mm requires two matrices with a positive K dimension")
    return _batch(self, mat2, integer=True)


def bmm(A, B):
    if A.ndim != 3 or B.ndim != 3 or A.size(0) != B.size(0):
        raise ValueError("bmm requires two equal batches of matrices")
    return _batch(A, B)


def _ends(offs, size, count):
    if offs is None or offs.dtype != torch.int32 or offs.ndim != 1:
        raise ValueError("expected a vector of int32 cumulative group ends")
    if count is not None and offs.numel() != count:
        raise ValueError("group count and offsets disagree")
    # Eager scheduling synchronizes only this small metadata vector. Never use
    # an unvalidated device index as a slice end or an output address.
    if getattr(torch.npu, "is_current_stream_capturing", lambda: False)():
        raise RuntimeError("dynamic grouped matrix offsets require eager execution")
    ends = [0, *offs.tolist()]
    if ends[-1] != size or any(x > y for x, y in zip(ends, ends[1:])):
        raise ValueError("offsets must be nondecreasing and cover the partitioned axis")
    return list(zip(ends, ends[1:]))


def group_mm(A, B, offs=None, bias=None, out_dtype=None):
    """Grouped product with row, column, reduction or batch partitions."""
    check_device([A, B] if offs is None else [A, B, offs])
    if A.ndim not in (2, 3) or B.ndim not in (2, 3) or A.size(-1) != B.size(-2):
        raise ValueError("incompatible grouped matrix dimensions")
    if A.dtype not in _FLOATS or A.dtype != B.dtype or out_dtype not in (None, A.dtype):
        raise TypeError("expected matching grouped matrix types")
    if bias is not None:
        raise ValueError("grouped matrix bias is unsupported")
    if A.ndim == B.ndim == 3:
        if offs is not None:
            raise ValueError("batched grouped matrix product requires no offsets")
        return bmm(A, B)
    m, k = A.shape[-2:]
    n = B.size(-1)
    if A.ndim == B.ndim:
        spans = _ends(offs, k, None)
        result = A.new_empty((len(spans), m, n))
        for i, (start, end) in enumerate(spans):
            output_copy(mm(A[:, start:end], B[start:end]), result[i])
    elif A.ndim == 2:
        spans = _ends(offs, m, B.size(0))
        result = A.new_empty((m, n))
        for i, (start, end) in enumerate(spans):
            if end != start:
                output_copy(mm(A[start:end], B[i]), result[start:end])
    else:
        spans = _ends(offs, n, A.size(0))
        result = A.new_empty((m, n))
        for i, (start, end) in enumerate(spans):
            if end != start:
                output_copy(mm(A[i], B[:, start:end]), result[:, start:end])
    return result


def grouped_mm_backward(grad_output, mat1, mat2, offs=None):
    """Support the FlagGems ragged-row and uniform backward contracts."""
    check_device([grad_output, mat1, mat2])
    if mat2.ndim != 3 or mat1.ndim != (2 if offs is not None else 3):
        raise ValueError("expected row groups or uniformly batched inputs")
    if (
        mat1.size(-1) != mat2.size(-2)
        or grad_output.shape != (*mat1.shape[:-1], mat2.size(-1))
        or mat1.dtype != grad_output.dtype
        or grad_output.dtype != torch.bfloat16
    ):
        raise ValueError("invalid grouped matrix gradient shape or dtype")
    grad_a = group_mm(grad_output, mat2.transpose(-1, -2), offs)
    grad_b = group_mm(mat1.transpose(-1, -2), grad_output, offs)
    return grad_a, grad_b


def matmul(a, b):
    la = a.ndim == 1
    rb = b.ndim == 1
    result = _batch(a.unsqueeze(0) if la else a, b.unsqueeze(-1) if rb else b)
    if la:
        result = result.squeeze(-2)
    return result.squeeze(-1) if rb else result


def dot(self, tensor):
    if self.ndim != 1 or tensor.ndim != 1:
        raise ValueError("dot requires vectors")
    return matmul(self, tensor)


def outer(inp, vec2):
    if inp.ndim != 1 or vec2.ndim != 1:
        raise ValueError("outer requires vectors")
    return mm(inp[:, None], vec2[None, :])


def mv(self, vec):
    if self.ndim != 2 or vec.ndim != 1:
        raise ValueError("mv requires a matrix and a vector")
    return matmul(self, vec)


def mm_out(a, b, *, out):
    return output_copy(mm(a, b), out)


def int_mm_out(self, mat2, *, out):
    return output_copy(int_mm(self, mat2), out)


def bmm_out(A, B, out):
    return output_copy(bmm(A, B), out)


def matmul_out(a, b, *, out):
    return output_copy(matmul(a, b), out)


def _reduce(labels, tensor, remove):
    if not remove:
        return labels, tensor
    axes = tuple(labels.index(k) for k in remove)
    keep = tuple(k for k in labels if k not in remove)
    if any(tensor.size(i) == 0 for i in axes):
        return keep, _zeros(tuple(tensor.size(labels.index(k)) for k in keep), tensor)
    if not keep and tensor.numel() > 4096:
        values = packed(tensor)
        while values.numel() > 4096:
            count = values.numel()
            size = min(2048, count)
            while size > 1 and count % size:
                size -= 1
            if size == 1:
                break
            values = _run(values.view(-1, size), "sum", -1, dtype=torch.float32)
        return keep, _run(values, "sum", dtype=tensor.dtype)
    return keep, _run(tensor, "sum", axes)


def _arrange(labels, tensor, order, sizes):
    if labels != order:
        tensor = tensor.permute(tuple(labels.index(k) for k in order))
    shape = tuple(sizes[k] for k in order)
    if tuple(tensor.shape) != shape:
        tensor = tensor.expand(shape)
    return tensor


def _pair(left, right, keep, sizes):
    la, a = left
    lb, b = right
    batch, rows, cols, reduce, drop_a, drop_b = equation.pair(la, lb, keep)
    la, a = _reduce(la, a, drop_a)
    lb, b = _reduce(lb, b, drop_b)
    a = _arrange(la, a, batch + rows + reduce, sizes)
    b = _arrange(lb, b, batch + reduce + cols, sizes)
    batch_shape = tuple(sizes[k] for k in batch)
    result = batch + rows + cols
    m, k, n = (prod(sizes[key] for key in part) for part in (rows, reduce, cols))
    if not (m and k and n and prod(batch_shape)):
        return result, _zeros(tuple(sizes[key] for key in result), a)
    a = packed(a).view(*batch_shape, m, k)
    b = packed(b).view(*batch_shape, k, n)
    value = _batch(a, b)
    return result, value.view(tuple(sizes[key] for key in result))


def einsum(*args, path=None):
    """Support string and sublist equations including ellipses and diagonals."""
    if len(args) < 2:
        raise ValueError("einsum requires a specification and operands")
    if isinstance(args[0], str):
        spec = args[0]
        operands = (
            args[1]
            if len(args) == 2 and isinstance(args[1], (list, tuple))
            else args[1:]
        )
    else:
        count = len(args) // 2
        spec = (args[1 : 2 * count : 2], args[-1] if len(args) % 2 else None)
        operands = args[: 2 * count : 2]
    check_device(operands)
    if operands[0].dtype not in _FLOATS or any(
        t.dtype != operands[0].dtype for t in operands
    ):
        raise TypeError("einsum requires matching floating point operands")
    eq = equation.parse(spec, [t.shape for t in operands])
    pending = []
    for labels, tensor in zip(eq.inputs, operands):
        keys, shape, steps = equation.diagonal(labels, tensor.shape, tensor.stride())
        if keys != labels:
            tensor = tensor.as_strided(shape, steps)
        pending.append((keys, tensor))
    for left, right in equation.pairs(len(pending), path):
        lhs, rhs = pending[left], pending[right]
        for pos in sorted((left, right), reverse=True):
            pending.pop(pos)
        required = set(eq.output).union(*(labels for labels, _ in pending))
        pair = _pair(lhs, rhs, required, eq.sizes)
        if path is None:
            pending.insert(0, pair)
        else:
            pending.append(pair)
    (value,) = pending
    labels, result = _reduce(*value, set(value[0]) - set(eq.output))
    return _arrange(labels, result, eq.output, eq.sizes)


def _product(kind, left, right):
    if kind == "addmv":
        if left.ndim != 2 or right.ndim != 1:
            raise ValueError("addmv expects a matrix and a vector")
        return _batch(left, right[:, None], accumulate=True).squeeze(-1)
    if kind == "addr":
        if left.ndim != 1 or right.ndim != 1:
            raise ValueError("addr expects two vectors")
        return _batch(left[:, None], right[None, :], accumulate=True)
    if kind in ("baddbmm", "addbmm"):
        if left.ndim != 3 or right.ndim != 3 or left.size(0) != right.size(0):
            raise ValueError("mismatched batch dimensions")
        product = _batch(left, right, accumulate=True)
        if kind == "addbmm":
            if left.size(0) == 0:
                return _zeros(product.shape[1:], left, torch.float32)
            return _run(product, "sum", 0)
        return product
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("addmm expects two matrices")
    return _batch(left, right, accumulate=True)


def _matrix_sum(kind, inplace=False):
    def execute(
        bias, left, right, out_dtype=None, *, beta=1, alpha=1, out=None, use_gelu=False
    ):
        dtype = out_dtype or left.dtype
        if dtype not in (left.dtype, torch.float32) or bias.dtype not in (
            left.dtype,
            dtype,
        ):
            raise TypeError("incompatible matrix bias or output dtype")
        if inplace:
            out = bias
        activation = ""
        if kind == "_addmm_activation":
            activation = "gelu" if use_gelu else "relu"
        product = _product(kind, left, right)
        result = _combine(
            product, bias, alpha=alpha, beta=beta, dtype=dtype, activation=activation
        )
        return output_copy(result, out)

    return execute


def linear(input, weight, bias=None):
    if not input.ndim or weight.ndim != 2 or input.size(-1) != weight.size(1):
        raise ValueError("linear expects a final feature dimension matching weight")
    if bias is not None and bias.dtype != input.dtype:
        raise TypeError("linear bias dtype mismatch")
    x = packed(input).view(prod(input.shape[:-1]), input.size(-1))
    y = _batch(x, weight.T, accumulate=True)
    z = _combine(y, bias, dtype=input.dtype)
    return z.view(*input.shape[:-1], weight.size(0))


def linear_backward(input, grad_output, weight, output_mask):
    if (
        not input.ndim
        or weight.ndim != 2
        or input.size(-1) != weight.size(1)
        or grad_output.shape != (*input.shape[:-1], weight.size(0))
        or len(output_mask) != 3
    ):
        raise ValueError("invalid linear backward shapes")
    rows = prod(input.shape[:-1])
    grad = packed(grad_output).view(rows, weight.size(0))
    dx = dw = db = None
    if output_mask[0]:
        dx = mm(grad, weight).view(input.shape)
    if output_mask[1]:
        dw = mm(grad.T, packed(input).view(rows, input.size(-1)))
    if output_mask[2]:
        db = _run(grad, "sum", 0) if rows else _zeros((weight.size(0),), grad)
    return dx, dw, db


def implementations():
    result = dict(
        mm=mm,
        mm_out=mm_out,
        group_mm=group_mm,
        grouped_mm_backward=grouped_mm_backward,
        int_mm=int_mm,
        int_mm_out=int_mm_out,
        bmm=bmm,
        bmm_out=bmm_out,
        matmul=matmul,
        matmul_out=matmul_out,
        mv=mv,
        outer=outer,
        dot=dot,
        linear=linear,
        linear_backward=linear_backward,
    )
    for kind in ("addmm", "addbmm", "baddbmm", "addr", "addmv", "_addmm_activation"):
        result[kind] = result[kind + "_out"] = _matrix_sum(kind)
        if kind != "_addmm_activation":
            result[kind + "_"] = _matrix_sum(kind, True)
    result["addmm_dtype"] = result["addmm_dtype_out"] = _matrix_sum("addmm")
    return result
