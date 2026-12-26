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

"""Compose induced matrix norms from TLE row reductions."""

import torch

from .rows import _run, axes, output_copy


def _induced_order(rank, dims, order):
    if rank < 2 or len(dims) != 2:
        raise ValueError("a matrix norm needs two dimensions")
    axes(rank, dims)
    first, second = (i % rank for i in dims)
    if order in (float("inf"), -float("inf")):
        first, second = second, first
    elif order not in (1, -1):
        raise ValueError(f"invalid induced matrix norm {order!r}")
    return first, second, "max" if order > 0 else "min"


def linalg_matrix_norm(
    A, ord="fro", dim=(-2, -1), keepdim=False, dtype=None, *, out=None
):
    from ..ops.linalg_matrix_norm import linalg_matrix_norm as spectral

    if A.ndim < 2 or len(dim) != 2:
        raise ValueError("a matrix norm needs two dimensions")
    if ord in (2, -2, "nuc"):
        return spectral(A, ord, dim, keepdim, dtype=dtype, out=out)
    ty = dtype or A.dtype
    if not (A.dtype.is_floating_point and ty.is_floating_point):
        raise TypeError("expected real floating-point matrix operands")
    if torch.promote_types(ty, A.dtype) != ty:
        raise TypeError("matrix norm cannot narrow the input dtype")
    if out is not None and (out.dtype != ty or out.device != A.device):
        raise ValueError("the output must match the norm dtype and device")
    if ord == "fro":
        result = _run(A, "norm_2", dim, keepdim, dtype=ty)
    else:
        # Keep both axes until the last reduction. abs-sums along columns
        # and along rows are different for non-square and permuted inputs.
        first, second, op = _induced_order(A.ndim, dim, ord)
        sums = _run(A, "norm_1", first, True, dtype=ty)
        result = _run(sums, op, second, True)
        if not keepdim:
            result = result.squeeze((first, second))
    if out is not None and out.shape != result.shape:
        out.resize_(result.shape)
    return output_copy(result, out)


def linalg_norm(A, ord=None, dim=None, keepdim=False, *, dtype=None):
    from ..ops.linalg_norm import linalg_norm as vector

    if isinstance(dim, int):
        dim = (dim,)
    if (dim is not None and len(dim) == 2) or (dim is None and A.ndim == 2):
        return linalg_matrix_norm(
            A,
            "fro" if ord is None else ord,
            (-2, -1) if dim is None else dim,
            keepdim,
            dtype=dtype,
        )
    return vector(A, ord, dim, keepdim, dtype=dtype)
