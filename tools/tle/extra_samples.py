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

"""Public constructors, data movement, reductions and small dense systems."""

import torch


def extra_sample(key, seed, x, y, rand):
    name, _, kind = key.partition(".")
    other = seed != 23
    if name in ("cat", "concat", "concatenate"):
        return [[x, rand(3, 13) if other else rand(5, 7)], 0 if other else 1], {}
    if name in ("vstack", "dstack"):
        return [[x, y]], {}
    if name in ("clone", "alias_copy", "detach_copy", "flipud", "fliplr"):
        return [x], {}
    if name == "view_copy":
        return [x, [13, 5]], {}
    if name == "arange":
        values = {"": [37], "start": [-5, 33], "start_step": [15, -22, -3]}
        return values[kind], dict(
            device=torch.device("cpu"), dtype=torch.int32 if other else torch.float32
        )
    if name == "eye":
        return ([9] if not kind else [9, 5 if other else 13]), dict(
            device=torch.device("cpu")
        )
    if name in ("fill", "fill_"):
        return [x, torch.tensor(-1.25) if kind.startswith("Tensor") else 2.5], {}
    if name == "full_like":
        return [x, -2.25], {}
    if name == "diag":
        return [x if other else y[0], -1 if other else 2], {}
    if name == "diagflat":
        return [x, -1 if other else 2], {}
    if name == "diagonal_copy":
        return [x, 2 if other else -1, 0, 1], {}
    if name == "diff":
        return [x, 2 if other else 1, 0 if other else 1], {}
    if name == "select_copy":
        return [x, 1 if other else 0, 3], {}
    if name in ("fmax", "fmin"):
        x[0, 1] = y[1, 0] = float("nan")
        return [x, y], {}
    if name == "count_nonzero":
        x[1::2] = 0
        return [x, 0 if other else 1], {}
    if name == "isin":
        a = (x * 7).int()
        b = torch.tensor([-4, -3, 2, 3, 5], dtype=torch.int32)
        values = {
            "Scalar_Tensor": [3, b],
            "Tensor_Scalar": [a, 2],
            "Tensor_Tensor": [a, b],
        }
        return values[kind], dict(invert=other)
    if name == "log_sigmoid_forward":
        return [x], {}
    if name == "log_sigmoid_backward":
        return [y, x, torch.exp(-x.abs())], {}
    if name == "hardshrink":
        return [x, 0.375], {}
    if name.rstrip("_") == "hardtanh":
        return [x, -0.75, 0.25], {}
    if name.rstrip("_") == "leaky_relu":
        return [x, 0.125], {}
    if name.rstrip("_") == "celu":
        return [x, 0.75], {}
    if name in ("inner", "ger"):
        return [x[0], y[0] if name == "inner" else rand(9)], {}
    if name in ("linalg_matrix_power", "linalg_inv_ex"):
        mat = torch.eye(3) + rand(3, 3) * 0.125
        return (
            [mat, 3 if other else 2] if name == "linalg_matrix_power" else [mat]
        ), {}
    if name in ("linalg_matrix_norm", "linalg_norm"):
        order = (
            "fro"
            if kind.startswith("str_ord") or kind == "ord_str"
            else (1 if other else -1)
        )
        return [x, order, [0, 1], other], {}
    if name == "linalg_cross":
        return [rand(7, 3), rand(7, 3)], dict(dim=1)
    if name == "linalg_vander":
        return [x[0]], dict(N=4)
    return None
