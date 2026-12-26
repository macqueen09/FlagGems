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

"""Deterministic CPU arguments for exercising exact ATen overloads."""

import torch

UNARY = set("""
abs absolute acos arccos acosh arccosh asin arcsin asinh arcsinh atan arctan atanh arctanh ceil cos
cosh deg2rad digamma erf erfc erfinv exp exp2 expm1 fix floor frac gelu hardsigmoid hardswish i0
isfinite isinf isnan isneginf isposinf isreal lgamma log log10 log1p log2 logit logical_not mish
nan_to_num neg negative positive rad2deg reciprocal relu relu6 round rsqrt selu sgn sigmoid sign
signbit silu sin sinc sinh softplus softsign sqrt square tan tanh trunc
""".split())


def _schema(key):
    name, _, variant = key.partition(".")
    return getattr(getattr(torch.ops.aten, name), variant or "default")


def _case(key, seed):
    name, _, kind = key.partition(".")
    rng = torch.Generator().manual_seed(seed)

    def rand(*dims):
        return torch.randn(*dims, generator=rng)

    def small(*dims):
        return torch.randint(-4, 5, dims, generator=rng, dtype=torch.int8)

    x = rand(5, 13)
    y = rand(5, 13).abs() + 0.2
    args = [x]
    kwargs = {}
    out = None
    outputs = [arg.name for arg in _schema(key)._schema.arguments if arg.is_out]
    if outputs:
        out = outputs[0] if len(outputs) == 1 else tuple(outputs)
    from extra_samples import extra_sample
    from spatial_samples import convolution_case, is_conv, pooling_case
    from training_samples import training_case

    additional = extra_sample(key, seed, x, y, rand)
    if additional is not None:
        return (*additional, out)

    training = training_case(name, seed, rand, x, y)
    if training is not None:
        return training, {}, out

    if name == "column_stack":
        return [[rand(5), rand(5, 3), rand(5, 1)]], {}, out
    if name == "cross":
        dims = (7, 3) if seed == 23 else (3, 5)
        return [rand(*dims), rand(*dims), 1 if seed == 23 else 0], {}, out
    if name == "greater_":
        return [x, 0.0 if kind == "Scalar" else y], {}, out
    if name == "renorm_":
        return [x, 2, int(seed != 23), 1.25], {}, out
    if name == "special_round":
        return [x], dict(decimals=0 if seed == 23 else 1), out
    if name == "triangular_solve":
        upper = seed == 23
        m = rand(4, 4) * 0.2
        a = (m.triu() if upper else m.tril()) + torch.eye(4) * 1.5
        return [rand(4, 2), a, upper, not upper, False], {}, out
    if name in ("rrelu_with_noise", "rrelu_with_noise_"):
        # Exercise deterministic inference only.
        return [x, rand(5, 13), 0.1, 0.3, False], {}, out
    if name == "linalg_matrix_rank":
        # Rank two and rank one, with singular values far from the tolerance.
        a = torch.tensor([[2.0, 1.0], [1.0, 3.0 if seed == 23 else 0.5]])
        tol = torch.tensor(1e-3) if "tensor" in kind else 1e-3
        if kind.startswith("atol_rtol"):
            return [a], dict(atol=tol, rtol=tol), out
        return [a, tol], {}, out
    if name == "not_equal":
        other = 0.0 if kind == "Scalar" else x.clone()
        x[::2, ::2] = 0.0
        return [x, other], {}, out
    if name == "pad_sequence":
        return [[rand(3, 4), rand(5, 4)], seed == 819, -1.25], {}, out
    if name == "_sobol_engine_scramble_":
        dim = 2 if seed == 23 else 3
        directions = torch.quasirandom.SobolEngine(dim).sobolstate.clone()
        lower = torch.randint(2, (dim, 30, 30), generator=rng, dtype=torch.int64).tril()
        return [directions, lower, dim], {}, out
    if name == "_weight_norm":
        args = [x, rand(5, 1), 0] if seed == 23 else [x, rand(1, x.shape[1]), 1]
        return args, {}, out
    if name == "bernoulli":
        return [(x >= 0).to(torch.float32)], {}, out
    if name == "bernoulli_":
        if kind == "float":
            return [x, 0.0 if seed == 23 else 1.0], {}, out
        return (
            [
                x,
                (
                    (x[0:1] > 0).to(torch.float32)
                    if seed == 23
                    else (x <= 0).to(torch.float32)
                ),
            ],
            {},
            out,
        )
    if name == "narrow_copy":
        return [x, 1, 2 if seed == 23 else -5, 4], {}, out
    if name in ("select_scatter", "slice_scatter"):
        data = rand(4, 4) if seed == 23 else rand(24).as_strided((4, 4), (5, 1), 3)
        if name == "select_scatter":
            return [data, rand(4), 0, 1], {}, out
        return [data, rand(2, 4), 0, 1, 4, 2], {}, out
    if name == "constant_pad_nd":
        return [x, [2, 1, -1, 2], -0.75], {}, out
    if name == "gather_backward":
        index = torch.randint(13, (5, 4), generator=rng)
        index[:, 2] = index[:, 1]
        return [rand(5, 4), x, 1, index, seed == 819], {}, out
    if name == "index_select_backward":
        axis = 0 if seed == 23 else -1
        return (
            [
                rand(4, 13) if axis == 0 else rand(5, 4),
                list(x.shape),
                axis,
                torch.tensor([3, 0, 3, 2]),
            ],
            {},
            out,
        )
    if name == "select_backward":
        return [rand(5), list(x.shape), -1, 3 if seed == 23 else -1], {}, out
    if name == "slice_backward":
        start, stop, step = (1, 12, 2) if seed == 23 else (-11, 13, 3)
        return (
            [
                rand(5, len(range(*slice(start, stop, step).indices(13)))),
                list(x.shape),
                -1,
                start,
                stop,
                step,
            ],
            {},
            out,
        )
    if name == "diagonal_backward":
        off = 1 if seed == 23 else -2
        return [rand(3, 5 if off > 0 else 3), [5, 3, 13], off, 0, -1], {}, out
    if name == "trace_backward":
        return [rand(1).reshape(()), [5, 13] if seed == 23 else [7, 4]], {}, out
    if name == "value_selecting_reduction_backward":
        idx = torch.randint(13, (5,), generator=rng)
        return [rand(5), 1, idx, [5, 13], False], {}, out
    if name == "pad":
        return [x, [2, 1, 1, 2], "constant", -0.75], {}, out
    if name in ("tile", "repeat"):
        return [x, [2, 3]], {}, out
    if name == "_gather_sparse_backward":
        index = torch.randint(13, (5, 4), generator=rng)
        return [x, 1, index, rand(5, 4)], {}, out
    if name in (
        "_unsafe_index_put",
        "_index_put_impl_",
        "index_put",
        "index_put_",
        "index",
        "_unsafe_index",
    ):
        indices = [torch.tensor([3, 1, 4]), torch.tensor([11, 6, 1])]
        if name in ("index", "_unsafe_index"):
            return [x, indices], {}, out
        return [x, indices, rand(3), seed == 819], {}, out
    if name == "mode":
        # Tie all frequencies. Each candidate has one unique index.
        n = 256 if seed == 23 else 273
        data = torch.randperm(n, generator=rng).to(torch.int16) - n // 2
        return [data.reshape(1, -1), 1, seed == 819], {}, out
    if name == "_masked_scale":
        return [x, x > 0.17, 1.25], {}, out
    if name == "_prelu_kernel":
        return [x, y[:1]], {}, out
    if name == "_saturate_weight_to_fp16":
        return [x * 62000], {}, out
    if name == "binary_cross_entropy_backward":
        return [x, y.sigmoid(), rand(*x.shape).sigmoid(), None, 0], {}, out
    if name in ("bitwise_not", "bitwise_not_"):
        return [small(*x.shape).int()], {}, out
    if name == "diag_embed":
        return [x, 1], {}, out
    if name == "diagonal_backward":
        return [x, [5, 13, 14], 1, 1, 2], {}, out
    if name in ("elu", "elu_"):
        return [x, 0.25, 1.25, 0.5], {}, out
    if name == "elu_backward":
        saved = seed == 819
        v = torch.ops.aten.elu.default(x, 0.25, 1.25, 0.5) if saved else x
        return [y, 0.25, 1.25, 0.5, saved, v], {}, out
    if name == "flip":
        return [x, [1]], {}, out
    if name in (
        "frexp",
        "special_airy_ai",
        "special_exp2",
        "special_spherical_bessel_j0",
    ):
        return [x], {}, out
    if name in ("gelu_backward", "hardswish_backward"):
        return [y, x], {}, out
    if name == "glu_backward":
        return [y, torch.cat([x, rand(*x.shape)], 1), 1], {}, out
    if name in ("greater_equal", "greater_equal_", "greater", "less"):
        return [x, 0.3 if kind == "Scalar" else y], {}, out
    if name in ("hstack", "stack"):
        return [[x, y]], {}, out
    if name == "isclose":
        return [x, torch.where(x > 0, x, y)], {}, out
    if name == "repeat_interleave":
        return [x, 2, 1], {}, out
    if name == "rrelu_with_noise_functional":
        return [x, torch.zeros_like(x)], {}, out
    if name == "sigmoid_backward":
        return [y, x.sigmoid()], {}, out
    if name == "tanh_backward":
        return [y, x.tanh()], {}, out
    if name == "softshrink_backward":
        return [y, x, 0.25], {}, out
    if "chebyshev_polynomial" in name:
        degree = (
            4 if kind == "n_scalar" else torch.randint(0, 7, x.shape, generator=rng)
        )
        return [x.sigmoid(), degree], {}, out
    if name == "special_modified_bessel_k1":
        if seed == 819:
            y[0, :10] = torch.tensor(
                [-1, 0, -0.0, 1e-5, 1.24, 1.25, 1.26, 40, float("inf"), float("nan")]
            )
        return [y], {}, out
    if name in ("special_entr", "special_log1p"):
        return [y], {}, out
    if name == "threshold":
        return [x, 0.25, -1.5], {}, out
    if name == "threshold_backward":
        return [y, x, 0.25], {}, out
    if name.startswith(("fractional_max_pool", "max_unpool")):
        from spatial_samples import fractional_case

        return fractional_case(name, rand, seed), {}, out
    if "pool" in name and name.lstrip("_").startswith(("avg_", "max_", "adaptive_")):
        return pooling_case(name, rand, seed), {}, out
    if is_conv(name):
        return convolution_case(name, kind, rand), {}, out
    if name in (
        "igamma_",
        "special_gammainc",
        "special_gammaincc",
        "igammac_",
        "igammac",
    ):
        a = torch.tensor([0.125, 0.7, 0.95, 1.0, 1.5, 2.0, 3.5, 4.5]).view(2, 4)
        if seed == 819:
            return [a.T, torch.tensor([0.0, 7.0])], {}, out
        return (
            [a, torch.tensor([[0.03, 0.5, 0.9, 1.0], [2.0, 3.0, 4.5, 12.0]])],
            {},
            out,
        )
    if name == "_scaled_grouped_mm":
        dtype = torch.float8_e4m3fn if seed == 819 else torch.float16
        a = rand(6, 8).to(dtype)
        b = rand(3, 8, 8).to(dtype)
        rows, columns = rand(6), rand(3, 8)
        bias = rand(3, 8)
        ends = torch.tensor([1, 1, 6], dtype=torch.int32)
        if seed != 819:
            a, rows, ends = a.view(3, 2, 8), rows.view(3, 2), None
        return [a, b, rows, columns, ends, bias], {"out_dtype": torch.float32}, out
    if name == "_grouped_mm":
        a = rand(6, 8).bfloat16()
        b = rand(3, 8, 8).bfloat16()
        if seed == 819:
            return [a, b, torch.tensor([1, 1, 6], dtype=torch.int32)], {}, out
        return [a.view(3, 2, 8), b], {}, out
    if name == "block_diag":
        parts = (
            [rand(2, 3), rand(2, 3)]
            if seed == 819
            else [rand(3), rand(3, 2).T, rand(1).squeeze()]
        )
        return [parts], {}, out
    if name.startswith("_cast_"):
        source = x.half() if name == "_cast_Float" else x * 6.25
        return [source, False], {}, out
    if name in ("_add_relu", "_add_relu_"):
        return [x, y[:1]], dict(alpha=-0.375), out
    if name == "_aminmax":
        if seed == 819:
            x[0, :2] = torch.tensor([float("inf"), -float("inf")])
        return [x], {}, out
    if name in ("_is_any_true", "_is_all_true"):
        return [x > (-10.0 if seed == 819 else 10.0)], {}, out
    if name.startswith("_cdist_"):
        a, b = rand(1, 3, 8), rand(1, 4, 8)
        b[0, 1] = a[0, 2]
        if name == "_cdist_forward":
            return [a, b, 2.0, 2], {}, out
        distance = torch.cdist(a, b)
        return [rand(1, 3, 4), a, b, 2.0, distance], {}, out
    if name == "_convert_indices_from_coo_to_csr":
        rows = torch.tensor([0, 0, 0, 2, 3, 3, 5], dtype=torch.int64)
        return [rows, 7], dict(out_int32=seed == 819), out
    if name == "_convert_indices_from_csr_to_coo":
        crow = torch.tensor([0, 3, 3, 4, 6, 6, 7, 7], dtype=torch.int64)
        col = torch.tensor([0, 2, 4, 1, 2, 5, 2], dtype=torch.int64)
        return [crow, col], dict(out_int32=seed == 819, transpose=seed != 819), out
    if name == "_cholesky_solve_helper":
        mat = rand(4, 4)
        factor = torch.linalg.cholesky(mat @ mat.T + 2.0 * torch.eye(4))
        upper = seed == 819
        return [rand(4, 2), factor.T.contiguous() if upper else factor, upper], {}, out
    if name in ("_conj_copy", "_conj_physical"):
        return [torch.complex(x, y)], {}, out
    if name in ("linalg_eigh", "_linalg_eigh"):
        # Separated eigenvalues admit a per-column sign check.
        mat = rand(2, 2) * 0.125
        mat = mat + mat.T + torch.diag(torch.tensor([1.0, 3.0]))
        return [mat, "L" if seed == 23 else "U"], {}, out
    if name == "linalg_pinv":
        mat = torch.eye(2) + 0.125 * rand(2, 2)
        if seed == 819:
            # Force a rank-one matrix and an explicit singular-value cutoff.
            mat[1] = 2.0 * mat[0]
        if not kind:
            return [mat, 1e-5, False], {}, out
        tol = torch.tensor if "tensor" in kind else float
        return [mat], dict(atol=tol(1e-6), rtol=tol(1e-5)), out
    if name == "_fused_adamw_":
        sizes = [11] if seed == 23 else [11, 33]
        groups = [[rand(n) for n in sizes] for _ in range(3)]
        squares = [rand(n).abs() + 0.5 for n in sizes]
        amsgrad = seed == 819
        maxima = [s + 0.25 for s in squares] if amsgrad else []
        groups.extend(
            [squares, maxima, [torch.tensor(float(j + 2)) for j in range(len(sizes))]]
        )
        options = dict(
            lr=torch.tensor(0.03125) if kind == "tensor_lr" else 0.03125,
            beta1=0.875,
            beta2=0.9375,
            weight_decay=0.125,
            eps=1e-8,
            amsgrad=amsgrad,
            maximize=amsgrad,
        )
        return groups, options, None
    if name == "_fused_sgd_":
        groups = [[rand(7), rand(3, 11)] for _ in range(3)]
        options = dict(
            weight_decay=0.125,
            momentum=0.5,
            lr=0.0625,
            dampening=0.0,
            nesterov=True,
            maximize=False,
            is_first_step=False,
        )
        if kind == "tensor_lr":
            options.update(
                lr=torch.tensor(0.0625),
                maximize=True,
                grad_scale=torch.tensor(2.0),
                found_inf=torch.tensor(1.0 if seed == 819 else 0.0),
            )
        return groups, options, None
    if name.startswith("_foreach_"):
        op = name[len("_foreach_") :].rstrip("_")

        def group():
            return [(rand(5, 13) * 0.125 + 0.5).clamp(0.075, 0.925) for _ in range(2)]

        args = [group()]
        if op in ("addcdiv", "addcmul", "lerp"):
            args.append(group())
            if op != "lerp":
                args.append(group())
            args.append(
                group()
                if kind == "List"
                else (
                    [0.25, 0.75]
                    if kind == "ScalarList"
                    else torch.tensor([0.25, 0.75]) if kind == "Tensor" else 0.375
                )
            )
        elif op == "copy":
            args.append(group())
        elif op == "norm":
            args.append(2.0)
        elif kind == "ScalarAndTensor":
            args.insert(0, 1.25)
        elif kind:
            args.append(
                group()
                if kind == "List"
                else (
                    [0.25, 0.75]
                    if kind == "ScalarList"
                    else torch.tensor(0.75) if kind == "Tensor" else 0.375
                )
            )
            if op in ("add", "sub") and kind in ("Tensor", "List"):
                kwargs["alpha"] = -0.5
    elif name in ("any", "all"):
        args = [x > 0]
        if kind:
            args += [[1] if kind == "dims" else 1, True]
    elif name in ("sum", "mean", "nansum"):
        if kind in ("dim", "dim_IntList", "IntList_out") or name == "nansum":
            args += [[0], True]
    elif name in ("prod", "min", "max"):
        if name == "prod":
            args[0] = 1 + x / 15
        if kind:
            args += [1, True]
    elif name in ("argmax", "argmin", "amax", "amin", "logsumexp"):
        args += [1 if name.startswith("arg") else [1], True]
    elif name == "aminmax":
        kwargs = dict(dim=1, keepdim=True)
    elif name in ("var", "std", "var_mean", "std_mean"):
        if kind == "correction":
            args += [[0]]
            kwargs = dict(correction=1, keepdim=True)
        else:
            args += [False]
    elif name == "linalg_vector_norm":
        args += [2.0, [1], True]
    elif name.rstrip("_") in ("cumprod", "cumsum", "logcumsumexp"):
        args = [x / 5 + 1, 1]
    elif name in ("_softmax", "_log_softmax"):
        args += [-1, False]
    elif name in ("_softmax_backward_data", "_log_softmax_backward_data"):
        forward = torch.log_softmax if name.startswith("_log") else torch.softmax
        args += [forward(y, 1), 1, torch.float32]
    elif name == "native_layer_norm":
        args += [[13], rand(13), rand(13), 1e-5]
    elif name == "rms_norm":
        args += [[13], rand(13), 1e-5]
    elif name.rstrip("_") in (
        "addmm",
        "_addmm_activation",
        "addbmm",
        "baddbmm",
        "addmv",
        "addr",
    ):
        op = name.rstrip("_")
        kwargs = dict(alpha=-0.625, beta=0.25 if seed % 3 else 0.0)
        if op == "addmv":
            args = [rand(3), rand(3, 5), rand(5)]
        elif op == "addr":
            args = [rand(3, 7), rand(3), rand(7)]
        elif op in ("addbmm", "baddbmm"):
            bias = rand(3, 7) if op == "addbmm" else rand(2, 3, 7)
            args = [bias, rand(2, 3, 5), rand(2, 5, 7)]
        else:
            bias = rand(3, 7) if name.endswith("_") else rand(7)
            args = [bias, rand(3, 5), rand(5, 7)]
            if kind in ("dtype", "dtype_out"):
                operand = torch.float16 if seed % 3 else torch.bfloat16
                args = [bias, args[1].to(operand), args[2].to(operand), torch.float32]
            if op == "_addmm_activation":
                kwargs["use_gelu"] = bool(seed % 3)
        if kwargs["beta"] == 0.0:
            args[0].fill_(float("nan"))
    elif name == "linear":
        args = [rand(2, 3, 5), rand(7, 5), rand(7)]
    elif name == "linear_backward":
        args = [rand(2, 3, 5), rand(2, 3, 7), rand(7, 5), [True, True, True]]
    elif name == "matrix_exp":
        # Exercise the registered bmm path with and without repeated squaring.
        args = [rand(2, 3, 3) * (0.05 if seed == 23 else 0.5)]
    elif name == "linalg_matmul":
        args = [rand(3, 5), rand(5, 7)] if seed == 23 else [rand(2, 3, 5), rand(5, 7)]
    elif name in ("mm", "matmul", "bmm", "_int_mm", "mv", "outer", "dot"):
        args = [rand(3, 5), rand(5, 7)]
        if name == "bmm":
            args = [rand(2, 3, 5), rand(2, 5, 7)]
        if name == "_int_mm":
            args = [small(16, 32), small(32, 16)]
        if name in ("dot", "outer"):
            args = [rand(13), rand(13 if name == "dot" else 9)]
        if name == "mv":
            args = [x, rand(13)]
    elif name in ("take", "take_along_dim", "gather", "embedding", "index_select"):
        x = rand(3, 7)
        idx = torch.randint(0, 7, (3, 5), generator=rng)
        idx[0, :3] = torch.tensor([0, 6, 6])
        if name == "take":
            args = [x, torch.tensor([[0, -1, 7], [20, -21, 0]])]
        elif name == "take_along_dim":
            args = [x, idx, 1]
        elif name == "gather":
            args = [x, 1, idx]
        elif name == "embedding":
            args = [rand(7, 3), idx[:2], 0, False, False]
        else:
            args = [x, 1, idx[0]]
    elif name.rstrip("_") in (
        "scatter",
        "scatter_reduce",
        "scatter_add",
        "index_add",
        "index_copy",
        "index_fill",
    ):
        base = name.rstrip("_")
        x = rand(3, 7)
        src = rand(3, 5)
        unique = torch.tensor([4, 1, 6, 0, 3])
        repeated = torch.tensor([4, 1, 6, 6, 0])
        if base.startswith("index_"):
            idx = unique if base == "index_copy" else repeated
            args = [x, 1, idx, src]
            if base == "index_add":
                kwargs["alpha"] = 0.75
            if base == "index_fill":
                args[2] = torch.tensor([2, 1, -1, 2, -3])
                args[3] = torch.tensor(0.75) if kind.endswith("_Tensor") else 0.75
        else:
            idx = unique if kind == "src" else repeated
            args = [x, 1, idx.repeat(3, 1), src]
            if kind == "reduce":
                kwargs["reduce"] = "add"
            if base == "scatter_reduce":
                args.append("mean" if seed % 3 else "amax")
                kwargs["include_self"] = bool(seed % 3)
    elif name == "einsum":
        args = ["ij,jk,kl->il", [rand(3, 5), rand(5, 7), rand(7, 2)]]
        kwargs = dict(path=[1, 2, 0, 1])
    elif name == "roll":
        args = (
            [rand(3, 7), [2], []]
            if seed == 23
            else [rand(3, 7).T, [2, -1, 1], [0, 1, 0]]
        )
    elif name in ("msort", "argsort", "kthvalue", "median", "nanmedian"):
        if name == "argsort":
            args += [0, True]
        elif name == "kthvalue":
            args += [3, -1, True]
        elif name in ("median", "nanmedian"):
            if kind.startswith("dim"):
                args += [1, True]
            x[0, 2] = float("nan")
            if name == "nanmedian":
                x[1] = float("nan")
    elif name == "sort":
        if kind == "stable":
            args[0][:, 1] = x[:, 2]
            kwargs = dict(stable=True, dim=1, descending=True)
        else:
            args += [1, True]
    elif name == "topk":
        args += [4, 1, False, True]
    elif name == "polar":
        args = [y, x]
    elif name.rstrip("_") == "masked_fill":
        args += [x > 0, torch.tensor(0.125) if kind == "Tensor" else 0.125]
    elif name.rstrip("_") in (
        "mul",
        "add",
        "sub",
        "div",
        "divide",
        "true_divide",
        "floor_divide",
        "fmod",
        "remainder",
        "copysign",
        "eq",
        "ne",
        "lt",
        "gt",
        "le",
        "ge",
    ):
        if kind.startswith("Scalar_Tensor"):
            args = [0.75, y]
        else:
            args += [0.75 if kind.split("_")[0] == "Scalar" else y]
        if kind.endswith("_mode"):
            kwargs = dict(rounding_mode="trunc" if seed % 3 else "floor")
    elif name.rstrip("_") in ("addcmul", "addcdiv"):
        args += [rand(*x.shape), y]
        kwargs["value"] = 0.25
    elif name.rstrip("_") in (
        "hypot",
        "nextafter",
        "logaddexp",
        "logaddexp2",
        "maximum",
        "minimum",
        "arctan2",
        "atan2",
        "heaviside",
        "special_xlog1py",
    ):
        args += [y]
    elif name.rstrip("_") == "pow":
        if kind == "Scalar" and name == "pow":
            args = [1.25, x]
        else:
            args = [y, 1.75 if kind in ("Tensor_Scalar", "Scalar") else x]
    elif name.rstrip("_") == "xlogy":
        if "Scalar_Self" in kind:
            args = [1.25, y]
        else:
            args += [1.25 if "Scalar_Other" in kind else y]
    elif name.rstrip("_") in ("logical_xor", "logical_and", "logical_or"):
        args = [x > 0.0, y < 1.0]
    elif name in (
        "__and__",
        "__or__",
        "__xor__",
        "__iand__",
        "__ior__",
        "__ixor__",
        "__lshift__",
        "__rshift__",
        "__ilshift__",
        "__irshift__",
    ) or name.rstrip("_") in (
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "bitwise_left_shift",
        "bitwise_right_shift",
        "gcd",
        "lcm",
    ):
        a = torch.randint(-50, 50, x.shape, dtype=torch.int32, generator=rng)
        b = torch.randint(0, 6, x.shape, dtype=torch.int32, generator=rng)
        if kind.startswith("Scalar_Tensor"):
            args = [3, b]
        elif kind in ("Scalar", "Scalar_out") or kind.startswith("Tensor_Scalar"):
            args = [a, 2]
        else:
            args = [a, b]
    elif name.rstrip("_") == "clamp":
        args += [-y, y] if kind == "Tensor" else [-0.5, 1.25]
    elif name.rstrip("_") in ("clamp_max", "clamp_min"):
        args += [0.125]
    elif name.rstrip("_") == "lerp":
        args += [y, torch.sigmoid(y) if kind == "Tensor" else 0.25]
    elif name == "where":
        args = [x < 0, x, y]
    elif name == "float_power":
        if kind.startswith("Scalar"):
            args = [1.25, x.double()]
        elif kind.startswith("Tensor_Scalar"):
            args = [y.double(), 1.25]
        else:
            args = [y.double(), x.double()]
    elif name == "ldexp":
        args = [x.double(), torch.randint(-9, 10, x.shape, generator=rng)]
    elif name == "full":
        args = [[5, 13], 1.0 + 2.0**-41]
        kwargs = dict(dtype=torch.float64, device=torch.device("cpu"))
    elif name == "special_hermite_polynomial_he":
        args = [x.double(), torch.randint(0, 11, x.shape, generator=rng)]
    elif name == "silu_backward":
        args = [x.double(), y.double()]
    elif name.rstrip("_") in UNARY:
        base = name.rstrip("_")
        if base in (
            "sqrt",
            "rsqrt",
            "log",
            "log2",
            "log10",
            "reciprocal",
            "lgamma",
            "digamma",
        ):
            args = [y]
        elif base in ("asin", "acos", "atanh", "arcsin", "arccos", "arctanh", "erfinv"):
            args = [x.clamp(-0.9, 0.9)]
        elif base in ("acosh", "arccosh"):
            args = [y + 1]
        elif base in ("log1p", "logit"):
            args = [torch.sigmoid(x)]
        elif base in (
            "isfinite",
            "isinf",
            "isnan",
            "isneginf",
            "isposinf",
            "nan_to_num",
            "signbit",
        ):
            x[0, :4] = torch.tensor([float("inf"), -float("inf"), float("nan"), -0.0])
        elif base == "logical_not":
            args = [x > 0]
    else:
        raise ValueError(f"missing test fixture for {key}")
    return args, kwargs, out
