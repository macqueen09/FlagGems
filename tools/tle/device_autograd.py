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

"""Forward and vector-Jacobian product comparisons for catalog adjoints.

A tested forward ATen key and a tested standalone Python adjoint are both
distinct from executing backward through the Torch autograd graph. Separate
the two phases, including when autograd uses only framework operations.
"""

import argparse
import json
import os
import traceback
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from launch_evidence import receipts
from public_samples import _schema
from sample_stream import draws

# These keys are chosen explicitly. Some names in the catalog use legacy
# spellings or specify a family whose actual schema includes an overload.
SAMPLING = {"bernoulli_.Tensor", "geometric_", "exponential_"}
# The vendor has disabled this ATen registration. Test only its Python API.
PYTHON_ONLY = {"exponential_"}


def offset(seed):
    return 4 if seed == 819 else 0


CONTROLS = ("asin", "acos", "_weight_norm", "_conv_depthwise2d", "diagflat")

CATALOG = {
    "addbmm": "addbmm_backward",
    "addmv": "addmv_backward",
    "addr": "addr_backward",
    "amax": "amax_backward",
    "amin": "amin_backward",
    "col2im": "col2im_backward",
    "conv_depthwise3d": "conv_depthwise3d_backward",
    "im2col": "im2col_backward",
    "index_add": "index_add_backward",
    "index_copy": "index_copy_backward",
    "kthvalue": "kthvalue_backward",
    "linalg_vector_norm": "linalg_vector_norm_backward",
    "mv": "mv_backward",
    "nanmedian": "nanmedian_backward",
    "prod": "prod_backward",
    "scatter.src": "scatter_backward",
    "scatter_add": "scatter_add_backward",
    "scatter_reduce.two": "scatter_reduce_backward",
    "silu": "silu_backward",
    "sort": "sort_backward",
    "sort.stable": "sort_backward",
    "std_mean.correction": "std_mean_backward",
    "sum.dim_IntList": "sum_backward",
    "trunc": "trunc_backward",
    "var_mean.correction": "var_mean_backward",
    "bernoulli_.Tensor": "bernoulli_tensor_backward_",
    "geometric_": "geometric_backward_",
    "exponential_": "exponential_backward_",
    "atan": "atan_backward",
    "baddbmm": "baddbmm_backward",
    "binary_cross_entropy_with_logits": "binary_cross_entropy_with_logits_backward",
    "block_diag": "block_diag_backward",
    "bmm": "bmm_backward",
    "flip": "flip_backward",
    "frac": "frac_backward",
    "le_.Tensor": "le_backward_",
    "nanmedian.dim": "nanmedian_backward",
    "nansum": "nansum_backward",
    "narrow_copy": "narrow_copy_backward",
    "polar": "polar_backward",
    "pow.Tensor_Tensor": "pow_backward",
    "prod.dim_int": "prod_backward",
    "special_xlog1py": "special_xlog1py_backward",
    "stack": "stack_backward",
    "std.correction": "std_backward",
    "sum": "sum_backward",
    "take": "take_backward",
    "_unsafe_index_put": "unsafe_index_put_backward",
    "mm": "mm_backward",
    "abs": "abs_backward",
    "roll": "roll_backward",
    "log2": "log2_backward",
    "mul.Tensor": "mul_backward",
    "add.Tensor": "add_backward",
    "relu": "relu_backward",
}


def inputs(key, seed, device):
    rng = torch.Generator().manual_seed(seed)
    params = []

    def leaf(*shape, positive=False):
        v = torch.randn(*shape, generator=rng) * 0.6
        if positive:
            v = v.abs() + 0.3
        v = v.to(device).requires_grad_()
        params.append(v)
        return v

    kwargs = {}
    if key in ("asin", "acos"):
        # Bound the derivative away from both singular endpoints.
        raw = torch.rand(3, 7, generator=rng) * 1.7 - 0.85
        v = raw.to(device).requires_grad_()
        params.append(v)
        args = [v]
    elif key in (
        "addbmm",
        "addmv",
        "addr",
        "col2im",
        "conv_depthwise3d",
        "_conv_depthwise2d",
        "im2col",
        "index_add",
        "index_copy",
        "mv",
        "scatter.src",
        "scatter_add",
        "scatter_reduce.two",
    ):
        from public_samples import _case

        args, kwargs, out = _case(key, seed)
        if out:
            raise AssertionError("expected a differentiable overload")

        def copy(v):
            if not isinstance(v, torch.Tensor):
                return v
            tensor = v.to(device)
            if tensor.is_floating_point():
                params.append(tensor.requires_grad_())
            return tensor

        args = [copy(x) for x in args]
    elif key == "diagflat":
        args = [leaf(3, 4), 2 if seed == 23 else -3]
    elif key == "_weight_norm":
        args = (
            [leaf(5, 7), leaf(5, 1), 0] if seed == 23 else [leaf(5, 7), leaf(1, 7), 1]
        )
    elif key == "bernoulli_.Tensor":
        x = leaf(3, 7)
        prob = torch.tensor(
            [[0.0, 0.25, 0.50, 0.625, 0.75, 0.875, 1.0]],
            device=device,
            requires_grad=True,
        )
        params.append(prob)
        args = [x.clone(), prob]
    elif key in ("geometric_", "exponential_"):
        args = [leaf(3, 7).clone(), 0.25]
    elif key in ("bmm", "baddbmm"):
        args = [leaf(2, 3, 4), leaf(2, 4, 7)]
        if key == "baddbmm":
            args.insert(0, leaf(2, 3, 7))
            kwargs = {"alpha": 0.75, "beta": -0.5}
    elif key == "mm":
        args = [leaf(3, 4), leaf(4, 7)]
    elif key == "block_diag":
        args = [[leaf(2, 3), leaf(1, 4)]]
    else:
        x = leaf(3, 7, positive=key in ("polar", "pow.Tensor_Tensor", "log2"))
        args = [x]
        if key == "roll":
            args.extend([[3], [1]] if seed == 23 else [[2, -1], [0, 1]])
        elif key in ("amin", "amax", "sum.dim_IntList"):
            args.extend([[1], True])
        elif key == "kthvalue":
            args.extend([3, 1, True])
        elif key == "linalg_vector_norm":
            args.extend([2.0, [1], True])
        elif key in ("sort", "sort.stable"):
            kwargs = dict(dim=1, descending=seed == 23)
            if key == "sort.stable":
                kwargs["stable"] = True
        elif key in ("std_mean.correction", "var_mean.correction"):
            args.append([1])
            kwargs = dict(correction=1, keepdim=True)
        elif key == "stack":
            args = [[x, leaf(3, 7)], 1]
        elif key == "binary_cross_entropy_with_logits":
            args.extend([torch.rand(x.shape, generator=rng).to(device), None, None, 1])
        elif key == "flip":
            args.append([0, 1])
        elif key == "le_.Tensor":
            # The mutation must be on a non-leaf tensor.
            args = [x.clone(), torch.randn(x.shape, generator=rng).to(device)]
        elif key == "nanmedian.dim":
            args.extend([1, False])
        elif key == "narrow_copy":
            args.extend([1, 2 if seed == 23 else -5, 4])
        elif key in (
            "pow.Tensor_Tensor",
            "polar",
            "mul.Tensor",
            "add.Tensor",
            "special_xlog1py",
        ):
            args.append(leaf(3, 7, positive=key == "special_xlog1py"))
        elif key == "prod.dim_int":
            args.extend([1, True])
        elif key == "std.correction":
            args.append([1])
            kwargs = dict(correction=1, keepdim=True)
        elif key == "take":
            args.append(torch.tensor([2, 0, 2, 12, 20], device=device))
        elif key == "_unsafe_index_put":
            args.extend([[torch.tensor([2, 0], device=device)], leaf(2, 7), False])
    return params, args, kwargs


def forward(key, args, kwargs):
    result = _schema(key)(*args, **kwargs)
    if key in ("std_mean.correction", "var_mean.correction"):
        return torch.stack(tuple(result))
    return result if isinstance(result, torch.Tensor) else result[0]


def reference(key, seed):
    leaves, args, kwargs = inputs(key, seed, "cpu")
    if key == "narrow_copy":
        # ATen CPU has no narrow_copy derivative. Compare with a copied view.
        output = torch.narrow(*args).clone()
    elif key in ("_conv_depthwise2d", "conv_depthwise3d"):
        from spatial_samples import spatial_reference

        output = spatial_reference(key, args)
    else:
        output = forward(key, args, kwargs)
    rng = torch.Generator().manual_seed(seed + 15)
    tangent = torch.randn(output.shape, dtype=output.dtype, generator=rng)
    gradients = torch.autograd.grad(output, leaves, tangent)
    if any(not torch.isfinite(v).all() for v in (output, *gradients)):
        raise ValueError("non-finite reference")
    if key in SAMPLING:
        if any(torch.count_nonzero(g) for g in gradients):
            raise AssertionError("nonzero derivative for an in-place random draw")
        if key == "bernoulli_.Tensor":
            values = args[1].detach().expand_as(output).flatten().tolist()
        else:
            values = [args[1]] * output.numel()
        stream, _ = draws(key, seed, offset(seed), values)
        output = torch.tensor(stream, dtype=output.dtype).reshape(output.shape)
    return output.detach(), tangent, gradients


def check(actual, expected):
    if actual.device.type != "npu":
        raise ValueError("expected NPU output")
    value = actual.detach().cpu()
    torch.testing.assert_close(value, expected, rtol=5e-5, atol=4e-6)
    return dict(
        shape=list(value.shape),
        dtype=str(value.dtype),
        max_abs=float((value - expected).abs().max()),
    )


def trial(key, seed, fn):
    import flag_gems as fg
    from flag_gems.runtime.backend._ascend.tle import stats, use
    from flag_gems.runtime.backend._ascend.tle.execution import observe_launches

    out, dy, grads = reference(key, seed)
    leaves, args, kwargs = inputs(key, seed, "npu")
    tangent = dy.npu()

    def traced(call):
        before = stats().get("agent_launch", 0)
        with observe_launches() as events:
            result = call()
            torch.npu.synchronize()
        count = stats().get("agent_launch", 0) - before
        return result, dict(launches=count, receipts=receipts(events, count))

    export = key in PYTHON_ONLY
    manager = nullcontext() if export else fg.use_gems(include=[fn.__name__])
    if key in SAMPLING:
        generator = torch.Generator(device=args[0].device).manual_seed(seed)
        generator.set_offset(offset(seed))
        kwargs["generator"] = generator
        initial_version = args[0]._version

    with use("agent"), manager:
        if not export and key not in fg.all_registered_keys():
            raise ValueError(f"not registered: {key}")

        def invoke():
            return fn(*args, **kwargs) if export else forward(key, args, kwargs)

        value, fwd = traced(invoke)
        if key in SAMPLING:
            if not fwd["launches"]:
                raise AssertionError("sampling did not execute the Agent kernel")
            if (
                value.data_ptr() != args[0].data_ptr()
                or value._version <= initial_version
            ):
                raise AssertionError(
                    "in-place probability fill did not update the original"
                )
            _, increment = draws(key, seed, offset(seed), [])
            if generator.get_offset() != offset(seed) + increment:
                raise AssertionError("changed generator offset")
            fwd.update(offset=offset(seed), increment=increment)
        if (
            key == "narrow_copy"
            and value.untyped_storage().data_ptr()
            == args[0].untyped_storage().data_ptr()
        ):
            raise AssertionError("narrow_copy must own its storage")
        # Launch receipts use a ContextVar. Keep the engine in this thread so
        # backward contributes to the same trace, including NPU dispatches.
        with torch.autograd.set_multithreading_enabled(False):
            derivatives, bwd = traced(
                lambda: torch.autograd.grad(value, leaves, tangent, retain_graph=True)
            )
        # Compare with the normal engine as well. Do not attribute these
        # extra launches to the single-thread trace above.
        again = torch.autograd.grad(value, leaves, tangent)
        torch.npu.synchronize()
        bwd["default_engine"] = [check(a, b) for a, b in zip(again, grads, strict=True)]
        from flag_gems.runtime.backend._ascend.tle.training import NATIVE_FORMULAS

        if key in NATIVE_FORMULAS:
            after, _, cpu_grads = reference(key, seed)
            torch.testing.assert_close(after, out)
            for a, b in zip(cpu_grads, grads, strict=True):
                torch.testing.assert_close(a, b)
            bwd["cpu_preserved"] = True
    fwd["result"] = check(value, out)
    bwd["gradients"] = [check(a, b) for a, b in zip(derivatives, grads, strict=True)]
    return dict(seed=seed, forward=fwd, backward=bwd)


def run(args):
    if not args.cpu_only:
        from device_public import _limit

        import flag_gems as fg

        if torch.npu.device_count() != 1 or os.getenv("FLAGGEMS_TLE_ROUTE") != "agent":
            raise RuntimeError("isolate one device and set FLAGGEMS_TLE_ROUTE=agent")
        keys = {row[0]: row[1] for row in fg._FULL_CONFIG}

    if len(set(args.select)) != len(args.select):
        raise ValueError("duplicate key")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for key in args.select:
        row = dict(key=key, id=CATALOG.get(key), phase="running", trials=[])
        row["kind"] = "python" if key in PYTHON_ONLY else "registered"
        if not args.cpu_only:
            row["soc"] = torch.npu.get_device_name(torch.npu.current_device())
        rows.append(row)
        try:
            for seed in (23, 819):
                if args.cpu_only:
                    result, _, grads = reference(key, seed)
                    value = dict(seed=seed, shape=list(result.shape), leaves=len(grads))
                else:
                    with _limit(args.case_timeout):
                        fn = getattr(fg, key) if key in PYTHON_ONLY else keys[key]
                        value = trial(key, seed, fn)
                row["trials"].append(value)
            row["phase"] = "reference" if args.cpu_only else "passed"
            if not args.cpu_only:
                for stage in ("forward", "backward"):
                    row[stage] = sum(t[stage]["launches"] for t in row["trials"])
        except Exception as exc:
            row.update(phase="failed", error=str(exc)[-480:])
            (args.output / f"{key}.err").write_text(
                traceback.format_exc(), encoding="utf8"
            )
            if "5070" in str(exc):
                raise
        (args.output / "results.json").write_text(
            json.dumps(rows, indent=2), encoding="utf8"
        )
        print(key, row["phase"], row.get("error", "")[:135], flush=True)
    print(Counter(r["phase"] for r in rows))
    return all(r["phase"] != "failed" for r in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--select", choices=[*CATALOG, *CONTROLS], nargs="+", default=list(CATALOG)
    )
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--case-timeout", type=int, default=320)
    raise SystemExit(0 if run(parser.parse_args()) else 1)
