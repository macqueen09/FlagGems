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

"""Contract probes for the non-JIT part of the FlagGems registry.

These probes DO NOT count toward Agent kernel executions. Some entries are
CPU factories or delegate to native PyTorch sparse and nested storage. Keep
their device and native API limitations visible in the results.
"""

import argparse
import json
import os
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle.execution import observe_launches, stats

STORAGE = (
    "resize_",
    "resize_as_",
    "set_",
    "set_.source_Tensor",
    "set_.source_Tensor_storage_offset",
    "_copy_from_and_resize",
    "_copy_from_and_resize.out",
    "pin_memory",
    "_pin_memory",
)
TRANSFORMS = ("_fw_primal", "_make_dual", "_unpack_dual", "_remove_batch_dim")
COMPOSITE = (
    "_thnn_fused_lstm_cell_backward_impl",
    "slow_conv_transpose2d_backward",
    "slow_conv_transpose3d_backward",
    "to_sparse_backward",
    "histogram.bin_ct",
    "histogram.bins_tensor",
)
EIGEN = (
    "linalg_eigvals",
    "_linalg_eigvals",
    "linalg_eigvals.out",
    "linalg_ldl_factor_ex",
)
QUANTIZED = ("_empty_affine_quantized", "_empty_per_channel_affine_quantized")
SPARSE = (
    "_dimI",
    "_dimV",
    "sparse_dim",
    "dense_dim",
    "_indices",
    "_values",
    "_nnz",
    "_coalesced_",
    "col_indices",
    "resize_as_sparse_",
    "sparse_resize_and_clear_",
    "sparse_bsc_tensor.ccol_row_value",
    "sparse_bsc_tensor.ccol_row_value_size",
    "sparse_bsr_tensor.crow_col_value",
    "sparse_bsr_tensor.crow_col_value_size",
    "_sparse_coo_tensor_with_dims",
    "_sparse_coo_tensor_with_dims.out",
    "_sparse_compressed_tensor_with_dims",
)
NESTED = (
    "_nested_tensor_from_tensor_list",
    "_nested_tensor_size",
    "_nested_tensor_strides",
    "_nested_tensor_storage_offsets",
    "_nested_compute_contiguous_strides_offsets",
    "_nested_view_from_buffer",
    "_nested_view_from_buffer_copy",
    "_nested_view_from_jagged",
)
CASES = STORAGE + TRANSFORMS + COMPOSITE + EIGEN + QUANTIZED + SPARSE + NESTED


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def equal(value, expected, device="npu", tol=0.0):
    require(value.device.type == device, f"expected {device}, got {value.device}")
    torch.testing.assert_close(value.cpu(), expected, atol=tol, rtol=tol)


def aliases(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def storage(key, fn, seed):
    source = (torch.arange(24, dtype=torch.float32) + seed).reshape(4, 6)
    if key in ("pin_memory", "_pin_memory"):
        x = source.t()
        y = fn(x)
        require(
            y.is_pinned() and not aliases(y, x),
            "expected independent pinned allocation",
        )
        require(y.stride() == x.stride(), "pinned layout changed")
        equal(y, x, "cpu")
        return "cpu-pinned"
    x = source.npu()
    if key.startswith("_copy"):
        dst = x.new_empty(0)
        if key.endswith(".out"):
            out = x.new_empty(0)
            result = fn(x.t(), dst, out=out)
            require(result is out, "lost output identity")
            equal(out, source.t())
        else:
            require(fn(x.t(), dst) is dst, "lost destination identity")
        equal(dst, source.t())
        return "npu"
    if key in ("resize_", "resize_as_"):
        target = (2, 3, 4) if seed else (6, 2)
        expected = source.flatten()[: int(torch.Size(target).numel())].reshape(target)
        arg = target if key == "resize_" else x.new_empty(target)
        require(fn(x, arg) is x, "resize did not mutate input")
        equal(x, expected)
        require(x.is_contiguous(), "expected contiguous shape")
        return "npu"
    dst = x.clone()
    if key == "set_":
        previous = dst.untyped_storage()
        result = fn(dst)
        require(
            previous.nbytes() >= source.numel() * source.element_size(),
            "original storage changed",
        )
        require(
            dst.numel() == 0 and dst.untyped_storage().nbytes() == 0,
            "expected empty storage",
        )
    else:
        if key.endswith("offset"):
            args = (2, [3, 2], [5, 1] if seed else [2, 1])
            result = fn(dst, x, *args)
            expected = source.as_strided(args[1], args[2], args[0])
        else:
            result = fn(dst, x[:, 1:].t())
            expected = source[:, 1:].t()
        equal(result, expected)
        require(
            aliases(dst, x)
            and dst.stride() == expected.stride()
            and dst.storage_offset() == expected.storage_offset(),
            "expected source view",
        )
    require(dst is result, "lost destination identity")
    return "npu"


def transforms(key, fn, seed):
    source = torch.arange(6.0).reshape(2, 3)
    if seed:
        source = source.T
    x = source.npu()
    if key == "_remove_batch_dim":
        y = fn(x, 1, 4, 0)
        require(y.stride(0) == 0, "lost broadcast")
        equal(y, source.expand(4, *source.shape))
    elif key == "_fw_primal":
        y = fn(x, 0)
        equal(y, source)
    else:
        ad = torch.autograd.forward_ad
        with ad.dual_level() as level:
            tangent = (source * 0.5).npu()
            if key == "_make_dual":
                y, dy = ad.unpack_dual(fn(x, tangent, level))
            else:
                y, dy = fn(ad.make_dual(x, tangent), level)
            equal(y, source)
            equal(dy, source * 0.5)
    require(aliases(y, x), "transform lost aliasing")
    return "npu"


def composite(key, fn, seed):
    generator = torch.Generator().manual_seed(70 + seed)

    def draw(*dims):
        return torch.randn(*dims, generator=generator) * 0.25

    if key.startswith("histogram."):
        data = torch.tensor([[-2.0, -1.0, -0.5, 0.0], [0.25, 0.5, 1.0, 2.0]])
        weight = (draw(*data.shape).abs() + 0.1) if seed else None
        args = dict(weight=weight, density=bool(seed))
        if key.endswith("bin_ct"):
            bins = 4
            args["range"] = (-1.0, 1.0)
        else:
            bins = torch.tensor([-1.0, -0.5, 0.25, 1.0])
        expected = torch.histogram(data, bins, **args)
        if weight is not None:
            args["weight"] = weight.npu()
        actual = fn(
            data.npu(), bins.npu() if isinstance(bins, torch.Tensor) else bins, **args
        )
        for a, b in zip(actual, expected, strict=True):
            equal(a, b, tol=2e-6)
        return "npu"
    if key == "to_sparse_backward":
        grad = draw(2, 3).npu()
        dx = fn(grad, grad.clone())
        equal(dx, grad.cpu())
        require(not aliases(dx, grad), "gradient was not copied")
    elif key.startswith("slow_conv"):
        rank = 2 if "2d" in key else 3
        kernel = [2] * rank
        x = draw(1, 2, *([3] * rank)).requires_grad_()
        w = draw(2, 3, *kernel).requires_grad_()
        stride = [1 + seed] * rank
        padding = [seed] * rank
        op = F.conv_transpose2d if rank == 2 else F.conv_transpose3d
        y = op(x, w, stride=stride, padding=padding)
        dy = draw(*y.shape)
        expected = torch.autograd.grad(y, (x, w), dy)
        actual = fn(
            dy.npu(), x.detach().npu(), w.detach().npu(), kernel, stride, padding
        )
        for a, b in zip(actual, expected, strict=True):
            equal(a, b, tol=2e-5)
    else:
        gates = draw(2, 12).requires_grad_()
        cx = draw(2, 3).requires_grad_()
        i, f, g, o = gates.chunk(4, dim=-1)
        active = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
        cy = active[1] * cx + active[0] * active[2]
        hy = active[3] * cy.tanh()
        dh, dc = draw(2, 3), draw(2, 3)
        dg, dx = torch.autograd.grad((hy, cy), (gates, cx), (dh, dc))
        expected = dg, dx, dg.sum(0) if seed else torch.empty(0)
        args = (dh, dc, cx, cy, torch.cat(active, dim=1))
        actual = fn(*(t.detach().npu() for t in args), bool(seed))
        for a, b in zip(actual, expected, strict=True):
            equal(a, b, tol=2e-5)
    return "npu"


def eigen(key, fn, seed):
    diagonal = torch.tensor([2.0 + seed, -1.0, 5.0])
    x = diagonal.diag().npu()
    if key == "linalg_ldl_factor_ex":
        ld, pivots, info = fn(x)
        equal(ld, diagonal.diag())
        equal(pivots, torch.arange(1, 4, dtype=torch.int32))
        require(info.item() == 0, "LDL factorization failed")
    else:
        if key.endswith("out"):
            out = torch.empty(3, dtype=torch.complex64, device=x.device)
            values = fn(x, out=out)
            require(values is out, "lost out identity")
        else:
            values = fn(x)
        require(
            values.device.type == "npu" and values.dtype == torch.complex64,
            "expected complex64",
        )
        equal(values.cpu().imag, torch.zeros(3), "cpu")
        equal(values.cpu().real.sort().values, diagonal.sort().values, "cpu")
    return "npu"


def quantized(key, fn, seed):
    size = [2, 4 + seed]
    opts = dict(dtype=torch.qint8, device="cpu")
    if "channel" in key:
        scales = torch.tensor([0.25, 0.5], dtype=torch.double)
        zeros = torch.tensor([0, 1])
        x = fn(size, scales=scales, zero_points=zeros, axis=0, **opts)
        equal(x.q_per_channel_scales(), scales, "cpu")
        equal(x.q_per_channel_zero_points(), zeros, "cpu")
        require(x.q_per_channel_axis() == 0, "channel axis")
    else:
        x = fn(size, scale=0.25, zero_point=seed, **opts)
        require(
            x.q_scale() == 0.25 and x.q_zero_point() == seed, "quantization parameters"
        )
    require(
        list(x.shape) == size and x.dtype == torch.qint8 and x.device.type == "cpu",
        "unexpected factory metadata",
    )
    return "cpu"


def sparse(key, fn, seed):
    dims = [3 + seed, 4]
    indices = torch.tensor([[0, 1], [1, 3]])
    values = torch.tensor([5.0, -2.0]) + seed
    x = torch.sparse_coo_tensor(indices, values, dims)
    if key in ("_dimI", "sparse_dim", "_dimV", "dense_dim", "_nnz"):
        require(
            fn(x) == (0 if key in ("_dimV", "dense_dim") else 2),
            "sparse rank or length",
        )
    elif key in ("_indices", "_values"):
        dst = fn(x)
        equal(dst, indices if key == "_indices" else values, "cpu")
        require(
            aliases(dst, x._indices() if key == "_indices" else x._values()),
            "lost sparse view",
        )
    elif key == "_coalesced_":
        require(fn(x, True) is x and x.is_coalesced(), "coalescing")
    elif key == "col_indices":
        csr = x.to_sparse_csr()
        equal(fn(csr), indices[1], "cpu")
    elif key.startswith("sparse_b"):
        axis = torch.tensor([0, 1, 2])
        offsets = torch.tensor([0, 1])
        data = torch.arange(8.0).reshape(2, 2, 2) + seed
        result = fn(axis, offsets, data, *([[4, 4]] if key.endswith("size") else []))
        expected = (
            torch.sparse_bsc if key.startswith("sparse_bsc") else torch.sparse_bsr
        )
        require(result.layout == expected, "block sparse layout")
        equal(result.to_dense(), torch.block_diag(*data.unbind()), "cpu")
    elif key == "resize_as_sparse_":
        template = torch.empty((6, 7), layout=torch.sparse_coo)
        require(fn(x, template) is x and x.size() == template.size(), "sparse resize")
        equal(x._values(), values, "cpu")
    elif key == "sparse_resize_and_clear_":
        require(
            fn(x, [1, 2], 2, 0) is x and x._nnz() == 0 and x.size() == (1, 2), "clear"
        )
    elif key == "_sparse_compressed_tensor_with_dims":
        y = fn(
            0,
            0,
            dims,
            [],
            torch.int64,
            dtype=torch.float32,
            layout=torch.sparse_csr,
            device=torch.device("cpu"),
        )
        require(
            y.layout == torch.sparse_csr and y._nnz() == 0 and list(y.shape) == dims,
            "CSR factory",
        )
    else:
        if key.endswith("out"):
            result = fn(2, 0, dims, out=x)
            require(result is x, "lost out identity")
        else:
            result = fn(2, 0, dims, device=torch.device("cpu"), dtype=torch.float32)
        require(
            result.layout == torch.sparse_coo
            and list(result.shape) == dims
            and result._nnz() == 0,
            "COO factory",
        )
    return "cpu"


def nested(key, fn, seed):
    data = torch.arange(15.0).reshape(5, 3) + seed
    items = list(data.split([2, 3]))
    sizes = torch.tensor([[2, 3], [3, 3]])
    strides = torch.tensor([[3, 1], [3, 1]])
    offsets = torch.tensor([0, 6])
    meta = {
        "_nested_tensor_size": sizes,
        "_nested_tensor_strides": strides,
        "_nested_tensor_storage_offsets": offsets,
    }
    if key in meta:
        x = torch.nested.nested_tensor(items)
        equal(fn(x), meta[key], "cpu")
        return "cpu"
    if key == "_nested_compute_contiguous_strides_offsets":
        actual = fn(sizes)
        for a, b in zip(actual, (strides, offsets), strict=True):
            equal(a, b, "cpu")
        return "cpu"
    if key == "_nested_view_from_jagged":
        y = fn(data, torch.tensor([0, 2, 5]), torch.empty(0))
        require(aliases(y.values(), data), "jagged buffer lost alias")
    elif key == "_nested_tensor_from_tensor_list":
        y = fn(items)
    else:
        y = fn(data.flatten(), sizes, strides, offsets)
        require(
            aliases(y.values(), data) != key.endswith("copy"), "unexpected buffer alias"
        )
    require(y.is_nested, "expected a nested tensor")
    for a, b in zip(y.unbind(), items, strict=True):
        equal(a, b, "cpu")
    return "cpu"


def run(args):
    if (
        torch.npu.device_count() != 1
        or fg.vendor_name != "ascend"
        or os.getenv("FLAGGEMS_TLE_ROUTE") != "agent"
    ):
        raise RuntimeError("select one idle Ascend device and enable Agent mode")
    if len(set(args.select)) != len(args.select):
        raise ValueError("duplicate selection")
    args.output.mkdir(parents=True, exist_ok=False)
    functions = {row[0]: row[1] for row in fg._FULL_CONFIG}
    groups = (
        (STORAGE, storage),
        (TRANSFORMS, transforms),
        (COMPOSITE, composite),
        (EIGEN, eigen),
        (QUANTIZED, quantized),
        (SPARSE, sparse),
        (NESTED, nested),
    )
    results = []
    for key in args.select:
        test = next(f for keys, f in groups if key in keys)
        kind = "registered" if key in functions else "python"
        row = dict(
            key=key,
            family=test.__name__,
            kind=kind,
            cases=[],
            phase="running",
            soc=torch.npu.get_device_name(torch.npu.current_device()),
        )
        results.append(row)
        try:
            fn = functions[key] if kind == "registered" else getattr(fg, key)
            row["implementation"] = fn.__module__ + "." + fn.__qualname__
            for seed in (0, 1):
                before = stats()
                with observe_launches() as events:
                    device = test(key, fn, seed)
                    torch.npu.synchronize()
                after = stats()
                require(
                    not events
                    and all(
                        after.get(k, 0) == before.get(k, 0)
                        for k in ("agent_launch", "tle_launch")
                    ),
                    "unexpected compiler launch",
                )
                row["cases"].append(dict(case=seed, device=device, agent_launches=0))
            row["phase"] = "passed"
        except Exception as exc:
            row.update(phase="failed", error=str(exc)[:500])
            (args.output / (key + ".err")).write_text(
                traceback.format_exc(), encoding="utf8"
            )
            if "5070" in str(exc):
                raise
        (args.output / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8"
        )
        print(key, row["phase"], row.get("error", "")[:100], flush=True)
    return all(r["phase"] == "passed" for r in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--select", choices=CASES, default=CASES, nargs="+")
    raise SystemExit(0 if run(parser.parse_args()) else 1)
