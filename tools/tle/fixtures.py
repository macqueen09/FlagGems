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

"""Small, auditable alternative calling conventions for the offline census.

Keep all parameter choices in the manifest. Read-only helper arguments may be
tiles rather than scalar JIT parameters. In that case build a real Triton caller
with the matching loads and invoke the original JIT without editing its body.
"""

import ast
import hashlib
import linecache
import math
import re

from inventory import name


def _dense(dims):
    return tuple(math.prod(dims[i + 1 :]) for i in range(len(dims)))


def _shape(profile, key):
    signature = profile["signature"]
    c = profile["constants"]
    width = profile["width"]
    if key in signature and signature[key].startswith("*"):
        return
    if key in c and isinstance(c[key], tuple):
        return
    low = key.lower()
    if low.endswith(("_mask", "_valid")) or low in (
        "mask",
        "valid",
        "in_range",
        "predicate",
    ):
        signature[key] = "i1"
    elif low in (
        "x",
        "y",
        "z",
        "t",
        "v",
        "val",
        "value",
        "values",
        "a",
        "b",
        "c",
        "acc",
        "accumulator",
        "tensor",
        "data",
        "logits",
        "scores",
        "src",
        "input",
        "grad",
    ):
        signature[key] = "fp32"
    elif low in ("idx", "offsets", "index", "indices", "count", "pos", "offset"):
        signature[key] = "i32"
    else:
        return
    return (width,)


def _tile_arguments(profile, fn, info):
    signature = profile["signature"]
    c = profile["constants"]
    calls = set(info["calls"])
    direct = set()
    matrix = bool({"dot", "dot_scaled", "trans", "permute"} & calls)
    axis2 = False
    for expr in ast.walk(fn):
        if isinstance(expr, ast.Call):
            op = name(expr.func).split(".")[-1]
            if op in (
                "reduce",
                "sum",
                "min",
                "max",
                "associative_scan",
                "argmax",
                "argmin",
                "dot",
                "dot_scaled",
                "trans",
                "permute",
                "gather",
                "reshape",
                "split",
                "join",
            ):
                direct.update(a.id for a in expr.args[:2] if isinstance(a, ast.Name))
                if any(
                    isinstance(arg, ast.Constant) and arg.value == 1
                    for arg in expr.args[1:]
                ):
                    axis2 = True
                if any(
                    kw.arg == "axis"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == 1
                    for kw in expr.keywords
                ):
                    axis2 = True
        if (
            isinstance(expr, ast.Attribute)
            and expr.attr in ("shape", "numel")
            and isinstance(expr.value, ast.Name)
        ):
            direct.add(expr.value.id)
        if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
            direct.add(expr.value.id)
    tiles = {}
    for k in signature:
        if k in profile["effects"]:
            continue
        if (
            k not in direct
            and not (direct and not profile["effects"])
            and k.lower() not in ("mask", "offsets")
        ):
            continue
        dims = _shape(profile, k)
        if dims:
            if matrix:
                dims = (16, 16)
            elif axis2:
                dims = (4, 4)
            if fn.name.startswith("_bf_") and "HALF" in c and "BLOCK" in c:
                dims = (2 * c["HALF"], c["BLOCK"])
            tiles[k] = dims
    static = {}
    if fn.name in ("program_id", "num_programs") and "axis" in signature:
        static["axis"] = 0
    if not tiles and not static:
        return
    params, scalars = {}, {}
    for i, (key, ty) in enumerate(signature.items()):
        if key in static:
            continue
        if key in tiles:
            ty = "*i8" if ty == "i1" else "*" + ty
        elif i in profile["scalars"]:
            scalars[len(params)] = profile["scalars"][i]
        params[key] = ty
    profile.update(
        signature=params, scalars=scalars, tensor_inputs=tiles, static_inputs=static
    )


def compact(profile, fn, info, alt):
    """Use nonzero feature masks, dense small shapes and consistent strides."""
    c = profile["constants"]
    width = profile["width"]
    sig = profile["signature"]
    scalars = profile["scalars"]
    flags = {
        "has_",
        "need_",
        "compute_",
        "return_",
        "with_",
        "write_",
        "do_",
        "requires_",
        "save_",
    }
    has_shape = any(
        k.lower() in ("shape", "sizes", "dims", "sh") and isinstance(v, tuple)
        for k, v in c.items()
    )
    index_ops = any(
        x in info["file"] for x in ("scatter", "gather", "argsort", "index_")
    )
    is_conv = "conv" in info["file"]
    profile["fixture"] = "compact"
    for key, value in c.items():
        low = key.lower()
        if "shape" in low and re.search(r"\d$", low):
            c[key] = 2
        elif low.startswith(tuple(flags)):
            c[key] = not alt
        elif low in (
            "axis_stride",
            "out_axis_stride",
            "stride_axis",
            "stride_dim",
            "stride_k",
            "stride_n",
        ):
            c[key] = 1
        elif (
            has_shape
            and re.fullmatch(r"[a-z]{1,3}s\d?", low)
            and low not in ("bs", "ks", "os")
        ):
            c[key] = (width // 2, 1)
        elif isinstance(value, tuple):
            if "stride" in low:
                dims = (2,) * (len(value) - 1) + (width // 2,)
                c[key] = _dense(dims)
            elif "shape" in low or low in ("sizes", "sh"):
                c[key] = (2,) * (len(value) - 1) + (width // 2,)
        elif low in (
            "log_block",
            "log2_block",
            "log2_block_size",
            "log_block_size",
            "log2n",
            "log_n",
        ):
            c[key] = width.bit_length() - 1
        elif low in (
            "warps",
            "num_warps",
            "num_cores",
            "cores",
            "ncores",
            "ncores_c",
            "parts",
            "split_k",
        ):
            c[key] = 1
        elif low in ("half", "block_half", "half_block"):
            c[key] = width // 2
        elif low in ("rank", "num_dims", "n_dim", "ndim", "d_const", "ndims"):
            c[key] = 2
        elif low in (
            "is_double",
            "is_fp64",
            "use_fp64",
            "fp64",
            "use_double",
            "double",
            "is_complex",
        ):
            c[key] = False
        elif low in ("invn", "inv_n", "inv_count"):
            c[key] = 1.0 / width
        elif key == "MODE" and "batch_norm" in info["file"]:
            c[key] = 0xFD
        elif low in (
            "needx",
            "needy",
            "needw",
            "needb",
            "gx",
            "gy",
            "gw",
            "gb",
            "dx",
            "dy",
        ):
            c[key] = not alt
        elif is_conv:
            if re.fullmatch(r"(?:dil|stride|k|pad)\d+", low):
                c[key] = int(not low.startswith("pad"))
            elif low in (
                "taps",
                "ks",
                "g",
                "groups",
                "stride_h",
                "stride_w",
                "kh",
                "kw",
            ):
                c[key] = 1
            elif low in ("ci", "co", "ng", "cg", "np", "co_tile", "ci_tile", "dense"):
                c[key] = 16
            elif low in ("i0", "i1", "i2", "h", "w", "oh", "ow", "ih", "iw"):
                c[key] = 2
        if key == "DT" and fn.name.startswith(("_unpack4", "_pack4")):
            c[key] = {"tl_dtype": "fp16"}
    for i, (k, ty) in enumerate(sig.items()):
        low = k.lower()
        if ty.startswith("*"):
            if any(
                x in low
                for x in (
                    "ptrs_ptr",
                    "addr_ptr",
                    "pointers_ptr",
                    "addresses",
                    "ptr_table",
                    "pointer_table",
                    "array_of_ptr",
                )
            ):
                sig[k] = "*i64"
            elif index_ops and low in ("i", "ind", "idx", "indices", "index", "indptr"):
                sig[k] = "*i32"
            elif (
                index_ops
                and "argsort" in info["file"]
                and low in ("out", "o", "output", "y")
            ):
                sig[k] = "*i64"
            elif low.startswith("mask"):
                sig[k] = "*i1"
            elif "fp8" in info["file"] and low in (
                "x",
                "x_ptr",
                "input_ptr",
                "src_ptr",
                "inp",
            ):
                sig[k] = "*i8"
            continue
        if low.endswith(("_mask", "_valid")) or low in (
            "mask",
            "valid",
            "in_range",
            "predicate",
        ):
            sig[k], scalars[i] = "i1", True
        elif low in (
            "min_val",
            "max_val",
            "neg_inf",
            "pos_inf",
            "grad_scale",
            "factor",
            "invn",
        ):
            sig[k], scalars[i] = "fp32", -1e4 if low == "neg_inf" else 1.0
        elif (
            low in ("x", "y", "s", "z", "val", "a", "b", "v", "input", "value")
            and not profile["effects"]
        ):
            if "f64" in fn.name or "double" in fn.name:
                sig[k], scalars[i] = "fp64", 0.5
            elif "unpack" in fn.name:
                sig[k], scalars[i] = "i64", 1
            elif not alt:
                sig[k], scalars[i] = "fp32", 1.0
        elif "stride" in low or re.fullmatch(r"(?:[xygs]s?|stride_?)\d+", low):
            if ty in ("i32", "i64"):
                scalars[i] = (
                    width
                    if low.endswith(("0", "_m", "row", "_h", "_am", "_bk", "_cm"))
                    else 1
                )
        elif low in (
            "batch",
            "batches",
            "bs",
            "num_heads",
            "batch_size",
            "groups",
            "cores",
            "num_cores",
        ):
            scalars[i] = 1
    if alt:
        _tile_arguments(profile, fn, info)
    _contracts(profile, fn, info, alt)


def pointer_tile(name, view, sig):
    """Generate a dense matrix of addresses or a repeated counter address."""
    dims = tuple(view["shape"])
    repeat = view.get("repeat", False)
    if (
        type(repeat) is not bool
        or type(view.get("transpose", False)) is not bool
        or not (
            len(dims) == 2 or (repeat and len(dims) == 1 and not view.get("transpose"))
        )
        or not all(type(d) is int and d > 0 and d & (d - 1) == 0 for d in dims)
        or math.prod(dims) > 65536
        or name not in sig
        or not name.isidentifier()
        or not sig[name].startswith("*")
    ):
        raise ValueError("invalid pointer tile")
    if repeat:
        ptr = f"({name} + tl.zeros({dims}, tl.int32))"
    else:
        ptr = f"tl.reshape({name} + tl.arange(0, {math.prod(dims)}), {dims})"
    return f"tl.trans({ptr})" if view.get("transpose") else ptr


def wrapper(fn, original, profile):
    """Materialize tile inputs in an ordinary Triton caller visible to inspect."""
    import triton
    import triton.language as tl

    sig = profile["signature"]
    args = list(sig) + [f"{k}: tl.constexpr" for k in profile["constants"]]
    lines = [f"def fixture_entry({', '.join(args)}):"]
    actual = []
    for arg in fn.args.posonlyargs + fn.args.args:
        k = arg.arg
        if k in profile["static_inputs"]:
            value = profile["static_inputs"][k]
            if isinstance(value, dict) and "dtype" in value:
                actual.append(
                    "tl."
                    + {"i32": "int32", "fp32": "float32", "fp16": "float16"}[
                        value["dtype"]
                    ]
                )
            elif isinstance(value, dict) and "iota" in value:
                n, step = value["iota"], value.get("step", 1)
                if not (
                    type(n) is type(step) is int
                    and 0 < n <= 65536
                    and n & (n - 1) == 0
                    and 0 < step < 2**31 // n
                ):
                    raise ValueError("invalid fixture coordinate vector")
                actual.append(f"(tl.arange(0, {n}) * {step})")
            elif isinstance(value, dict) and "operands" in value:
                names = value["operands"]
                if not names or not all(t in sig and t.isidentifier() for t in names):
                    raise ValueError("invalid argument pack")
                actual.append("(" + ", ".join(names) + ",)")
            else:
                actual.append(repr(value))
        elif k in profile.get("pointer_tiles", {}):
            actual.append(pointer_tile(k, profile["pointer_tiles"][k], sig))
        elif k in profile["tensor_inputs"]:
            shape = profile["tensor_inputs"][k]
            n = math.prod(shape)
            token = f"tl.load({k} + tl.arange(0, {n}))"
            # A logical predicate is stored in bytes at the GM boundary.
            # Persist this distinction so replay can recreate the i1 tensor.
            if sig[k] == "*i1":
                profile.setdefault("predicate_inputs", []).append(k)
                sig[k] = "*i8"
            if sig[k] == "*i8" and (
                k.lower().endswith("mask") or k in profile.get("predicate_inputs", ())
            ):
                token = f"({token} != 0)"
            if len(shape) > 1:
                token = f"tl.reshape({token}, {shape})"
            actual.append(token)
        else:
            actual.append(k)
    lines.append(f"    return original({', '.join(actual)})")
    text = "\n".join(lines) + "\n"
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = "<tle_fixture_" + digest + ">"
    linecache.cache[path] = (len(text), None, text.splitlines(True), path)
    env = dict(tl=tl, original=original, __name__="tle_fixture_" + digest)
    exec(compile(text, path, "exec"), env)
    profile["wrapper"] = text
    return triton.jit(env["fixture_entry"])


def _assertions(fn, constants):
    """Apply simple equality constraints from unconditional tl.static_assert."""

    def apply(test):
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            for term in test.values:
                apply(term)
        if (
            isinstance(test, ast.UnaryOp)
            and isinstance(test.op, ast.Not)
            and isinstance(test.operand, ast.Name)
        ):
            if test.operand.id in constants:
                constants[test.operand.id] = False
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return
        left, right = test.left, test.comparators[0]
        if (
            isinstance(test.ops[0], ast.Eq)
            and isinstance(left, ast.Name)
            and left.id in constants
        ):
            if isinstance(right, ast.Constant) and type(right.value) in (int, bool):
                constants[left.id] = right.value
            elif (
                isinstance(right, ast.BinOp)
                and isinstance(right.op, ast.Add)
                and isinstance(right.left, ast.Name)
                and isinstance(right.right, ast.Constant)
            ):
                v = constants.get(right.left.id)
                if type(v) is int and type(right.right.value) is int:
                    constants[left.id] = v + right.right.value
        if (
            isinstance(test.ops[0], ast.Lt)
            and isinstance(left, ast.Constant)
            and isinstance(right, ast.Name)
            and type(left.value) is int
            and 0 < left.value <= 1024
            and type(constants.get(right.id)) is int
            and constants[right.id] <= left.value
        ):
            constants[right.id] = 1 << left.value.bit_length()

    for expr in fn.body:
        if isinstance(expr, ast.Expr) and isinstance(expr.value, ast.Call):
            condition = expr.value
            if name(condition.func).endswith(".static_assert") and condition.args:
                apply(condition.args[0])


def _contracts(profile, fn, info, alt):
    """Honor layout and scalar type constraints of explicitly scheduled kernels."""
    c = profile["constants"]
    sig = profile["signature"]
    scalars = profile["scalars"]
    _shape_arguments(profile, fn, info, alt)
    _dense_layouts(profile, fn, info)
    _assertions(fn, c)
    if type(c.get("N")) is int and type(c.get("BLOCK")) is int and "LOG_BLOCK" in c:
        c["BLOCK"] = max(c["BLOCK"], 1 << (c["N"] - 1).bit_length())
        c["LOG_BLOCK"] = c["BLOCK"].bit_length() - 1
    if fn.name.startswith("_argsort_medium"):
        c["BLOCK"] = 512
    if "argsort" in info["file"]:
        for key in sig:
            if key.lower() in ("values", "inp", "value", "x", "input", "src"):
                if "byte" in fn.name or c.get("BITS") == 8:
                    ty = "i8"
                elif "narrow" in fn.name:
                    ty = "fp16"
                elif "int64" in fn.name:
                    ty = "i64"
                else:
                    ty = "fp32"
                if sig[key].startswith("*"):
                    sig[key] = "*" + ty
                else:
                    sig[key] = ty
                    scalars[list(sig).index(key)] = 1.0 if ty.startswith("fp") else 1
            if key.lower() in ("indices", "idx", "idx_ptr", "perm", "ids") and sig[
                key
            ].startswith("*"):
                sig[key] = "*i32"
    if "shift" in info["file"]:
        for k, v in dict(NS=2, STAGES=5, KILL=-32).items():
            if k in c:
                c[k] = v
    if "bitwise" in info["file"] and "DT" in c:
        c["DT"] = {"tl_dtype": "i32"}
    if "w8a8" in info["file"]:
        for k in sig:
            if k.upper() == "PARTIAL":
                sig[k] = "*i32"
            if k.upper() in ("A", "B", "A_PTR", "B_PTR", "X", "W") and sig[
                k
            ].startswith("*"):
                sig[k] = "*i8"
    if fn.name == "_im2col_rows":
        c.update(
            PACK_PLANES=False,
            MERGE=False,
            STRIP=False,
            TRANSPOSE=False,
            CONTIGUOUS_WIDTH=False,
        )
        sig["x"] = sig["out"]
    if fn.name == "diagonal_copy_dma_kernel":
        sig["src"] = sig["dst"]
        scalars.pop(list(sig).index("src"), None)
    if "topk_w8a16_fp8" in info["file"] and "_ascend" in info["file"]:
        sizes = dict(
            B=32,
            KEEP=8,
            WIDTH=64,
            K=8,
            P=4,
            N=32,
            G=32,
            NG=1,
            STAGE=0,
            GROUPS=1,
            PREFIX=False,
            M=1,
            TOTAL=1,
            CORES=1,
            C=1,
            E5=False,
        )
        if fn.name == "_merge_stage":
            sizes["B"] = 128
        if fn.name == "_row_select":
            sizes["N"] = 4096
        for k in c:
            if k in sizes:
                c[k] = sizes[k]
        tiles = {
            "_prefix_view": dict(pairs=(64, "fp32")),
            "_merge_stage": dict(pairs=(256, "fp32")),
            "_sort": dict(v=(32, "fp32"), ids=(32, "u32")),
            "_compact": dict(key=(32, "fp16"), values=(32, "fp16")),
            "_gather_only": dict(values=(32, "fp16"), mask=(2, "u16")),
        }.get(fn.name, {})
        if tiles:
            profile.setdefault("static_inputs", {})
            for key, (size, ty) in tiles.items():
                profile.setdefault("tensor_inputs", {})[key] = (size,)
                sig[key] = "*" + ty
                scalars.pop(list(sig).index(key), None)
        for k, ty in dict(
            Q="*i8",
            S="*fp16",
            V="*fp32",
            Output="*fp16",
            Indices="*i32",
            J="*i32",
            Index="*i16",
        ).items():
            if k in sig:
                sig[k] = ty
                scalars.pop(list(sig).index(k), None)


def _dense_layouts(profile, fn, info):
    """Set mutually consistent stride families, including metadata held in constexprs.

    Different operators spell the same row pitch as e.g. stride_om, stride_qm,
    sWm or out_row_stride. Never bind both non-singleton axes to unit stride.
    The footprint proof must still accept the complete address expression.
    """
    constants, signature = profile["constants"], profile["signature"]
    scalars = profile["scalars"]
    width = profile["width"]
    path = info["file"]
    combined = {
        **constants,
        **{k: scalars[i] for i, k in enumerate(signature) if i in scalars},
    }
    keys = {k.lower() for k in combined}
    is_attention = any(k in path for k in ("attn", "attention", "flash", "sdpa"))
    is_conv = "conv" in path
    nchw = {
        "input_n_stride": width * 4,
        "input_c_stride": 4,
        "input_height_stride": 2,
        "input_width_stride": 1,
        "output_n_stride": width * 4,
        "output_c_stride": 4,
        "output_height_stride": 2,
        "output_width_stride": 1,
        "weight_ci_stride": width,
        "weight_co_stride": 1,
        "weight_height_stride": 1,
        "weight_width_stride": 1,
        "input_channels": width,
        "output_channels": width,
        "input_width": 2,
        "input_height": 2,
        "output_width": 2,
        "output_height": 2,
        "weight_width": 1,
        "weight_height": 1,
        "stride_height": 1,
        "stride_width": 1,
        "padding_width": 0,
        "padding_height": 0,
        "sd": 1,
        "sh": 1,
        "sw": 1,
        "kd": 1,
        "kh": 1,
        "kw": 1,
        "dd": 1,
        "dh": 1,
        "dw": 1,
        "pd": 0,
        "ph": 0,
        "pw": 0,
        "d": 2,
        "h": 2,
        "w": 2,
        "od": 2,
        "oh": 2,
        "ow": 2,
        "hw": 4,
        "w_out": 2,
        "xsn": width * 4,
        "xsc": 4,
        "xsh": 2,
        "xsw": 1,
        "osn": width * 4,
        "osc": 4,
        "osh": 2,
        "osw": 1,
        "w_sn": width,
        "w_sk": 1,
        "w_sc": 1,
        "so_co": width,
        "so_ci": 1,
        "so_kh": 1,
        "so_kw": 1,
    }
    for k, old in combined.items():
        if not isinstance(old, int):
            continue
        low = k.lower()
        value = None
        if is_conv and low in nchw:
            value = nchw[low]
        elif "_pad_circular" in path:
            if low in ("w", "h", "d"):
                value = 4
            elif low in ("wo", "ho", "do"):
                value = 6
            elif low.startswith("pl") or low.startswith("pr"):
                value = 1
        elif "outer1_size" in keys and low.endswith("_stride"):
            if low.endswith("component_stride"):
                value = 1
            elif low.endswith("outer1_stride"):
                value = 3
            elif low.endswith("outer0_stride"):
                value = 3 * width
        elif low in (
            "block_id",
            "pid_r",
            "col_base",
            "pid",
            "start_row",
            "start_col",
            "j0",
        ):
            value = 0
        elif low in ("log2_block_size", "log2_block", "log_block"):
            continue
        elif low in ("s_lead", "s_dim", "s_trail"):
            value = {"s_lead": width * width, "s_dim": width, "s_trail": 1}[low]
        elif re.fullmatch(r"(?:stride_|s_?)[a-z]{1,2}_?[mnkdbhz]", low) and (
            low.startswith("stride_")
            or any(x != low and x[:-1] == low[:-1] for x in keys)
        ):
            # E.g. strides for the A/B operands and output matrix or Q/K/V/O.
            prefix, axis = low[:-1], low[-1]
            suffixes = {x[-1] for x in keys if x[:-1] == prefix}
            if axis in ("b", "z"):
                value = width * width
            elif axis == "h":
                value = width * width if is_attention else width
            elif axis == "m":
                value = width
            elif axis == "n":
                value = width if suffixes & {"k", "d"} else 1
            elif axis == "k":
                value = (
                    width
                    if "n" in suffixes and "m" not in suffixes and not is_attention
                    else 1
                )
            elif axis == "d":
                value = 1
        elif "stride" in low:
            if low.endswith(
                (
                    "stride_batch",
                    "batch_stride",
                    "stride_b",
                    "stride_t",
                    "stride_s",
                    "plane_stride",
                )
            ):
                value = width * width
            elif low.endswith(
                (
                    "stride_row",
                    "row_stride",
                    "stride_m",
                    "stride_seqlen",
                    "feat_stride",
                    "r_stride",
                    "stride_q",
                    "stride_h",
                    "stride_r",
                    "stride_l",
                    "stride_0",
                    "stride_head",
                )
            ):
                value = width
            elif low.endswith(
                (
                    "spatial_stride",
                    "stride_k",
                    "stride_i",
                    "stride_n",
                    "stride_d",
                    "stride_f",
                    "stride_c",
                    "stride_1",
                    "stride_headsize",
                    "stride_col",
                )
            ):
                value = 1
            if low == "stride_b" and "cholesky_solve" in path:
                value = width
            if low == "ostride" and "xdim" in keys:
                value = width
        elif low in ("s0", "s1", "s2") and "s1" in keys:
            value = width ** max(0, (2 if "s2" in keys else 1) - int(low[1:]))
        if value is not None:
            if k in constants:
                constants[k] = value
            else:
                scalars[list(signature).index(k)] = value


def _shape_arguments(profile, fn, info, alt):
    """Use tuples for parameters passed to a strided-offset helper."""
    c = profile["constants"]
    sig = profile["signature"]
    scalars = profile["scalars"]
    w = profile["width"]
    shapes = set()
    strides = set()
    vector_args = {}
    source = ast.unparse(fn)
    for call in ast.walk(fn):
        if not isinstance(call, ast.Call):
            continue
        tag = name(call.func).split(".")[-1]
        if tag == "len" and call.args and isinstance(call.args[0], ast.Name):
            k = call.args[0].id
            if any(v in k.lower() for v in ("shape", "size", "dim", "stride")):
                (strides if "stride" in k.lower() else shapes).add(k)
        if len(call.args) >= 3 and any(
            v in tag.lower() for v in ("offset", "_off", "strid")
        ):
            for a, b in zip(call.args, call.args[1:]):
                if isinstance(a, ast.Name) and isinstance(b, ast.Name):
                    if (
                        a.id in c
                        and b.id in c
                        and re.search("SH$|SHAPE$|SIZES$|TARGET$", a.id.upper())
                    ):
                        shapes.add(a.id)
                        strides.add(b.id)
        if tag == "pointer_type":
            for k, ty in sig.items():
                if ty.startswith("*") and any(
                    s in k.lower() for s in ("meta", "ptrs", "addr", "pointer")
                ):
                    sig[k] = "*i64"
        if tag == "associative_scan" and call.args:
            args = call.args[0]
            if isinstance(args, ast.Tuple) and not profile["effects"]:
                for t in args.elts:
                    if isinstance(t, ast.Name) and t.id in sig:
                        vector_args[t.id] = "i32" if "ind" in t.id.lower() else "fp32"
                if len(call.args) > 1 and isinstance(call.args[1], ast.Name):
                    axis = call.args[1].id
                    if axis in sig:
                        profile.setdefault("static_inputs", {})[axis] = 0
    if "OSH" in c and "OSTR" in c:
        shapes.add("OSH")
        strides.add("OSTR")
    if "RSH" in c and "RSTR" in c:
        shapes.add("RSH")
        strides.add("RSTR")
    if "SH" in c and any(t in c for t in ("XS", "GS", "ST", "TS")):
        shapes.add("SH")
        strides.update(k for k in ("XS", "GS", "ST", "TS", "WS", "MS", "RS") if k in c)
    if "XSH" in c and "OSH" in c:
        shapes.update(("XSH", "OSH"))
        strides.update(("XS", "OS"))
    if "RSHAPE" in c and "VSTRIDES" in c and "TARGET" in c:
        shapes.add("TARGET")
    if fn.name in ("part_max_with_index", "part_min_with_index"):
        vector_args.update({k: "i32" if "ind" in k.lower() else "fp32" for k in sig})
    if alt and not profile["effects"]:
        for k in sig:
            if k.lower() in (
                "vals",
                "inp_vals",
                "in_indices_vals",
                "val1",
                "val2",
                "idx1",
                "idx2",
            ):
                vector_args[k] = (
                    "i32" if "ind" in k.lower() or "idx" in k.lower() else "fp32"
                )
    static = profile.get("static_inputs", {})
    for k in shapes | strides:
        value = (w // 2, 1) if k in strides else (2, w // 2)
        if k in c:
            c[k] = value
        elif k in sig and k not in profile["effects"]:
            static[k] = value
    if vector_args or static:
        profile["static_inputs"] = static
        tiles = profile.setdefault("tensor_inputs", {})
        for k, ty in vector_args.items():
            tiles[k] = (w,)
            sig[k] = "*" + ty
        new_sig, values = {}, {}
        for i, (k, ty) in enumerate(sig.items()):
            if k in static:
                continue
            if i in scalars and not ty.startswith("*"):
                values[len(new_sig)] = scalars[i]
            new_sig[k] = ty
        sig.clear()
        sig.update(new_sig)
        scalars.clear()
        scalars.update(values)
    if re.search(r"\b(?:4294967295|6364136223846793005|9223372036854775807)\b", source):
        for k, ty in sig.items():
            if ty in ("i32", "*i32"):
                sig[k] = ty.replace("i32", "i64")
