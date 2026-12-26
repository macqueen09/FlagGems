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

"""Typed compile fixtures for JIT helpers, shape tuples and packed buffers.

A prototype describes one caller. Preserve its scalar values, tile shapes,
constexprs and operand packs for replay. Only AST parameters are changed.
This module never modifies a kernel or defines a substitute for a failing op.
"""

import ast
import re

from inventory import name


def callback(kind):
    """Higher-order foreach kernels receive a scalar function from their caller."""
    import triton

    @triton.jit
    def unary(x):
        return -x

    @triton.jit
    def binary(x, y):
        return x + y

    @triton.jit
    def ternary(x, y, z, scale):
        return x + scale * y * z

    @triton.jit
    def complex_pair(x, y):
        return x, -y

    return {
        "unary": unary,
        "binary": binary,
        "ternary": ternary,
        "complex_pair": complex_pair,
    }[kind]


class Fixture:
    """Preserve the MLIR argument order across static and tile arguments."""

    def __init__(self, profile):
        self.profile = profile
        self.signature = profile["signature"]
        keys = list(self.signature)
        self.values = {keys[i]: v for i, v in profile["scalars"].items()}
        self.constants = profile["constants"]
        self.static = profile.setdefault("static_inputs", {})
        self.tiles = profile.setdefault("tensor_inputs", {})
        self.width = profile["width"]

    def scalar(self, k, ty, v):
        if k in self.signature:
            self.tiles.pop(k, None)
            self.signature[k] = ty
            self.values[k] = v

    def value(self, k, v):
        if k in self.constants:
            self.bind(k, v)
        elif (
            k in self.values
            and k not in self.tiles
            and k in self.signature
            and not self.signature[k].startswith("*")
        ):
            self.values[k] = v

    def pointer(self, k, ty):
        if k in self.signature:
            self.tiles.pop(k, None)
            self.signature[k] = "*" + ty

    def tile(self, k, dtype, *shape):
        if k in self.signature:
            self.signature[k] = "*" + dtype
            self.tiles[k] = tuple(shape or (self.width,))

    def bind(self, k, val):
        if k in self.constants:
            self.constants[k] = val
        elif k in self.static or k in self.signature:
            self.tiles.pop(k, None)
            self.signature.pop(k, None)
            self.static[k] = val

    def pack(self, k, count, dtype):
        if k in self.signature:
            variables = [k + "_part" + str(i) for i in range(count)]
            self.bind(k, {"operands": variables})
            for var in variables:
                if var in self.signature:
                    raise ValueError("name collision in tuple fixture")
                self.signature[var] = "*" + dtype

    def finish(self):
        self.profile["scalars"] = {
            i: self.values[k]
            for i, (k, ty) in enumerate(self.signature.items())
            if not ty.startswith("*")
        }


def _shapes(f, fn, alt):
    # The original JIT accepts tuple-valued arguments that may be indexed,
    # transposed or passed as one argument to another DSL function.
    args = {a.arg for a in fn.args.args}
    subs = {
        x.value.id
        for x in ast.walk(fn)
        if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name)
    }
    width = f.width
    for k in args & (set(f.static) | set(f.signature)):
        low = k.lower()
        if k not in subs and not (
            low.endswith(("strides", "sizes", "shape"))
            and any(v.lower().endswith(("shape", "sizes")) for v in args)
        ):
            continue
        if low in (
            "bin_counts",
            "sizes",
            "shape",
            "encoded_sizes",
            "dims",
            "input_sizes",
            "output_shape",
        ):
            f.bind(k, (2, width // 2))
        if low.endswith(("strides", "strides_")):
            f.bind(k, (width // 2, 1))
    if fn.name.startswith("histogramdd"):
        f.pack("edge_ptrs", 2, "fp32")
        f.bind("bin_counts", (2, width // 2))
        f.bind("bin_sizes", (2, width // 2))
        f.bind("out_strides", (width // 2, 1))
    if fn.name.startswith("_eb_backward_") and fn.name.endswith("_packed"):
        for k in f.signature:
            f.pointer(
                k, "fp32" if k in ("grad", "acc", "out", "weights", "values") else "i32"
            )
    if fn.name.startswith(("_truncate_indexed", "_trunc_out", "_sign_strided")):
        f.bind("mantissa", 0)
        f.bind("DOUBLE_WORDS", False)
        f.bind("WIDE", False)
        f.bind("wide", False)
    if fn.name.startswith("foreach_") or "fn" in f.constants:
        for k in f.constants:
            if k.endswith("_DT") or k == "DT":
                f.constants[k] = {"tl_dtype": "fp16" if alt else "fp32"}
        if "fn" in f.constants:
            kind = next((k for k in ("binary", "ternary") if k in fn.name), "unary")
            if "c2c" in fn.name:
                kind = "complex_pair"
            elif "c2r" in fn.name:
                kind = "binary"
            f.constants["fn"] = {"operator": kind}
        for k in f.signature:
            if k in ("meta_ptr", "meta", "ptrs") or k.endswith("_raw"):
                f.pointer(k, "i64")


def _numeric(f, fn, module, alt):
    label = fn.name
    low = label.lower()
    integral = "bitwise" in module or low.startswith(
        (
            "_or_",
            "and_tensor",
            "_bor_",
            "_isreal_c128",
            "_complex_copy",
            "_complex_transpose",
            "_coalesce",
            "_embedding_bag_check_flags",
            "_key_all",
            "_key_pool",
            "_gid_",
        )
    )
    for k, ty in f.signature.items():
        key = k.lower()
        if ty.startswith("*") and k not in f.tiles:
            if integral or key in (
                "key_ptr",
                "cnt_ptr",
                "total_ptr",
                "keyin_ptr",
                "cnt",
                "counts",
                "g_key_out",
                "y_key",
                "tile_sum_ptr",
                "block_sum_ptr",
                "s_ptr",
                "keyin",
                "hist_ptr",
                "metadata",
                "error",
                "errors",
            ):
                f.pointer(
                    k, "i64" if label.startswith(("_key_", "_gid_")) or alt else "i32"
                )
            elif "nonzero_static" in label:
                f.pointer(k, "fp32" if key in ("x_ptr", "input_ptr") else "i64")
            elif "unique" in module and (
                "sum" in key or "prefix" in key or "cum" in key
            ):
                f.pointer(k, "i64" if alt else "i32")
            elif "fp64" in label and key in (
                "x",
                "x_ptr",
                "input",
                "inp",
                "values",
                "input_ptr",
            ):
                f.pointer(k, "fp64")
            elif "hist" in key or "bucket" in key:
                f.pointer(k, "i32")
        elif not ty.startswith("*"):
            if key in (
                "x_f32",
                "xf",
                "log_beta",
                "a_min",
                "b_min",
                "a_max",
                "b_max",
                "mu",
                "lambda_",
                "alpha_val",
                "p_val",
                "step_float",
                "slope",
                "lo_val",
                "hi_val",
            ) or (label == "logspace_kernel" and key in ("base", "start", "end")):
                f.scalar(k, "fp32", 0.5)
            elif key == "base" and label != "logspace_kernel":
                f.scalar(k, "i32", 0)
            elif integral and key in ("scalar", "other", "value"):
                f.scalar(k, "i32", 1)
            elif label == "_mix32":
                f.scalar(k, "u32", 7)
    if "nonzero_static" in label:
        f.bind("fill_value", -1)
        f.bind("IS_BFLOAT16", False)
        f.bind("IS_COMPLEX", False)
        f.bind("total_out", 2 * f.width)
    if label == "_wrapped_quantized_linear_prepacked_kernel":
        f.pointer("weight", "i8")
    if label == "_sparse_reduce_kernel":
        for k in ("s_ptr", "y_key", "g_idx"):
            f.pointer(k, "i64")
    if label.startswith("_sspm_scan"):
        f.pointer("cnt_ptr", "i32")
    if "f16" in label or "bf16" in label or low == "_trunc":
        for key in ("x", "v", "z", "value", "a"):
            if key in f.signature and not f.signature[key].startswith("*"):
                f.scalar(key, "bf16" if "bf16" in low else "fp16", 1.0)
    if label.startswith("_fp64"):
        f.scalar("x", "fp64", 1.0)
    if label in ("_expm1_grad", "_ascend_bilinear_triangle_weight", "_aten_pow_scalar"):
        for key in f.signature:
            f.scalar(key, "fp32", 0.5)
    if label.startswith(
        (
            "_selu_",
            "_adamw_correction",
            "_digamma_body",
            "poisson_inverse",
            "_complex_logaddexp",
            "_zeta_compute",
        )
    ):
        for key in f.signature:
            f.scalar(key, "fp32", 0.5)


def _tensors(f, fn, alt):
    """Make input tiles explicit when a JIT body is normally inlined."""
    sym = fn.name
    w = f.width
    if sym in ("_zeta_compute", "_quantize_mxfp4_pair"):
        for k in f.signature:
            f.tile(k, "fp32", w)
    if sym == "_cauchy_kernel":
        f.bind("EVICTION", "")
        f.bind("SHAPE", (2, w * 2))
        f.bind("STRIDES", (w * 2, 1))
        f.scalar("median", "fp32", 0.0)
        f.scalar("sigma", "fp32", 1.0)
        f.scalar("n", "i32", w * 4)
    if sym == "_geqrf_column_kernel":
        for k, v in (("m", w), ("k", 2), ("j0", 0), ("c", 1), ("sWb", 2 * w)):
            f.scalar(k, "i32", v)
    if sym == "_mode_sort_histogram_by_bucket":
        for k, v in (
            ("N", 32),
            ("BINS", 16),
            ("PASSES", 8),
            ("BITS", 4),
            ("BLOCK", 32),
        ):
            f.bind(k, v)
        f.pointer("arr_ptr", "i32")
        f.pointer("out_ptr", "i32")
    if sym == "glu_kernel_tle":
        for k, v in (
            ("D_P2", w),
            ("D", w - 1),
            ("ROWS_PER_PROGRAM", 1),
            ("LOOP_UNROLL", 1),
        ):
            f.bind(k, v)
        f.scalar("stride_xn", "i32", (w - 1) * 2)
        f.scalar("stride_outn", "i32", w - 1)
    if sym == "_scatter_tiles" and "TLE_SCAN" in f.constants:
        for k in (
            "Totals",
            "Prefix",
            "GroupPrefix",
            "Source",
            "Histogram",
            "Ordered",
            "Result",
        ):
            f.pointer(k, "i32")
        for k in ("tiles", "groups"):
            f.scalar(k, "i32", 1)
        for k, v in (
            ("TLE_SCAN", True),
            ("USE_TLE", False),
            ("FUSED", False),
            ("SINGLE_GROUP", True),
            ("FIRST", True),
            ("TILE", 32),
        ):
            f.bind(k, v)
    if sym == "diagonal_copy_dma_kernel":
        f.bind("SPLIT", True)
        f.bind("WIDE_INDEX", alt)
        f.bind("BLOCK", 32)
        for k, v in (
            ("group", 1),
            ("rows", 1),
            ("length", 8),
            ("start", 0),
            ("row_stride", 64),
            ("diagonal_stride", 9),
        ):
            f.scalar(k, "i32", v)
    if sym == "raw_pack_weights_tap_co_ci":
        f.bind("CG", 16)
    if sym == "_bor_dsa":
        f.bind("DT", {"tl_dtype": "i32"})
        f.bind("BLOCK", 8)
        f.scalar("n", "i32", 8)
    if sym in ("_get_finfo_val", "_min_value", "_get_iinfo_val", "get_dtype_min"):
        f.bind("dtype", {"dtype": "i32" if "iinfo" in sym else "fp32"})
        f.bind("return_max", not alt)
    if sym in ("_bfly", "_nv_butterfly"):
        for k in f.signature:
            f.tile(k, "fp32", f.constants.get("N", w), f.constants.get("BLOCK", w))
    if sym in (
        "_loss_pair",
        "_extrema",
        "_small_loss_at",
        "_search_small_bounds",
        "_walk",
    ):
        f.tile("x", "fp32")
        f.tile("lane", "i32")
        f.bind("RESIDENT", True)
    if sym.startswith(
        (
            "_chunk_",
            "_dense_float_floor",
            "_nonzero_static_local_rank",
            "_binary_gcd",
            "_cheb_t_",
            "_standard_gamma_backward",
            "compute_vdot",
            "_bucket_",
            "_reduce_bucket",
            "_rotate_pair",
            "_split_last",
            "_elem",
            "_mr_sturm_rank_reg",
        )
    ):
        for k in f.signature:
            if k in f.profile["effects"]:
                continue
            integer = (
                "gcd" in sym
                or "rank" in sym
                or "bucket" in sym
                or k.lower()
                in (
                    "i",
                    "n",
                    "degree",
                    "lane",
                    "lanes",
                    "axis",
                    "count",
                    "idx",
                    "offsets",
                    "mask",
                    "indices",
                )
            )
            shape = (4, 4) if sym.startswith("_rotate_pair") else (w,)
            f.tile(k, "i32" if integer else "fp32", *shape)
    if (
        "flash" in sym
        or "attn_" in sym
        or "compensated" in sym
        or "softmax_rescale" in sym
        or sym
        in (
            "apply_mask",
            "_grad_a",
            "_ascend_compensated_dot",
            "_det_singular_adjugate",
        )
    ):
        for k in f.signature:
            if k in f.profile["effects"]:
                continue
            low = k.lower()
            if low in (
                "o",
                "do",
                "p",
                "q",
                "k",
                "v",
                "dp",
                "s",
                "a",
                "b",
                "acc",
                "dk",
                "dv",
                "g",
                "ds",
                "dq",
                "kt",
                "vt",
                "qk",
                "qk_t",
                "w",
                "xt",
                "dout",
            ):
                f.tile(k, "fp32" if alt else "fp16", 16, 16)
            elif low in ("rows", "cols", "offs_m", "offs_n", "offs_k", "offs_d"):
                f.tile(k, "i32", 16)
            elif low in (
                "lse",
                "l_i",
                "m_i",
                "d",
                "delta",
                "l",
                "m",
                "m_i_new",
                "l_i_new",
            ):
                f.tile(k, "fp32", 16)
        for k in (
            "M",
            "N",
            "BM",
            "BN",
            "DIM",
            "D",
            "BLOCK_M",
            "BLOCK_N",
            "HEAD_DIM",
            "BLOCK_DMODEL",
        ):
            if k in f.constants:
                f.bind(k, 16)


def refine(profile, fn, info, alt):
    profile["fixture"] = "typed"
    f = Fixture(profile)
    _shapes(f, fn, alt)
    _numeric(f, fn, info["file"], alt)
    _tensors(f, fn, alt)
    _layout(f, fn, info["file"], alt)
    _origin(f, fn.name, info["file"])
    _caller(f, fn.name, info["file"], alt)
    _memory_layouts(f, fn.name, alt)
    from tensor_profiles import refine_layout

    refine_layout(f, fn.name, info["file"])
    from small_profiles import refine_small

    refine_small(f, fn.name, info["file"], alt=alt)
    for k, value in f.constants.items():
        if re.fullmatch(".*(?:NUM_STAGES|STAGES|PIPELINE_STAGES)", k.upper()):
            f.constants[k] = 1
        if k in ("ALLOW_TF32", "USE_TF32", "IS_TF32", "TF32", "use_tf32", "allow_tf32"):
            f.constants[k] = False
    for item in ast.walk(fn):
        if (
            not isinstance(item, ast.Call)
            or name(item.func).split(".")[-1] != "arange"
            or len(item.args) < 2
        ):
            continue
        end = item.args[1]
        if (
            isinstance(end, ast.BinOp)
            and isinstance(end.op, ast.FloorDiv)
            and isinstance(end.left, ast.Name)
        ):
            if (
                isinstance(end.right, ast.Constant)
                and type(end.right.value) is int
                and end.left.id in f.constants
            ):
                k = end.left.id
                if type(f.constants[k]) is int:
                    f.constants[k] = max(f.constants[k], end.right.value)
    if not f.static:
        # An argument initially inferred as metadata can become a real GM
        # pointer. Recover the declaration order before assigning ABI slots.
        positions = {
            arg.arg: i for i, arg in enumerate(fn.args.posonlyargs + fn.args.args)
        }
        ordered = sorted(f.signature.items(), key=lambda pair: positions[pair[0]])
        f.signature.clear()
        f.signature.update(ordered)
    f.finish()


def _layout(f, fn, path, alt):
    """Model small dense callers with matching logical extents and pitches."""
    sym = fn.name
    w = f.width
    keys = set(f.values) | set(f.constants)

    def assign(**values):
        for key, value in values.items():
            f.value(key, value)

    for k in keys:
        low = k.lower()
        if low in (
            "part_base",
            "tail_start",
            "start",
            "m_idx",
            "tile_h_idx",
            "round_idx",
            "block_idx",
            "tile_idx",
            "state_idx",
            "state_index",
            "batch_idx",
            "col_idx",
            "row_idx",
        ):
            f.value(k, 0)
        if (
            re.fullmatch(r"s[a-z]+[012]", low)
            and k[:-1] + "0" in keys
            and k[:-1] + "1" in keys
        ):
            f.value(k, w ** ((2 if k[:-1] + "2" in keys else 1) - int(k[-1])))
        if (
            re.fullmatch(r"s[a-z][ij]", low)
            and k[:-1] + "i" in keys
            and k[:-1] + "j" in keys
        ):
            f.value(k, 1 if low.endswith("j") else w)
        if low in ("program0", "program1", "program2") or re.fullmatch(
            r"pid[0-9]", low
        ):
            f.value(k, 0)
    if {"AM", "AK", "BK", "BN", "CM", "CN"} <= keys:
        assign(AM=w, AK=1, BK=w, BN=1, CM=w, CN=1, M=w, N=w, K=w, PID=0)
    if "OM" in keys and "ON" in keys:
        assign(OM=w, ON=1)
    if {"SX0", "SY0", "SO0"} <= keys:
        assign(PM=0, PN=0, SX0=w, SX1=1, SY0=w, SY1=1, SO0=w)
    if sym in ("_attn_fwd", "_attn_fwd_d256") and "stride_o_seqlen" in keys:
        assign(
            GROUP_HEAD=1,
            HEAD_DIM=16,
            HEAD_DIM_ACTUAL=16,
            BLOCK_M=16,
            BLOCK_N=16,
            STAGE=1,
            Z=1,
            Q_CTX=16,
            KV_CTX=16,
            kv_head_num=1,
            q_head_num=1,
            PRE_LOAD_V=False,
            HAS_ATTN_MASK=alt,
        )
        for k in keys:
            if k.startswith("stride_"):
                f.value(
                    k,
                    (
                        256
                        if k.endswith(("_head", "_batch"))
                        else 1 if k.endswith(("headsize", "kv_seqlen")) else 16
                    ),
                )
        for k in ("Q", "K", "V", "Out"):
            f.pointer(k, "fp16")
    if re.fullmatch(r"_flatten_n\d+(?:_strided)?", sym):
        for k in keys:
            if re.fullmatch("v[0-9]", k):
                f.scalar(k, "i64", (w << 32) + w * int(k[-1]))
            if re.fullmatch(r"S[0-9][0-3]", k):
                f.value(k, 2 ** (3 - int(k[-1])))
            if re.fullmatch(r"D[0-9][1-3]", k):
                f.value(k, 2)
        f.bind("MASKED", True)
    if sym == "_swiglu_process_tile":
        assign(M=w, H=w, input_stride_m=w, output_stride_m=w)
    if sym in ("_trap_if", "put_kernel", "put_scatter_kernel"):
        assign(
            IS_CONTIGUOUS=True,
            HAS_PRECOMPUTED_OFFSETS=False,
            IS_ACCUMULATE=alt,
            RANK=1,
            RANK_DYN=1,
            inp_shape0=w,
            inp_stride0=1,
        )
        f.pointer("layout_ptr", "i64")
        f.scalar("cond", "i32", 0)
    if sym == "multinomial_with_replacement":
        assign(K=4, N=4, NBLOCK=8, philox_offset=0)
    if "cdist" in path:
        assign(MODE=2, dim=w, p=2.0)
    if "conv" in path or "conv" in sym:
        _conv_layout(f, keys)
    if "cholesky" in sym or "slogdet" in sym:
        assign(n=4, N=4, M=4, stride_a=16, stride_lu=16, s0=16, s1=4, s2=1)
    if sym in ("_householder_left_fused_kernel", "_householder_right_fused_kernel"):
        assign(i=0)
    if sym.startswith(("_ssum_", "_ssbd_")):
        assign(SPARSE_DIM=2)
    if sym.startswith("_merge_at"):
        assign(IDX=0)
    if sym.startswith("_sign_"):
        assign(stride=w)
    if sym.startswith("scan_part_"):
        f.pointer("in_indices", "i64")
    if sym == "_cross_general_kernel":
        assign(
            SHAPE=(2, w // 2),
            SA=(3 * w // 2, 3),
            SB=(3 * w // 2, 3),
            SO=(3 * w // 2, 3),
        )


def _conv_layout(f, keys):
    w = f.width
    spatial = (
        8
        if any(
            k.lower() in ("od", "out_d_stride", "input_depth", "output_depth")
            for k in keys
        )
        else 4
    )
    sizes = dict(
        input_depth=2,
        output_depth=2,
        input_height=2,
        output_height=2,
        in_height=2,
        out_height=2,
        out_depth=2,
        in_depth=2,
        input_width=2,
        output_width=2,
        in_width=2,
        out_width=2,
        input_channels=w,
        output_channels=w,
        in_channels=w,
        out_channels=w,
        input_channels_per_group=w,
        output_channels_per_group=w,
        batch_size=1,
        kernel_width=1,
        kernel_height=1,
        kernel_depth=1,
        weight_depth=1,
        stride_depth=1,
        dilation_depth=1,
        dilation_height=1,
        dilation_width=1,
        padding_depth=0,
        padding_height=0,
        padding_width=0,
        groups=1,
        group=1,
        co=w,
        ci=w,
        ic=w,
        oc=w,
        n=1,
        i0=2,
        i1=2,
        i2=2,
        k0=1,
        k1=1,
        k2=1,
        o0=2,
        o1=2,
        o2=2,
        ks=1,
        os=8,
        group_size=1,
        h=2,
        w=2,
        d=2,
        s0=1,
        s1=1,
        s2=1,
        ho=2,
        wo=2,
        oh=2,
        ow=2,
        stride_h=1,
        stride_w=1,
        stride_d=1,
        sgo_n=4 * w,
        sgo_co=4,
        sgo_ho=2,
        sgo_wo=1,
        sgi_n=4 * w,
        sgi_ci=4,
        sgi_h=2,
        sgi_w=1,
        out_c=w,
        in_c=w,
        in_n=1,
        out_n=1,
        compact_height=2,
        compact_width=2,
        stride_height=1,
        stride_width=1,
        co_blocks_per_group=1,
        cin_g=w,
        cg_g=w,
        hi=2,
        wi=2,
        hgo=2,
        wgo=2,
        pad_h=0,
        pad_w=0,
        dil_h=1,
        dil_w=1,
        num_kblk=1,
        w_sci=w,
        w_scj=1,
        w_sh=1,
        w_sw=1,
        w_s0=w,
        w_s1=1,
        w_s2=1,
        w_s3=1,
        c_in_pg=w,
        c_out_pg=w,
        out0=2,
        out1=2,
        out2=2,
        in0=2,
        in1=2,
        in2=2,
        kvol=1,
        k12=1,
        p0=0,
        p1=0,
        p2=0,
        dl0=1,
        dl1=1,
        dl2=1,
        x_ns=w * 8,
        x_cs=8,
        x_0s=4,
        x_1s=2,
        x_2s=1,
        w_ic_s=1,
        w_oc_s=w,
        w_k0_s=1,
        w_k1_s=1,
        w_k2_s=1,
        out_ns=w * 8,
        out_cs=8,
        out_0s=4,
        out_1s=2,
        out_2s=1,
        tile_start=0,
        sw_co=w,
        sw_ci=1,
        sw_kh=1,
        sw_kw=1,
        sp_pid=w * w,
        sp_co=w,
        sgw_co=w,
        sgw_ci=1,
        sgw_kh=1,
        sgw_kw=1,
        sgb_pid=w,
        split_k=1,
        cikk=w,
    )
    for k in keys:
        low = k.lower()
        if low in sizes:
            f.value(k, sizes[low])
            continue
        row = re.fullmatch(
            r"(input|output|in|out)_(n|c|m|height|width|depth|d|h|w|sp)_stride", low
        )
        step = re.fullmatch(r"s[xogd]([nchwd])", low)
        extra = re.fullmatch(r"(?:go|gi|o|dx|dy|x|y)_s([nchwd])", low)
        if extra:
            step = extra
        if row or step:
            axis = row[2] if row else step[1]
            pitch = dict(
                n=w * spatial,
                c=spatial,
                m=spatial,
                height=2,
                width=1,
                depth=4,
                h=2,
                w=1,
                d=4,
                sp=1,
            )
            f.value(k, pitch[axis])
        if re.fullmatch(r"(w|weight)_(m|n|oc|co|o)_stride|swo", low):
            f.value(k, w)
        if re.fullmatch(
            r"(w|weight)_(c|k|ci|ic|w|h|d|width|height|depth)_stride|sw[chw]", low
        ):
            f.value(k, 1)


def _origin(f, sym, path):
    """Choose active tiles, including the second program of prefix fixups."""
    w = f.width

    def assign(**values):
        for key, value in values.items():
            f.value(key, value)

    if sym.endswith("_tv_kernel"):
        for k in ("out", "dst", "src", "values", "inp", "weight", "x", "y", "inv_rms"):
            f.pointer(k, "fp32")
        for k in ("indices", "index"):
            f.pointer(k, "i32")
        assign(
            BLOCK_T=4,
            BLOCK_M=4,
            BLOCK_WIDTH=8,
            BLOCK_DIM=8,
            DIM=5,
            WIDTH=5,
            num_tokens=3,
            num_indices=3,
            vocab_size=6,
            num_rows=6,
            eps=1e-5,
        )
    if "foreach" in path:
        assign(
            offs=0,
            off=0,
            pid=0,
            idx=0,
            ck0=0,
            nc=1,
            lp=0,
            local=0,
            tile_id=0,
            tile_count=1,
            b=0,
            loc=0,
            chunk=0,
            n=w,
            n_elements=w,
        )
        if sym == "_div_tile":
            assign(p=0)
    if "unique" in path or "isin_" in sym:
        assign(global_pid=0, origin_num_tasks=w, num_tasks=w, global_ctas_num=1)
    if sym in (
        "max_backward_tile_kernel",
        "mode_backward_tile_kernel",
        "_mul_contiguous_tile",
    ):
        assign(chunk=0, pid=0, offset=0, base=0, off=0, loc=0, start=0)
    if sym.startswith(("add_base_", "multiply_base_")):
        assign(n_elements=2 * w, B=2 * w, C=1, part_num=2)
        f.profile["grid"] = (1, 2, 1) if "_abc_" in sym else (2, 1, 1)
    if sym in ("_full", "_index_add_contiguous_suffix_flat_kernel"):
        assign(
            total_count=w, index_len=w, suffix_size=1, out_dim=w, BLOCKS_PER_PROGRAM=1
        )
        f.profile["grid"] = (2, 1, 1)
    if sym == "_triu_zero":
        assign(n=w * 2, sl=w * 2, bl=w * w * 4, FULL=True)
        f.profile["grid"] = (1, 1, 2)
    if sym == "_precompute_weights_kernel":
        assign(
            output_size=4, input_size=4, scale=1.0, support=1, invscale=1, MAX_KSIZE=3
        )
    if sym in ("_lu_factor_trailing_update_no_pivot_kernel", "_lu_trailing_update_par"):
        assign(
            M=w * 2,
            N=w * 2,
            K0=0,
            m=w * 2,
            n=w * 2,
            k0=0,
            row_offset=w,
            col_offset=w,
            PANEL=w,
        )
    if sym.startswith(
        (
            "_matrix_rank_bidiag_",
            "_bidiag_",
            "_mr_bidiag_",
            "_mr_tridiag_",
            "_mr_rrqr_",
            "_q_apply",
            "_tsqr_q_",
        )
    ):
        assign(
            K=4,
            N=4,
            M=4,
            ROWS=4,
            RS=4,
            J=0,
            CC0=0,
            APITCH=4,
            UPITCH=16,
            WPITCH=16,
            PPITCH=64,
            NPROG=1,
            NCC=1,
            NRC=1,
            NTR=1,
            coff=0,
            ld=4,
            qcols=4,
            n=4,
            k=4,
            mp=4,
            RM=4,
            PW=4,
            TQ=4,
            MAX_ROWS=4,
            CHUNK=4,
        )
    if sym in ("_sqrth_mm_kernel", "_sqrth_div_kernel"):
        assign(ORDER=w, TA=False, TB=False, F64=False)
    if sym == "_jacobi_round_kernel":
        assign(ring=3, R=4, C=4, round_idx=0, w_batch_stride=16, v_batch_stride=16)
    if sym == "classic_mm":
        assign(total_tiles_streamk=0, GROUP_M=1)
    if sym.startswith("_householder_apply_"):
        assign(
            i=0,
            M=w,
            N=w,
            stride_cm=w,
            stride_cn=1,
            stride_im=w,
            stride_ik=1,
            stride_tb=w,
        )
    if sym == "_rrelu_with_noise_train_group":
        assign(off=0, N=w)
    if sym.startswith("_tril_inplace_"):
        assign(diag=0, M=w, N=w, total=w * w)
    if sym in (
        "_flat_body",
        "_truncate_tail",
        "_dma_tiles",
        "_copy_tile",
        "_diag_write_kernel",
        "_expm1_tail_kernel",
        "_lerp_tail_kernel",
        "_rsub_scalar_tail_kernel",
        "_vsrb_rows_kernel",
    ):
        assign(
            offs=0,
            offsets=0,
            first=0,
            last=w,
            offset=0,
            min_off=0,
            m=w,
            start0=0,
            base0=0,
            off0=0,
            r0=0,
            numel=w,
            n=w,
            n_elements=w,
            n_rows=w,
            fragments=1,
            CPLX=False,
        )
    if sym == "_truncate_indexed":
        for k in ("sizes", "strides"):
            f.bind(k, ())
    if sym == "_store_sample":
        assign(index=0)
    if sym == "_embedding_bag_metadata":
        assign(
            bag=0,
            begin=0,
            end=w,
            num_indices=w,
            num_bags=1,
            num_weights=w,
            code=0,
            valid_offsets=True,
            stride_i=1,
            index_block=w,
        )
    if sym == "_ascend_flash_bwd_short":
        assign(sq=4, sk=4, hq=1, hk=1, dim=w, wl=-1, wr=-1, scale=0.5)
    if sym == "trsm_diag_single_kernel":
        assign(
            k=w,
            row_start=0,
            row_end=2,
            n_col=1,
            n_batch=1,
            stride_a=w,
            stride_x=w,
            UNIT=False,
        )
    if sym == "_fold_strided_tile":
        assign(
            tile=0,
            count=16,
            c=1,
            h=4,
            w=4,
            oh=6,
            ow=6,
            sn=36,
            sc=36,
            sh=6,
            sw=1,
            left=1,
            right=1,
            top=1,
            bottom=1,
        )
    if "cholesky" in sym:
        assign(o0=16, o1=4, o2=1, NSTEPS=4)
    if sym == "_dense_softmax_kernel":
        assign(
            outer=1,
            L=w,
            inner=w,
            nchunk=1,
            stride_r=w,
            stride_l=w,
            outer_stride=w * w,
            ACC64=False,
        )
    if sym.startswith(("_input_gradient_", "_weight_gradient_")):
        for k, v in zip(
            ("IS", "DS0", "DS1", "DS2", "DS3", "DS4"), (8, 8 * w, 8, 4, 2, 1)
        ):
            f.value(k, v)
        assign(STRIDE0=1, STRIDE1=1, STRIDE2=1)
    if sym in ("_cross_general_kernel", "_sub_strided", "_pointwise_strided"):
        stride = 3 if "cross" in sym else 1
        pitches = (w // 2 * stride, stride)
        assign(SHAPE=(2, w // 2), SA=pitches, SB=pitches, SO=pitches, STRIDES=pitches)
    if sym.startswith(("_or_strided_", "_rad2deg_strided_")):
        for p in ("S", "s"):
            seq = sorted(
                [
                    k
                    for k in set(f.values) | set(f.constants)
                    if re.fullmatch(p + "[0-9]", k)
                ]
            )
            for i, k in enumerate(reversed(seq)):
                f.value(k, 2**i)
    if sym.startswith("_sign_"):
        assign(step=w)


def _caller(f, sym, path, alt):
    """Supply the argument categories used by scalar and inlined callers."""
    w = f.width

    def assign(**values):
        for key, value in values.items():
            f.value(key, value)

    for k in ("SCALAR", "WEIGHTED", "MEAN", "IS_COMPLEX", "DYNAMIC", "IS_FLOAT"):
        if k in f.constants and type(f.constants[k]) is float:
            f.bind(k, bool(alt))
    if sym in ("_grid_sampler_2d_backward_kernel", "grid_sampler_3d_backward_kernel"):
        assign(
            interpolation_mode=1,
            padding_mode=0,
            align_corners=False,
            N=1,
            C=1,
            H=2,
            W=2,
            OH=2,
            OW=2,
            iD=2,
            iH=2,
            iW=2,
            oD=2,
            oH=2,
            oW=2,
            num_elements=8,
        )
        for k in f.values:
            if re.fullmatch("(go|inp|grid|gi|gg)_s[NCDHW]", k):
                f.value(
                    k,
                    dict(N=8, C=8, D=4, H=2, W=1)[k[-1]]
                    * (3 if k.startswith(("grid", "gg")) else 1),
                )
    if sym.startswith("_segment_reduce"):
        assign(
            IS_MAX=True,
            IS_MIN=False,
            IS_PROD=False,
            IS_MEAN=False,
            IS_SUM=False,
            total_rows=2,
            segment_count=2,
            segment_length=2,
            inner_size=1,
            data_size_axis=4,
        )
    if sym == "_trunc_out":
        f.bind("sizes", ())
        f.bind("strides", ())
    if sym == "_bernoulli_kernel":
        assign(RANK=0, n=w)
    if "UNROLL" in f.constants and f.constants["UNROLL"] == 0:
        assign(UNROLL=1)
    if "EMPTY" in f.constants:
        assign(EMPTY=False)
    if sym in (
        "_validate_q_kernel",
        "_check_idx",
        "_index_check_bounds_kernel",
        "_assert_async_kernel",
    ):
        f.tile("idx", "i32", w)
        f.tile("mask", "i1", w)
        f.pointer("index", "i64")
        f.pointer("x_ptr", "i32")
        f.bind("MSG", "test assertion")
        assign(BLOCK=w, N=w, n_in=w)
    if sym == "_keylist_prefix_kernel":
        assign(PB=4, BLOCK=32, nb=1, numel=32)
    if sym in ("_bwd_fast_gkey", "_fold_key", "_ssbd_coord"):
        for k in ("mid", "offs", "e"):
            f.tile(k, "i32", w)
        for k in ("m", "mask"):
            f.tile(k, "i1", w)
        for k in ("idx", "idx_ptr", "stride_ptr"):
            f.pointer(k, "i64")
        assign(NNZ=w, n=w, nnz=w, sd=2)
    if sym == "_split_last4":
        f.tile("x", "i32", 1, 1, 1, 1, 1, 1, 4)
    if sym.startswith("_ssbd_") or sym == "_sparse_reduce_kernel":
        for k in (
            "KEYS",
            "IDX",
            "SLOTS",
            "TOTAL",
            "g_key_out",
            "kx_ptr",
            "y_key",
            "s_ptr",
            "g_idx",
        ):
            f.pointer(k, "i64")
        for k in ("WEIGHTS", "fx_ptr", "g_vals"):
            f.pointer(k, "fp32")
        assign(STEPS=2, CN=w)
    if sym == "_fused" and "batch_norm" in path:
        assign(MS=1, RS=1, WS=1, SH=w, XS=w, GS=w, DS=w, N=1, C=1, HW=w)
    if "cartesian_prod" in path:
        assign(
            N=2,
            SIZES=(2, 2),
            PRS=(2, 1),
            WIDE=False,
            BLOCK_ROWS=4,
            M=4,
            s0=2,
            s1=2,
            pr0=2,
            pr1=1,
        )
        if "PTRS" in f.constants:
            del f.constants["PTRS"]
            f.signature["PTRS"] = "*fp32"
            f.pack("PTRS", 2, "fp32")
            assign(NEEDS=(True, True))
            f.bind("DT", {"tl_dtype": "fp32"})
    if sym in ("_info_flag_kernel", "_coo_finish_bounds_kernel"):
        for k in f.signature:
            if f.signature[k].startswith("*"):
                f.pointer(k, "i32" if sym == "_info_flag_kernel" else "i64")
    if sym in ("_lu_bwd_right_solve", "_lu_bwd_left_solve", "_apply_reflector"):
        f.tile("x", "fp32", w)
        f.tile("rows", "i32", w)
        f.tile("row_mask", "i1", w)
        assign(D=w, N=w, idx=0)
    if sym in ("_scalar_grad", "_coords_grad"):
        f.bind("rd", {"dtype": "fp32"})
        for k in ("n", "in_addr"):
            f.tile(k, "i32", w)
        f.tile("a0", "fp32", w)
        f.tile("inb", "i1", w)
        assign(EO=1, size=w, stride=1, in_stride=1, sp=1)
    if sym.startswith(("median_radix_", "median_fp64_")):
        f.pointer("row_data", "fp64")
        f.pointer("inp", "fp32")
        f.pointer("prefix_ptr", "i64")
        f.pointer("bins", "i32")
        f.pointer("indices", "i64")
        assign(byte_idx=0, KEY_BYTES=4, BIN_BLOCK=256, IS_FLOAT=True)
    if sym == "_xor_peer":
        f.tile("x", "i32", w, w)
        assign(BLOCK_ROWS=w, BLOCK_COLS=w, step=1)
    if sym in ("_mul_backward_grad_one", "_trilinear_grad_one"):
        for k in f.constants:
            if k.endswith("_divs"):
                f.bind(k, (8, 4, 2, 1))
    if sym == "repeat_backward_kernel":
        assign(
            INPUT_SHAPE=(2, 2),
            REPEATS=(1, 2),
            GRAD_STRIDES=(4, 1),
            N_REPEATS=2,
            n_input=4,
        )
    if sym == "scatter_reduce_prod_scan_kernel":
        assign(scan_shape=w, DIM=0, out_numel=w)
    if sym == "_cheb_t_uniform_degree":
        f.scalar("nv", "i32", 3)
    if sym == "_w_strided_kernel":
        assign(N_MODE=0, degree=2)
    if "special_psi" in path:
        for k in ("shp_ptr", "xst_ptr", "ost_ptr"):
            f.pointer(k, "i32")
        f.tile("offs", "i32", w)
        f.bind("ndim", 1)
        for k in ("x_ptr", "g_ptr", "o_ptr"):
            f.pointer(k, "fp64" if sym.endswith("64") else "fp32")
    if sym == "_nv_butterfly":
        f.tile("r", "fp32", w)
        f.tile("i", "fp32", w)
        f.pointer("TW", "fp32")
        assign(N=w, HALF=w // 2)
    if sym in ("_compare_and_swap", "_bitonic_merge", "argsort"):
        f.tile("x", "fp32", 8)
        f.tile("ids", "i32", 8)
        f.bind("flip", False)
        assign(i=1, n_dims=3, stage=2, order=1, dim=0)
    if sym in ("_get_topmask_and_fullmask", "_fpval_to_key_with_nan", "_key_to_fpval"):
        f.tile("x", "fp32" if sym == "_fpval_to_key_with_nan" else "u32", w)
        f.tile("x_bits", "u32", w)
    if sym == "compute_vdot":
        f.bind("inp_is_conj", False)
        f.bind("other_is_conj", True)
    if sym.startswith("weight_norm"):
        for k in f.signature:
            if f.signature[k].startswith("*"):
                f.pointer(k, "fp32")
        assign(M=w, N=w)
    if sym.endswith("pack4"):
        for k in ("a", "b", "c", "d"):
            f.tile(k, "fp16", w)
        f.tile("v", "i64", w)
        f.bind("DT", {"tl_dtype": "fp16"})
    if sym == "window_length":
        assign(stride=1, kernel=2)
    if sym.startswith(("_load_stride_", "_store_stride_")):
        f.tile("c", "i32", w)
        f.tile("live", "i1", w, w)
        assign(BW=w, NC=w, PACKED=False, d=0, h=0)
    if sym in ("_aminmax_reduce", "_copy_output"):
        f.pointer("Meta", "i64")
        assign(
            DENSE=True,
            SINGLE=True,
            MERGE=False,
            STRIDED=False,
            ROW_MAJOR=True,
            reduced=w,
            outer=1,
            inner=1,
            tasks=1,
            pitch=w,
            step=1,
            tiles_per_part=1,
            rank=1,
        )
    if "argsort" in path:
        for k in ("permutation", "positions", "codes"):
            f.pointer(k, "i32")
    if sym == "_bor_strided":
        f.bind("O_TY", {"tl_dtype": "i32"})
        for k in ("a_ptr", "b_ptr", "o_ptr"):
            f.pointer(k, "i32")
    if sym in ("tl_max_tie_break_right", "tl_min_tie_break_right"):
        f.bind("axis", 0)
        f.bind("keep_dims", False)
    if sym == "_legacy_scatter":
        for k in (
            "grad",
            "indices",
            "mapping",
            "bag_size",
            "maximum_indices",
            "weights",
            "acc",
        ):
            f.pointer(k, "fp32" if k in ("grad", "weights", "acc") else "i32")
    if "flash_bwd" in sym:
        for k in (
            "Q",
            "K",
            "V",
            "O",
            "DO",
            "LSE",
            "DQ",
            "DK",
            "DV",
            "DELTA",
            "CQ",
            "CK",
            "RNG",
        ):
            f.pointer(k, "i32" if k in ("CQ", "CK", "RNG") else "fp32")
        assign(HK=1, HQ=1, BD=16, DIM=16, sq_max=4, sk_max=4)
    if sym == "_mr_sturm_rank_reg":
        for k in ("atol", "rtol"):
            f.scalar(k, "fp32", 0.0001)
        for k in ("dd", "ee", "d_raw"):
            f.tile(k, "fp32", w)
        assign(HERMITIAN=False, BISECT_ITERS=2)
    if sym in ("_grouped_excl_scan", "_scan_f16_gather"):
        f.tile("values", "fp16" if sym == "_scan_f16_gather" else "i32", 16)
        assign(BLOCK_SIZE=16, SCAN_GROUP_SIZE=4)
    if sym.startswith(("radix_type", "_argsort_narrow")):
        f.tile("k", "i32", w)
    if sym == "fused_rrelu_with_noise_train_graph_kernel":
        f.pointer("so_ptr", "i64")
        f.scalar("lower", "fp32", 0.1)
        f.scalar("span", "fp32", 0.2)
    if sym == "_lo":
        f.scalar("OUT", "i32", w)
        f.scalar("s", "fp32", 0.5)

    if "upsample" in path or "interpolate" in sym:
        for k in ("reciprocal_scale_h", "reciprocal_scale_w"):
            f.scalar(k, "fp32", 1.0)
        if "bilinear2d_aa" in sym or "bicubic2d_aa" in sym:
            assign(
                N=1,
                C=1,
                IH=2,
                IW=2,
                OH=2,
                OW=2,
                BLOCK_X=2,
                BLOCK_Y=2,
                num_h=1,
                num_w=1,
                den_h=1,
                den_w=1,
                interpolate_h=2,
                interpolate_w=2,
                exact_h=True,
                exact_w=True,
            )
    if sym == "_conj_copy_clamped_kernel":
        f.pointer("dst_ptr", "i32")
        f.pointer("src_ptr", "i32")
        assign(SIGN=-(1 << 31), MASK=1, REM=1, n_elements=w)
    if sym in (
        "_ge_scalar_tile",
        "_ge_scalar_stride",
        "_lt_tensor_kernel",
        "_ne_bulk_kernel",
        "_ge_tle_kernel",
    ):
        for k in ("Out", "o_ptr", "out_ptr"):
            f.pointer(k, "i8")
        assign(TILES=1, ntiles=1, n=w, DT=0, ONESHOT=True)
        if sym == "_ge_tle_kernel":
            f.pointer("a_ptr", "fp32")
            f.pointer("b_ptr", "fp32")
    if sym == "_less_equal_scalar_kernel":
        assign(NSTAGE=1, n=w)
    if sym == "_copy_patch_kernel":
        assign(
            n_outer=2,
            GR=2,
            RS1=1,
            N=4,
            W=4,
            C0=0,
            R0=0,
            D1SPAN=2,
            AFFINE=True,
            NOVALID=False,
            MASK_C1=False,
        )
    if sym.startswith("_ne3d_bwd_"):
        assign(
            TILE_H=2,
            RW=4,
            S_D=1,
            S_H=1,
            S_W=1,
            CHUNK=8,
            BLOCK=8,
            GO_PLANE=8,
            GI_PLANE=8,
            GO_SD=8,
            GO_SH=4,
            GI_SD=8,
            GI_SH=4,
            Q_W=2,
            OW_C=2,
            Q_D=1,
            Q_H=1,
            RHO_W=0,
            RHO_H=0,
            RHO_D=0,
            ROWS=2,
        )
        if sym == "_ne3d_bwd_dn_kernel":
            assign(GO_SD=4, GO_SH=2, GO_PLANE=4)
    if sym == "_index_add_contiguous_suffix_kernel":
        # The real caller reserves row group zero. Include the active
        # program and exercise repeated destination indices on a full row.
        assign(
            row_count=3,
            index_len=3,
            out_dim=2,
            suffix_size=16,
            BLOCK_M=16,
            BLOCK_N=16,
            ROW_BLOCKS_PER_PROGRAM=1,
            FULL_COLUMNS=True,
            ACCUMULATE_FP32=False,
        )
        f.pointer("index", "i32")
        f.pointer("out", "fp32")
        f.pointer("src", "fp32")
        f.scalar("alpha", "fp32", 0.5)
        f.profile["grid"] = (2, 1, 1)
        f.profile["storage_elements"] = dict(out=32, index=3, src=48)
    if sym == "_index_add_short_kernel":
        assign(INDEX_LEN=2, SUFFIX=2, count=2, out_dim=4, BLOCK=2)
        f.profile["grid"] = (2, 1, 1)
    if sym == "_addbmm_dsa_kernel":
        assign(nb=1, sA_b=256, sB_b=256, TA=False, TB=False, GROUP_M=1)
    if sym == "_cov_kernel_dsa":
        assign(sx=16, sy=1)
        f.scalar("fact", "fp32", 15.0)
        f.scalar("w_sum", "fp32", 16.0)
    if sym in ("_matrix_exp_bmm_kernel", "_matrix_exp_square_kernel"):
        for k in ("A", "B", "C_IN", "C_OUT"):
            f.pointer(k, "fp32")
        f.pointer("S", "i32")
        assign(SCALE_A=False, SCALE_B=False)
    if sym == "cholesky_solve_ub_blocked_kernel":
        assign(
            N=4,
            BLOCK_K=4,
            BLOCK_M=4,
            BLOCK_N=4,
            BLOCK_RHS=1,
            nrhs=1,
            upper=False,
            batch_stride_L=16,
            batch_stride_B=4,
            stride_L=4,
            stride_B=1,
        )
    if sym == "_segment_reduce_uniform_other_backward_kernel":
        assign(BLOCK_M=2, BLOCK_N=2, BLOCK_K=1)
    if sym == "_padded_dense_to_jagged_multi_kernel":
        assign(
            NUM_JAGGED_DIMS=2,
            deepest_parent_count=2,
            chunks_per_sequence=1,
            inner_size=2,
            prefix_padded_volume=2,
            final_max_length=2,
            total_L=4,
            max_length_0=2,
            max_length_1=2,
            OFFSET_SIZE_0=2,
            OFFSET_SIZE_1=3,
            LOG_OFFSET_SIZE_0=1,
            LOG_OFFSET_SIZE_1=2,
            BLOCK_SIZE=4,
        )
    if sym == "_ssbd_small_coalesce_keys":
        f.static.pop("SIZES", None)
        f.signature["SIZES"] = "*i64"
    if sym == "_store_stride_two_row":
        for k in ("even", "odd"):
            f.tile(k, "fp32", 4, 4)
        f.tile("live", "i1", *((8, 4) if not alt else (4, 8)))
        f.tile("c", "i32", 4)
        assign(BC=4, BW=4, NC=4, ID=1, IH=1, IW=8, d=0, h=0, PITCH=4, PACKED=not alt)
    if sym == "topk_kernel_radix_tle":
        f.pointer("Yi", "i64")
        assign(
            K=4, K_PAD=4, RADIX_BITS=2, BLOCK_N=16, stride_xm=16, stride_ym=4, n_cols=16
        )
    if sym in ("_lu_bwd_right_solve", "_lu_bwd_left_solve"):
        f.tile("x", "fp32", w, w)
        for k in ("U_base", "L_base"):
            f.pointer(k, "fp32")
    if sym == "cudnn_ctc_loss_backward_kernel":
        assign(T=2, N=1, C=4, BLANK=0, STATE_COUNT_MAX=3, DETERMINISTIC=False)
    if sym == "_sqrth_backward_fused_kernel":
        assign(F64=False, COMPLEX=False, N=16, ORDER=16)
    if sym == "median_radix_locate_kernel":
        for k in ("rank_ptr", "bins"):
            f.pointer(k, "i64")
    if sym == "_widen_fp8":
        f.tile("x", "fp32", w)
        f.bind("dtype", {"dtype": "fp32"})
    if sym == "_reflect":
        assign(N=4, M=4, J=1, BS=(1,), BN=4, BM=4, BACKWARD=alt, TS=(4, 1), DTS=(4, 1))
        for k in ("AS", "CS", "OS", "GS", "DAS", "DS"):
            f.bind(k, (16, 4, 1))
    if sym == "_copy_matrix_kernel":
        pitch = (w * w, w, 1)
        assign(
            BATCH=(1,), SRC_STRIDES=pitch, DST_STRIDES=pitch, ROWS=w, COLS=w, BLOCK=w
        )
    if sym == "poisson_inverse":
        f.scalar("seed", "i64", 77)
        for k in ("c0", "c1", "z"):
            f.tile(k, "i32", w)
        f.tile("lam", "fp32", w)
    if sym == "index_kernel" and "ISTRIDES" in f.constants:
        f.pack("INDICES", 1, "i32")
        f.pointer("MASK", "i8")
        assign(
            QUERY=(w,),
            XSHAPE=(w,),
            XSTRIDES=(1,),
            GSTRIDES=(1,),
            BPOS=(0,),
            MAPPING=(0,),
            SLOTS=(0,),
            ISTRIDES=((1,),),
            MSTRIDES=(1,),
            MODE=0,
            MASKED=True,
            CLAMP=0,
            FILL=0,
            B=w,
            N=w,
        )
    if sym == "window_length":
        f.tile("output", "i32", w)
    if sym == "_aminmax_reduce":
        assign(
            DECODE=0,
            FP64=False,
            OFFSET64=False,
            outer=1,
            reduced=w,
            inner=1,
            BM=1,
            BR=w,
            tiles_per_part=1,
            output_tiles=1,
            tasks=1,
            tiles_in_row=1,
            GATHER_SPAN=w,
        )
    if sym == "_argsort_row_lsd_high":
        f.pointer("inp", "i32")
    if sym == "_walk":
        for k in ("X", "Table"):
            f.pointer(k, "fp32")
    if sym == "_small_loss_at":
        f.tile("table", "fp32", w)
        f.scalar("index", "i32", 1)
    if sym in ("_walk", "_choose_qparams_kernel"):
        assign(
            n=w,
            bins=4,
            min_bins=2,
            qmax=7,
            side=1,
            DENSE=True,
            FAST=alt,
            RESIDENT=not alt,
        )
    if sym == "_diagonal_copy_kernel":
        assign(
            NEGATIVE=False,
            SIGN_WORDS=0,
            STORAGE_WORDS=1,
            SIGN_SHIFT=0,
            WIDE_INDEX=False,
            size=w,
            start=0,
        )
    if sym == "_reflection_pad3d_flat":
        assign(
            PACK=1,
            NEGATE=False,
            CONJUGATE=False,
            COMPONENT_WORDS=1,
            FLOAT_SIGN=False,
            DENSE=True,
            COPY=False,
            C=1,
            D=2,
            H=2,
            W=2,
            OD=4,
            OH=4,
            OW=4,
            FRONT=1,
            TOP=1,
            LEFT=1,
            SN=8,
            SC=8,
            SD=4,
            SH=2,
            SW=1,
            TN=64,
            TC=64,
            TD=16,
            TH=4,
            TW=1,
            elements=64,
        )
    if sym in (
        "digit_hist_kernel",
        "radix_sortbykey_scatter_kernel",
        "_mode_histogram16_select",
        "_mode_radix_prefix",
        "_mode_radix_scatter",
    ):
        for k in ("H", "P", "X", "Y", "key", "key_in", "key_out"):
            f.pointer(k, "i32")
        f.scalar("bit_mask", "i32", 3)
        assign(
            bins=4,
            bits_per_pass=2,
            passes=1,
            p=0,
            shift=0,
            n_elements=w,
            bins_segment=4,
        )
    if sym == "_scatter_search_block":
        for k in ("key", "t1"):
            f.tile(k, "i32", w)
        f.tile("sorted_src", "fp32", w)
        assign(LOGS=w.bit_length() - 1, S=w)
    if sym.startswith("upsample_linear1d_backward_align") and "BLOCK_2W" in f.constants:
        assign(rows=1, IN_W=w, OUT_W=w * 2, BLOCK_W=w, BLOCK_2W=w * 2)
    if sym == "_box_sum_kernel":
        assign(
            RD=2,
            RH=2,
            RW=2,
            ID=1,
            IH=1,
            IW=4,
            OD=2,
            OH=2,
            OW=8,
            C=8,
            CR=4,
            JH=1,
            PADDED=False,
            NUMEL=32,
        )
    if sym in ("_fused_stft", "_fused_real_stft", "_fused_real_full_stft"):
        f.pointer("W", "fp32")
        f.pointer("X", "fp32")
        f.pointer("Y", "fp32")
        assign(
            META=(
                1,
                8,
                8,
                4,
                8,
                0,
                8,
                1,
                1,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                0,
                False,
                1.0,
                8 if sym == "_fused_real_full_stft" else 5,
                3,
            )
        )
    if sym in ("_mode_radix_prefix", "_mode_radix_scatter"):
        assign(M=1, N=32, NT=1, S=32, B=32, shift=0, R=4)
    if sym == "_mode_histogram16_select":
        assign(B=1024, M=1)
    if sym == "_scatter_search_block":
        f.tile("dst", "i32", w)
    if sym == "_diagonal_copy_kernel":
        f.bind("shape", ((2 << 1) | 1, (2 << 1) | 1))
        f.bind("strides", (((4 + 1) << 1) | 1, ((1 + 1) << 1) | 1))
        assign(size=4)
    if sym == "fft_kernel_tle":
        assign(N=8, LOG_N=3, stride_in=8, stride_out=8, n_rows=1)
    if sym in ("concat_and_cache_mla_kernel", "concat_and_cache_mla_v2_kernel"):
        assign(
            kv_dtype=0,
            kv_lora_rank=w,
            pe_dim=w,
            block_size=1,
            block_stride=w * 2,
            entry_stride=w * 2,
            kv_c_stride=w,
            k_pe_stride=w,
        )
    if sym in (
        "_process_histogram_step",
        "_final_select_radix",
        "tle_top_k_per_row_prefill",
        "tle_top_k_per_row_decode",
        "kernel_tle_bucket_sort_topk",
        "_tle_final_select_radix",
    ):
        for k in tuple(f.signature):
            if f.signature[k].startswith("*"):
                f.pointer(
                    k, "fp32" if "logit" in k or k in ("x_ptr", "x", "X") else "i32"
                )
        assign(
            ROW=1,
            MULTIPLE_BLOCKS_PER_ROW=False,
            BLOCK_SIZE=16,
            seq_len=16,
            stride_xm=16,
            stride_xn=1,
            stride_outm=4,
            stride_outn=1,
            row_start=0,
            row_end=16,
            skip_elems=0,
        )
    if sym in ("weight_int4pack_mm_kernel", "weight_int8pack_mm_kernel"):
        for k in ("A_ptr", "SZ_ptr", "C_ptr"):
            f.pointer(k, "fp16")
    if sym == "_t18_lincomb_row":
        f.pointer("COEFF", "fp32")
        f.scalar("k", "i32", 1)
        for k in ("p0", "p1", "p2", "p3", "p4"):
            f.tile(k, "fp32", 4, 4)
    if sym == "_grad_b_inverse_kernel":
        assign(N=16, P=16, BLOCK=16, LEFT=True, F64=False)
    if sym == "_conv_kernel" and "C_in_pg" in f.signature:
        for k in ("x_ptr", "w_ptr", "b_ptr", "out_ptr"):
            f.pointer(k, "fp16")
        for k in tuple(f.signature)[4:]:
            f.scalar(k, "i32", 1)
        _conv_layout(f, f.signature)
        assign(
            KDIM=w,
            F32=False,
            TRANSPOSED=bool(alt),
            HAS_BIAS=False,
            BLOCK_M=16,
            BLOCK_N=16,
            BLOCK_K=16,
        )
    if sym == "_int_mm_dot_kernel":
        for k in ("a_ptr", "b_ptr"):
            f.pointer(k, "i8")
        f.pointer("out_ptr", "i32")
        assign(
            GROUP_M=1,
            M=16,
            N=16,
            K=32,
            BLOCK_M=16,
            BLOCK_N=16,
            BLOCK_K=32,
            stride_am=32,
            stride_ak=1,
            stride_bk=16,
            stride_bn=1,
            stride_om=16,
            stride_on=1,
            EVEN_M=True,
            EVEN_N=True,
            EVEN_K=True,
            EXPLICIT_OUT_DTYPE=not alt,
        )
    if sym in ("_kslice_trsm_kernel", "_kslice_trsm_kernel_notle"):
        assign(IS_FP64=False, SMALL_N=True)
        block = 8 if alt else 4
        assign(
            N=block,
            K=block,
            stride_a_n=block,
            stride_b_k=block,
            BLOCK_SIZE=block,
            K_SLICE=block,
            BM=block,
            UPPER=True,
            UNIT=True,
        )
    if sym == "_fused_sgd_kernel":
        for k in (
            "param_ptrs",
            "grad_ptrs",
            "momentum_ptrs",
            "lr_ptr",
            "grad_scale_ptr",
            "found_inf_ptr",
        ):
            f.pointer(k, "fp32")
        f.scalar("numel", "i32", w)
        f.scalar("block_offset", "i32", 0)
        f.scalar("lr_scalar", "fp64", 0.125)
        assign(
            DIRECT_TENSOR=True,
            n_tensors=1,
            BLOCK_SIZE=w,
            LR_IS_TENSOR=False,
            weight_decay=0.25,
            momentum=0.5,
            dampening=0.0,
            nesterov=True,
            maximize=False,
            is_first_step=False,
            has_grad_scale=True,
            has_found_inf=True,
        )
    if sym == "_bwd_fast_gseq":
        assign(BLOCK_ROWS=1, F64=False, ROWS=1, Dn=w)
    if sym == "_sparse_reduce_kernel":
        f.pointer("fx_ptr", "i64")
    if sym == "_ssbd_small_coalesce_keys":
        f.pointer("WEIGHTS", "i64")
        assign(SD=2)
    if (
        sym in ("_rows_body", "_plane_kernel", "_exact_rows_auto_kernel")
        and "NLOG" in f.constants
    ):
        assign(
            OD=2,
            ID=2,
            OH=2,
            IH=2,
            OW=2,
            IW=4,
            ODHW=4,
            NLOG=1,
            INV=0.5,
            QD=1,
            QH=1,
            QW=2,
            B=2,
            ROWS=2,
            NROWS=4,
            s_d=4,
            s_h=2,
            s_c=8,
            s_n=8,
        )
    if sym == "_complex_bwd_part_kernel":
        f.bind("fsize", w)
        for k in ("ocount", "o_gstep", "ostep", "fcount", "f_gstep"):
            f.bind(k, (w,) if k in ("ocount", "fcount") else (1,))
        assign(ODIM=1, FDIM=1, PART=1, LEN=w, ROUNDS=1, LANES=w, n_out=w)
    if sym == "cross_attention_fwd_kernel":
        assign(PIPELINE_NS=1, QUERY_HEADS=1, KV_HEADS=1)
        for k in f.values:
            if k.startswith("stride_"):
                f.value(
                    k,
                    (
                        1
                        if k.endswith(("_dim", "_key"))
                        else (16 if k.endswith(("_seq", "_query")) else 256)
                    ),
                )
    if sym == "_aten_pow_scalar":
        assign(IS32=True, IS64=False, IS16=False, e=2)
    if sym == "_fused" and "SH" in f.constants:
        assign(SH=(2, 2), XS=(4, 4, 2, 1), GS=(4, 4, 2, 1), MASK=(True, True, True))
    if sym == "_combined_gradients":
        for k in ("GO", "W", "DX", "X", "Y", "DW", "DB"):
            f.pointer(k, "fp32")
        # One 1x1 filter on a single 2x2 image. Each of the first two
        # programs computes one complete tile. The last reduces the bias.
        sizes = (1, 1, 1, 1, 1, 2, 2, 1, 2, 2, 1, 1, 1)
        steps = (1, 1, 1, 0, 0, 0, 1, 1, 1)
        spatial = (4, 4, 4, 2, 1)
        weights = (1,) * 5
        types = ({"tl_dtype": "fp32"}, {"tl_dtype": "i32"})
        dxi = sizes + (4, 4, 1) + steps + spatial + weights + spatial
        dwi = sizes + (4, 1) + steps + spatial + spatial + weights
        assign(
            DX_META=dxi + (False,) + types + (4, 2),
            DW_META=dwi + types + (4, 4, 1),
            DB_META=(1, 1, 2, 2, 4) + spatial + (1,) + types + (4,),
            DX_KIND=0,
            DW_DOT=False,
            DX_COUNT=1,
            DW_COUNT=1,
            DX_GRID0=1,
            DW_GRID0=1,
            DW_GRID1=1,
        )
    if sym == "_flatten_weight_kernel":
        f.pointer("seg_ptr", "i64")
        f.pointer("out_ptr", "fp32")
    if sym == "_sct3d_fwd_kernel":
        assign(
            DOT=bool(alt),
            ST1=True,
            F64=False,
            C_in=1,
            C_out=1,
            S=4,
            W_out=2,
            HW=4,
            D_in=1,
            H_in=2,
            W_in=2,
            sC=4,
            sD=4,
            sH=2,
            sW=1,
            sN=4,
            wCi=1,
            wCo=1,
            wKd=1,
            wKh=1,
            wKw=1,
            oC=4,
            oD=4,
            oH=2,
            oW=1,
            oN=4,
            NSP=1,
            stD=1,
            stH=1,
            stW=1,
            paD=0,
            paH=0,
            paW=0,
            diD=1,
            diH=1,
            diW=1,
        )
    if sym == "_to_sss_kernel":
        for k in ("dense_ptr", "packed_ptr"):
            f.pointer(k, "fp16")
        f.pointer("meta_ptr", "i16")
        assign(
            BLOCK_R=2,
            BLOCK_META=2,
            PER_META=16,
            KSPARSE=4,
            GROUP=32,
            INTERWEAVE=4,
            META_I32=False,
            nrows=32,
            ncols=32,
            meta_nrows=32,
            stride0=32,
            stride1=1,
        )
    if sym == "_bss_fast_kernel":
        assign(TPR=2, R=2, TPB=8, V=4, J=4, n_tiles=2)
    if sym in (
        "bmm_int8_vector_loop",
        "bmm_int8_vector_full",
        "bmm_direct_scaled_mm",
        "mm_int8_vector_full",
    ):
        for k in ("A", "B"):
            f.pointer(k, "i8")
        for k in ("SA", "SB"):
            f.pointer(k, "fp32")
        if sym == "bmm_direct_scaled_mm":
            assign(M=16, N=16, K=32, PADDED_M=16, BM=16, BN=16, BK=32, CORES=1)
        else:
            assign(
                M=1, N=2, K=32, AM=32, AK=1, BKS=1, BNS=32, OM=2, ON=1, BN=2, BK=1024
            )
    if sym == "_column_stack_kernel":
        assign(
            BLOCK=4,
            NIN=2,
            CONV=False,
            OD={"tl_dtype": "fp16"},
            BR=1,
            s1=1,
            s2=2,
            s3=2,
            o0=0,
            o1=2,
            n0=2,
            n1=2,
            sr0=2,
            sr1=2,
            cs0=1,
            cs1=1,
            K=4,
        )
    if sym in ("_pad_split_cast_kernel", "_fused_split_cast_3d_kernel"):
        f.pointer("out_ptr", "fp32")
        assign(
            SW=2,
            BLOCK_ROWS=2,
            BLOCK_Q=4,
            W_POW2=8,
            WQ=4,
            BLOCK_P=1,
            CAST_TO_FP32=True,
            W=8,
            H=2,
            D=1,
            PD=0,
            PH=0,
            PW=0,
            ROWS=2,
            NC=1,
            halo_row_stride=8,
            in_c_stride=16,
            in_d_stride=16,
            out_c_stride=16,
            out_d_stride=16,
            out_row_stride=4,
            out_r_stride=8,
        )
    if sym == "upsample_linear1d_backward_scale2_window_dot_kernel":
        f.pointer("grad_out_ptr", "fp16")
        f.pointer("grad_in_ptr", "fp16")
        assign(IN_W=4, OUT_W=8, rows=1, COEFF_DTYPE=0)


def _memory_layouts(f, sym, alt):
    """Coherent input and destination strides for multi-axis programs.

    Defaulting an unknown pitch to one aliases every output column with
    the next row. Use the layouts from the callers, retaining true padding.
    """

    def assign(**values):
        for k, v in values.items():
            f.value(k, v)

    if sym == "_meta_reorder":
        assign(qb_stride=8, m_total_rows=32, n16=2, ncols2=16)
    if sym == "_dense_softmax_kernel":
        assign(
            outer=1,
            L=4,
            inner=2,
            nchunk=1,
            stride_r=8,
            stride_l=2,
            outer_stride=8,
            B_L=4,
            B_I=2,
            ACC64=False,
        )
    if sym == "_ssum_scatter":
        assign(KEEP_MASK=1, SPARSE_DIM=2, nnz=4, DENSE_NUM=2, BLOCK=4)
    if sym == "_packed_merge":
        assign(
            N=8,
            RUN=4,
            BLOCK=8,
            STEPS=3,
            LOG_BLOCK=3,
            SHAPE=(1, 8),
            OUT_STRIDES=(8, 1),
            AXIS=1,
            INDEX_BITS=32,
        )
    if sym == "_lowp_pair_kernel":
        spec = (4, 4, 4, 4, 1, 4, 1, 4, 1, 16, 16, 16, 0)
        assign(X=spec, Y=spec, COUNT=1)
        f.profile["grid"] = (2, 1, 1)
    if sym in ("_dw3d_gi_kernel", "_dw3d_gi_autotuned"):
        assign(
            iD=2,
            iH=2,
            iW=2,
            NC=1,
            oD=2,
            oH=2,
            oW=2,
            go_sn=8,
            go_sc=8,
            go_sd=4,
            go_sh=2,
            go_sw=1,
            w_sc=1,
            w_sd=1,
            w_sh=1,
            w_sw=1,
            gi_sn=8,
            gi_sc=8,
            gi_sd=4,
            gi_sh=2,
            gi_sw=1,
            sD=1,
            sH=1,
            sW=1,
            pD=0,
            pH=0,
            pW=0,
            dD=1,
            dH=1,
            dW=1,
            kD=1,
            kH=1,
            kW=1,
            BW=2,
            ROWS=4,
            NCB=1,
            ACC_F64=False,
        )
    if sym == "conv_transpose1d_forward_kernel":
        assign(
            batch_size=1,
            input_width=4,
            out_channels=2,
            out_width=4,
            input_n_stride=8,
            input_c_stride=4,
            input_w_stride=1,
            weight_ic_stride=2,
            weight_oc_stride=1,
            weight_w_stride=1,
            output_n_stride=8,
            output_c_stride=4,
            output_w_stride=1,
            in_channels=2,
            kernel_width=1,
            stride_width=1,
            padding_width=0,
            dilation_width=1,
            groups=1,
        )
    if sym == "_conv_bwd_input_kernel":
        assign(
            NP=4,
            T1=1,
            T2=2,
            T3=2,
            P=4,
            S2=2,
            S3=2,
            CIN_G=2,
            COUT_G=2,
            K_TOTAL=2,
            KS=1,
            K23=1,
            K3=1,
            NK=1,
            st1=1,
            st2=1,
            st3=1,
            pd1=0,
            pd2=0,
            pd3=0,
            dl1=1,
            dl2=1,
            dl3=1,
            gn=8,
            gc=4,
            gt1=4,
            gt2=2,
            gt3=1,
            on=8,
            oc=4,
            os1=4,
            os2=2,
            os3=1,
            wci=1,
            wco=2,
            wk1=1,
            wk2=1,
            wk3=1,
            wg=4,
            TRANSPOSED=False,
        )
    if sym in ("_scd2d_fwd_kernel", "_scd2d_fwd_f64_kernel"):
        assign(
            H=2,
            W=2,
            HW_OUT=4,
            W_OUT=2,
            K_TOT=1,
            XSN=4,
            XSC=4,
            XSH=2,
            XSW=1,
            W_SN=1,
            W_SC=1,
            W_SKH=1,
            W_SKW=1,
            OSN=4,
            OSC=4,
            OSH=2,
            OSW=1,
            B_SN=1,
            C_IN=1,
            C_OUT=1,
            K_H=1,
            K_W=1,
            S_H=1,
            S_W=1,
            P_H=0,
            P_W=0,
            D_H=1,
            D_W=1,
            IEEE=True,
            AB_TILES=1,
        )
    if sym == "_sct2d_dot":
        assign(
            Cin=2,
            Hin=2,
            Win=2,
            Cout=2,
            Hout=2,
            Wout=2,
            xs0=8,
            xs1=4,
            xs2=2,
            xs3=1,
            ws0=2,
            ws1=1,
            ws2=1,
            ws3=1,
            os0=8,
            os1=4,
            os2=2,
            os3=1,
            KH=1,
            KW=1,
        )
    if sym == "_pointwise_strided" and "OS" in f.constants:
        assign(N=8, SHAPE=(2, 4), GS=(4, 1), XS=(4, 1), OS=(4, 1))
    if sym == "_pad_copy_kernel":
        assign(
            num_rows=2,
            in_shape=(2, 4),
            out_stride=(6, 1),
            in_row_stride=(1, 1),
            pad_left=(0, 1),
            NDIM=2,
            IN_LAST=4,
            PAD_L=1,
            BLOCK=4,
            TILES=1,
            ROWS=2,
            MASKED=True,
        )
    if sym == "_acosh_kernel":
        assign(numel=8, SHAPE=(2, 4), STRIDES=(4, 1), BLOCK=8)
    if sym in ("_attn_bwd", "_attn_bwd_d256") and "stride_tok" in f.signature:
        assign(
            stride_z=256,
            stride_h=256,
            stride_tok=16,
            stride_d=1,
            kv_stride_z=256,
            kv_stride_h=256,
            H=1,
            Q_CTX=16,
            KV_CTX=16,
            kv_head_num=1,
            GROUP_HEAD=1,
            BLOCK_M1=16,
            BLOCK_N1=16,
            BLOCK_M2=16,
            BLOCK_N2=16,
            BLOCK_DMODEL=16,
        )
    if sym == "_cross_general_kernel":
        assign(
            vectors=4, SHAPE=(3, 4), AXIS=0, SA=(4, 1), SB=(4, 1), SO=(4, 1), BLOCK_I=4
        )
    if sym == "_flat_conv3d_kernel":
        assign(
            in_n_stride=8,
            in_c_stride=8,
            in_d_stride=4,
            out_n_stride=8,
            out_c_stride=8,
            out_d_stride=4,
            tot_p=4,
            RS=2,
            WQ=2,
            C_IN=1,
            OC=1,
            OD=2,
            NEED_OCMASK=True,
            NEED_CMASK=True,
        )
    if sym == "flash_fwd_splitkv_combine_kernel":
        assign(
            out_split_stride=32,
            lse_split_stride=4,
            out_b_stride=32,
            out_s_stride=8,
            out_h_stride=8,
            n_splits=2,
            q_total=4,
            head_size=8,
            BLOCK_M=4,
            BLOCK_K=8,
            MAX_N_SPLITS=2,
            num_heads=1,
            seqlen_q=4,
        )
    if sym in ("_k_nd", "_k_nd_s", "_k_nd_64", "_k_nd_64s"):
        assign(n=8, d0=2, d1=4, l0=4, l1=1, u0=4, u1=1, v0=4, v1=1, NDIM=2)
    if sym in ("_gru_timeloop_kernel", "_gru_timeloop_hsplit_kernel"):
        assign(
            COMPUTE_DTYPE={"tl_dtype": "fp32"},
            out_feature_offset=0,
            hidden_size=16,
            seq_len=2,
            state_idx=0,
            u_stride_s=48,
            u_stride_b=48,
            w_hh_stride_r=16,
            w_hh_stride_c=1,
            hx_stride_s=16,
            hx_stride_b=16,
            hx_stride_f=1,
            out_stride_s=16,
            out_stride_b=16,
            out_stride_f=1,
            final_h_stride_s=16,
            final_h_stride_b=16,
            final_h_stride_f=1,
            batch_size=1,
            HAS_BIAS=False,
            REVERSE=False,
            PACKED=False,
        )
    if sym == "_less_scalar_kernel":
        assign(n=8, BLOCK=8, TAIL=False)
    if sym.startswith("_mr_") and "WPITCH" in f.constants:
        # The solver stores 64 x 64 panels, including the padded fringe.
        assign(
            M=4,
            N=4,
            K=4,
            ROWS=4,
            RS=64,
            WPITCH=4096,
            J=0,
            APITCH=4,
            TALL=True,
            HERMITIAN=False,
            NRC=1,
            RB0=0,
            NRT=1,
        )
    if sym == "rnn_tanh_packed_recurrent_ascend_kernel":
        assign(
            row_offset=0,
            active_batch=1,
            output_feature_size=16,
            state_index=0,
            max_batch=1,
            hidden_size=16,
            direction=0,
            BLOCK_B=16,
            BLOCK_H=16,
        )
    if sym == "_sign_strided":
        f.bind("encoded_strides", (8, 2))
        f.bind("encoded_sizes", (4, 8))
        assign(n=8, NEGATED=False, WIDE=False, DOUBLE_WORDS=False)
    if sym == "_glu_bwd_jvp_kernel":
        assign(
            K=2,
            R1=4,
            D=0,
            RANK=2,
            E0=4,
            E1=4,
            BLOCK_J=2,
            BLOCK_R=4,
            INDT={"tl_dtype": "fp32"},
            ROUND=False,
            IS64=False,
            C64=False,
            SELA=False,
            SELJ=False,
            SELR=False,
            GRID1D=True,
            NJB=1,
            NRB=1,
            xsd=4,
            dsd=4,
            gsd=4,
            qsd=4,
            osd=4,
        )
        for prefix in ("xs", "ds", "gs", "qs", "os"):
            f.value(prefix + "0", 4)
            f.value(prefix + "1", 1)
    if sym == "_full" and "alpha" in f.signature and "BLOCK" in f.constants:
        f.profile["grid"] = (3, 1, 1)
    if sym == "sort_kernel" and "SORT_IMPL" in f.constants:
        assign(
            N_COLS=8,
            SEG_LEN=8,
            NUM_SEG=1,
            NUM_SEG_PER_ROW=1,
            ROW_WORDS=16,
            SEGS_PER_CORE=1,
            NUM_CORES_C=1,
            TMP_SIZE=128,
            SORT_TOPK=8,
            PROP_SEG=16,
            SORT_IMPL=0,
        )
    if sym == "_up_ne3d_bwd_kernel":
        for k in ("scale_d", "scale_h", "scale_w"):
            f.scalar(k, "fp32", 2.0)
        assign(
            ID=1,
            IH=2,
            IW=4,
            OD=2,
            OH=4,
            OW=8,
            NC=1,
            C=1,
            go_sn=64,
            go_sc=64,
            go_sd=32,
            go_sh=8,
            go_sw=1,
            gi_sn=8,
            gi_sc=8,
            gi_sd=8,
            gi_sh=4,
            gi_sw=1,
            MAX_D=2,
            MAX_H=2,
            MAX_W=2,
            IS_FP64=False,
            IS_INT=False,
            FUSED_NC=True,
            FULL=True,
            ROW_BULK=False,
            ROW_W=4,
            TILE_STRIDE=2,
            BLOCK_W=4,
            LOG_BW=2,
            BLOCK=8,
        )
    if sym in (
        "_atan_inplace_group_kernel",
        "_group_copy_kernel",
        "_log10_fused_kernel",
        "_log10_fused_same_kernel",
        "_pow_multi_kernel",
        "_sigmoid_multi_kernel",
        "_sinh_fused_kernel",
        "_tan_fused4",
        "_tan_fused16",
        "_tan_fused4_eq",
        "_tan_fused16_eq",
    ):
        # Bind addresses as actual typed tensors, not unchecked integer
        # device addresses. Exercise all slots of the uniform selector.
        assign(BLOCK=8, IDX64=False, T=16, NTILE=1, F64=False, FULL=True, p=1, n=8)
        for k in f.signature:
            if k.startswith("n") and k[1:].isdigit():
                assign(**{k: 8})
        if sym == "_group_copy_kernel":
            f.profile["grid"] = (1, 8, 1)
        elif sym == "_pow_multi_kernel":
            f.profile["grid"] = (1, 16, 1)
        else:
            f.profile["grid"] = (4 if sym.startswith("_tan_fused4") else 16, 1, 1)
    if sym == "_sort_runs" and "Packed" in f.signature:
        assign(B=8, N=32, TILES=4, DESC=False)
        f.profile["grid"] = (4, 1, 1)
        for key in ("X", "Packed"):
            f.pointer(key, "fp32")
    if sym == "_sort_stream" and "TILE_FINAL" in f.constants:
        for key in ("X", "Src", "Dst"):
            f.pointer(key, "fp32")
        assign(W=32, N=32, RUN=8, GROUPS=1, FINAL=True, DESC=False, TILE_FINAL=True)
        f.pointer("I", "i64")
        f.pointer("Y", "i32")
    if sym == "_stage1" and "Q" in f.signature and "NG" in f.constants:
        assign(N=32, K=8, G=32, NG=1, B=32, P=1, DESC=True, E5=False, TOTAL=1, CORES=1)
        f.pointer("Q", "u8")
        f.pointer("V", "fp16")
        f.pointer("Indices", "i64")
    if sym == "_row_select" and "Q" in f.signature:
        assign(N=32, K=8, M=1, C=1, DESC=True)
        f.pointer("Q", "u8")
    if sym == "raw_pack_weights_k64_64_32":
        f.pointer("W", "fp16")
        f.pointer("WP64", "fp16")
        f.pointer("WP32", "fp16")
        assign(CG=32, CO=64)
        # The two grid-stride loops have 160 and 40 jobs respectively.
        f.profile["grid"] = (20, 1, 1)
    if sym in (
        "generic_merge_unpack_kernel",
        "final_merge_unpack_kernel",
        "core_local_nocopy_merge_kernel",
    ):
        # Four sorted runs, caller's full chunk and iteration contracts.
        assign(
            NUM_SEG=4,
            NUM_SEG_PER_ROW=4,
            SEG_LEN=8,
            ROW_WORDS=64,
            RUN_LEN=8,
            RUN_STRIDE=8,
            NUM_RUNS_C=4,
            SRC_PHASE=0,
            K=8,
            CHUNK_C=8,
            IN_CAP=64,
            OUT_CAP=64,
            MAX_STREAM_ITERS=12,
            MAX_WAYS_C=4,
            UNPACK_CHUNK=8,
            NUM_CHUNKS=1,
        )

    if sym.startswith("_conv_transpose2d_"):
        # Match each physical layout with the geometry of one complete
        # tile. The 3x3 kernel decomposes a stride-two output into phases.
        tiled = sym == "_conv_transpose2d_stride2_pad1_3x3_kernel"
        size = 2 if tiled else 4
        kernel = 3 if tiled else 1
        stride = 2 if tiled else 1
        out = (size - 1) * stride - (2 if tiled else 0) + kernel
        channels = 16
        assign(
            batch_size=1,
            input_height=size,
            input_width=size,
            output_height=out,
            output_width=out,
            input_channels=channels,
            output_channels=channels,
            input_channels_per_group=channels,
            output_channels_per_group=channels,
            weight_height=kernel,
            weight_width=kernel,
            stride_height=stride,
            stride_width=stride,
            padding_height=int(tiled),
            padding_width=int(tiled),
            dilation_height=1,
            dilation_width=1,
            output_padding_height=0,
            output_padding_width=0,
            compact_height=size,
            compact_width=size,
            output_residue_h=0,
            output_residue_w=0,
            groups=1,
            n_subgrids=stride * stride,
            co_blocks_per_group=1,
            has_bias=True,
            input_n_stride=channels * size * size,
            input_c_stride=size * size,
            input_height_stride=size,
            input_width_stride=1,
            weight_ci_stride=channels * kernel * kernel,
            weight_co_stride=kernel * kernel,
            weight_height_stride=kernel,
            weight_width_stride=1,
            output_n_stride=channels * out * out,
            output_c_stride=out * out,
            output_height_stride=out,
            output_width_stride=1,
            total_elements=channels * out * out,
            BLOCK_NHW=16,
            BLOCK_CO=16,
            BLOCK_CI=16,
            BLOCK_SIZE=64,
        )
        for key in f.signature:
            if key.endswith("_pointer"):
                f.pointer(key, "fp16")
        if tiled:
            f.profile["grid"] = (4, 1, 1)
        if sym in (
            "_conv_transpose2d_scatter_init_kernel",
            "_conv_transpose2d_general_kernel",
        ):
            f.profile["grid"] = (4, 1, 1)
    if sym == "_upsample_nearest_exact3d_backward_contiguous_kernel":
        for field in ("scale_d", "scale_h", "scale_w"):
            f.scalar(field, "fp32", 2.0)
        assign(
            N=1,
            C=1,
            ID=1,
            IH=2,
            IW=4,
            OD=2,
            OH=4,
            OW=8,
            spatial_numel=8,
            MAX_D=2,
            MAX_H=2,
            MAX_W=2,
            BLOCK_SIZE=8,
            IS_FP64=False,
            IS_BYTE=False,
        )
    if sym == "_geqrf_panel_apply_kernel":
        assign(m=8, n=8, k=8, j0=0, jend=4, sWb=64, BLOCK_M=8)
        f.profile["grid"] = (4, 1, 1)
    if sym == "_sqrth_embed_kernel":
        assign(N=4, ORDER=4, COMPLEX=False, BLOCK=16)
    if sym == "fused_exponential_kernel":
        assign(N=32, BLOCK=8, UNROLL=4)
        f.scalar("is_double", "i1", False)
        f.scalar("lambd", "fp32", 1.25)
        f.scalar("eps", "fp32", 1e-6)
        f.scalar("philox_seed", "i64", 171)
        f.scalar("philox_offset", "i64", 0)
    if sym == "_kernel_direct" and "MAX_WIN_D" in f.constants:
        assign(
            in_n=1,
            in_c=1,
            in_d=2,
            in_h=4,
            in_w=4,
            out_d=1,
            out_h=2,
            out_w=2,
            OUT_PER_BLOCK=4,
            CHAN_PER_BLOCK=1,
            MAX_WIN_D=2,
            MAX_WIN_H=2,
            MAX_WIN_W=2,
        )
    if sym == "_streamed_solve_kernel":
        assign(
            N=4,
            K=4,
            BATCH=(1,),
            A_STRIDES=(16, 4, 1),
            B_STRIDES=(16, 4, 1),
            UPPER=False,
            UNIT=False,
            ROWS=4,
            COLS=4,
            ITEMS=1,
        )
    if sym == "_tbqkv_tle_kernel":
        assign(S=8, H=1, HD=8, DH=8, NBLK=1, BS=8, D=8)
        f.scalar("scale", "fp32", 8**-0.5)
        f.profile["grid"] = (3, 1, 1)
    if sym == "_fused_copy_kernel" and "s7" in f.signature:
        assign(BLOCK=16)
        for j in range(8):
            f.pointer(f"s{j}", "fp16")
            f.value(f"o{j}", 16 * j)
            f.value(f"n{j}", 16)
            f.value(f"c{j}", j + 1)
        f.pointer("dst", "fp16")
        f.profile["grid"] = (8, 1, 1)
    if sym in ("_kA", "_kA4", "_kC") and "OUT_RS" in f.signature:
        assign(
            W=16,
            PL=3,
            PR=5,
            PPL=8,
            PPR=8,
            R=4,
            IN_RS=16,
            OUT_RS=24,
            BC=0,
            W_OUT=24,
            PW_OUT=32,
        )
        f.pointer("in_ptr", "fp16")
        f.pointer("out_ptr", "fp16")
        f.profile["grid"] = (1 if sym == "_kA4" else 4, 1, 1)
    if (
        sym
        in ("_nll2d_sweep_kernel", "_nll2d_kernel", "_wsum_kernel", "_scatter_kernel")
        and "tgt_ptr" in f.signature
    ):
        assign(
            N=1,
            C=2,
            HW=8,
            W=4,
            s_n=16,
            s_c=8,
            s_h=4,
            s_w=1,
            E=8,
            ignore_index=8,
            HAS_WEIGHT=True,
            CONTIG=True,
            INT64=False,
            BLOCK=8,
            REDUCTION=1 if sym == "_nll2d_sweep_kernel" else 0,
        )
        f.pointer("tgt_ptr", "i32")
    if sym in ("_gs2d_kernel", "_gs3d_kernel") and "meta_ptr" in f.signature:
        assign(
            AC=True,
            MODE=0,
            PAD=0,
            GRID_FAST=True,
            FULL=True,
            SCALAR_PATH=True,
            PPAD=True,
            EXACT=False,
            BLOCK=8,
        )
        f.pointer("meta_ptr", "i32")
    if sym == "cholesky_solve_single_rhs_full_vector_kernel":
        assign(batch_stride_L=64, batch_stride_B=8, stride_L=8, stride_B=1)
