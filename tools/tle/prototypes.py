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

"""Reproducible compile-only prototype generation for the handwritten JIT census.

A prototype is an explicit hypothesis about a single function signature.
It cannot stand in for any real caller, parameter set, device or ATen schema.
"""

import ast
import re
from collections import defaultdict

from inventory import name

MEMORY = {"load", "store", "make_block_ptr", "partition_view"}
POINTER_NAMES = {
    "input",
    "input1",
    "input2",
    "inp",
    "grad",
    "grad_output",
    "grad_input",
    "indices",
    "index_tensor",
    "weight",
    "src",
    "dst",
    "output",
    "out",
    "bias_tensor",
    "query",
    "key",
    "value_tensor",
    "params",
    "logits",
    "offsets_ptr",
}
FLOATS = {
    "eps",
    "epsilon",
    "alpha",
    "beta",
    "gamma",
    "scale",
    "scale_factor",
    "alpha1",
    "p",
    "threshold",
    "sm_scale",
    "softmax_scale",
    "temperature",
    "momentum",
    "dropout_p",
    "min_value",
    "max_value",
    "fill_value",
    "value_scalar",
    "scalar",
    "mean",
    "std",
    "lr",
    "slope",
    "base",
    "start_value",
    "end_value",
}


def _base(node, aliases, params, seen=None):
    """Trace a pointer operand through assignment and pointer arithmetic."""
    if seen is None:
        seen = set()
    if isinstance(node, ast.Name):
        if node.id in params:
            return [node.id]
        if node.id in seen:
            return []
        seen.add(node.id)
        return [
            k
            for arg in aliases.get(node.id, ())
            for k in _base(arg, aliases, params, seen)
        ]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left = _base(node.left, aliases, params, seen)
        right = _base(node.right, aliases, params, seen)
        tagged = [n for n in left + right if n.lower().endswith(("_ptr", "_ptrs"))]
        return tagged or left or right
    if isinstance(node, ast.Call):
        op = name(node.func).rsplit(".", 1)[-1]
        if op in ("make_block_ptr", "advance", "partition_view"):
            first = (
                node.args[0]
                if node.args
                else next((kw.value for kw in node.keywords if kw.arg == "base"), None)
            )
            return _base(first, aliases, params, seen)
        if op == "where" and len(node.args) == 3:
            return [
                k for arg in node.args[1:] for k in _base(arg, aliases, params, seen)
            ]
        if op == "to" and isinstance(node.func, ast.Attribute):
            return _base(node.func.value, aliases, params, seen)
    if isinstance(node, (ast.Tuple, ast.List)):
        return [k for elt in node.elts for k in _base(elt, aliases, params, seen)]
    if isinstance(node, ast.IfExp):
        return _base(node.body, aliases, params, seen) + _base(
            node.orelse, aliases, params, seen
        )
    if isinstance(node, ast.Subscript):
        return _base(node.value, aliases, params, seen)
    return []


def effects(fn, callees=None):
    """Find direct GM effects. Device helpers need an enclosing launch."""
    aliases = defaultdict(list)
    params = {a.arg for a in fn.args.args}
    result = defaultdict(set)
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    aliases[t.id].append(node.value)
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        kind = name(node.func).rsplit(".", 1)[-1]
        if callees and kind in callees:
            target, child = callees[kind]
            actuals = dict(zip((p.arg for p in target.args.args), node.args))
            actuals.update((k.arg, k.value) for k in node.keywords)
            for label, roles in child.items():
                for base in _base(actuals.get(label), aliases, params):
                    result[base].update(roles)
        if kind in ("copy", "masked_copy") and ".dsa." in name(node.func):
            for operand, effect in zip(node.args[:2], ("load", "store")):
                for base in _base(operand, aliases, params):
                    result[base].add(effect)
        if kind not in MEMORY and not kind.startswith("atomic_"):
            continue
        operand = (
            node.args[0]
            if node.args
            else next(
                (
                    kw.value
                    for kw in node.keywords
                    if kw.arg in ("pointer", "ptr", "base")
                ),
                None,
            )
        )
        for base in _base(operand, aliases, params):
            result[base].add(kind)
    return {k: sorted(v) for k, v in result.items()}


def signatures(tree):
    """Propagate device helper effects through local call edges."""
    table = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            table[node.name] = (node, effects(node))
    for _ in range(8):
        updated = {
            name: (node, effects(node, table)) for name, (node, _) in table.items()
        }
        if updated == table:
            break
        table = updated
    return {node.lineno: roles for node, roles in table.values()}


def _uses(fn):
    """Infer scalar type, tuple rank and dtype constraints from DSL uses."""
    ranks = {}
    dtypes = set()
    floating = set()
    integral = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            key = node.value.id
            literal = node.slice
            rank = 2
            if isinstance(literal, ast.Constant) and type(literal.value) is int:
                rank = max(rank, literal.value + 1)
            ranks[key] = max(rank, ranks.get(key, 0))
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Mod, ast.FloorDiv, ast.LShift, ast.RShift)
        ):
            integral.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
        if not isinstance(node, ast.Call):
            continue
        kind = name(node.func).rsplit(".", 1)[-1]
        params = node.args
        if kind in {"to", "pointer_type"} and params:
            dtypes.add(name(params[0]))
        if kind in {"cast", "zeros"} and len(params) > 1:
            dtypes.add(name(params[1]))
        if kind == "full" and len(params) > 2:
            dtypes.add(name(params[2]))
        dtypes.update(
            name(k.value) for k in node.keywords if k.arg in ("dtype", "out_dtype")
        )
        if kind in {
            "exp",
            "exp2",
            "sin",
            "cos",
            "log",
            "log2",
            "sqrt",
            "rsqrt",
            "div_rn",
            "erf",
        }:
            floating.update(a.id for a in params if isinstance(a, ast.Name))
        if kind in {"range", "static_range", "arange", "cdiv"}:
            integral.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
    return ranks, dtypes, floating, integral


def _index_sources(fn, control):
    """Trace integral offsets back to scalar parameters and metadata loads.

    Stop at explicit conversions, including float-to-index conversions.
    Values flowing through loads that survive this walk need integer
    storage, even when the data operands of the kernel are floating point.
    """
    params = {a.arg for a in fn.args.args}
    aliases = defaultdict(list)
    dependencies = set()
    visited = set()
    typed = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for arg in node.targets:
                if isinstance(arg, ast.Name):
                    aliases[arg.id].append(node.value)
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            aliases[node.target.id].append(node.value)

    def mark(expr):
        if expr in visited:
            return
        visited.add(expr)
        if isinstance(expr, ast.Name):
            if expr.id in params and expr.id not in control:
                dependencies.add(expr.id)
            for value in aliases.get(expr.id, ()):
                mark(value)
        elif isinstance(expr, ast.Call):
            kind = name(expr.func).rsplit(".", 1)[-1]
            if kind == "load" or kind.startswith("atomic_"):
                if expr.args:
                    dependencies.update(_base(expr.args[0], aliases, params))
            elif kind in (
                "minimum",
                "maximum",
                "cdiv",
                "min",
                "max",
                "multiple_of",
                "max_contiguous",
                "where",
            ):
                for arg in expr.args[int(kind == "where") :]:
                    mark(arg)
        elif isinstance(expr, ast.Subscript):
            mark(expr.value)
        elif isinstance(expr, ast.IfExp):
            mark(expr.body)
            mark(expr.orelse)
        elif isinstance(expr, (ast.BinOp, ast.UnaryOp, ast.Tuple, ast.List)):
            for child in ast.iter_child_nodes(expr):
                mark(child)

    for node in ast.walk(fn):
        if isinstance(node, ast.BinOp) and isinstance(
            node.op,
            (
                ast.FloorDiv,
                ast.Mod,
                ast.LShift,
                ast.RShift,
                ast.BitOr,
                ast.BitAnd,
                ast.BitXor,
            ),
        ):
            mark(node)
        if not isinstance(node, ast.Call):
            continue
        op = name(node.func).rsplit(".", 1)[-1]
        if node.args and (op in MEMORY or op.startswith("atomic_")):
            mark(node.args[0])
        if op in ("range", "static_range", "arange", "cdiv"):
            for expr in node.args:
                mark(expr)
        if op == "dot" and any(
            k.arg == "out_dtype" and name(k.value).endswith(".int32")
            for k in node.keywords
        ):
            for arg in node.args[:2]:
                for key in _base_loads(arg, aliases, params):
                    typed[key] = "i8"
    return dependencies, typed


def _base_loads(expr, aliases, params, seen=None):
    if seen is None:
        seen = set()
    if expr in seen:
        return
    seen.add(expr)
    if isinstance(expr, ast.Name):
        for alias in aliases.get(expr.id, ()):
            yield from _base_loads(alias, aliases, params, seen)
    if isinstance(expr, ast.Call) and name(expr.func).endswith(".load") and expr.args:
        yield from _base(expr.args[0], aliases, params)


def constants(profile):
    """Restore tl.dtype constants from the explicitly typed JSON record."""
    import triton.language as tl

    def resolve(v):
        if isinstance(v, dict) and set(v) == {"tl_dtype"}:
            return {
                "fp32": tl.float32,
                "fp16": tl.float16,
                "i32": tl.int32,
                "i64": tl.int64,
            }[v["tl_dtype"]]
        if isinstance(v, dict) and set(v) == {"operator"}:
            from typed_fixtures import callback

            return callback(v["operator"])
        if isinstance(v, (list, tuple)):
            return tuple(resolve(x) for x in v)
        return v

    return {k: resolve(v) for k, v in profile["constants"].items()}


def _literal(key, width, multi, alt, default):
    low = key.lower()
    if (
        default is not None
        and isinstance(default, ast.Constant)
        and default.value is not None
    ):
        return default.value
    if low.startswith(("max_k", "max_oh", "max_ow", "max_ih", "max_iw", "max_tap")):
        return 2
    if low.startswith(
        (
            "is_",
            "has_",
            "use_",
            "do_",
            "with_",
            "enable_",
            "allow_",
            "return_",
            "apply_",
            "compute_",
            "need_",
            "keep_",
            "even_",
            "check_",
        )
    ):
        return alt
    if low in (
        "causal",
        "desc",
        "descending",
        "ascending",
        "reverse",
        "sorted",
        "even",
        "inplace",
        "shared",
        "wide",
        "i64",
        "fp64",
        "keepdim",
        "unroll",
        "aligned",
        "exact",
        "accumulate",
        "training",
        "log",
        "normalized",
        "ceil_mode",
        "conj",
    ):
        return alt
    if low in ("rank", "ndim", "ndims", "num_dims", "dims"):
        return 2
    if low in (
        "axis",
        "dim",
        "reduce_dim",
        "padding_idx",
        "pad",
        "offset",
        "diagonal",
        "start",
        "padding",
    ):
        return 0
    if "stride" in low:
        if low.endswith("strides") or low == "stride_tuple":
            return (width, 1)
        return (
            width
            if low.endswith(("0", "m", "row", "h", "bk", "_r", "_k_b"))
            or "row_stride" in low
            else 1
        )
    if "shape" in low or low in ("sizes", "dims_tuple"):
        return (2, width)
    if low in ("mode", "order", "kind", "op", "reduction", "operation", "padding_mode"):
        return int(alt)
    if low in (
        "num_stages",
        "groups",
        "group_size",
        "step",
        "num_warps",
        "dilation",
        "sh",
        "sw",
        "kh",
        "kw",
        "ph",
        "pw",
        "dh",
        "dw",
        "groupsize",
        "part_num",
    ):
        return 1
    if (
        "block" in low
        or low.startswith(("tile", "chunk"))
        or low in ("bm", "bn", "bk", "bd", "bs")
    ):
        return width
    if low in (
        "prec",
        "input_precision",
        "dot_precision",
        "fp32_precision",
        "matmul_precision",
    ):
        return "ieee"
    if low in ("acc64", "double", "is_double", "use_double", "fp64", "high_precision"):
        return False
    if low in ("scale", "base", "p") and key.isupper():
        return 1
    if low.endswith(("_r", "_c")) and low.startswith("s"):
        return width if low.endswith("_r") else 1
    if low in ("precision", "math_precision"):
        return "ieee"
    if low in FLOATS and not (key.isupper() and len(key) == 1):
        return 1e-5 if low in ("eps", "epsilon") else 0.5
    if low.startswith(("stride", "offset_", "pad_", "s_")) or re.fullmatch(
        r"s\d+", low
    ):
        return 1
    if low in (
        "seed",
        "increment",
        "count",
        "batch",
        "batch_size",
        "batchsize",
        "num_heads",
        "num_groups",
        "channel",
        "channels",
        "num_channels",
        "num_layers",
        "num_batches",
    ):
        return 1
    if low in ("rows", "m", "b", "batch", "c", "h", "w") and not multi:
        return 1
    return width


def prototype(fn, info, *, alt=False, roles=None, fixture="base"):
    formals = fn.args.posonlyargs + fn.args.args
    defaults = [None] * (len(formals) - len(fn.args.defaults)) + fn.args.defaults
    multi = any(k in info["calls"] for k in ("dot", "make_block_ptr", "dot_scaled"))
    control = effects(fn) if roles is None else roles
    ranks, dtypes, floating_args, integral = _uses(fn)
    dependencies, typed = _index_sources(fn, control)
    integral.update(dependencies)
    # A synthetic block length is not a sensible trip count, especially
    # inside a nest of tl.static_range. Bound compile-time expansion.
    bounds = {
        term.id
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and name(node.func).endswith(".static_range")
        for arg in node.args[:2]
        for term in ast.walk(arg)
        if isinstance(term, ast.Name)
    }
    lanes = {
        node.args[1].id
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and name(node.func).endswith(".arange")
        and len(node.args) == 2
        and isinstance(node.args[1], ast.Name)
    }
    width = 32 if typed else 16 if multi or alt else 32
    if fixture in ("compact", "typed") and not multi:
        width = 4 if alt else 8
    force_int = any(
        token in info["file"]
        for token in ("bitwise", "logical_", "shift", "gcd", "lcm")
    )
    profile = dict(signature={}, constants={}, scalars={}, effects=control, width=width)
    index = 0
    for arg, default in zip(formals, defaults):
        key = arg.arg
        low = key.lower()
        annotation = name(arg.annotation).split(".")[-1]
        value = _literal(key, width, multi, alt, default)
        if low in ("acc64", "double", "use_double", "is_double", "fp64", "use_fp64"):
            value = False
        ptr = (
            key in control
            or "_ptr" in low
            or low.startswith("ptr_")
            or low in POINTER_NAMES
            and (not alt or low in ("src", "dst", "out", "output"))
            or bool(re.fullmatch(r"(?:p|in|input|out|src|dst)\d+", low))
            or alt
            and any(name(node) == key + ".dtype.element_ty" for node in ast.walk(fn))
        )
        if key in integral and key not in control and "_ptr" not in low:
            ptr = False
            if isinstance(value, float):
                value = width
        if annotation == "constexpr":
            if key in lanes:
                value = width
            if key in bounds and type(value) is int and value > 4 and not multi:
                value = 4
            if (
                key in dtypes
                or low in ("in_dt", "out_dt", "acc_dt", "compute_type", "integer_type")
                or low.endswith("dtype")
            ):
                ty = "i32" if "int" in low or "idx" in low or "index" in low else "fp32"
                value = {"tl_dtype": ty}
            elif key in ranks or (
                alt and low.endswith(("shape", "strides", "stride", "sizes"))
            ):
                rank = min(ranks.get(key, 2), 32)
                if alt and rank < 4:
                    rank = 4
                if "stride" in low:
                    value = (width,) * (rank - 1) + (1,)
                elif "pad" in low:
                    value = (0,) * rank
                else:
                    value = (2,) * rank
            elif low in ("ndim", "ndims", "rank", "n_const", "nd", "d_const"):
                value = 2
            profile["constants"][key] = value
            continue
        if ptr:
            idx = any(
                v in low
                for v in (
                    "indice",
                    "index",
                    "offset",
                    "length",
                    "count",
                    "idx",
                    "hist",
                    "lock",
                )
            )
            idx |= any(
                v in low
                for v in (
                    "shape",
                    "stride",
                    "size",
                    "pivot",
                    "bins",
                    "indptr",
                    "rowptr",
                    "cumsum",
                    "cu_seq",
                    "seqlen",
                    "start_loc",
                    "batch_map",
                    "prefix",
                )
            )
            idx |= low in (
                "base_ptr",
                "perm_ptr",
                "row_ptr",
                "rows_ptr",
                "col_ptr",
                "ptrs",
                "keys_ptr",
                "meta_ptr",
            )
            idx |= key in dependencies or low in (
                "meta",
                "lengths",
                "starts",
                "ends",
                "keys",
                "perm",
                "cursor",
                "slots",
                "order_ptr",
                "repeats_ptr",
                "part_sums_ptr",
            )
            dtype = "i32" if idx or force_int else "fp32" if multi == alt else "fp16"
            if key in typed:
                dtype = typed[key]
            if low.startswith(("mask", "flag", "predicate")):
                dtype = "i8"
            profile["signature"][key] = "*" + dtype
        else:
            floating = (
                isinstance(value, float)
                or annotation in ("float", "float32", "float64")
                or key in floating_args
                and key not in integral
                or (
                    alt
                    and not control
                    and key not in integral
                    and low
                    in (
                        "x",
                        "y",
                        "z",
                        "a",
                        "b",
                        "c",
                        "v",
                        "v1",
                        "v2",
                        "re",
                        "im",
                        "real",
                        "imag",
                    )
                )
            )
            ty = "fp32" if floating else "i64" if annotation == "int64" else "i32"
            profile["signature"][key] = ty
            if not isinstance(value, (float, int)):
                value = 1
            profile["scalars"][index] = float(value) if floating else int(value)
        index += 1
    if fixture in ("compact", "typed"):
        from fixtures import compact

        compact(profile, fn, info, alt)
    if fixture == "typed":
        from typed_fixtures import refine

        refine(profile, fn, info, alt)
    _packed_layout(profile)
    return profile


def _packed_layout(profile):
    """Use the caller's proposal-to-word relationship for stream sort kernels."""
    c = profile["constants"]
    if not {"K", "ROW_WORDS"}.issubset(c) and not {"K", "NUM_SEG_PER_ROW"}.issubset(c):
        return
    k = profile["width"]
    # Two words per proposal, four runs per group. A single-core fixture
    # uses one group so every inferred length and capacity is consistent.
    values = dict(
        K=k,
        MAX_WAYS_C=4,
        NUM_RUNS_C=4,
        NUM_SEG_PER_ROW=4,
        NUM_CORES_C=1,
        RUN_LEN=k,
        SORT_RUN_LEN=k,
        CHUNK_C=k,
        UNPACK_CAP=k,
        UNPACK_CHUNK=k,
        NUM_CHUNKS=1,
        STREAM_CAP=8 * k,
        IN_CAP=8 * k,
        OUT_CAP=8 * k,
        LOCAL_GROUPS_C=1,
        CORE_WORK_LEN=4 * k,
        CORE_OUT_LEN=k,
        SRC_PHASE=0,
        MAX_STREAM_ITERS=12,
        SKIP_FINAL_COPY=False,
    )
    for key in c:
        if key.endswith("ROW_WORDS"):
            c[key] = 8 * k
        elif key in values:
            c[key] = values[key]
    for key in profile["signature"]:
        if key.endswith("GM"):
            profile["signature"][key] = "*fp32"
        elif key == "Yi":
            profile["signature"][key] = "*i64"
