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

"""Build a source and runtime feature matrix without importing torch or running kernels.

Usage: python tools/tle/inventory.py --output /tmp/catalog --census .../census.json
Join by schema, exported ID and actual callable. File-level primitive columns
are conservative (including backwards, autotune branches and local helpers).
Separate A5 and other vendor implementations from A2/A3 counts.
"""

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

AREAS = (
    "ops",
    "fused",
    "deprecated",
    "experimental_ops",
    "modules",
    "utils",
    "runtime/backend/_ascend",
)
KNOWN = {
    "memory": "load store make_block_ptr advance",
    "address": "arange program_id num_programs cdiv multiple_of max_contiguous assume",
    "reduction": "sum min max argmin argmax reduce reduce_or xor_sum",
    "scan": "cumsum cumprod associative_scan",
    "selection": "gather sort histogram bitonic_merge",
    "matrix": "dot dot_scaled",
    "layout": (
        "reshape trans permute split join ravel expand_dims broadcast broadcast_to "
        "cat interleave extract_slice insert_slice"
    ),
    "allocation": "full zeros zeros_like full_like",
    "vector": (
        "maximum minimum abs sqrt sqrt_rn rsqrt exp exp2 log log2 sigmoid fma div_rn "
        "fdiv floor ceil clamp cos sin atan2 umulhi where map_elementwise"
    ),
    "type": "pointer_type constexpr dtype cast get_int_dtype",
    "rng": "philox rand rand4x randint randint4x randn",
    "control": "static_range range debug_barrier device_assert static_assert static_print device_print",
    "assembly": "inline_asm_elementwise",
}
FEATURES = {op: group for group, names in KNOWN.items() for op in names.split()}

# The catalog also names tests of backward semantics, variants and aliases
# which are not separate Python callables. Keep these joins visible in CSV.
ALIASES = {
    "amp_update_scale_": ("_amp_update_scale_",),
    "arange_start_step": ("arange_start",),
    "float_power_": ("float_power_tensor_scalar_", "float_power_tensor_tensor_"),
    "floor_divide_scalar_": ("floor_divide_",),
    "le_backward_": ("le_",),
    "mm_w8a8": ("mm_w8a8_int8",),
    "mm_w8a8_out": ("mm_w8a8_int8_out",),
    "nested_view_from_buffer_backward": ("_nested_view_from_buffer_backward",),
    "philox_normal_": ("_philox_normal_",),
    "rms_norm_w8a16": ("rms_norm_w8a16_int8", "rms_norm_w8a16_fp8"),
    "slow_conv2d_backward": ("_slow_conv2d_backward",),
    "special_xlog1py_backward": ("special_xlog1py",),
    "std_backward": ("std",),
    "topk_w8a16": ("topk_w8a16_fp8",),
}


def feature(op):
    if op.startswith("atomic_"):
        return "atomic"
    if op.startswith("standard."):
        return FEATURES.get(op.removeprefix("standard.").lstrip("_"), "unclassified")
    if op.startswith(("math.", "libdevice.", "extra.")):
        return "math_ext"
    if op.startswith("gems."):
        return "gems_helper"
    if op.startswith(("tle.", "tlex.")):
        return "tle"
    return FEATURES.get(op, "unclassified")


def name(node):
    if isinstance(node, ast.Call):
        return name(node.func)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return name(node.value) + "." + node.attr
    return ""


def simple(node):
    return node.value if isinstance(node, ast.Constant) else ""


def export_map(tree):
    exports, public = {}, None
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for item in node.names:
                mod = node.module.removeprefix("flag_gems.").replace(".", "/")
                exports[item.asname or item.name] = (mod, item.name)
        elif isinstance(node, ast.Assign) and name(node.targets[0]) == "__all__":
            if isinstance(node.value, (ast.List, ast.Tuple)):
                public = {simple(i) for i in node.value.elts}
    return {k: v for k, v in exports.items() if public is None or k in public}


def config_map(tree):
    """Static potential schemas, including both sides of version guards."""
    result = defaultdict(set)
    for stmt in tree.body:
        for item in ast.walk(stmt):
            if not isinstance(item, (ast.Assign, ast.AnnAssign)):
                continue
            target = item.targets[0] if isinstance(item, ast.Assign) else item.target
            if not name(target).lower().endswith("_config"):
                continue
            for tup in ast.walk(item.value):
                if isinstance(tup, ast.Tuple) and len(tup.elts) >= 2:
                    key, fn = simple(tup.elts[0]), name(tup.elts[1])
                    if isinstance(key, str) and key and fn:
                        result[key].add(fn)
    return result


def classify_call(fn, aliases):
    root = fn
    while isinstance(root, ast.Attribute):
        root = root.value
    if not isinstance(root, ast.Name):
        return ""  # load(...).to(...) is one load and a tensor method
    raw = name(fn)
    first, _, rest = raw.partition(".")
    expanded = aliases.get(first, first)
    full = expanded + ("." + rest if rest else "")
    if full.startswith("triton.language."):
        return full[len("triton.language.") :].removeprefix("core.")
    if full.startswith("triton.experimental.tle."):
        return "tle." + full[len("triton.experimental.tle.") :]
    if full.startswith(
        ("flag_gems.utils.triton_lang_extension.", "utils.triton_lang_extension.")
    ):
        # Many kernels use the name "tle" for this unrelated helper.
        return "gems." + full.split(".triton_lang_extension.", 1)[1]
    if first in ("tl", "tle", "tlex", "libdevice") and rest:
        return rest if first == "tl" else raw
    return ""


def _imports(body, inherited=None):
    """Include optional imports guarded by try/except and version tests.

    Do not leak imports local to one function into the classification of a
    sibling kernel. This pass collects static dependencies without importing
    vendor packages on the machine generating the report.
    """
    aliases = dict(inherited or {})
    todo = list(reversed(body))
    while todo:
        s = todo.pop()
        if isinstance(
            s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        if isinstance(s, ast.Import):
            for item in s.names:
                if item.asname:
                    aliases[item.asname] = item.name
        elif isinstance(s, ast.ImportFrom):
            for item in s.names:
                if s.module:
                    aliases[item.asname or item.name] = s.module + "." + item.name
        else:
            todo.extend(reversed(list(ast.iter_child_nodes(s))))
    return aliases


def analyze_module(path, rel):
    raw = path.read_bytes()
    tree = ast.parse(raw, filename=rel)
    inherited = _imports(tree.body)
    funcs, primitives, kernels = [], Counter(), []
    symbols = {
        s.name for s in tree.body if isinstance(s, (ast.FunctionDef, ast.ClassDef))
    }
    for f in ast.walk(tree):
        if not isinstance(f, ast.FunctionDef):
            continue
        decs = {name(d) for d in f.decorator_list}
        d = {d.split(".")[-1] for d in decs}
        funcs.append(f.name)
        if not d.intersection({"jit", "pointwise_dynamic"}):
            continue
        aliases = _imports(f.body, inherited)
        calls = Counter()
        control = Counter()
        for node in ast.walk(f):
            if isinstance(node, ast.Call):
                op = classify_call(node.func, aliases)
                if op:
                    calls[op] += 1
                if isinstance(node.func, ast.Attribute) and node.func.attr in (
                    "to",
                    "reshape",
                    "trans",
                    "broadcast_to",
                ):
                    control["method." + node.func.attr] += 1
            elif isinstance(
                node,
                (
                    ast.If,
                    ast.IfExp,
                    ast.For,
                    ast.While,
                    ast.BinOp,
                    ast.Compare,
                    ast.UnaryOp,
                ),
            ):
                op = (
                    type(node.op).__name__
                    if hasattr(node, "op")
                    else type(node).__name__
                )
                control[op] += 1
        primitives.update(calls)
        kernels.append(
            dict(
                file=rel,
                line=f.lineno,
                symbol=f.name,
                dynamic="pointwise_dynamic" in d,
                calls=dict(sorted(calls.items())),
                syntax=dict(sorted(control.items())),
            )
        )
    return {
        "file": rel,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "functions": funcs,
        "symbols": sorted(symbols),
        "kernels": len(kernels),
        "pointwise": sum(k["dynamic"] for k in kernels),
        "calls": dict(sorted(primitives.items())),
    }, kernels


def write_csv(path, rows):
    if not rows:
        raise ValueError("empty report " + path.name)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def strings(values):
    return "|".join(sorted(set(values)))


def inventory(root, output, census=None):
    src = root / "src/flag_gems"
    catalog = (root / "conf/operators.yaml").read_bytes()
    ops = yaml.safe_load(catalog)["ops"]
    ids = [op["id"] for op in ops]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate catalog IDs")
    output.mkdir(parents=True, exist_ok=True)
    cfg = config_map(ast.parse((src / "__init__.py").read_bytes()))
    known, devices = defaultdict(set), defaultdict(set)
    by_fn, by_file, kernels, exports = defaultdict(set), {}, [], {}
    for area in AREAS:
        folder = src / area
        if not folder.is_dir():
            continue
        for f in sorted(folder.rglob("*.py"), key=lambda x: x.as_posix()):
            if "a5" in f.relative_to(folder).parts:
                continue
            rel = f.relative_to(src).as_posix()
            if rel.startswith("runtime/backend/_ascend/tle/"):
                # Compiler adapters must not inflate the upstream corpus.
                continue
            result, ks = analyze_module(f, rel)
            by_file[rel] = result
            kernels.extend(ks)
            for fn in result["symbols"]:
                by_fn[fn].add(rel)
            if f.name != "__init__.py":
                continue
            imports = export_map(ast.parse(f.read_bytes()))
            label = f.parent.relative_to(src).as_posix()
            if label not in {
                "ops",
                "fused",
                "deprecated",
                "experimental_ops",
                "modules",
                "runtime/backend/_ascend/ops",
                "runtime/backend/_ascend/fused",
                "runtime/backend/_ascend/deprecated",
            }:
                continue
            exports[label] = sorted(imports)
            mapping = devices if label.startswith("runtime/") else known
            for public, (mod, fn) in imports.items():
                if "/" not in mod:
                    mod = label + "/" + mod
                if mod.startswith("_ascend/"):
                    mod = "runtime/backend/" + mod
                for suffix in (".py", "/__init__.py"):
                    if (src / (mod + suffix)).is_file():
                        mapping[public].add(mod + suffix)
                        break
    active, attempts = defaultdict(list), defaultdict(list)
    if census:
        for row in census["full_config"]:
            active[row["key"]].append(row)
        for row in census["attempts"]:
            attempts[row["key"]].append(row)
    rows, op_features = [], defaultdict(set)
    for op in ops:
        key = op["id"]
        schemata = set(op.get("for") or ())
        schema_fns = {fn for schema in schemata for fn in cfg[schema]}
        selected = [r for schema in schemata for r in active[schema]]
        tried = [r for schema in schemata for r in attempts[schema]]
        successful = [r for r in tried if r["registered"]]
        bound = (
            {key, *ALIASES.get(key, ())}
            | schema_fns
            | {r["callable"] for r in selected}
        )
        generic = {f for fn in bound for f in known[fn]}
        device = {f for fn in bound for f in devices[fn]}
        actual = {r["source"] for r in selected if r["source"] in by_file}
        added = {
            r["source"]
            for r in selected
            if r["source"].startswith("runtime/backend/_ascend/tle/")
        }
        if (
            key == "einsum"
            and (src / "runtime/backend/_ascend/tle/contraction.py").is_file()
        ):
            added.add("runtime/backend/_ascend/tle/contraction.py")
        if not generic:
            for fn in bound:
                generic.update(f for f in by_fn[fn] if not f.startswith("runtime/"))
        if not device:
            for fn in bound:
                device.update(f for f in by_fn[fn] if f.startswith("runtime/"))
        paths = generic | device | actual
        related = sorted(f for f in paths if f in by_file)
        direct = sorted((actual or device or generic) & by_file.keys())
        all_ops = {p for f in related for p in by_file[f]["calls"]}
        for primitive in all_ops:
            op_features[primitive].add(key)
        flags = {feature(x) for x in all_ops}
        n = sum(by_file[f]["kernels"] for f in direct)
        dyn = sum(by_file[f]["pointwise"] for f in direct)
        if dyn:
            flags.add("pointwise_dynamic")
        rows.append(
            {
                "id": key,
                "kind": strings(op.get("kind") or ()),
                "labels": strings(op.get("labels") or ()),
                "for": strings(schemata),
                "potential_fns": strings(schema_fns),
                "aliases": strings(ALIASES.get(key, ())),
                "generic": strings(generic),
                "ascend": strings(device),
                "runtime_files": strings(actual),
                "tle_sources": strings(added),
                "matched_files": len(related) + len(added),
                "active_file_jits": n,
                "active_file_dynamic": dyn,
                "family": strings(flags)
                or ("host_or_composite" if paths else "tle" if added else "unresolved"),
                "primitives_in_files": strings(all_ops),
                "runtime_schema": strings(r["key"] for r in selected),
                "registered": strings(r["key"] for r in successful),
                "registration_errors": strings(
                    r["key"] for r in tried if not r["registered"]
                ),
            }
        )
    calls = Counter()
    for k in kernels:
        calls.update(k["calls"])
    primitives = [
        {
            "name": p,
            "family": feature(p),
            "calls": calls[p],
            "kernels": sum(p in k["calls"] for k in kernels),
            "catalog_file_candidates": len(op_features[p]),
        }
        for p in sorted(calls)
    ]
    summary = dict(
        catalog_ids=len(rows),
        unique_schema_names=len({v for op in ops for v in op.get("for") or ()}),
        catalog_sha256=hashlib.sha256(catalog).hexdigest(),
        files=len(by_file),
        kernels=len(kernels),
        primitive_kinds=len(primitives),
        pointwise_bodies=sum(k["dynamic"] for k in kernels),
        ids_with_sources=sum(bool(r["matched_files"]) for r in rows),
        ids_with_runtime_schema=sum(bool(r["runtime_schema"]) for r in rows),
        ids_with_registration=sum(bool(r["registered"]) for r in rows),
        unresolved=[r["id"] for r in rows if not r["matched_files"]],
        unclassified_calls=sorted(p for p in calls if feature(p) == "unclassified"),
        registered_keys=sum(r["registered"] for v in attempts.values() for r in v),
        registry_only_keys=sorted(
            set(active) - {v for op in ops for v in op.get("for") or ()}
        ),
    )
    write_csv(output / "operators.csv", rows)
    write_csv(output / "primitives.csv", primitives)
    dump(output / "files.json", by_file)
    dump(output / "kernels.json", kernels)
    dump(output / "exports.json", exports)
    dump(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--census", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    census = (
        json.loads(args.census.read_text(encoding="utf-8")) if args.census else None
    )
    print(json.dumps(inventory(args.root, args.output, census), indent=2))


if __name__ == "__main__":
    main()
