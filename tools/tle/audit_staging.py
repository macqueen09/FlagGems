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

"""Differentially audit automatic TLE staging on identical JIT profiles.

Only erase private, type-preserving UB round trips. Preserve control flow,
effects, mask operands, alternate values and all projected attributes. A
canonical match concerns the captured SSA schema, not untested input shapes
or numerical accuracy. Different graphs are reported for review.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_coverage import digest, index, read, write


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _tile_type(name):
    layout = re.fullmatch(r"!tile\.buf<\[([0-9, ]+)\], ([a-z]+\d+|f8E4M3FN), ub>", name)
    if layout:
        dims = layout[1].split(", ")
        if all(n.isdecimal() and int(n) for n in dims):
            return "tensor<" + "x".join([*dims, layout[2]]) + ">"


def _private_tiles(graph, annotations=None):
    """Require single assignment, no aliases, no block escape and an immutable read."""
    ops = graph["ops"]
    types = graph["types"]
    uses = defaultdict(list)
    for j, op in enumerate(ops):
        for v in op["inputs"]:
            uses[v].append(j)
    definitions = {v: j for j, op in enumerate(ops) for v in op["outputs"]}
    omit = set()
    aliases = {}
    for j, alloc in enumerate(ops):
        if (
            alloc["name"] != "tile.alloc"
            or alloc["attrs"] != {"space": "ub"}
            or alloc["regions"]
            or alloc["inputs"]
            or len(alloc["outputs"]) != 1
        ):
            continue
        key = alloc["outputs"][0]
        if len(uses[key]) != 2:
            continue
        a, b = uses[key]
        store, load = ops[a], ops[b]
        if not (
            j < a < b
            and alloc["block"] == store["block"] == load["block"]
            and store["name"] == "tile.store_tensor"
            and not store["attrs"]
            and not store["regions"]
            and not store["outputs"]
            and len(store["inputs"]) == 2
            and store["inputs"][1] == key
            and load["name"] == "tile.to_tensor"
            and not load["regions"]
            and load["inputs"] == [key]
            and len(load["outputs"]) == 1
        ):
            continue
        source = store["inputs"][0]
        result = load["outputs"][0]
        if types[result] != types[source] or types[result] != _tile_type(types[key]):
            continue
        if load["attrs"]:
            # On a staged load the dot padding hint follows the value to
            # its immutable read. Compare the exact hint at its sole source.
            k = definitions.get(source)
            if (
                annotations is None
                or k is None
                or k >= a
                or uses[source] != [a]
                or ops[k]["name"] != "tt.load"
                or ops[k]["outputs"] != [source]
                or ops[k]["block"] != alloc["block"]
                or "annotations" in ops[k]["attrs"]
                or _encode(_attributes(load["attrs"]))
                != _encode({"annotations": [[{"dot_pad_only_k": True}]]})
            ):
                continue
            annotations[k] = load["attrs"]
        aliases[result] = source
        omit.update((j, a, b))
    return omit, aliases


def _attributes(value):
    if isinstance(value, dict):
        return {k: _attributes(v) for k, v in value.items() if k != "line"}
    if isinstance(value, list):
        return [_attributes(v) for v in value]
    return value


def normalize(graph):
    annotations = {}
    omit, aliases = _private_tiles(graph, annotations)
    types = graph["types"]
    names = {}

    def register(value):
        if value in names or value in aliases:
            raise ValueError("multiple definitions of an SSA value")
        names[value] = len(names)
        return types[value]

    def resolve(value):
        for _ in range(len(aliases) + 1):
            if value not in aliases:
                return names[value]
            value = aliases[value]
        raise ValueError("cyclic tile substitution")

    blocks = [[register(v) for v in args] for args in graph["blocks"]]
    live = [
        dict(o, attrs={**o["attrs"], **annotations[j]}) if j in annotations else o
        for j, o in enumerate(graph["ops"])
        if j not in omit
    ]
    outputs = [[register(v) for v in o["outputs"]] for o in live]
    ops = []
    for op, out in zip(live, outputs):
        node = {
            k: v
            for k, v in op.items()
            if k not in ("line", "inputs", "outputs", "attrs")
        }
        ops.append(
            (node, list(map(resolve, op["inputs"])), out, _attributes(op["attrs"]))
        )

    data = {
        k: _attributes(v)
        for k, v in graph.items()
        if k
        not in (
            "source_sha256",
            "args",
            "types",
            "blocks",
            "ops",
            "pointer_identities",
            "packed_pointer_aliases",
        )
    }
    for k in ("pointer_identities", "packed_pointer_aliases"):
        if k in graph:
            # The reader already folded away the original pointer definition.
            data[k] = sorted((types[x], resolve(y)) for x, y in graph[k].items())
    data.update(args=list(map(resolve, graph["args"])), blocks=blocks, ops=ops)
    return digest(_encode(data)), len(aliases)


def _read_graph(root, row):
    folder = root / str(row["i"])
    raw = (folder / "g.json").read_bytes()
    graph = json.loads(raw)
    if (
        digest(raw) != row["graph_sha256"]
        or digest((folder / "common.mlir").read_bytes()) != row["common"]
        or graph["source_sha256"] != row["common"]
    ):
        raise ValueError(f"invalid capture digest for {row['i']}")
    return graph


def compare(staged, baseline):
    left, n = normalize(staged)
    right, m = normalize(baseline)
    if staged["source_sha256"] == baseline["source_sha256"] and left == right:
        status = "identical"
    elif left == right:
        status = "normalized"
    else:
        status = "review"
    return dict(
        status=status,
        staged_paths=n,
        control_paths=m,
        staged_ssa=left,
        control_ssa=right,
    )


def audit(staged, controls):
    main = index(read(staged), "i", int)
    remaining = {i for i, r in main.items() if r["phase"] == "captured"}
    result = []
    for file in controls:
        for control in read(file):
            i = control["i"]
            if i not in remaining or control.get("stage_memory") is not False:
                raise ValueError(f"unexpected control for {i}")
            remaining.remove(i)
            row = main[i]
            if not row.get("stage_memory", True) or "control_common" in row:
                raise ValueError(f"unstaged reference for {i}")
            item = dict(
                i=i,
                module=row["module"],
                line=row["line"],
                fn=row["fn"],
                loader=row["loader"],
                common=row["common"],
                baseline=control.get("common", ""),
                status="control_" + control["phase"],
                staged_paths=None,
                control_paths=None,
                staged_ssa="",
                control_ssa="",
                error=control.get("error", ""),
            )
            if control["phase"] == "captured":
                if any(
                    _encode(row[k]) != _encode(control[k])
                    for k in ("module", "fn", "line", "source", "loader", "profile")
                ) or row["common"] != control.get("control_common"):
                    raise ValueError(f"mismatched control for {i}")
                profile = json.dumps(row["profile"], separators=(",", ":")).encode()
                if row.get("profile_sha256", digest(profile)) != digest(profile):
                    raise ValueError(f"invalid staged profile digest for {i}")
                a = _read_graph(staged.parent, row)
                b = _read_graph(file.parent, control)
                item.update(compare(a, b))
            result.append(item)

    if remaining:
        raise ValueError(f"{len(remaining)} missing staging controls")
    return sorted(result, key=lambda r: r["i"])


def review_profiles(staged, records, dest):
    """Freeze both loader classes for replay of the residual set."""
    selected = {row["i"] for row in records if row["status"] == "review"}
    if not selected:
        return
    required = ("i", "module", "line", "fn", "source", "loader", "profile", "common")
    groups = defaultdict(list)
    for row in read(staged):
        if row["i"] in selected:
            selected.remove(row["i"])
            loader = row["loader"]
            if loader not in ("source", "imported"):
                raise ValueError(f"invalid loader: {loader}")
            groups[loader].append({k: row[k] for k in required})
    if selected:
        raise ValueError("missing staging profiles")
    for loader, entries in groups.items():
        with (dest / ("review-" + loader + ".json")).open("x", encoding="utf-8") as out:
            json.dump(entries, out, separators=(",", ":"))


def _initial(file, record):
    root = file.parent / str(record["i"])
    if digest((root / "initial.mlir").read_bytes()) != record["initial_common"]:
        raise ValueError("changed initial module")
    if record.get("initial_error"):
        return None
    raw = (root / "initial.json").read_bytes()
    data = json.loads(raw)
    if (
        digest(raw) != record["initial_graph"]
        or data["source_sha256"] != record["initial_common"]
    ):
        raise ValueError("changed initial graph")
    return data


def _dead_descriptor_offsets(graph):
    """Recognize unused i32 additions emitted for block-pointer geometry."""
    ops = graph["ops"]
    seen = {v for op in ops for v in op["inputs"]}
    removed = set()
    for j, op in enumerate(ops):
        if op["name"] != "tt.advance":
            continue
        for n, offset in enumerate(op["inputs"][1:], 1):
            if j + n >= len(ops):
                break
            add = ops[j + n]
            if (
                add["name"] != "arith.addi"
                or add["attrs"]
                or add["regions"]
                or add["block"] != op["block"]
                or len(add["inputs"]) != 2
                or add["inputs"][1] != offset
                or len(add["outputs"]) != 1
            ):
                break
            key = add["outputs"][0]
            if graph["types"][key] == "i32" and key not in seen:
                removed.add(j + n)
    return dict(graph, ops=[op for j, op in enumerate(ops) if j not in removed]), len(
        removed
    )


def _masked_transfers(staged, control):
    """Count positional replacements, leaving the two graphs unequal.

    The 3.5 tile.copy node omits the actual extent. A range comparison
    and zero fill document the emitted instructions. They cannot establish
    that the original Python extent, address or alignment was correct.
    """
    names = {"tile.copy", "tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas"}
    left, right = (
        [op for op in graph["ops"] if op["name"] in names]
        for graph in (staged, control)
    )
    if len(left) != len(right):
        return None
    defs = {key: op for op in staged["ops"] for key in op["outputs"]}

    def zero(key):
        op = defs.get(key)
        if op and op["name"] == "arith.sitofp" and len(op["inputs"]) == 1:
            op = defs.get(op["inputs"][0])
        return bool(
            op and op["name"] == "arith.constant" and op["attrs"].get("value") == 0
        )

    def range_mask(key, depth=0):
        op = defs.get(key)
        if depth > 12 or not op:
            return False
        args = op["inputs"]
        if op["name"] == "arith.andi" and len(args) == 2:
            return all(range_mask(x, depth + 1) for x in args)
        if op["name"] == "tt.broadcast" and len(args) == 1:
            return range_mask(args[0], depth + 1)
        if op["name"] != "arith.cmpi" or len(args) != 2:
            return False
        a, b = (defs.get(x, {}) for x in args)
        if a.get("name") == "tt.reshape" and len(a["inputs"]) == 1:
            a = defs.get(a["inputs"][0], {})
        if b.get("name") not in ("tt.splat", "arith.constant"):
            return False
        pred = op["attrs"].get("predicate")
        if a.get("name") == "tt.make_range":
            return pred == "slt" and a["attrs"].get("start") == 0
        return a.get("name") == "arith.addi" and pred in ("sge", "slt")

    reads = writes = 0
    for new, old in zip(left, right):
        if new["name"] == old["name"]:
            continue
        if (
            old["name"] != "tile.copy"
            or len(old["inputs"]) != 2
            or new["attrs"]
            or len(new["inputs"]) != 3
            or new["block"] != old["block"]
        ):
            return None
        gm = ["!tt.ptr<" in control["types"][x] for x in old["inputs"]]
        _, second, third = new["inputs"]
        if (
            gm == [True, False]
            and new["name"] == "tt.load"
            and zero(third)
            and range_mask(second)
        ):
            reads += 1
        elif (
            gm == [False, True]
            and new["name"] == "tt.store"
            and range_mask(third)
            and defs.get(second, {}).get("name") == "tile.to_tensor"
        ):
            writes += 1
        else:
            return None
    return (reads, writes) if reads + writes else None


def initial_review(staged, records, pairs):
    """Localize canonical differences without suppressing them in the report."""
    reference = index(read(staged), "i", int)
    remaining = {r["i"]: r for r in records if r["status"] == "review"}
    out = []
    for left, right in pairs:
        a, b = (index(read(file), "i", int) for file in (left, right))
        if set(a) != set(b):
            raise ValueError("incomplete pair of initial modules")
        for i, row in a.items():
            peer = b[i]
            if i not in remaining:
                raise ValueError(f"unexpected initial pair for {i}")
            item = remaining.pop(i)
            if (
                not row.get("stage_memory", True)
                or peer.get("stage_memory") is not False
                or peer.get("control_common") != item["common"]
                or row.get("replayed_common") != item["common"]
                or row.get("common") != item["common"]
                or peer.get("common") != item["baseline"]
                or any(
                    r["phase"] != "captured"
                    or any(
                        _encode(r[k]) != _encode(reference[i][k])
                        for k in ("module", "source", "fn", "line", "loader", "profile")
                    )
                    for r in (row, peer)
                )
            ):
                raise ValueError(f"stale initial pair for {i}")

            x, y = _initial(left, row), _initial(right, peer)
            _read_graph(left.parent, row)
            _read_graph(right.parent, peer)
            result = dict(
                i=i,
                module=row["module"],
                fn=row["fn"],
                line=row["line"],
                common=row["common"],
                baseline=peer["common"],
                initial=row["initial_common"],
                initial_control=peer["initial_common"],
                status="unprojected",
                staged_paths=None,
                control_paths=None,
                staged_ssa="",
                control_ssa="",
                copy_change=None,
                dead_offsets=0,
                masked_reads=0,
                masked_writes=0,
                finding="unprojected",
                error=" | ".join(
                    r["initial_error"] for r in (row, peer) if "initial_error" in r
                ),
            )
            if x is not None and y is not None:
                result.update(compare(x, y))
                result["copy_change"] = sum(
                    op["name"] == "tile.copy" for op in x["ops"]
                ) - sum(op["name"] == "tile.copy" for op in y["ops"])
                result["finding"] = "pre_pass"
                if result["status"] == "review":
                    result["finding"] = (
                        "copy_change" if result["copy_change"] else "review"
                    )
                    if result["finding"] == "copy_change":
                        counts = _masked_transfers(x, y)
                        if counts:
                            result.update(
                                finding="bounded_copy",
                                masked_reads=counts[0],
                                masked_writes=counts[1],
                            )
                    if result["finding"] == "review":
                        trimmed, count = _dead_descriptor_offsets(x)
                        if count and compare(trimmed, y)["status"] != "review":
                            result.update(finding="unused_offsets", dead_offsets=count)
            out.append(result)
    if remaining:
        raise ValueError(f"{len(remaining)} initial pairs missing for review")
    return sorted(out, key=lambda r: r["i"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--controls", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--initial-pair",
        nargs=2,
        type=Path,
        action="append",
        metavar=("STAGED", "CONTROL"),
        help="two --initial replays covering the canonical review set, order staged then unstaged",
    )
    args = parser.parse_args()
    records = audit(args.staged, args.controls)
    summary = dict(
        kernels=len(records),
        status=dict(Counter(r["status"] for r in records)),
        staged_paths=sum(r["staged_paths"] or 0 for r in records),
        control_paths=sum(r["control_paths"] or 0 for r in records),
    )
    initial = (
        initial_review(args.staged, records, args.initial_pair)
        if args.initial_pair
        else []
    )
    args.output.mkdir(exist_ok=False, parents=True)
    if initial:
        write(args.output, "initial.csv", initial)
        summary["initial"] = dict(Counter(r["status"] for r in initial))
        summary["initial_findings"] = dict(Counter(r["finding"] for r in initial))
        for key in ("masked_reads", "masked_writes", "dead_offsets"):
            summary[key] = sum(r[key] for r in initial)
    write(args.output, "staging.csv", records)
    review_profiles(args.staged, records, args.output)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(summary))
