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

"""Find review candidates for new vector operations in captured Common IR.

Consume an agent.compat impact report and the exact inputs audited by
audit_coverage. An SSA edge is necessary for each proposed combination.
The result is a worklist for review, never permission to contract arithmetic,
rewrite a load or bypass scheduling, validation or device tests.
"""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_coverage import digest, index, join, read, rows

SUPPORTED = {
    "mla",
    "madd",
    "maddrelu",
    "relu",
    "lrelu",
    "cmp_mask",
    "sel_mask",
    "gatherb",
}
VIEWS = {"tt.splat", "tt.broadcast", "tt.expand_dims", "tt.reshape"}
INDEX_OPS = VIEWS | {
    "arith.addi",
    "arith.subi",
    "arith.muli",
    "arith.divsi",
    "arith.divui",
    "arith.extsi",
    "arith.extui",
    "arith.trunci",
    "arith.index_cast",
}
FLOAT = re.compile(r"tensor<(?:[1-9]\d*x)+(?:f16|bf16|f32)>")
MASK = re.compile(r"tensor<(?:[1-9]\d*x)+i1>")


def features(impact):
    if any(impact.get(k) is not True for k in ("clean", "same_inputs", "lock_match")):
        raise ValueError("requires a clean SDK replay with matching inputs and lock")
    if not impact["tests"] or any(t["after"] != "ok" for t in impact["tests"]):
        raise ValueError("candidate replay did not pass")
    added = {}
    for change in impact["changes"]:
        prefix, _, op = change["feature"].partition(".")
        if prefix != "VECTOR_OPS" or change["kind"] != "added":
            continue
        if op in added or change["after"] is not True:
            raise ValueError(f"invalid vector capability {op}")
        added[op] = change["review"]["requires"]
    return added


def positive_zero(value, definitions):
    seen = set()
    while value in definitions and value not in seen:
        seen.add(value)
        op = definitions[value]
        if op["name"] == "arith.constant":
            x = op["attrs"].get("value")
            if isinstance(x, dict):
                return x.get("bits") == 0
            return type(x) in (float, int) and x == 0 and math.copysign(1.0, x) > 0
        if op["name"] not in VIEWS:
            break
        (value,) = op["inputs"]
    return False


def stage_sources(graph, definitions, users):
    """Follow only private, single-write tiles without aliases or escaping views."""
    value_of = {}
    seen = {}
    for node in graph["ops"]:
        if node["name"] == "tile.store_tensor":
            value, tile = node["inputs"]
            alloc = definitions.get(tile)
            if (
                alloc
                and alloc["name"] == "tile.alloc"
                and alloc["block"] == node["block"]
                and sum(u["name"] == "tile.store_tensor" for u in users[tile]) == 1
                and all(
                    u["name"] in ("tile.store_tensor", "tile.to_tensor")
                    for u in users[tile]
                )
            ):
                seen[tile] = value
        if node["name"] == "tile.to_tensor":
            (tile,) = node["inputs"]
            (result,) = node["outputs"]
            if (
                tile in seen
                and node["block"] == definitions[tile]["block"]
                and graph["types"][seen[tile]] == graph["types"][result]
            ):
                value_of[result] = seen[tile]
    return value_of


def index_load(pointer, definitions, types, block, staged):
    # Follow the pointer chain, then only integer offset data. Loading the
    # base pointer or computing a predicate alone is not a gather witness.
    work, seen = [(pointer, True, ())], set()
    while work:
        key, address, path = work.pop()
        node = definitions.get(key)
        if key in seen or not node or node["block"] != block:
            continue
        seen.add(key)
        op = node["name"]
        path = (key, *path)
        if address and op == "tt.addptr":
            base, offset = node["inputs"]
            work.extend(((base, True, path), (offset, False, path)))
        elif op in VIEWS:
            work.extend((k, address, path) for k in node["inputs"])
        elif not address:
            if op == "tt.load" and re.fullmatch(
                r"tensor<(?:[1-9]\d*x)+i(?:16|32|64)>", types[key]
            ):
                return path
            if key in staged:
                work.append((staged[key], False, path))
            elif op in INDEX_OPS or op == "arith.select":
                parts = node["inputs"][1:] if op == "arith.select" else node["inputs"]
                work.extend((k, False, path) for k in parts)
    return None


def leaky(select, definitions):
    pred, yes, no = select["inputs"]
    compare = definitions.get(pred)
    if not compare or compare["name"] != "arith.cmpf":
        return
    a, b = compare["inputs"]
    name = compare["attrs"]["predicate"]
    if positive_zero(b, definitions):
        x = a
    elif positive_zero(a, definitions):
        x = b
        name = {"olt": "ogt", "ole": "oge", "ogt": "olt", "oge": "ole"}.get(name)
    else:
        return
    if name in ("olt", "ole"):
        yes, no = no, yes
    product = definitions.get(no)
    if (
        name in ("olt", "ole", "ogt", "oge")
        and yes == x
        and product
        and product["name"] == "arith.mulf"
        and product["inputs"].count(x) == 1
    ):
        yield "lrelu", [pred, no]


def candidates(graph):
    types = graph["types"]
    defs = {}
    users = defaultdict(list)
    for node in graph["ops"]:
        for key in node["outputs"]:
            if key in defs:
                raise ValueError(f"repeated SSA output {key}")
            defs[key] = node
        for key in node["inputs"]:
            users[key].append(node)

    staged = stage_sources(graph, defs, users)

    def patterns(op, dst):
        tag, src = op["name"], op["inputs"]
        ty = types[dst]
        if (
            tag == "arith.cmpf"
            and MASK.fullmatch(ty)
            and FLOAT.fullmatch(types[src[0]])
        ):
            if any(
                u["name"] == "arith.select"
                and u["inputs"][0] == dst
                and u["block"] == op["block"]
                for u in users[dst]
            ):
                yield "cmp_mask", []
        if tag == "tt.load" and ty.startswith("tensor<"):
            addr = defs.get(src[0])
            if addr and addr["name"] == "tt.addptr":
                loaded = index_load(src[0], defs, types, op["block"], staged)
                if loaded is not None:
                    yield "gatherb", loaded
        if not FLOAT.fullmatch(ty):
            return
        if (
            tag == "arith.select"
            and MASK.fullmatch(types[src[0]])
            and types[src[1]] == types[src[2]] == ty
        ):
            yield "sel_mask", [src[0]] if src[0] in defs else []
            yield from leaky(op, defs)
        if tag == "math.fma" and all(types[k] == ty for k in src):
            yield "madd", []
        if tag == "arith.addf":
            for k in dict.fromkeys(src):
                if defs.get(k, {}).get("name") == "arith.mulf" and types[k] == ty:
                    yield "mla", [k]
        if tag == "arith.maximumf":
            a, b = src
            for x, bound in ((a, b), (b, a)):
                if (
                    types[x] != ty
                    or not positive_zero(bound, defs)
                    or positive_zero(x, defs)
                ):
                    continue
                yield "relu", [bound]
                if defs.get(x, {}).get("name") == "math.fma":
                    yield "maddrelu", [x, bound]

    for op in graph["ops"]:
        if len(op["outputs"]) != 1:
            continue
        (dst,) = op["outputs"]
        for kind, inputs in patterns(op, dst):
            if not all(defs[key]["block"] == op["block"] for key in inputs):
                continue
            yield dict(
                feature=kind,
                line=op["line"],
                block=op["block"],
                result=dst,
                type=types[dst],
                inputs="|".join(op["inputs"]),
                opcode=op["name"],
                producers="|".join(
                    f"{k}={defs[k]['name']}@{defs[k]['line']}" for k in inputs
                ),
                consumers=join(f"{u['name']}@{u['line']}" for u in users[dst]),
                shared_inputs=join(k for k in inputs if len(users[k]) > 1),
            )


def verified_graph(folder, item, proof):
    data = (folder / "g.json").read_bytes()
    graph = json.loads(data)
    common = digest((folder / "common.mlir").read_bytes())
    profile = digest(json.dumps(item.get("profile"), separators=(",", ":")).encode())
    if (
        not (item["source"] == proof["source"] and proof["source"])
        or not (digest(data) == item["graph_sha256"] == proof["graph"])
        or not (common == graph["source_sha256"] == item["common"] == proof["common"])
        or (
            proof["dynamic"] == "0"
            and (profile != proof["profile"] or int(proof["i"]) != item["i"])
        )
        or proof["captured"] != "1"
    ):
        raise ValueError(f"stale graph or profile at {folder}")
    return graph


def artifacts(inputs, proofs):
    ids = {(p["module"], int(p["line"]), p["function"]): i for i, p in proofs.items()}
    if len(ids) != len(proofs):
        raise ValueError("duplicate source keys in coverage")
    expected = {i for i, p in proofs.items() if p["captured"] == "1"}
    for root in inputs:
        for item in read(root / "data.json"):
            if item["phase"] != "captured":
                continue
            key = (item["module"], item["line"], item["fn"])
            i = ids.get(key)
            if i not in expected:
                raise ValueError(f"unknown or duplicate capture {key}")
            expected.remove(i)
            folder = root / str(item["i"])
            yield proofs[i], verified_graph(folder, item, proofs[i])
    if expected:
        raise ValueError(f"missing captures for {len(expected)} kernels")


def run(args):
    impact = read(args.impact)
    rules = features(impact)
    proofs = index(rows(args.coverage / "jit.csv"), "i", int)
    args.output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    kernels, checked, live = defaultdict(set), defaultdict(set), defaultdict(set)
    total = 0
    with (args.output / "candidates.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        fields = (
            "i module function active_ids stock_ids strict guard common graph profile "
            "feature line block result type inputs opcode producers consumers shared_inputs"
        ).split()
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for proof, graph in artifacts(args.data, proofs):
            total += 1
            for proposal in candidates(graph):
                key = proposal["feature"]
                if key not in rules:
                    continue
                counts[key] += 1
                kernels[key].add(proof["i"])
                if proof["strict"] == "1":
                    checked[key].add(proof["i"])
                    if proof["active_ids"] and not proof["guard"]:
                        live[key].add(proof["i"])
                writer.writerow(
                    {**{f: proof[f] for f in fields if f in proof}, **proposal}
                )
    summary = dict(
        impact=digest(args.impact.read_bytes()),
        coverage=digest((args.coverage / "jit.csv").read_bytes()),
        candidates=digest((args.output / "candidates.csv").read_bytes()),
        mode="review_only",
        versions=impact["versions"],
        cases=len(impact["tests"]),
        scanned=total,
        untraced=len(proofs) - total,
        matched=len(set().union(*kernels.values())),
        rules={
            op: dict(
                supported=op in SUPPORTED,
                sites=counts[op],
                kernels=len(kernels[op]),
                strict=len(checked[op]),
                active_strict_without_guard=len(live[op]),
                review=guard,
            )
            for op, guard in rules.items()
        },
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(total, "graphs", sum(counts.values()), "review candidates", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impact", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
