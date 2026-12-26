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

"""Trace the registration table and Python exports independently of catalog IDs.

Some registered overloads have no exact match in the operator catalog.
A public Python export can also implement a different path from a registered
overload. Track each root separately, including the legacy source trees.
Only structural reachability and the selected specialization proofs are used.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_coverage import codes, digest, guard, index, join, read, rows, write
from audit_launches import require
from reachability import Graph, identity, location


def family(path):
    if path.startswith("runtime/backend/_ascend/deprecated/"):
        return "ascend_legacy"
    if path.startswith("deprecated/"):
        return "generic_legacy"
    if path.startswith("experimental_ops/"):
        return "experimental"
    if path.startswith(("ops/", "fused/", "runtime/backend/_ascend/")):
        return "operator"
    return "other"


def roots(census):
    for row in census["attempts"]:
        if row["registered"]:
            yield "registered", row["key"], row
    for name, row in sorted(census["public"].items()):
        yield family(row["source"] or ""), name, row


def trace(graph, definitions, census, catalog_keys):
    seen = set()
    for group, key, source in roots(census):
        space = "aten" if group == "registered" else "python"
        require((space, key) not in seen, f"duplicate entry {space}/{key}")
        seen.add((space, key))
        entry = graph.root(source)
        if group != "other":
            require(entry, f"unresolved entry {space}/{key}")
        visited = graph.walk(entry)
        bodies = graph.jits.intersection(visited)
        ids = {definitions[node] for node in bodies if node in definitions}
        generators = {
            location(b) for b in visited if "source_generator" in graph.flags[b]
        }
        yield dict(
            route=census["route"],
            namespace=space,
            key=key,
            family=group,
            available=int(bool(source.get("schema"))) if space == "aten" else "",
            exact_catalog_keys=(
                join(catalog_keys.get(key, ())) if space == "aten" else ""
            ),
            roots=join(location(r) for r in entry),
            generators=join(generators),
            adapter_jits=join(location(v) for v in bodies if v not in definitions),
            upstream=ids,
        )


def proof_counts(ids, proofs):
    conditional = {i for i in ids if proofs[i]["guard"]}
    active = ids - conditional
    pending = sorted(i for i in active if proofs[i]["strict"] != "1")
    return dict(
        definitions=len(ids),
        conditional=len(conditional),
        unguarded=len(active),
        unguarded_strict=len(active) - len(pending),
        pending=pending,
    )


def measure(data, proofs):
    ids = set().union(*(r["upstream"] for r in data))
    return dict(
        entries=len(data),
        no_static_jit=sum(not r["upstream"] and not r["adapter_jits"] for r in data),
        **proof_counts(ids, proofs),
    )


def relationship(key, declared):
    """The catalog's 'for' keys locate entry points, not tested semantics."""
    if not declared:
        return "unlinked"
    if "backward" in key:
        return (
            "backward"
            if any("backward" in k for k in declared)
            else "forward_for_backward"
        )
    if key in declared:
        return "same_name"
    return "related"


def bindings(graph, catalog, data, label, proofs):
    """Preserve both sides when a backward ID is filed under a forward key.

    A Python export can have the same name as the catalog ID, yet implement
    an autograd-aware forward. Existence of the name proves no gradient.
    """
    lookup = {(row["namespace"], row["key"]): row for row in data}
    positions = {location(node): node for node in graph.qual}
    require(len(positions) == len(graph.qual), "ambiguous source locations")
    for key, item in catalog.items():
        declared = codes(item["for"]) - {"None"}
        kind = relationship(key, declared)
        attempts = {k: lookup[("aten", k)] for k in declared if ("aten", k) in lookup}
        export = lookup.get(("python", key))
        helpers = set()
        if kind == "forward_for_backward":
            seeds = {positions[p] for r in attempts.values() for p in codes(r["roots"])}
            helpers = {
                location(node)
                for node in graph.walk(seeds)
                if "backward" in node[2].lower()
                or node[2].lower().endswith(("_vjp", "_bwd"))
            }
        exact = export["upstream"] if export else set()
        linked = set().union(*(r["upstream"] for r in attempts.values()))
        yield dict(
            route=label,
            id=key,
            relationship=kind,
            declared=join(declared),
            registered=join(attempts),
            available=join(k for k, row in attempts.items() if row["available"]),
            same_name_export=int(bool(export)),
            named_roots=export["roots"] if export else "",
            alias_exports=join(
                k for k in codes(item.get("aliases", "")) if ("python", k) in lookup
            ),
            backward_names_in_linked_paths=join(helpers),
            linked_jit=join(linked),
            named_jit=join(exact),
            named_extra=join(exact - linked),
            named_adapters=export["adapter_jits"] if export else "",
            named_generators=export["generators"] if export else "",
            conditional=join(i for i in exact | linked if proofs[i]["guard"]),
            pending=join(
                i
                for i in exact | linked
                if not proofs[i]["guard"] and proofs[i]["strict"] != "1"
            ),
        )


def analyze(args):
    kernels_path = args.catalog / "kernels.json"
    files_path = args.catalog / "files.json"
    inventory = args.catalog / "operators.csv"
    evidence = args.coverage / "jit.csv"
    kernels = read(kernels_path)
    definitions = {identity(row): i for i, row in enumerate(kernels)}
    require(len(definitions) == len(kernels), "duplicate JIT identity")
    proofs = index(rows(evidence), "i", int)
    require(
        set(proofs) == set(range(len(kernels))), "coverage and inventory sizes differ"
    )
    catalog_keys = {}
    catalog = index(rows(inventory), "id")
    links = []
    for item in catalog.values():
        for key in codes(item["for"]):
            if key != "None":
                catalog_keys.setdefault(key, set()).add(item["id"])
    paths = []
    report = {}
    for snapshot in args.census:
        census = read(snapshot)
        label = census["route"]
        require(label not in report, "duplicate route")
        for i, kernel in enumerate(kernels):
            proof = proofs[i]
            require(
                identity(kernel)
                == (proof["module"], int(proof["line"]), proof["function"]),
                "JIT identity mismatch",
            )
            require(
                guard(kernel, census["features"]) == proof["guard"], "guard mismatch"
            )
        graph = Graph(args.root, read(files_path), census["public"])
        require(not set(definitions) - graph.jits, "catalog and sources disagree")
        data = list(trace(graph, definitions, census, catalog_keys))
        bound = list(bindings(graph, catalog, data, label, proofs))
        links.extend(bound)
        gradients = [r for r in bound if r["relationship"] == "forward_for_backward"]
        grouped = {
            kind: [r for r in data if r["family"] == kind]
            for kind in sorted({r["family"] for r in data})
        }
        scoped = [
            r
            for r in data
            if r["family"]
            in {"registered", "operator", "experimental", "ascend_legacy"}
        ]
        report[label] = dict(
            catalog_relationships=Counter(r["relationship"] for r in bound),
            forward_gradient_exports=sum(r["same_name_export"] for r in gradients),
            forward_gradient_symbols=sum(
                bool(r["backward_names_in_linked_paths"]) for r in gradients
            ),
            namespaces=Counter(r["namespace"] for r in data),
            groups={k: measure(v, proofs) for k, v in grouped.items()},
            registered_without_catalog=sum(
                not r["exact_catalog_keys"] for r in grouped["registered"]
            ),
            registered_and_ascend=measure(scoped, proofs),
            all_exports=measure(
                [
                    r
                    for r in data
                    if r["namespace"] == "python" and r["family"] != "other"
                ],
                proofs,
            ),
        )
        paths.extend(data)
    scopes = {"registered", "operator", "experimental", "ascend_legacy"}
    primary_ids = {i for i, p in proofs.items() if p["active_ids"] or p["stock_ids"]}
    union = [r for r in paths if r["family"] in scopes]
    added = set().union(*(r["upstream"] for r in union)) - primary_ids
    report["extra_definitions"] = sorted(added)
    report["combined"] = proof_counts(primary_ids | added, proofs)
    for row in paths:
        ids = row["upstream"]
        row.update(
            upstream=join(ids),
            outside_catalog_paths=join(ids - primary_ids),
            conditional=join(i for i in ids if proofs[i]["guard"]),
            pending=join(
                i for i in ids if not proofs[i]["guard"] and proofs[i]["strict"] != "1"
            ),
        )
    report["inputs"] = [
        dict(path=str(p), sha256=digest(p.read_bytes()))
        for p in [kernels_path, files_path, inventory, evidence, *args.census]
    ]
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output, "endpoints.csv", paths)
    write(args.output, "bindings.csv", links)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(report["combined"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--census", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    analyze(parser.parse_args())
