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

"""Link source call spans to retained, location-bearing Common IR.

Location provenance is useful for compiler review. It does not establish
which branch ran, or whether a given operator was responsible for every
instruction at that location. Constants can be folded, and CSE may retain
only one origin. Unmatched and untraced sites are kept in the output.
"""

import argparse
import ast
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from audit_coverage import digest, index, join, read, rows, write
from inventory import _imports, classify_call
from site_ops import recognizable

_ALIAS = re.compile(r"(#loc\d*) = loc\((.*)\)$")
_FILE = re.compile(r'"([^"]*?flag_gems/[^"]+\.py)":(\d+):(\d+)$')
_OP = re.compile(
    r'^\s*(?:%[^\s=]+(?:,\s*%[^\s=]+)*\s*=\s*)?"?([a-z]\w*(?:\.[\w_]+)+)\b'
)
_TAIL = re.compile(r" loc\((#loc\d*)\)$")


def location_resolver(aliases):
    """Yield the point of definition first, then each enclosing caller."""

    @lru_cache(maxsize=None)
    def points(key):
        expr = aliases[key]
        m = _FILE.fullmatch(expr)
        if m and "/flag_gems/" in "/" + m[1]:
            return ((m[1].rsplit("flag_gems/", 1)[1], int(m[2]), int(m[3])),)
        name = re.fullmatch(r'"[^"]*"\((#loc\d*)\)', expr)
        if name:
            return points(name[1])
        call = re.fullmatch(r"callsite\((#loc\d*) at (#loc\d*)\)", expr)
        if call:
            return points(call[1]) + points(call[2])
        # Preserve the depth for generated code and external callee locations.
        return (None,)

    return points


def located_ops(common, debug):
    """Use line numbers from the canonical dump, ignoring debug name changes."""
    aliases = {}
    code = []
    for line in debug.splitlines():
        m = _ALIAS.fullmatch(line)
        if m:
            if m[1] in aliases:
                raise ValueError("repeated debug alias")
            aliases[m[1]] = m[2]
        elif line.strip():
            code.append(line)
    points = location_resolver(aliases)
    raw = [(i, s) for i, s in enumerate(common.splitlines(), 1) if s.strip()]
    if len(raw) != len(code):
        raise ValueError("inconsistent MLIR line counts")
    regions = {}
    for (line, plain), located in zip(raw, code, strict=True):
        a, b = _OP.match(plain), _OP.match(located)
        if (a and a[1]) != (b and b[1]):
            raise ValueError(f"inconsistent MLIR operation at line {line}")
        loc = _TAIL.search(located)
        indent = len(plain) - len(plain.lstrip())
        if a and loc:
            yield line, a[1], points(loc[1])
        elif a and plain.rstrip().endswith("{"):
            regions[indent] = (line, a[1])
        elif plain.lstrip().startswith("}") and not plain.rstrip().endswith("{"):
            head = regions.pop(indent, None)
            if head and loc:
                yield head[0], head[1], points(loc[1])


def call_spans(tree, definition):
    aliases = _imports(definition.body, _imports(tree.body))
    offset = definition.col_offset
    for node in ast.walk(definition):
        if isinstance(node, ast.Call):
            name = classify_call(node.func, aliases)
            if name:
                start = node.lineno, node.col_offset - offset
                end = node.end_lineno, node.end_col_offset - offset
                yield start, end, name


def enclosing(spans, point):
    # Nested calls can share a location. Keep only an unambiguous innermost call.
    hits = [s for s in spans if s[0] <= point < s[1]]
    if hits:
        candidates = [
            item
            for item in hits
            if all(item[0] >= outer[0] and item[1] <= outer[1] for outer in hits)
        ]
        if len(candidates) == 1:
            return candidates[0]
    return None


def identity(item):
    return item["module"], int(item["line"]), item["fn"]


def load_captures(roots):
    traces = {}
    for root in roots:
        for item in read(root / "data.json"):
            if item["phase"] != "captured":
                raise ValueError(f"incomplete capture {root} {item['i']}")
            key = identity(item)
            if key in traces:
                raise ValueError(f"duplicate trace {key}")
            traces[key] = root / str(int(item["i"])), item
    return traces


def mapped(root, item, source, proof):
    common = (root / "common.mlir").read_bytes()
    graph = (root / "g.json").read_bytes()
    debug = (root / "locations.mlir").read_bytes()
    if (
        item["source"],
        item["common"],
        item["graph_sha256"],
        item["locations_sha256"],
    ) != (source, digest(common), digest(graph), digest(debug)) or json.loads(graph)[
        "source_sha256"
    ] != item[
        "common"
    ]:
        raise ValueError(f"changed capture {root}")
    if proof and (
        (source, item["common"], item["graph_sha256"])
        != (proof["source"], proof["common"], proof["graph"])
        or (
            proof["profile"]
            and proof["profile"]
            != digest(json.dumps(item.get("profile"), separators=(",", ":")).encode())
        )
    ):
        raise ValueError(f"trace does not match coverage {root}")
    records = defaultdict(list)
    for op in json.loads(graph)["ops"]:
        if op["line"]:
            records[op["line"]].append(op)
    return located_ops(common.decode(), debug.decode()), records


def attribute(spans, path, operations, records):
    matched = defaultdict(list)
    direct, callers = defaultdict(list), defaultdict(list)
    for number, op, chain in operations:
        for depth, point in enumerate(chain):
            if not point or point[0] != path:
                continue
            # TV expansion may synthesize many SSA nodes at the same
            # location. Match the printed opcode, preserving the specific
            # agent semantics for decoded local-memory intrinsics.
            items = records.get(number, ())
            name, attrs = op, {}
            if len(items) == 1 and (
                items[0]["name"] == op or items[0]["name"].startswith("agent.")
            ):
                name, attrs = items[0]["name"], items[0]["attrs"]
            compatible = [
                s
                for s in spans
                if s[0] <= point[1:] < s[1] and recognizable(s[2], name, attrs)
            ]
            if len(compatible) == 1:
                matched[compatible[0]].append((number, name))
            site = enclosing(spans, point[1:])
            if site:
                (callers if depth else direct)[site].append((number, op))
                break
    return direct, callers, matched


def evidence(catalog, base, traces, proofs=None):
    files = read(catalog / "files.json")
    captures = set(traces)
    kernels = read(catalog / "kernels.json")
    if proofs is not None and set(proofs) != set(range(len(kernels))):
        raise ValueError("coverage and inventory sizes differ")
    definitions = defaultdict(list)
    for i, item in enumerate(kernels):
        definitions[item["file"]].append((i, item))
    for path, entries in definitions.items():
        src = (base / path).read_bytes()
        source = digest(src)
        if source != files[path]["sha256"]:
            raise ValueError(f"source changed {path}")
        tree = ast.parse(src)
        functions = {
            (n.name, n.lineno): n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
        }
        for i, spec in entries:
            raw = (path, spec["line"], spec["symbol"])
            spans = list(call_spans(tree, functions[spec["symbol"], spec["line"]]))
            if Counter(s[2] for s in spans) != spec["calls"] or len(spans) != len(
                set(spans)
            ):
                raise ValueError(f"changed call inventory {raw}")
            proof = proofs[i] if proofs is not None else {}
            if (
                proof
                and (proof["module"], int(proof["line"]), proof["function"]) != raw
            ):
                raise ValueError(f"changed coverage identity {i}")
            trace = traces.get(raw)
            if trace:
                captures.remove(raw)
                root, item = trace
                if not spec["dynamic"] and item["i"] != i:
                    raise ValueError(f"wrong catalog index {i}")
                direct, callers, matched = attribute(
                    spans, path, *mapped(root, item, source, proof)
                )
            for site in sorted(spans):
                (line, col), (end, limit), name = site
                local = direct.get(site, []) if trace else []
                outer = callers.get(site, []) if trace else []
                all_ops = sorted(local + outer)
                recognized = sorted(matched.get(site, [])) if trace else []
                yield dict(
                    primitive=name,
                    i=i,
                    module=path,
                    function=spec["symbol"],
                    line=line,
                    column=col,
                    end_line=end,
                    end_column=limit,
                    traced=int(bool(trace)),
                    attributed=int(bool(all_ops)),
                    direct=join(op for _, op in local),
                    via_call=join(op for _, op in outer),
                    instructions=len(all_ops),
                    compatible=join(op for _, op in recognized),
                    witnesses="|".join(f"{n}={op}" for n, op in recognized[:8]),
                    examples="|".join(f"{n}={op}" for n, op in all_ops[:8]),
                    capture_index=trace[1]["i"] if trace else "",
                    common=trace[1]["common"] if trace else "",
                    locations=trace[1]["locations_sha256"] if trace else "",
                    strict=proof.get("strict", ""),
                    guard=proof.get("guard", ""),
                    device=proof.get("device_matches_proof", ""),
                    active=int(bool(proof["active_ids"])) if proof else "",
                    stock=int(bool(proof["stock_ids"])) if proof else "",
                )
    if captures:
        raise ValueError(f"unknown trace {min(captures)}")


def summarize(data):
    grouped = defaultdict(list)
    for row in data:
        grouped[row["primitive"]].append(row)
    for name, sites in sorted(grouped.items()):
        matched = [s for s in sites if s["attributed"]]
        checked = [s for s in sites if s["compatible"]]
        first = next(
            (s for s in checked if s["strict"] == "1"), checked[0] if checked else None
        )
        yield dict(
            primitive=name,
            sites=len(sites),
            traced=sum(r["traced"] for r in sites),
            attributed=len(matched),
            strict_sites=sum(r["strict"] == "1" for r in matched),
            compatible_sites=len(checked),
            strict_compatible=sum(r["strict"] == "1" for r in checked),
            device_compatible=sum(r["device"] == "1" for r in checked),
            compatible=join(
                op for r in checked for op in r["compatible"].split("|") if op
            ),
            direct=join(op for r in matched for op in r["direct"].split("|") if op),
            via_call=join(op for r in matched for op in r["via_call"].split("|") if op),
            example=(
                f"{first['module']}:{first['line']}:{first['column']}" if first else ""
            ),
            catalog_index=first["i"] if first else "",
            witnesses=first["witnesses"] if first else "",
        )


def run(args):
    traces = load_captures(args.data)
    proof = index(rows(args.coverage / "jit.csv"), "i", int) if args.coverage else None
    data = list(evidence(args.catalog, args.root / "src" / "flag_gems", traces, proof))
    result = list(summarize(data))
    summary = dict(
        captures=len(traces),
        primitives=len(result),
        sites=len(data),
        traced=sum(r["traced"] for r in data),
        attributed=sum(r["attributed"] for r in data),
        primitives_with_compatible_sites=sum(r["compatible_sites"] > 0 for r in result),
        primitives_with_strict_compatible=sum(
            r["strict_compatible"] > 0 for r in result
        ),
        primitives_with_device_compatible=sum(
            r["device_compatible"] > 0 for r in result
        ),
        primitives_attributed=sum(r["attributed"] > 0 for r in result),
        primitives_with_strict_sites=sum(r["strict_sites"] > 0 for r in result),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output, "sites.csv", data)
    write(args.output, "by_primitive.csv", result)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--coverage", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
