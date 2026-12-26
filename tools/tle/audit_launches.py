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

"""Verify the per-launch receipts and report the actual flag_gems functions used.

A selected specialization and any dynamic body have direct evidence. A helper
named in a function may be inlined or pruned. Keep these references separate.
"""

import argparse
import ast
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path, PurePosixPath

from audit_coverage import digest, join, public_trials, read, write


def require(value, detail):
    if not value:
        raise ValueError(detail)


@lru_cache(maxsize=512)
def source(root, file):
    rel = PurePosixPath(file)
    require(
        not rel.is_absolute() and ".." not in rel.parts and "\\" not in file,
        "invalid source name",
    )
    path = (root / rel).resolve()
    require(path.is_relative_to(root.resolve()), "source outside repository")
    raw = path.read_bytes()
    locations = {}
    for node in ast.walk(ast.parse(raw)):
        if isinstance(node, ast.FunctionDef):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            locations[node.name, first] = node
            locations[node.name, node.lineno] = node
    return {digest(raw), digest(raw.replace(b"\r\n", b"\n"))}, locations


def location(root, origin):
    file, symbol = origin.get("file"), origin["symbol"]
    if file is None:
        text = origin.get("generated")
        if text is None:
            return "", symbol, 0
        sha = digest(text.encode())
        require(sha == origin["sha256"], "changed generated source")
        node = next(
            (
                n
                for n in ast.walk(ast.parse(text))
                if isinstance(n, ast.FunctionDef)
                and n.name == symbol
                and origin["line"] in [n.lineno] + [d.lineno for d in n.decorator_list]
            ),
            None,
        )
        require(node is not None, "unknown generated source position")
        return f"generated/{sha}.py", symbol, node.lineno
    hashes, definitions = source(root, file)
    require(origin.get("sha256") in hashes, f"changed source {file}")
    node = definitions.get((symbol, origin["line"]))
    require(
        node is not None, f"unknown source position {file}:{origin['line']}:{symbol}"
    )
    return file, symbol, node.lineno


def references(root, adapters):
    by_name = {(file, name): pos for file, name, pos in adapters}
    require(len(adapters) == len(by_name), "ambiguous adapter name")
    result = defaultdict(set)
    for ident in adapters:
        file, name, pos = ident
        fn = source(root, file)[1][name, pos]
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call):
                continue
            if isinstance(call.func, ast.Name):
                callee = call.func
            elif (
                isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "tl"
                and call.func.attr == "reduce"
                and len(call.args) >= 3
                and isinstance(call.args[2], ast.Name)
            ):
                callee = call.args[2]
            else:
                continue
            key = (file, callee.id)
            if key in by_name:
                result[ident].add((*key, by_name[key]))
    return result


def validate_receipt(record):
    require(record.get("verification") == "valid", "missing strict verification")
    require(
        type(record.get("count")) is int and record["count"] > 0, "bad launch count"
    )
    for field in ("common", "schedule", "cpp", "so"):
        require(re.fullmatch("[a-f0-9]{64}", record[field]), f"invalid digest {field}")
    require(
        record.get("soc") and record.get("symbol"), "missing device or launch symbol"
    )


def link(root, jobs, adapters):
    direct = defaultdict(set)
    possible = defaultdict(set)
    edges = references(root, adapters)
    actual, unknown = [], set()
    for key, run in jobs.items():
        require(run["valid"], f"missing successful device trials for {key}")
        for trial in run["trials"]:
            seed = trial["seed"]
            events = trial.get("receipts", [])
            require(
                events and sum(r["count"] for r in events) == trial["launches"],
                f"missing launch receipt for {key} seed {seed}",
            )
            for r in events:
                validate_receipt(r)
                names = {}
                for kind in ("kernel", "body"):
                    if kind not in r:
                        continue
                    item = location(root, r[kind])
                    file, name, line = item
                    names[kind] = f"{file}:{line}:{name}"
                    if not file:
                        unknown.add(name)
                    if file.startswith("runtime/backend/_ascend/tle/"):
                        require(item in adapters, f"unclassified adapter {item}")
                    direct[item].add(key)
                    for ref in edges[item]:
                        possible[ref].add(key)
                actual.append(
                    dict(
                        key=key,
                        run=run["run"],
                        seed=seed,
                        launches=r["count"],
                        kernel=names["kernel"],
                        body=names.get("body", ""),
                        soc=r["soc"],
                        symbol=r["symbol"],
                        common=r["common"],
                        schedule=r["schedule"],
                        cpp=r["cpp"],
                        so=r["so"],
                    )
                )
    coverage = []
    for item, desc in adapters.items():
        file, name, line = item
        status = (
            "direct" if direct[item] else "referenced" if possible[item] else "unseen"
        )
        coverage.append(
            dict(
                file=file,
                line=line,
                symbol=name,
                dynamic=int(desc["dynamic"]),
                status=status,
                direct=join(direct[item]),
                referenced=join(possible[item]),
            )
        )
    return actual, coverage, unknown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "adapters", type=Path, help="adapters.json from reachability.py"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--public",
        nargs="+",
        type=Path,
        required=True,
        help="device_public.py results, oldest first",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "src" / "flag_gems",
    )
    args = parser.parse_args()
    jobs = public_trials(args.public)
    raw = read(args.adapters)
    adapters = {(r["file"], r["symbol"], r["line"]): r for r in raw}
    require(len(raw) == len(adapters), "duplicate adapter")
    events, coverage, missing = link(args.root, jobs, adapters)
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output, "launches.csv", events)
    write(args.output, "adapters.csv", coverage)
    print(
        dict(
            keys=len(jobs),
            launches=sum(r["launches"] for r in events),
            specializations=len({r["so"] for r in events}),
            missing_sources=sorted(missing),
            adapters={
                state: sum(r["status"] == state for r in coverage)
                for state in ("direct", "referenced", "unseen")
            },
        )
    )


if __name__ == "__main__":
    main()
