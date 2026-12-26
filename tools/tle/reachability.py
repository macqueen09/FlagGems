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

"""Resolve catalog -> Python entry -> JIT definition paths without launching.

Conservative static reachability, never a numerical or dispatch success flag.
Keep dynamically generated code, unknown symbols and pure host paths visible.
Kernel indices refer to an immutable inventory, checked by file, line and name.
"""

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path

from inventory import ALIASES, analyze_module, dump, name, strings, write_csv

ADAPTER = "runtime/backend/_ascend/tle/"
DEFS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def entries(text):
    return set(text.split("|")) if text else set()


def module(path):
    return path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def body(items):
    """Walk this scope, without attributing a nested function's body to its parent."""
    todo = list(items)
    while todo:
        item = todo.pop()
        yield item
        if not isinstance(item, DEFS):
            todo.extend(ast.iter_child_nodes(item))


def relative(path, stmt):
    if stmt.level:
        root = module(path).split(".")
        n = stmt.level - int(path.endswith("/__init__.py"))
        return ".".join(root[: len(root) - n] + ([stmt.module] if stmt.module else []))
    return stmt.module or ""


def normalize(path):
    if path.startswith("flag_gems."):
        path = path[len("flag_gems.") :]
    if path.startswith("_ascend."):
        path = "runtime.backend." + path
    return path


class Graph:
    def __init__(self, root, paths, exports=None):
        self.exports = exports or {}
        self.nodes = defaultdict(set)
        self.alias = defaultdict(set)
        self.refs = {}
        self.classes = set()
        self.qual = {}
        self.flags = defaultdict(set)
        self.start = {}
        self.jits = set()
        self.src = root / "src/flag_gems"
        self.paths = set(paths)
        self.paths.update(
            f.relative_to(self.src).as_posix()
            for f in (self.src / ADAPTER).rglob("*.py")
        )
        for path in sorted(self.paths):
            tree = ast.parse((self.src / path).read_bytes(), filename=path)
            self.collect(path, module(path), tree.body, None)
        for symbol, record in self.exports.items():
            candidates = self.root(record)
            if candidates:
                self.nodes["flag_gems." + symbol].update(candidates)
        self.edges = {}
        for node, refs in self.refs.items():
            current = self.qual[node]
            links = set()
            for ref in refs:
                if ref.startswith("self.") or ref.startswith("cls."):
                    ref = current.rpartition(".")[0] + "." + ref.split(".", 1)[1]
                    scopes = [""]
                else:
                    scopes = [current + "."]
                    while scopes[-1] != module(node[0]) + ".":
                        scopes.append(scopes[-1][:-1].rpartition(".")[0] + ".")
                    scopes.append("")
                for scope in scopes:
                    found = self.resolve(scope + ref)
                    if found:
                        links.update(found)
                        break
            self.edges[node] = links - {node}

    def collect(self, path, prefix, items, caller):
        refs = set()
        for item in body(items):
            if isinstance(item, DEFS):
                node = (path, item.lineno, item.name)
                key = prefix + "." + item.name
                self.qual[node] = key
                self.nodes[key].add(node)
                self.start[node] = min(
                    [item.lineno] + [d.lineno for d in item.decorator_list]
                )
                if isinstance(item, ast.ClassDef):
                    self.classes.add(node)
                if any(
                    name(d).split(".")[-1] in ("jit", "pointwise_dynamic")
                    for d in item.decorator_list
                ):
                    self.jits.add(node)
                self.collect(path, key, item.body, node)
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # A default implementation can itself select a JIT body.
                    defaults = item.args.defaults + item.args.kw_defaults
                    self.refs[node].update(
                        v.id for v in defaults if isinstance(v, ast.Name)
                    )
            elif isinstance(item, (ast.ImportFrom, ast.Import)):
                for part in item.names:
                    key = prefix + "." + (part.asname or part.name)
                    target = part.name
                    if isinstance(item, ast.ImportFrom):
                        target = relative(path, item) + "." + target
                    if target == "flag_gems." + part.name and part.name in self.exports:
                        self.alias[key].add(target)
                    else:
                        self.alias[key].add(normalize(target))
            elif isinstance(item, ast.Assign):
                for target in item.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    alias = prefix + "." + target.id
                    value = item.value
                    if isinstance(value, (ast.Attribute, ast.Name)):
                        self.alias[alias].add(prefix + "." + name(value))
                    elif caller is None and isinstance(
                        value, (ast.List, ast.Tuple, ast.Dict)
                    ):
                        # A computed subscript may select any member of a
                        # module-level dispatch table such as conv2d._BINDERS.
                        # Do not treat dictionary keys as implementation names.
                        members = (
                            value.values if isinstance(value, ast.Dict) else value.elts
                        )
                        for entry in members:
                            if isinstance(entry, (ast.Name, ast.Attribute)):
                                self.alias[alias].add(prefix + "." + name(entry))
                    elif (
                        caller is None
                        and isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Name)
                    ):
                        # Rank-specific generators often expose a callable
                        # instance or an imported factory at module scope.
                        self.alias[alias].add(prefix + "." + value.func.id)
                    elif isinstance(value, ast.Call) and value.args:
                        arg = value.args[0]
                        if (
                            name(value.func) == "importlib.import_module"
                            and isinstance(arg, ast.Constant)
                            and isinstance(arg.value, str)
                            and arg.value.startswith("flag_gems.")
                        ):
                            self.alias[alias].add(normalize(arg.value))
                        elif (
                            isinstance(value.func, ast.Call)
                            and name(value.func.func).split(".")[-1]
                            == "pointwise_dynamic"
                            and isinstance(arg, ast.Name)
                        ):
                            self.alias[alias].add(prefix + "." + arg.id)
            elif caller and isinstance(item, ast.Call):
                fn = name(
                    item.func.value
                    if isinstance(item.func, ast.Subscript)
                    else item.func
                )
                if fn.endswith("spec_from_file_location") or fn == "exec":
                    self.flags[caller].add("source_generator")
                if fn.startswith("torch."):
                    self.flags[caller].add("torch_calls")
                if fn in (
                    "exec",
                    "eval",
                    "compile",
                    "getattr",
                    "importlib.import_module",
                ):
                    self.flags[caller].add("dynamic_python")
                if fn.endswith((".apply", ".run", ".forward", ".backward")):
                    refs.add(fn.rpartition(".")[0])
            elif (
                caller and isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
            ):
                refs.add(item.id)
            elif (
                caller
                and isinstance(item, ast.Attribute)
                and isinstance(item.ctx, ast.Load)
            ):
                ref = name(item)
                if ref and not ref.startswith(("tl.", "triton.", "torch.", "logger.")):
                    refs.add(ref)
        if caller:
            self.refs[caller] = refs

    @lru_cache(maxsize=65536)
    def resolve(self, key):
        result = set()
        work = [key]
        seen = set()
        while work and len(seen) < 64:
            current = work.pop()
            if current in seen:
                continue
            if current.count(".") > 24:
                continue
            seen.add(current)
            if current in self.nodes:
                result.update(self.nodes[current])
                if self.nodes[current] & self.classes:
                    for method in ("__init__", "__call__", "forward", "backward"):
                        result.update(self.nodes.get(current + "." + method, ()))
            parent = current
            while parent:
                for alias in self.alias.get(parent, ()):
                    if alias != parent and not alias.startswith(parent + "."):
                        work.append(alias + current[len(parent) :])
                parent = parent.rpartition(".")[0]
        return frozenset(result)

    def root(self, row):
        if row["source"] not in self.paths:
            return set()
        prefix = module(row["source"]) + "."
        qualname = row.get("code_path") or row.get("qualname") or row["callable"]
        key = prefix + qualname.replace(".<locals>.", ".")
        candidates = set(self.nodes.get(key, ()))
        if row.get("line"):
            candidates = {v for v in candidates if self.start[v] <= row["line"] <= v[1]}
        for callback in row.get("callbacks", ()):
            candidates.update(self.nodes.get(prefix + callback, ()))
        for file, qualified, line in row.get("bound_functions", ()):
            if file in self.paths:
                key = module(file) + "." + qualified.replace(".<locals>.", ".")
                candidates.update(
                    node
                    for node in self.nodes.get(key, ())
                    if self.start[node] <= line <= node[1]
                )
        return candidates

    def walk(self, roots):
        todo = deque(sorted(roots))
        paths = {v: [v] for v in roots}
        while todo:
            current = todo.popleft()
            for other in sorted(self.edges.get(current, ())):
                if other not in paths:
                    paths[other] = paths[current] + [other]
                    todo.append(other)
        return paths


def location(node):
    return f"{node[0]}:{node[1]}:{node[2]}"


def identity(row):
    return row["file"], row["line"], row["symbol"]


def join(catalog, root, census, destination):
    def load(file):
        return json.loads((catalog / file).read_bytes())

    with (catalog / "operators.csv").open(encoding="utf-8-sig", newline="") as f:
        ops = list(csv.DictReader(f))
    kernels = load("kernels.json")
    files = load("files.json")
    graph = Graph(root, files, census.get("public"))
    upstream = {identity(k): i for i, k in enumerate(kernels)}
    if len(upstream) != len(kernels) or set(upstream) - graph.jits:
        raise ValueError("source and catalog definitions disagree")
    meta = dict(enumerate(kernels))
    added = {}
    for path in sorted(graph.paths - files.keys()):
        _, definitions = analyze_module(graph.src / path, path)
        for definition in definitions:
            added[identity(definition)] = definition

    registered, selected = defaultdict(list), defaultdict(list)
    endpoints = census.get("public", {})
    for rec in census.get("full_config", []):
        selected[rec["key"]].append(rec)
    for rec in census.get("attempts", []):
        if rec["registered"]:
            registered[rec["key"]].append(rec)

    rows, paths, hits = [], {}, Counter()
    for op in ops:
        key = op["id"]
        keys = entries(op["for"])
        names = {key} | entries(op["potential_fns"]) | set(ALIASES.get(key, ()))
        candidates = [rec for k in keys for rec in registered[k]]
        source = "registered"
        if not candidates:
            candidates = [endpoints[n] for n in names if n in endpoints]
            source = "public"
        if not candidates:
            candidates = [rec for k in keys for rec in selected[k]]
            source = "configured"
        roots = set().union(*(graph.root(r) for r in candidates))
        if not roots:
            source = "static"
            fallback = (
                entries(op["ascend"])
                | entries(op["generic"])
                | entries(op.get("tle_sources"))
            )
            for path in fallback:
                for n in names:
                    roots.update(graph.resolve(module(path) + "." + n))
        if not roots:
            source = "unresolved"
        visited = graph.walk(roots)
        bodies = sorted(graph.jits.intersection(visited))
        paths[key] = {location(b): list(map(location, visited[b])) for b in bodies}
        ids = sorted(upstream[v] for v in bodies if v in upstream)
        supplemental = [k for k in bodies if k in added]
        hits.update(ids)
        primitives = {p for i in ids for p in meta[i]["calls"]}
        primitives.update(p for k in supplemental for p in added[k]["calls"])
        hints = {h for item in visited for h in graph.flags[item]}
        if any(meta[i]["dynamic"] for i in ids):
            hints.add("pointwise_dynamic")
        rows.append(
            {
                "id": key,
                "selection": source,
                "entries": strings(location(r) for r in roots),
                "reached_functions": len(visited),
                "jit_indices": "|".join(map(str, ids)),
                "pointwise": sum(meta[i]["dynamic"] for i in ids),
                "jit_count": len(ids),
                "adapter_jits": strings(location(b) for b in supplemental),
                "generators": strings(
                    location(b) for b in visited if "source_generator" in graph.flags[b]
                ),
                "primitives": strings(primitives),
                "hints": strings(hints),
                "schemata": op["for"],
                "registered": strings(k for k in keys if registered[k]),
            }
        )
    destination.mkdir(exist_ok=True, parents=True)
    write_csv(destination / "reachability.csv", rows)
    dump(destination / "paths.json", paths)
    dump(destination / "adapters.json", list(added.values()))
    summary = dict(
        ids=len(rows),
        selection=dict(Counter(row["selection"] for row in rows)),
        with_jit=sum(bool(row["jit_count"] or row["adapter_jits"]) for row in rows),
        reached_upstream_jit=len(hits),
        upstream_jit=len(upstream),
        reachable_pointwise=sum(meta[k]["dynamic"] for k in hits),
        unresolved=[row["id"] for row in rows if row["selection"] == "unresolved"],
    )
    dump(destination / "join.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            join(
                args.catalog,
                args.root,
                json.loads(args.census.read_bytes()),
                args.output,
            ),
            indent=1,
        )
    )
