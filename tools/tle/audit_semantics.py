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

"""Connect catalog IDs to exact ATen, Python, view and derivative evidence.

The 'for' field can name a forward key for an adjoint. Keep all evidence
separate so a registration, a traced helper, and a forward launch cannot
turn into a positive gradient result.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from audit_coverage import codes, digest, index, join, read, rows, write
from audit_launches import location, require, validate_receipt


def validate_output(record):
    require(record["dtype"].startswith("torch."), "missing result dtype")
    require(all(type(n) is int and n > 0 for n in record["shape"]), "bad shape")
    error = record["max_abs"]
    require(math.isfinite(error) and error >= 0, "invalid deviation")
    return error


def graph_runs(root, inputs, catalog, registered, arch=None, exported=()):
    seen = set()
    for file in inputs:
        for run in read(file):
            key = run["key"]
            name = run["id"]
            if arch is not None:
                require(run["soc"] == arch, "autograd device mismatch")
            require(name in catalog and "backward" in name, "unknown derivative ID")
            kind = run.get("kind", "registered")
            require(kind in ("registered", "python"), "unknown graph entry type")
            require(
                key in (exported if kind == "python" else registered),
                "missing recorded entry point",
            )
            require((key, name) not in seen, "duplicate derivative run")
            seen.add((key, name))
            require(run["phase"] == "passed", "failed autograd comparison")
            trials = run["trials"]
            require(sorted(t["seed"] for t in trials) == [23, 819], "bad seeds")
            checks = dict(id=name, key=key, kind=kind, run=file.parent.parent.name)
            for direction in ("forward", "backward"):
                values = []
                counts = []
                for t in trials:
                    stage = t[direction]
                    increments = {
                        "geometric_": 256,
                        "exponential_": 512,
                        "bernoulli_.Tensor": 12,
                    }
                    if direction == "forward" and key in increments:
                        require(
                            stage.get("increment") == increments[key]
                            and stage.get("offset") == (4 if t["seed"] == 819 else 0)
                            and stage.get("launches", 0) > 0,
                            "invalid random stream",
                        )
                    count = stage["launches"]
                    evidence = stage["receipts"]
                    require(
                        type(count) is int
                        and count >= 0
                        and sum(r["count"] for r in evidence) == count,
                        "missing launch",
                    )
                    for record in evidence:
                        validate_receipt(record)
                        if arch is not None:
                            require(record["soc"] == arch, "receipt device mismatch")
                        for field in ("kernel", "body"):
                            if field in record:
                                location(root, record[field])
                    outputs = (
                        [stage["result"]]
                        if direction == "forward"
                        else stage["gradients"]
                    )
                    require(outputs, "no compared result")
                    values.extend(validate_output(out) for out in outputs)
                    counts.append(count)
                require(sum(counts) == run[direction], "inconsistent total")
                checks[direction + "_outputs"] = len(values)
                checks[direction + "_max_abs"] = max(values)
                checks[direction + "_launches"] = sum(counts)
                checks[direction + "_agent_trials"] = sum(n > 0 for n in counts)
            for flag in ("default_engine", "cpu_preserved"):
                observed = [r["backward"].get(flag) for r in trials]
                checks[flag] = sum(v is not None for v in observed)
                if checks[flag]:
                    require(checks[flag] == len(trials), "incomplete gradient control")
                    for other, t in zip(observed, trials, strict=True):
                        if flag == "cpu_preserved":
                            require(other is True, "CPU gradient changed")
                            continue
                        grads = t["backward"]["gradients"]
                        require(
                            len(other) == len(grads), "different default engine arity"
                        )
                        for a, b in zip(other, grads, strict=True):
                            validate_output(a)
                            require(
                                a["shape"] == b["shape"] and a["dtype"] == b["dtype"],
                                "default engine shape or dtype mismatch",
                            )
            yield checks


def framework_runs(files):
    evidence = {}
    for file in files:
        for run in read(file):
            key = run["key"]
            require(key not in evidence, "duplicate framework evidence")
            require(run["phase"] == "passed", "failed framework comparison")
            require(
                sorted(r["case"] for r in run["cases"]) == [0, 1], "missing scenarios"
            )
            require(
                all(r["agent_launches"] == 0 for r in run["cases"]), "unexpected launch"
            )
            evidence[key] = run
    return evidence


def match(ops, bindings, public, exports, graphs, framework):
    require(set(ops) == set(bindings), "different catalogs")
    for name, op in ops.items():
        binding = bindings[name]
        keys = codes(binding["available"])
        measured = keys & public
        require(
            measured == codes(op["tested_keys"]), f"tested keys disagree for {name}"
        )
        associated = binding["relationship"] == "forward_for_backward"
        direct = bool(int(binding["same_name_export"])) and name in exports
        leaves = [r for r in graphs if r["id"] == name]
        zero = {
            k
            for k, r in framework.items()
            if (
                k == name and bool(int(binding["same_name_export"]))
                if r.get("kind") == "python"
                else k in keys
            )
        }
        yield dict(
            id=name,
            relationship=binding["relationship"],
            aten=join(measured) if not associated else "",
            forward_only=join(measured) if associated else "",
            python=name if direct else "",
            aliases=join(exports & codes(binding["alias_exports"])),
            graph=join(r["key"] for r in leaves),
            graph_agent_forward=join(
                r["key"] for r in leaves if r["forward_agent_trials"] == 2
            ),
            graph_agent_backward=join(
                r["key"] for r in leaves if r["backward_agent_trials"] == 2
            ),
            framework=join(zero),
            helper=binding["backward_names_in_linked_paths"],
            conditional=join(codes(binding["conditional"]) | codes(op["conditional"])),
            pending=join(codes(binding["pending"]) | codes(op["pending_strict"])),
        )


def report(args):
    op_file = args.coverage / "operators.csv"
    schema_file = args.coverage / "schemas.csv"
    binding_file = args.endpoints / "bindings.csv"
    run_file = args.runs / "runs.csv"
    catalog = index(rows(op_file), "id")
    registered = {
        r["key"]
        for r in rows(schema_file)
        if r["registered"] == "1" and r["schema_present"] == "1"
    }
    bindings = index([r for r in rows(binding_file) if r["route"] == "agent"], "id")
    ledger = index(rows(run_file), "key")
    public = {key for key, r in ledger.items() if r["suite"] == "aten"}
    require(
        public == {r["key"] for r in rows(schema_file) if r["tested"] == "1"},
        "mismatched public runs",
    )
    exports = {
        key.removeprefix("export/")
        for key, r in ledger.items()
        if r["suite"] == "export"
    }
    endpoint_file = args.endpoints / "endpoints.csv"
    python_entries = {
        r["key"]
        for r in rows(endpoint_file)
        if r["namespace"] == "python" and r["route"] == "agent"
    }
    arch = read(args.runs / "summary.json")["architecture"]
    graphs = list(
        graph_runs(
            args.root / "src/flag_gems",
            args.autograd,
            catalog,
            registered,
            arch,
            python_entries,
        )
    )
    framework = framework_runs(args.framework)
    linked = list(match(catalog, bindings, public, exports, graphs, framework))
    fields = (
        "aten",
        "forward_only",
        "python",
        "graph",
        "graph_agent_forward",
        "graph_agent_backward",
        "framework",
        "conditional",
        "pending",
    )
    inputs = [
        op_file,
        schema_file,
        binding_file,
        endpoint_file,
        args.runs / "summary.json",
        run_file,
        *args.autograd,
        *args.framework,
    ]
    stats = dict(
        ids=len(linked),
        architecture=arch,
        relationships=Counter(r["relationship"] for r in linked),
        ids_by_evidence={k: sum(bool(r[k]) for r in linked) for k in fields},
        autograd_pairs=len(graphs),
        graph_kinds=Counter(r["kind"] for r in graphs),
        framework_keys=len(framework),
        launches={
            k: sum(r[k + "_launches"] for r in graphs) for k in ("forward", "backward")
        },
        observations={
            k: sum(r[k + "_outputs"] for r in graphs) for k in ("forward", "backward")
        },
        sources=[
            dict(name="/".join(p.parts[-3:]), sha256=digest(p.read_bytes()))
            for p in inputs
        ],
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output, "evidence.csv", linked)
    if graphs:
        write(args.output, "autograd.csv", graphs)
    (args.output / "summary.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )
    print({k: v for k, v in stats.items() if k != "sources"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("coverage", "endpoints", "runs", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--autograd", type=Path, nargs="+", default=[])
    p.add_argument("--framework", type=Path, nargs="+", default=[])
    report(p.parse_args())
