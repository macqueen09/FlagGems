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

"""Audit source inventory, Common IR, Agent IR, build and device receipts.

This command is offline. It never loads a shared library. A successful
receipt binds the exact same Common IR, rendered C++, library and input
profile. The device runner is responsible for hashing the actual loaded file.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def require(predicate, reason):
    if not predicate:
        raise ValueError(reason)


def unique(records, description):
    ids = {r["i"]: r for r in records}
    require(
        len(ids) == len(records) and all(type(i) is int and i >= 0 for i in ids),
        description,
    )
    return ids


def verify(files, seeds, arch, guard):
    sources = {
        (k["file"], k["line"], k["symbol"]): i
        for i, k in enumerate(read(files.catalog))
        if k["dynamic"]
    }
    capture = unique(read(files.capture), "duplicate capture index")
    checks = unique(read(files.verify), "duplicate verification index")
    machine = unique(read(files.device), "duplicate device index")
    builds = unique(
        [r for file in files.build for r in read(file)], "duplicate build index"
    )
    require(sources and len(sources) == len(capture), "incomplete source inventory")
    require(
        set(capture) == set(checks) == set(machine) == set(builds),
        "missing or extra receipt",
    )
    require(seeds and len(seeds) == len(set(seeds)), "no or duplicate seeds")
    require(guard > 0, "positive guard length required")
    rows = []
    used = set()
    for i, s in sorted(capture.items()):
        key = (s["module"], s["line"], s["fn"])
        require(
            key in sources and key not in used, f"unknown or duplicate source {key}"
        )
        used.add(key)
        v, b, d = checks[i], builds[i], machine[i]
        for item, phase in ((s, "captured"), (v, "ok"), (b, "compiled"), (d, "passed")):
            require(
                (item["module"], item["fn"], item["phase"])
                == (s["module"], s["fn"], phase),
                f"incorrect {phase} receipt {key}",
            )
        path = files.capture.parent / str(i)
        ir = digest(path / "common.mlir")
        graph = read(path / "g.json")
        graph_hash = digest(path / "g.json")
        src = files.root / "src" / "flag_gems" / s["module"]
        require(
            digest(src) == s["source"] == v["source"] == d["source"],
            f"source mismatch {key}",
        )
        require(
            graph_hash == v["graph_sha256"] == d["graph_sha256"] == s["graph_sha256"],
            f"SSA mismatch {key}",
        )
        require(
            ir == graph["source_sha256"] == v["common"] == d["common"],
            f"Common IR mismatch {key}",
        )
        require(
            v["verification"] == "valid" and v["mappings"] > 0,
            f"unverified schedule {key}",
        )
        path = files.verify.parent / str(i)
        physical = path / "schedule.json"
        schedule = digest(physical)
        require(
            schedule == v["schedule"] == b["schedule"] == d["schedule"],
            f"schedule mismatch {key}",
        )
        (cpp,) = path.glob("*.cpp")
        require(
            digest(cpp) == v["cpp"] == b["cpp"] == d["cpp"],
            f"rendered code mismatch {key}",
        )
        require(
            b["library"] == d["library"] and re.fullmatch("[a-f0-9]{64}", d["library"]),
            f"loaded binary mismatch {key}",
        )
        require(d["arch"] == arch, f"hardware mismatch {key}")
        require(
            s["size"] == d["size"]
            and s["width"] == d["width"]
            and 0 < s["width"] < s["size"]
            and s["size"] % s["width"] > 0,
            f"expected a masked tail {key}",
        )
        require(
            s["outputs"] == len(s["results"]) and 1 <= s["outputs"] <= 3,
            f"output arity {key}",
        )
        tests = d["comparisons"]
        require(
            sorted(t["seed"] for t in tests) == sorted(seeds),
            f"seed set mismatch {key}",
        )
        ports = []
        for test in tests:
            require(test["guard"] >= guard, f"insufficient guard region {key}")
            require(
                sorted(o["port"] for o in test["outputs"]) == list(range(s["outputs"])),
                f"incomplete output set {key}",
            )
            for output in test["outputs"]:
                require(
                    output["tested"] == s["size"]
                    and output["mismatch"] == 0
                    and math.isfinite(output["max_abs"]),
                    f"device comparison failed {key}",
                )
                ports.append(output)
        rows.append(
            dict(
                catalog_index=sources[key],
                i=i,
                module=s["module"],
                fn=s["fn"],
                line=s["line"],
                size=s["size"],
                block=s["width"],
                types=",".join(s["results"]),
                arch=arch,
                seeds=len(tests),
                guards=min(q["guard"] for q in tests),
                values=sum(o["tested"] for o in ports),
                max_abs=max(o["max_abs"] for o in ports),
                source=s["source"],
                common=ir,
                graph_sha256=graph_hash,
                schedule=schedule,
                cpp=v["cpp"],
                library=d["library"],
            )
        )
    require(used == set(sources), "missed pointwise source")
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "capture", "verify", "device", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--build", nargs="+", type=Path, required=True)
    cli.add_argument("--seeds", nargs="+", type=int, required=True)
    cli.add_argument("--arch", required=True)
    cli.add_argument("--guard", type=int, default=64)
    args = cli.parse_args()
    records = verify(args, args.seeds, args.arch, args.guard)
    stats = dict(
        bodies=len(records),
        trials=sum(row["seeds"] for row in records),
        values=sum(row["values"] for row in records),
        types=Counter(row["types"] for row in records),
        arch=args.arch,
        seeds=args.seeds,
        inputs={
            str(path): digest(path)
            for path in (
                args.catalog,
                args.capture,
                args.verify,
                args.device,
                *args.build,
            )
        },
    )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "pointwise.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output / "audit.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
