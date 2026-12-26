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

"""Audit one disjoint suite of public calls, boundary cases and Python exports.

Read only completed results from trusted runs. Keep correctness launches apart
from warmed timing calls, and exact overloads apart from other entry points.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from audit_coverage import digest, index, join, read, write
from audit_launches import link, require


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def timing(row, minimum):
    stats = row.get("timing")
    if not stats:
        require(not minimum, "missing timing")
        return {}
    count = stats["repetitions"]
    require(type(count) is int and count >= max(1, minimum), "timing count")
    require(stats["seed"] in {t["seed"] for t in row["trials"]}, "unknown timed input")
    for prefix in ("event", "wall"):
        values = stats[prefix + "_ms"]
        require(len(values) == count and all(map(number, values)), "timing samples")
        require(median(values) == stats[prefix + "_median_ms"], "timing median")
    if "timed_launches" in stats:
        samples = stats["timed_launches"]
        require(
            len(samples) == count and all(type(n) is int and n > 0 for n in samples),
            "missing timed launch",
        )
    if "triton_median_ms" in stats:
        require(number(stats["triton_median_ms"]), "invalid Triton measurement")
    return stats


def errors(trial, export):
    if not export:
        data = trial["max_abs"]
    else:
        checks = trial["checks"]
        for r in checks:
            require(r["dtype"].startswith("torch."), "invalid result dtype")
            require(
                all(type(n) is int and n > 0 for n in r["shape"])
                and r["count"] == math.prod(r["shape"]),
                "invalid result shape",
            )
            require(number(r["rtol"]) and number(r["atol"]), "invalid tolerances")
        data = [r["max_abs"] for r in checks]
    require(data and all(map(number, data)), "invalid numerical comparison")
    return max(data)


def collect(inputs, seeds, minimum):
    require(
        len(seeds) >= 2 and len(set(seeds)) == len(seeds),
        "duplicate or insufficient seeds",
    )
    jobs, groups, metrics = {}, {}, []
    for category, files in inputs.items():
        export = category == "export"
        for file in files:
            records = index(read(file), "export" if export else "key")
            require(records, f"empty suite {file}")
            for name, row in records.items():
                if not export:
                    require(row["route"] == "agent", "unexpected route")
                    require(
                        name.endswith("/boundary") == (category == "boundary"),
                        "wrong suite",
                    )
                else:
                    require(name.isidentifier(), "invalid export")
                key = "export/" + name if export else name
                require(key not in jobs, f"duplicate record {key}")
                trials = row["trials"]
                require(row["phase"] == "passed", f"unsuccessful run {key}")
                require(
                    sorted(t["seed"] for t in trials) == sorted(seeds),
                    f"unexpected seeds {key}",
                )
                require(
                    all(
                        type(t["launches"]) is int and t["launches"] > 0 for t in trials
                    ),
                    "inactive case",
                )
                stats = timing(row, minimum if category == "aten" else 0)
                groups[key] = category
                run = file.parent.parent.name
                jobs[key] = dict(run=run, trials=trials, valid=True)
                metrics.append(
                    dict(
                        suite=category,
                        key=key,
                        run=run,
                        trials=len(trials),
                        seeds=join(seeds),
                        launches=sum(t["launches"] for t in trials),
                        max_abs=max(errors(t, export) for t in trials),
                        nan_ties=sum(t.get("nan_tie_indices", 0) for t in trials),
                        timed_seed=stats.get("seed", ""),
                        fixed_generator_state=int(
                            stats.get("fixed_generator_state", False)
                        ),
                        repetitions=stats.get("repetitions", 0),
                        timed_launches="|".join(
                            map(str, stats.get("timed_launches", []))
                        ),
                        event_median_ms=stats.get("event_median_ms", ""),
                        wall_median_ms=stats.get("wall_median_ms", ""),
                        triton_median_ms=stats.get("triton_median_ms", ""),
                    )
                )
    return jobs, groups, metrics


def run(args):
    suites = dict(aten=args.public, boundary=args.boundary, export=args.exports)
    jobs, groups, metrics = collect(suites, args.seeds, args.minimum)
    raw = read(args.adapters)
    definitions = {(r["file"], r["symbol"], r["line"]): r for r in raw}
    require(len(raw) == len(definitions), "duplicate adapter")
    inputs = [args.adapters] + [p for paths in suites.values() for p in paths]
    if args.manifest:
        inputs.append(args.manifest)
        keys = args.manifest.read_text(encoding="utf8").splitlines()
        require(
            len(keys) == len(set(keys))
            and set(keys) == {k for k, s in groups.items() if s == "aten"},
            "ATen manifest mismatch",
        )
    events, coverage, missing = link(args.root, jobs, definitions)
    require(not missing, f"unresolved source {missing}")
    by_key = defaultdict(list)
    for event in events:
        require(event["soc"] == args.arch, "device mismatch")
        event["suite"] = groups[event["key"]]
        by_key[event["key"]].append(event)
    for row in metrics:
        launches = by_key[row["key"]]
        row["libraries"] = len({e["so"] for e in launches})
        row["generated"] = int(
            any(e["kernel"].startswith("generated/") for e in launches)
        )
        row["sites"] = join(e["kernel"] for e in launches)
        row["bodies"] = join(e["body"] for e in launches if e["body"])
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output, "runs.csv", metrics)
    write(args.output, "launches.csv", events)
    write(args.output, "adapters.csv", coverage)
    summary = dict(
        architecture=args.arch,
        seeds=args.seeds,
        adapters=Counter(row["status"] for row in coverage),
        libraries=len({e["so"] for e in events}),
        suites={},
    )
    for name in suites:
        rows = [r for r in metrics if r["suite"] == name]
        summary["suites"][name] = dict(
            entries=len(rows),
            **{
                k: sum(r[k] for r in rows)
                for k in ("trials", "launches", "generated", "nan_ties", "repetitions")
            },
        )
    print(summary)
    summary["inputs"] = [
        dict(path=str(p), sha256=digest(p.read_bytes())) for p in inputs
    ]
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("adapters", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "src/flag_gems",
    )
    p.add_argument("--public", type=Path, nargs="+", required=True)
    p.add_argument("--exports", type=Path, nargs="+", default=[])
    p.add_argument("--boundary", type=Path, nargs="+", default=[])
    p.add_argument("--manifest", type=Path, help="optional exact ATen key list")
    p.add_argument("--seeds", type=int, nargs="+", default=[23, 819])
    p.add_argument("--arch", required=True)
    p.add_argument(
        "--minimum", type=int, default=0, help="minimum ATen timing repetitions"
    )
    run(p.parse_args())
