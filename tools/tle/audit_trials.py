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

"""Reconcile direct non-pointwise kernel runs with strict proofs and native builds."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from audit_coverage import digest, index, read, rows, write


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(files):
    found = {}
    for path in files:
        batch = index(read(path), "i", int)
        if set(found) & set(batch):
            raise ValueError(f"duplicate kernel across batches in {path}")
        found.update(batch)
    return found


def verify_trial(trial, tag):
    """An assertion-only run is useful but does not compare an output tensor."""
    writes = trial["writes"]
    count = len(writes)
    for name in ("input_digest", "reference_digest"):
        require(
            len(trial[name]) == count
            and all(re.fullmatch("[a-f0-9]{64}", value) for value in trial[name]),
            f"incomplete {name} {tag}",
        )
    require(
        len(trial["reads"]) == count
        and all(type(x) is int and x >= 0 for x in [*writes, *trial["reads"]]),
        f"bad footprint {tag}",
    )
    outputs = index(trial["outputs"], "port", int)
    require(
        {i for i, n in enumerate(writes) if n} <= outputs.keys(),
        f"unverified output {tag}",
    )
    total = 0
    for j, op in outputs.items():
        require(
            0 <= j < count
            and 0 <= op["untouched"] <= op["checked"]
            and op["matched"] == op["checked"] > 0
            and op["checked"] - op["untouched"] == writes[j],
            f"output mismatch {tag} port {j}",
        )
        require(
            re.fullmatch("[a-f0-9]{64}", op["digest"])
            and all(0 <= op[k] < math.inf for k in ("max_abs", "atol", "rtol")),
            f"invalid comparison {tag} port {j}",
        )
        total += op["checked"]
    if trial.get("inactive"):
        require(total > 0 and not any(writes), f"invalid inactive run {tag}")
        kind = "preservation"
    elif any(writes):
        kind = "numerical"
    else:
        require(not outputs and trial.get("assertions", 0) > 0, f"vacuous run {tag}")
        kind = "assertions"
    return dict(
        kind=kind,
        compared=total,
        written=sum(writes),
        preserved=total - sum(writes),
        assertions=trial.get("assertions", 0),
        max_abs=max((o["max_abs"] for o in outputs.values()), default=0),
        oracle=trial.get("independent", {}).get("oracle", ""),
    )


def verify(record, native, proof, arch, seeds, minimum):
    i = record["i"]
    require(
        record["phase"] == "passed"
        and record["architecture"] == arch
        and record["guard"] >= minimum
        and native["phase"] == "compiled"
        and proof["dynamic"] == "0"
        and proof["device_matches_proof"] == proof["strict"] == "1",
        f"unconfirmed direct test {i}",
    )
    for key in ("module", "fn", "cpp", "schedule", "library"):
        val = record[key]
        require(
            val and val == native[key] == proof["function" if key == "fn" else key],
            f"stale {key} {i}",
        )
    for key, column in (
        ("source", "source"),
        ("common", "common"),
        ("graph_sha256", "graph"),
        ("profile_sha256", "profile"),
    ):
        require(record[key] == proof[column], f"changed {column} {i}")
    for field in ("source", "common", "graph", "profile", "schedule", "cpp", "library"):
        require(
            re.fullmatch("[a-f0-9]{64}", proof[field]), f"missing digest {field} {i}"
        )
    trials = index(record["trials"], "seed", int)
    require(set(trials) == set(seeds), f"wrong seed set {i}")
    require(int(proof["device_trials"]) == len(trials), f"wrong trial count {i}")
    result = []
    for seed, trial in trials.items():
        detail = verify_trial(trial, f"{i}/{seed}")
        result.append(
            dict(
                i=i,
                module=record["module"],
                function=record["fn"],
                role=proof["role"],
                processor=native["kind"],
                seed=seed,
                guard=record["guard"],
                **detail,
                common=proof["common"],
                profile=proof["profile"],
                graph=proof["graph"],
                schedule=proof["schedule"],
                cpp=proof["cpp"],
                library=proof["library"],
            )
        )
    require(any(t["kind"] != "preservation" for t in result), f"no active test {i}")
    return result


def run(args):
    proof_file = args.coverage / "jit.csv"
    ledger = index(rows(proof_file), "i", int)
    expected = {
        i
        for i, r in ledger.items()
        if r["dynamic"] == "0" and r["device_matches_proof"] == "1"
    }
    device = inventory(args.device)
    native = inventory(args.native)
    require(
        expected and expected == set(device) == set(native), "different kernel sets"
    )
    require(
        len(set(args.seeds)) == len(args.seeds) >= 2 and args.guard >= 1,
        "invalid test bounds",
    )
    details = []
    for i in sorted(device):
        details.extend(
            verify(device[i], native[i], ledger[i], args.arch, args.seeds, args.guard)
        )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output, "trials.csv", details)
    summary = dict(
        architecture=args.arch,
        kernels=len(device),
        trials=len(details),
        kinds=Counter(t["kind"] for t in details),
        processors=Counter(r["kind"] for r in native.values()),
        numeric_kernels=len({t["i"] for t in details if t["kind"] == "numerical"}),
        with_oracle=len({t["i"] for t in details if t["oracle"]}),
        compared=sum(t["compared"] for t in details),
        written=sum(t["written"] for t in details),
        preserved=sum(t["preserved"] for t in details),
        seeds=args.seeds,
        minimum_guard=args.guard,
        inputs=[
            dict(path=str(p), sha256=digest(p.read_bytes()))
            for p in [proof_file, *args.device, *args.native]
        ],
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print({k: v for k, v in summary.items() if k != "inputs"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", type=Path, nargs="+", required=True)
    parser.add_argument("--native", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--guard", type=int, default=64)
    parser.add_argument("--arch", required=True)
    run(parser.parse_args())
