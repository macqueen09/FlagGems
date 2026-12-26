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

"""Combine disjoint or retried capture batches from one source inventory.

A later record replaces an earlier one if it reached the same or a later
stage. Optional --validation files are paired with the corresponding batches.
An already validated capture takes precedence over a new unvalidated one.
Every selection must be revalidated after merging. All attempts remain
traceable. A source position mismatch is fatal.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ORDER = ("worker", "import", "frontend", "parse", "capture", "abi", "captured")


VERIFIED = ("lowered", "serialized", "ok")


def _identity(row):
    fields = ("source", "common", "graph_sha256", "profile_sha256")
    if not all(row.get(k) for k in fields):
        # Older manifests can still be merged. They must go through a new
        # validation run before receiving credit for a verified conversion.
        return None
    return (int(row["i"]), row["module"], row["fn"], *(row[k] for k in fields))


def _verified_paths(files):
    passed = {}
    for path in files:
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row["phase"] not in VERIFIED:
                continue
            key = _identity(row)
            if key is None:
                continue
            passed[key] = max(VERIFIED.index(row["phase"]) + 1, passed.get(key, 0))
    return passed


def merge(batches, output, validation=()):
    attempts = {}
    latest = {}
    if validation and len(validation) != len(batches):
        raise ValueError(
            "expected one comma-separated validation list per batch, or '-'"
        )
    for pos, data in enumerate(batches):
        files = (
            []
            if not validation or validation[pos] == "-"
            else map(Path, validation[pos].split(","))
        )
        passed = _verified_paths(files)
        history = data.parent / "history.json"
        prior = (
            json.loads(history.read_text(encoding="utf-8")) if history.is_file() else {}
        )
        batch = json.loads(data.read_text(encoding="utf-8"))
        if len({x["i"] for x in batch}) != len(batch):
            raise ValueError(f"{data} contains repeated indices")
        for record in batch:
            i = int(record["i"])
            phase = record["phase"]
            if not record.get("stage_memory", True) or "control_common" in record:
                raise ValueError(f"unstaged control {i} cannot be used for coverage")
            if phase == "changed":
                raise ValueError(
                    f"changed Common IR for kernel {i} must be reviewed and recaptured"
                )
            key = (i, record["module"], record["fn"], record.get("line"))
            previous = latest.get(i)
            if previous and previous[0] != key:
                raise ValueError(f"inconsistent identity for kernel {i}")
            if previous and previous[1].get("source") and record.get("source"):
                if previous[1]["source"] != record["source"]:
                    raise ValueError(f"inconsistent source digest for kernel {i}")
            confirmed = 0
            if phase == "captured":
                graph = data.parent / str(i) / "g.json"
                graph_hash = hashlib.sha256(graph.read_bytes()).hexdigest()
                if record.get("graph_sha256", graph_hash) != graph_hash:
                    raise ValueError(f"corrupt SSA for kernel {i}")
                record["graph_sha256"] = graph_hash
                if "profile" in record:
                    encoded = json.dumps(
                        record["profile"], separators=(",", ":")
                    ).encode()
                    profile_hash = hashlib.sha256(encoded).hexdigest()
                    if record.get("profile_sha256", profile_hash) != profile_hash:
                        raise ValueError(f"corrupt profile for kernel {i}")
                    record["profile_sha256"] = profile_hash
                confirmed = passed.get(_identity(record), 0)
            rank = (ORDER.index(phase), confirmed)
            attempts.setdefault(i, []).extend(prior.get(str(i), ()))
            attempts[i].append(
                {
                    "confirmed": VERIFIED[confirmed - 1] if confirmed else None,
                    "batch": str(data),
                    "common": record.get("common"),
                    "graph_sha256": record.get("graph_sha256"),
                    "profile_sha256": record.get("profile_sha256"),
                    "status": phase,
                    "reason": record.get("error"),
                }
            )
            if not previous or rank >= previous[3]:
                latest[i] = (key, record, data.parent, rank)
    output.mkdir(exist_ok=False, parents=True)
    records = []
    for i in sorted(latest):
        _, record, root, _ = latest[i]
        if record["phase"] == "captured":
            src = root / str(i)
            dst = output / str(i)
            dst.mkdir()
            raw = (src / "g.json").read_bytes()
            graph_hash = hashlib.sha256(raw).hexdigest()
            if record.get("graph_sha256", graph_hash) != graph_hash:
                raise ValueError(f"corrupt SSA for kernel {i}")
            graph = json.loads(raw)
            digest = hashlib.sha256((src / "common.mlir").read_bytes()).hexdigest()
            if digest != graph["source_sha256"] or digest != record.get(
                "common", digest
            ):
                raise ValueError(f"corrupt Common IR for kernel {i}")
            if "locations_sha256" in record:
                debug = (src / "locations.mlir").read_bytes()
                if hashlib.sha256(debug).hexdigest() != record["locations_sha256"]:
                    raise ValueError(f"corrupt debug MLIR for kernel {i}")
                (dst / "locations.mlir").write_bytes(debug)
            for f in ("g.json", "common.mlir"):
                shutil.copyfile(src / f, dst / f)
        records.append(record)
    (output / "history.json").write_text(
        json.dumps(attempts, indent=1), encoding="utf-8"
    )
    (output / "data.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    print(Counter(r["phase"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("batch", type=Path, nargs="+")
    parser.add_argument("--validation", nargs="+", default=[])
    args = parser.parse_args()
    merge(args.batch, args.output, args.validation)
