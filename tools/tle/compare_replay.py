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

"""Freeze source and imported specializations, then audit another compiler build.

By default prepare omits the expected Common IR hash from the compiler's
input. compare checks both sets against their files and reports every delta.
Ordinary capture_kernels --profiles retains its exact-replay behaviour.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_coverage import (
    check_capture,
    collect_proofs,
    digest,
    index,
    join,
    read,
    write,
)

IDENTITY = ("i", "fn", "line", "module", "loader", "source")
LOADERS = ("source", "imported")


def _records(path):
    entries = index(read(path), "i", int)
    for i, row in entries.items():
        if row["phase"] != "captured":
            continue
        if i != row["i"] or row["loader"] not in LOADERS:
            raise ValueError(f"bad capture identity {i}")
        raw = json.dumps(row["profile"], separators=(",", ":")).encode()
        row.setdefault("profile_sha256", digest(raw))
    check_capture(path.parent, entries)
    return entries


def _save(root, name, data):
    with (root / name).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _baseline(path):
    rows = _records(path)
    selected = {i: r for i, r in rows.items() if r["phase"] == "captured"}
    if not selected:
        raise ValueError("baseline has no verified captures")
    return selected


def prepare(baseline, dest, staging_controls=False):
    rows = _baseline(baseline)
    dest.mkdir(parents=True, exist_ok=False)
    counts = {}
    fields = (*IDENTITY, "profile")
    if staging_controls:
        fields += ("common",)
    for kind in LOADERS:
        records = [
            {key: row[key] for key in fields}
            for row in rows.values()
            if row["loader"] == kind
        ]
        if records:
            _save(dest, kind + ".json", records)
            counts[kind] = len(records)
    _save(
        dest,
        "manifest.json",
        dict(
            baseline=digest(baseline.read_bytes()),
            loaders=counts,
            staging_controls=staging_controls,
        ),
    )
    return counts


def _deltas(before, after):
    for i, old in before.items():
        new = after[i]
        if new["phase"] != "captured":
            yield i, "failed"
            continue
        changed = [key for key in (*IDENTITY, "profile_sha256") if old[key] != new[key]]
        if changed:
            raise ValueError(f"unmatched replay {i}: {changed}")
        if old["common"] != new["common"]:
            yield i, "common_changed"
        elif old["graph_sha256"] != new["graph_sha256"]:
            yield i, "reader_changed"
        else:
            yield i, "unchanged"


def compare(baseline, candidates, dest, proofs=()):
    before = _baseline(baseline)
    after = {}
    origins = {}
    for p in candidates:
        batch = _records(p)
        repeated = set(after).intersection(batch)
        if repeated:
            raise ValueError(f"duplicate replay indices: {sorted(repeated)[:8]}")
        after.update(batch)
        origins.update(dict.fromkeys(batch, p))
    if set(before) != set(after):
        raise ValueError(
            f"replay selection changed: {sorted(set(before)^set(after))[:12]}"
        )

    records = collect_proofs(proofs, after)[0] if proofs else {}
    passed = {i for i, row in records.items() if row["phase"] == "ok"}
    rows = []
    for i, status in _deltas(before, after):
        old, new = before[i], after[i]
        old_ops = set(old["ops"])
        new_ops = set(new.get("ops", ()))
        rows.append(
            dict(
                i=i,
                module=old["module"],
                line=old["line"],
                symbol=old["fn"],
                loader=old["loader"],
                comparison=status,
                candidate_stage=new["phase"],
                strict=int(i in passed),
                added_ops=join(new_ops - old_ops) if status != "failed" else "",
                removed_ops=join(old_ops - new_ops) if status != "failed" else "",
                before=old["common"],
                after=new.get("common", ""),
                graph_before=old["graph_sha256"],
                graph_after=new.get("graph_sha256", ""),
                profile=old["profile_sha256"],
                error=new.get("error", "")[:500],
            )
        )
    summary = dict(
        total=len(rows),
        comparison=dict(Counter(r["comparison"] for r in rows)),
        strict=len(passed),
        changed_strict=sum(
            r["strict"] for r in rows if r["comparison"].endswith("_changed")
        ),
        affected_modules=len(
            {r["module"] for r in rows if r["comparison"] != "unchanged"}
        ),
        inputs=[
            dict(name=str(path), sha256=digest(path.read_bytes()))
            for path in (baseline, *candidates, *proofs)
        ],
    )
    dest.mkdir(parents=True, exist_ok=False)
    write(dest, "comparison.csv", rows)
    _save(dest, "summary.json", summary)
    _save(
        dest,
        "retest.json",
        [
            dict(
                i=r["i"],
                source=str(origins[r["i"]]),
                stage=r["candidate_stage"],
                comparison=r["comparison"],
            )
            for r in rows
            if r["comparison"] != "unchanged" and not r["strict"]
        ],
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    split = sub.add_parser("prepare")
    split.add_argument(
        "--staging-controls",
        action="store_true",
        help="include original Common IR digests for --no-stage-memory",
    )
    audit = sub.add_parser("compare")
    for cmd in (split, audit):
        cmd.add_argument("baseline", type=Path)
        cmd.add_argument("output", type=Path)
    audit.add_argument("--candidate", nargs="+", required=True, type=Path)
    audit.add_argument("--proofs", nargs="+", type=Path, default=[])
    audit.add_argument("--expect-identical", action="store_true")
    audit.add_argument("--require-strict", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(args.baseline, args.output, args.staging_controls))
        return 0
    report = compare(args.baseline, args.candidate, args.output, args.proofs)
    counts = report["comparison"]
    print(counts, "strict", report["strict"])
    if counts.get("failed") or (
        args.require_strict and report["strict"] != report["total"]
    ):
        return 1
    return int(args.expect_identical and counts.get("unchanged", 0) != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
