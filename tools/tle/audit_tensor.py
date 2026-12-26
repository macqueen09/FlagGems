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

"""Audit explicit Ascend TLE captures, SDK checks, native builds and NPU comparisons.

Each row denotes a typed specialization. All identities are intersections:
a new graph, code generator or shared library needs matching receipts. The
device check compares to the unlowered program. Timings are diagnostics.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from audit_pointwise import digest, read, require, unique


def checksum(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def trials(d, params, shapes, seeds, guards, exact, key):
    rows = d["trials"]
    require(d["guard"] >= guards and guards > 0, f"guard region {key}")
    require(
        sorted(t["seed"] for t in rows) == sorted(seeds),
        f"missing or repeated trials {key}",
    )
    expected = [i for i, p in enumerate(params) if p["access"] != "r"]
    count = len(shapes)
    require(bool(expected) and len(params) == count, f"wrong argument count {key}")
    outputs = []
    for row in rows:
        ports = row["outputs"]
        require(
            sorted(o["port"] for o in ports) == expected,
            f"missing or repeated output {key}",
        )
        require(
            all(
                len(row[field]) == count
                for field in ("reads", "writes", "input_digest", "reference_digest")
            ),
            f"incomplete reference {key}",
        )
        require(
            all(checksum(v) for v in row["input_digest"] + row["reference_digest"]),
            f"missing input digest {key}",
        )
        require(
            math.isfinite(row["seconds"]) and row["seconds"] >= 0,
            f"missing launch time {key}",
        )
        require(sum(row["writes"]) > 0, f"no data written {key}")
        for i, shape in enumerate(shapes):
            require(
                0 <= row["reads"][i] <= math.prod(shape)
                and 0 <= row["writes"][i] <= math.prod(shape),
                f"impossible footprint {key}",
            )
            if i not in expected:
                require(
                    not row["writes"][i]
                    and row["input_digest"][i] == row["reference_digest"][i],
                    f"read-only input changed {key}",
                )
        for out in ports:
            i = out["port"]
            ty = params[i]["dtype"]
            limits = {} if exact else {"f32": (5e-5, 3e-6), "f16": (2e-3, 5e-4)}
            rtol, atol = limits.get(ty, (0, 0))
            require(
                0 <= out["rtol"] <= rtol and 0 <= out["atol"] <= atol,
                f"tolerance widened {key}",
            )
            require(
                out["checked"] == out["matched"] == math.prod(shapes[i])
                and out["untouched"] + row["writes"][i] == out["checked"],
                f"incomplete output {key}",
            )
            require(
                math.isfinite(out["max_abs"])
                and out["max_abs"] >= 0
                and checksum(out["digest"]),
                f"invalid comparison {key}",
            )
            if out["rtol"] == out["atol"] == 0:
                require(
                    out["digest"] == row["reference_digest"][i],
                    f"bit pattern mismatch {key}",
                )
        outputs.extend(ports)
    return outputs


def verify(files, seeds, arch, guard):
    require(seeds and len(set(seeds)) == len(seeds), "missing or repeated seeds")
    catalog = {
        i: k
        for i, k in enumerate(read(files.catalog))
        if not k["dynamic"]
        and k["file"].startswith("runtime/backend/_ascend/ops/")
        and any(name.startswith("tle.") for name in k["calls"])
    }
    captures = unique(read(files.capture), "duplicate capture")
    sdk = unique(read(files.verify), "duplicate verification")
    native = unique([r for file in files.build for r in read(file)], "duplicate build")
    device = unique(read(files.device), "duplicate device check")
    require(
        catalog
        and catalog.keys()
        == captures.keys()
        == sdk.keys()
        == native.keys()
        == device.keys(),
        "missing or extra TLE definitions",
    )
    rows = []
    for i, k in sorted(catalog.items()):
        c, v, b, d = captures[i], sdk[i], native[i], device[i]
        key = (k["file"], k["symbol"], k["line"])
        require(c["line"] == key[2], f"line moved {key}")
        for row, phase in ((c, "captured"), (v, "ok"), (b, "compiled"), (d, "passed")):
            require(
                (row["module"], row["fn"], row["phase"]) == (*key[:2], phase),
                f"invalid {phase} receipt {key}",
            )
        src = files.root / "src" / "flag_gems" / k["file"]
        require(
            digest(src) == c["source"] == v["source"] == d["source"],
            f"source changed {key}",
        )
        folder = files.capture.parent / str(i)
        common = digest(folder / "common.mlir")
        graph = read(folder / "g.json")
        ssa = digest(folder / "g.json")
        require(
            common
            == graph["source_sha256"]
            == c["common"]
            == v["common"]
            == d["common"],
            f"changed Common IR {key}",
        )
        require(
            ssa == c["graph_sha256"] == v["graph_sha256"] == d["graph_sha256"],
            f"changed graph {key}",
        )
        profile = hashlib.sha256(
            json.dumps(c["profile"], separators=(",", ":")).encode()
        ).hexdigest()
        require(
            profile == v["profile_sha256"] == d["profile_sha256"],
            f"changed profile {key}",
        )
        path = files.verify.parent / str(i)
        sched = path / "schedule.json"
        require(
            v["verification"] == "valid"
            and v["mappings"] > 0
            and not v.get("inactive_operands"),
            f"unverified or inactive operand {key}",
        )
        require(
            digest(sched) == v["schedule"] == b["schedule"] == d["schedule"],
            f"schedule changed {key}",
        )
        (cpp,) = path.glob("*.cpp")
        require(
            digest(cpp) == v["cpp"] == b["cpp"] == d["cpp"],
            f"rendered code changed {key}",
        )
        require(
            checksum(b["library"]) and b["library"] == d["library"],
            f"binary changed {key}",
        )
        require(d["architecture"] == arch, f"wrong device {key}")
        params = read(sched)["params"]
        status = params[-1]["name"] == "address_status"
        require(status == d["checked"], f"wrong error reporting ABI {key}")
        if status:
            params.pop()
        require(
            len(set(v["permutation"])) == len(v["permutation"]) == len(params),
            f"operand order {key}",
        )
        require(v["role"] == c.get("role", "kernel"), f"entry type changed {key}")
        exact = any(op["name"] == "hivm.hir.custom" for op in graph["ops"])
        outputs = trials(d, params, v["shapes"], seeds, guard, exact, key)
        checked = sum(o["checked"] for o in outputs)
        untouched = sum(o["untouched"] for o in outputs)
        rows.append(
            dict(
                i=i,
                module=k["file"],
                line=k["line"],
                fn=k["symbol"],
                role=v["role"],
                sample=v["sample"],
                checked=status,
                launch_grid=v["grid"],
                mappings=v["mappings"],
                seeds=len(seeds),
                guard=d["guard"],
                outputs=len(outputs),
                positions=checked,
                untouched=untouched,
                written=checked - untouched,
                max_abs=max(o["max_abs"] for o in outputs),
                arch=arch,
                source=c["source"],
                profile=profile,
                common=common,
                graph_sha256=ssa,
                schedule=v["schedule"],
                cpp=v["cpp"],
                library=b["library"],
            )
        )
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "catalog", "capture", "verify", "device", "output"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--build", nargs="+", type=Path, required=True)
    cli.add_argument("--seeds", nargs="+", type=int, required=True)
    cli.add_argument("--arch", required=True)
    cli.add_argument("--guard", type=int, default=64)
    args = cli.parse_args()
    rows = verify(args, args.seeds, args.arch, args.guard)
    stats = {
        name: sum(r[name] for r in rows)
        for name in ("outputs", "positions", "untouched", "written")
    }
    stats.update(
        definitions=len(rows),
        files=len({r["module"] for r in rows}),
        roles=Counter(r["role"] for r in rows),
        samples=Counter(r["sample"] for r in rows),
        arch=args.arch,
        seeds=args.seeds,
        trials=len(rows) * len(args.seeds),
        max_abs=max(r["max_abs"] for r in rows),
        inputs={
            str(p): digest(p)
            for p in (args.catalog, args.capture, args.verify, args.device, *args.build)
        },
    )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "tensor.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "audit.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
