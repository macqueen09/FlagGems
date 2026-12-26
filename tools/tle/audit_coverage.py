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

"""Join operator, JIT, proof and device evidence without extrapolating to other inputs.

Use the same inventory order as capture_kernels. A pointwise index belongs
to its own capture set and must pass through catalog_index before joining.
A call graph is an over-approximation, not evidence of a device launch.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from host_paths import category


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def codes(value):
    return set(value.split("|")) - {""}


def join(values):
    return "|".join(map(str, sorted(set(values))))


def write(root, name, data):
    if not data:
        raise ValueError(f"empty report {name}")
    with (root / name).open("x", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, list(data[0]))
        w.writeheader()
        w.writerows(data)


def index(data, field, convert=str):
    lookup = {convert(r[field]): r for r in data}
    if len(data) != len(lookup):
        raise ValueError(f"duplicate {field}")
    return lookup


def checked_sources(base, catalog, pointwise, manual):
    hashes = {}
    if set(pointwise) & set(manual) or set(pointwise) | set(manual) != set(
        range(len(catalog))
    ):
        raise ValueError("catalog entries must have exactly one capture record")
    for i, fn in enumerate(catalog):
        if fn["dynamic"] != (i in pointwise):
            raise ValueError(f"wrong capture class for {i}")
        row = pointwise[i] if fn["dynamic"] else manual[i]
        if (row["module"], row["fn"], int(row["line"])) != (
            fn["file"],
            fn["symbol"],
            fn["line"],
        ):
            raise ValueError(f"moved or replaced kernel {i}")
        path = base / fn["file"]
        if path not in hashes:
            data = path.read_bytes()
            hashes[path] = {digest(data), digest(data.replace(b"\r\n", b"\n"))}
        if row.get("source") not in hashes[path]:
            raise ValueError(f"source content changed for {i}")
    return len(hashes)


def check_capture(root, entries):
    for i, rec in entries.items():
        if not rec.get("stage_memory", True) or "control_common" in rec:
            raise ValueError(f"unstaged control for {i}")
        if rec["phase"] != "captured":
            continue
        graph = (root / str(i) / "g.json").read_bytes()
        profile = json.dumps(rec["profile"], separators=(",", ":")).encode()
        common = digest((root / str(i) / "common.mlir").read_bytes())
        if (
            digest(graph) != rec["graph_sha256"]
            or digest(profile) != rec["profile_sha256"]
            or common != rec["common"]
            or common != json.loads(graph)["source_sha256"]
        ):
            raise ValueError(f"capture content changed for {i}")


def match(item, rec, profile="profile_sha256"):
    if not rec or rec["phase"] != "captured":
        return False
    return all(
        item.get(field) and item[field] == rec.get(field)
        for field in ("source", "fn", "module", "common", "graph_sha256")
    ) and (item.get(profile) and item[profile] == rec.get("profile_sha256"))


def collect_proofs(files, entries):
    result = {}
    failure = {}
    rejected = Counter()
    for file in files:
        for i, row in index(read(file), "i", int).items():
            rec = entries.get(i)
            if not match(row, rec):
                rejected[row["phase"]] += 1
                continue
            if row["phase"] == "ok":
                if (
                    row.get("verification") != "valid"
                    or not row.get("cpp")
                    or not row.get("schedule")
                ):
                    raise ValueError(f"incomplete verification {file}#{i}")
                result[i] = row
            elif row.get("schedule") and row["phase"] in (
                "verify",
                "eject",
                "serialized",
            ):
                if result.get(i, {}).get("phase") != "ok":
                    result[i] = row
            else:
                failure[i] = row
    return failure | result, rejected


def public_trials(files):
    # Latest attempt for each exact key wins, including a new failure.
    attempts = {}
    for file in files:
        records = [r for r in read(file) if r["route"] == "agent"]
        for key, row in index(records, "key").items():
            valid = (
                row["phase"] == "passed"
                and len({t["seed"] for t in row["trials"]}) >= 2
                and all(t["launches"] > 0 and t.get("max_abs") for t in row["trials"])
            )
            attempts[key] = dict(row, valid=valid, run=file.parent.parent.name)
    return attempts


def suite_info(tests):
    return dict(
        keys=len(tests),
        passed=sum(row["valid"] for row in tests.values()),
        trials=sum(len(row["trials"]) for row in tests.values() if row["valid"]),
        launches=sum(
            t["launches"]
            for row in tests.values()
            if row["valid"]
            for t in row["trials"]
        ),
    )


# Only these kernels are registered through bind_converged. The FP32 path
# in the same module does not use the CANN > 9.0.0 dispatch check.
_CONVERGED_CONV2D = {
    "pack_weights_taps_co_ci",
    "_pack_weight_slice_co_ci",
    "core1_pack_weights_co_ci",
    "core3_pack_weights_co_ci",
    "core4_pack_weights_k64_64_32",
    "raw_pack_weights_tap_co_ci",
    "raw_pack_weights_k64_64_32",
    "core1_pack_row_128_flat",
    "core1_nhwc_wxt_rows4_preload_dot",
    "core2_pad1_nchw",
    "core2_nchw_flat_bm256_dot",
    "core2_unpad_slots_to_29x29",
    "core3_write_split_bank_row",
    "core3_pack_split_direct_bank",
    "core3_parity_bank_wx_aic_dot",
    "core4_pack_4rows_1024_flat",
    "core4_read_w64_s2",
    "core4_read_w32",
    "core4_wxt_m128_rows4_k64_64_32_batch_dot",
    "core5_pad_nchw_row_xw32",
    "core5_pad_nchw_two_rows_xw32",
    "core5_nchw_flat_bm256_dot",
    "core5_unpad_nchw_w32_to_w24",
}


def guard(fn, features):
    # A guarded entry still appears in the raw totals and in the per-ID list.
    # Never grant its status to the caller or to the alternative implementation.
    key = fn["file"], fn["symbol"]
    if key[0] in (
        "deprecated/moe_align_block_size.py",
        "runtime/backend/_ascend/deprecated/moe_align_block_size.py",
    ) and key[1] in (
        "moe_align_block_size_tle_atomic_fused_coop",
        "moe_align_block_size_tle_cluster_fused",
    ):
        # Both callers explicitly require topk_ids.is_cuda. The four
        # ordinary NPU stages remain in the graph and need real proofs.
        return "cuda_mesh"
    if (
        features.get("converged_conv2d") is False
        and key[0] == "runtime/backend/_ascend/ops/conv2d.py"
        and key[1] in _CONVERGED_CONV2D
    ):
        return "requires_converged_conv2d"
    if (
        features.get("support_fp64") is False
        and key[0] == "ops/_linalg_det.py"
        and key[1] in ("_det_backward_lu_128", "_det_backward_singular_128")
    ):
        return "requires_fp64"
    return {
        ("ops/bmm_w8a8_fp8.py", "_bmm_w8a8_fp8_hopper_tma"): "cuda_hopper",
        ("ops/group_gemm.py", "grouped_mm_tma_kernel"): "cuda_tma",
        ("ops/group_gemm.py", "grouped_gemm_tma_kernel"): "cuda_tma",
        ("ops/grouped_mm_backward.py", "_dmat1_tma_kernel"): "cuda_tma",
        ("ops/mm.py", "_cluster_remote_gemm_kernel"): "cuda_cluster",
        ("ops/ctc_loss.py", "_debug_barrier"): "conditional_fallback",
        ("ops/igammac_.py", "lgamma"): "decorator_stub",
        ("utils/random_utils.py", "uint_to_uniform_float"): "conditional_fallback",
    }.get(key, "")


def link_devices(paths, entries, arch):
    linked = {}
    for path in paths:
        for i, row in index(read(path), "i", int).items():
            if not match(row, entries.get(i)):
                continue
            if (
                row["phase"] != "passed"
                or not row.get("library")
                or row.get("architecture") != arch
                or row.get("guard", 0) < 1
                or not row.get("cpp")
                or not row.get("schedule")
                or len({t["seed"] for t in row["trials"]}) < 2
            ):
                raise ValueError(f"missing device proof {path}#{i}")
            linked[i] = row
    return linked


def invert(data):
    result = defaultdict(set)
    for name, item in data.items():
        for i in map(int, codes(item["jit_indices"])):
            result[i].add(name)
    return result


def evidence(args, catalog, pointwise, entries, census, reach, stock):
    proofs, unlinked = collect_proofs(args.proofs, entries)
    arch = census["device"]
    device = link_devices(args.device, entries, arch)
    active, normal = invert(reach), invert(stock)
    if not set(active).union(normal) <= set(range(len(catalog))):
        raise ValueError("invalid call graph index")
    evidence = []
    for i, fn in enumerate(catalog):
        capture = pointwise[i] if fn["dynamic"] else entries[i]
        if fn["dynamic"]:
            if (
                int(capture["seeds"]) < 2
                or int(capture["guards"]) < 1
                or capture["arch"] != arch
                or not all(
                    capture.get(k)
                    for k in ("schedule", "cpp", "library", "common", "graph_sha256")
                )
            ):
                raise ValueError(f"missing pointwise audit {i}")
            proof = capture
            stage = "ok"
            trials = int(capture["seeds"])
            library = capture["library"]
            tested = True
            error = ""
        else:
            proof = proofs.get(i, {})
            stage = proof.get("phase", capture["phase"])
            trials = len(device.get(i, {}).get("trials", []))
            library = device.get(i, {}).get("library", "")
            tested = bool(
                trials
                and proof.get("cpp") == device[i]["cpp"]
                and proof.get("schedule") == device[i]["schedule"]
            )
            error = proof.get("error", capture.get("error", ""))
        evidence.append(
            dict(
                i=i,
                module=fn["file"],
                line=fn["line"],
                function=fn["symbol"],
                dynamic=int(fn["dynamic"]),
                role=capture.get("role", "pointwise" if fn["dynamic"] else "kernel"),
                active_ids=join(active[i]),
                stock_ids=join(normal[i]),
                guard=guard(fn, census.get("features", {})),
                stage=stage,
                captured=int(
                    bool(capture.get("common"))
                    and (fn["dynamic"] or capture["phase"] == "captured")
                ),
                serialized=int(bool(proof.get("schedule"))),
                strict=int(stage == "ok"),
                device_trials=trials,
                device_matches_proof=int(tested),
                source=capture["source"],
                common=capture.get("common", ""),
                graph=capture.get("graph_sha256", ""),
                profile=capture.get("profile_sha256", ""),
                schedule=proof.get("schedule", ""),
                cpp=proof.get("cpp", ""),
                library=library,
                detail=" ".join(str(error).split())[:380],
            )
        )
    return evidence, unlinked


def primitive_records(inventory, definitions, proofs):
    """Count enclosing JIT definitions, including helper specializations.

    An AST call may be guarded by constexprs, inlined or optimized away.
    Preserve all member indices so a consumer can verify the exact branch
    and dtype in Common IR before claiming execution of a primitive.
    """
    lookup = index(proofs, "i", int)
    members = defaultdict(set)
    observed = Counter()
    for i, kernel in enumerate(inventory):
        if (
            lookup[i]["function"] != kernel["symbol"]
            or lookup[i]["module"] != kernel["file"]
        ):
            raise ValueError("primitive inventory order changed")
        observed.update(kernel["calls"])
        for name in kernel["calls"]:
            members[name].add(i)
    if set(members) != set(index(definitions, "name")):
        raise ValueError("unclassified primitive")
    for definition in definitions:
        name = definition["name"]
        all_members = members[name]
        if len(all_members) != int(definition["kernels"]) or observed[name] != int(
            definition["calls"]
        ):
            raise ValueError(f"primitive membership changed for {name}")
        row = dict(definition)
        for prefix, scope in (
            ("all", None),
            ("active", "active_ids"),
            ("stock", "stock_ids"),
        ):
            subset = {
                i
                for i in all_members
                if scope is None or (lookup[i][scope] and not lookup[i]["guard"])
            }
            row[prefix + "_kernels"] = len(subset)
            for stage in ("captured", "serialized", "strict", "device_matches_proof"):
                row[prefix + "_" + stage] = sum(lookup[i][stage] for i in subset)
            row[prefix + "_pending"] = join(
                i for i in subset if not lookup[i]["strict"]
            )
        row["indices"] = join(all_members)
        row["guards"] = join(
            lookup[i]["guard"] for i in all_members if lookup[i]["guard"]
        )
        yield row


def primitive_summary(records):
    result = {}
    for scope in ("all", "active", "stock"):
        subset = [r for r in records if r[scope + "_kernels"]]
        result[scope] = dict(
            kinds=len(subset),
            any_serialized=sum(bool(r[scope + "_serialized"]) for r in subset),
            any_strict=sum(bool(r[scope + "_strict"]) for r in subset),
            all_strict=sum(not r[scope + "_pending"] for r in subset),
            any_matching_device=sum(
                bool(r[scope + "_device_matches_proof"]) for r in subset
            ),
        )
    return result


def op_records(catalog, reach, stock, proofs, tests):
    for name, item in catalog.items():
        selected = reach[name]
        active = {int(i) for i in codes(selected["jit_indices"])}
        raw = {int(i) for i in codes(stock[name]["jit_indices"])}
        guarded = {i for i in active if proofs[i]["guard"]}
        target = active - guarded
        passed = {i for i in active if proofs[i]["strict"]}
        serialized = {i for i in active if proofs[i]["serialized"]}
        device = {i for i in active if proofs[i]["device_matches_proof"]}
        keys = codes(item["registered"])
        checked = {key for key in keys if tests.get(key, {}).get("valid")}
        if keys != codes(selected["registered"]):
            raise ValueError(f"registry changed for {name}")
        yield dict(
            id=name,
            category=item["kind"],
            schema=item["for"],
            available=item["runtime_schema"],
            registered=join(keys),
            selection=selected["selection"],
            route=category(name, selected),
            stock_route=category(name, stock[name]),
            generators=selected.get("generators", ""),
            entries=selected["entries"],
            generic=item["generic"],
            ascend=item["ascend"],
            adapted=item["tle_sources"],
            jit=join(active),
            stock=join(raw),
            adapter_jits=selected["adapter_jits"],
            primitives=selected["primitives"],
            jit_total=len(active),
            serialized=len(serialized),
            strict=len(passed),
            matched_device=len(device),
            conditional=join(guarded),
            pending_strict=join(target - passed),
            pending_serialization=join(target - serialized),
            tested_keys=join(checked),
            untested_keys=join(keys - checked),
            hints=selected["hints"],
            no_jit_observed=int(not active and not selected["adapter_jits"]),
        )


def alias_records(catalog, census, tests):
    """Match live Python objects without moving coverage between ATen overloads."""
    exports = defaultdict(list)
    public = census["public"]
    for entry in census["attempts"]:
        if not entry["registered"]:
            continue
        for identity in ("same_export", "same_implementation"):
            for name in entry.get(identity, []):
                # Verify identity metadata against the entry recorded prior
                # to enable(). Closures need the object comparison as well.
                if name not in public or any(
                    entry[k] != public[name][k] for k in ("source", "line", "code_path")
                ):
                    raise ValueError(f"changed export {name}")
                exports[name].append((identity, entry))

    for key, spec in catalog.items():
        exact = codes(spec["registered"])
        for name in sorted({key} | codes(spec["aliases"])):
            for identity, entry in exports[name]:
                if entry["key"] in exact:
                    continue
                yield dict(
                    id=key,
                    declared=spec["for"],
                    lookup="id" if name == key else "related_name",
                    export=name,
                    identity=identity,
                    other_key=entry["key"],
                    schema_present=int(bool(entry.get("schema"))),
                    other_key_tested=int(
                        bool(tests.get(entry["key"], {}).get("valid"))
                    ),
                    file=entry["source"],
                    line=entry["line"],
                    implementation=entry["code_path"],
                )


def schema_records(census, tests, catalog):
    registered = {row["key"] for row in census["attempts"] if row["registered"]}
    known = {row["key"]: row for row in census["attempts"] if row["registered"]}
    reverse = defaultdict(set)
    for name, row in catalog.items():
        for key in codes(row["registered"]):
            reverse[key].add(name)
    if set(reverse) - registered:
        raise ValueError("stale registry")
    for key in sorted(registered | set(tests)):
        entry = tests.get(key, {})
        trials = entry.get("trials", [])
        yield dict(
            key=key,
            registered=int(key in registered),
            schema_present=int(bool(known.get(key, {}).get("schema"))),
            explicit_adapter=int(bool(known.get(key, {}).get("routed"))),
            ids=join(reverse[key]),
            tested=int(entry.get("valid", False)),
            latest=entry.get("phase", "unmeasured"),
            run=entry.get("run", ""),
            trials=len(trials),
            seeds=join(t["seed"] for t in trials),
            launches=sum(t["launches"] for t in trials),
            error=entry.get("error", "")[:240],
        )


def attribute(root, path, tests, schemata, operators):
    """Join exact overloads, not function-name guesses, to validated launches."""
    from audit_launches import link

    definitions = read(path)
    adapters = {(r["file"], r["symbol"], r["line"]): r for r in definitions}
    if len(adapters) != len(definitions):
        raise ValueError("duplicate adapter identity")
    events, coverage, missing = link(root, tests, adapters)
    if missing:
        raise ValueError(f"source not attributable: {sorted(missing)}")
    by_key = defaultdict(list)
    for event in events:
        by_key[event["key"]].append(event)

    def annotate(row, keys):
        evidence = [e for k in keys for e in by_key[k]]
        row.update(
            launch_sites=join(e["kernel"] for e in evidence),
            invoked_bodies=join(e["body"] for e in evidence if e["body"]),
            generated_launch=int(
                any(e["kernel"].startswith("generated/") for e in evidence)
            ),
            launch_count=sum(e["launches"] for e in evidence),
            libraries=len({e["so"] for e in evidence}),
        )

    for row in schemata:
        annotate(row, {row["key"]})
        if row["tested"] and (
            not row["registered"]
            or not row["schema_present"]
            or row["launch_count"] != row["launches"]
        ):
            raise ValueError(f"unregistered or incomplete launch evidence {row['key']}")
    for row in operators:
        annotate(row, codes(row["tested_keys"]))
    return events, coverage


def rollup(items):
    return dict(
        total=len(items),
        stages=Counter(v["stage"] for v in items),
        **{
            k: sum(v[k] for v in items)
            for k in (
                "captured",
                "serialized",
                "strict",
                "device_trials",
                "device_matches_proof",
            )
        },
    )


def run(args):
    census = read(args.census)
    if census["route"] != "agent" or census["count"] != 1:
        raise ValueError("expected a single-device Agent IR census")
    meta = read(args.catalog / "summary.json")
    inventory = read(args.catalog / "kernels.json")
    catalog = index(rows(args.catalog / "operators.csv"), "id")
    reach = index(rows(args.active), "id")
    stock = index(rows(args.stock), "id")
    if (
        set(reach) != set(catalog)
        or set(stock) != set(catalog)
        or len(catalog) != meta["catalog_ids"]
    ):
        raise ValueError("incomplete catalog join")
    pointwise = index(rows(args.pointwise), "catalog_index", int)
    entries = index(read(args.captures), "i", int)
    sources = checked_sources(
        args.root / "src" / "flag_gems", inventory, pointwise, entries
    )
    check_capture(args.captures.parent, entries)
    proof, unlinked = evidence(
        args, inventory, pointwise, entries, census, reach, stock
    )
    features = list(
        primitive_records(inventory, rows(args.catalog / "primitives.csv"), proof)
    )
    tests = public_trials(args.public)
    operators = list(op_records(catalog, reach, stock, proof, tests))
    schemata = list(schema_records(census, tests, catalog))
    aliases = list(alias_records(catalog, census, tests))
    active = [v for v in proof if v["active_ids"]]
    primary = [v for v in active if not v["guard"]]
    native = [v for v in proof if v["stock_ids"]]
    union = [v for v in proof if v["active_ids"] or v["stock_ids"]]
    events, coverage = [], []
    if args.adapters:
        events, coverage = attribute(
            args.root / "src/flag_gems", args.adapters, tests, schemata, operators
        )
    status = dict(
        device=census["device"],
        features=census.get("features", {}),
        source_files_with_jit=sources,
        ids=len(operators),
        selection=Counter(r["selection"] for r in operators),
        schema_ids=sum(bool(r["available"]) for r in operators),
        registered_ids=sum(bool(r["registered"]) for r in operators),
        registered_keys=sum(r["registered"] for r in schemata),
        callable_keys=sum(r["schema_present"] for r in schemata),
        export_relations=Counter(r["identity"] for r in aliases),
        adapted_keys=sum(r["explicit_adapter"] for r in schemata),
        tested_adapted_keys=sum(r["explicit_adapter"] * r["tested"] for r in schemata),
        public_adapter_evidence=Counter(item["status"] for item in coverage),
        public_libraries=len({e["so"] for e in events}),
        selection_paths=Counter(r["route"] for r in operators),
        stock_paths=Counter(r["stock_route"] for r in operators),
        ids_with_generators=sum(bool(r["generators"]) for r in operators),
        ids_with_tested_key=sum(bool(r["tested_keys"]) for r in operators),
        ids_with_upstream_jit=sum(bool(r["jit_total"]) for r in operators),
        ids_with_pending_conversion=sum(
            bool(r["pending_serialization"]) for r in operators
        ),
        ids_with_pending_proof=sum(bool(r["pending_strict"]) for r in operators),
        no_jit_observed=sum(r["no_jit_observed"] for r in operators),
        all_jits=rollup(proof),
        reachable=rollup(active),
        reachable_without_guards=rollup(primary),
        stock=rollup(native),
        stock_without_guards=rollup([v for v in native if not v["guard"]]),
        union=rollup(union),
        union_without_guards=rollup([v for v in union if not v["guard"]]),
        guards=Counter(v["guard"] for v in active if v["guard"]),
        public=suite_info(tests),
        unmatched_proofs=unlinked,
        primitive_kinds=meta["primitive_kinds"],
        enclosing_kernels=primitive_summary(features),
        catalog_hash=meta["catalog_sha256"],
    )
    paths = [
        args.census,
        args.catalog / "summary.json",
        args.catalog / "kernels.json",
        args.catalog / "operators.csv",
        args.catalog / "primitives.csv",
        args.active,
        args.stock,
        args.pointwise,
        args.captures,
        *args.proofs,
        *args.public,
        *args.device,
    ]
    if args.adapters:
        paths.append(args.adapters)
    status["inputs"] = [dict(name=str(p), sha256=digest(p.read_bytes())) for p in paths]
    root = args.output
    root.mkdir(exist_ok=False, parents=True)
    if args.adapters:
        write(root, "launches.csv", events)
        write(root, "adapters.csv", coverage)
    write(root, "jit.csv", proof)
    write(root, "primitives.csv", features)
    write(root, "operators.csv", operators)
    write(root, "schemas.csv", schemata)
    if aliases:
        write(root, "aliases.csv", aliases)
    (root / "summary.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "catalog",
        "census",
        "active",
        "stock",
        "pointwise",
        "captures",
        "output",
    ):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--proofs", nargs="+", type=Path, required=True)
    parser.add_argument("--device", nargs="+", type=Path, default=[])
    parser.add_argument("--public", nargs="+", type=Path, default=[])
    parser.add_argument(
        "--adapters",
        type=Path,
        help="Check all public launch receipts against adapters.json",
    )
    status = run(parser.parse_args())
    print(json.dumps({k: v for k, v in status.items() if k != "inputs"}, indent=2))
