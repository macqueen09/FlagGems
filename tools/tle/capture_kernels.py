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

"""Compile one or two documented prototypes per non-pointwise JIT definition.

No NPU launches. Record the first unreachable stage separately for each entry.
The source loader exercises unwrapped top-level JIT bodies. The imported loader
instead uses the live FlagGems objects and may initialize the device on import.
"""

import argparse
import ast
import gc
import hashlib
import inspect
import json
import re
import subprocess
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path

from prototypes import constants, prototype, signatures


def _unwrap(module, name):
    import triton

    value = getattr(module, name)
    seen = set()
    while not isinstance(value, triton.runtime.JITFunction):
        if id(value) in seen:
            raise ValueError("cyclic JIT wrapper")
        seen.add(id(value))
        value = value.fn
    return value


def _reason(exc):
    messages = []
    while exc is not None and len(messages) < 4:
        messages.append(type(exc).__name__ + " " + str(exc).strip()[-480:])
        exc = exc.__cause__
    return re.sub("0x[0-9a-f]{8,}", "0x...", " | ".join(messages))[-900:]


def _replay(previous, record):
    """Restore a serialized specialization and check its source identity."""
    for field in ("i", "fn", "line", "module", "loader", "source"):
        if record[field] != previous.get(field):
            raise ValueError(f"cannot replay a different {field} for {record['i']}")

    def restore(value):
        if isinstance(value, list):
            return tuple(restore(item) for item in value)
        if isinstance(value, dict):
            return {k: restore(v) for k, v in value.items()}
        return value

    p = restore(previous["profile"])
    p["scalars"] = {int(k): v for k, v in p["scalars"].items()}
    return p


def _one(
    fn,
    kernel,
    info,
    record,
    dest,
    target,
    roles,
    fixture,
    previous=None,
    locations=False,
    no_stage_memory=False,
    initial=False,
):
    from triton.experimental.tle.agent.abi import specialize
    from triton.experimental.tle.agent.front import compile_module
    from triton.experimental.tle.agent.reader import capture

    def observe_initial(module):
        folder = dest / str(record["i"])
        folder.mkdir(exist_ok=True)
        raw = module.str_nodebug().encode()
        (folder / "initial.mlir").write_bytes(raw)
        record["initial_common"] = hashlib.sha256(raw).hexdigest()
        try:
            graph = json.dumps(capture(module, inspect_only=True)).encode()
        except Exception as exc:
            # Unsupported pre-inlining IR still has a complete printed artifact.
            record["initial_error"] = _reason(exc)
            return
        (folder / "initial.json").write_bytes(graph)
        record["initial_graph"] = hashlib.sha256(graph).hexdigest()

    for alt in ((True,) if previous else (False, True)):
        profile = (
            _replay(previous, record)
            if previous
            else prototype(fn, info, alt=alt, roles=roles, fixture=fixture)
        )
        record.update(profile=profile, phase="frontend")
        try:
            entry = kernel
            if (
                profile.get("tensor_inputs")
                or profile.get("static_inputs")
                or profile.get("pointer_tiles")
            ):
                from fixtures import wrapper

                entry = wrapper(fn, kernel, profile)
            module = compile_module(
                entry,
                profile["signature"],
                constants(profile),
                stage_memory=not no_stage_memory,
                target=target,
                agent_intrinsics=True,
                **({"observe_initial": observe_initial} if initial else {}),
            )
            break
        except Exception as exc:
            record["attempts"].append(dict(profile=profile, error=_reason(exc)))
            if alt:
                raise
    if previous and previous.get("common"):
        key = "control_common" if no_stage_memory else "replayed_common"
        record[key] = previous["common"]
    record["phase"] = "capture"
    folder = dest / str(record["i"])
    folder.mkdir(exist_ok=True)
    text = module.str_nodebug()
    (folder / "common.mlir").write_bytes(text.encode())
    if locations:
        debug = str(module).encode()
        (folder / "locations.mlir").write_bytes(debug)
        record["locations_sha256"] = hashlib.sha256(debug).hexdigest()
    record["staged"] = "tile.store_tensor " in text
    graph = capture(module)
    raw = json.dumps(graph).encode()
    (folder / "g.json").write_bytes(raw)
    record["graph_sha256"] = hashlib.sha256(raw).hexdigest()
    record["ops"] = sorted({o["name"] for o in graph["ops"]})
    record["phase"] = "abi"
    scalars = profile["scalars"]
    if any(op["name"] == "tt.return" and op["inputs"] for op in graph["ops"]):
        from triton.experimental.tle.agent.returns import expose

        record["role"] = "helper"
        graph = expose(graph)
        if graph["return_abi"]["inputs"] == "values":
            scalars = {}
    normalized, perm = specialize(
        graph,
        scalars,
        grid=profile.get("grid", (1, 1, 1)),
        descriptor=profile.get("descriptor"),
        storage_offsets=profile.get("storage_offsets"),
    )
    record.update(
        phase="captured",
        permutation=perm,
        parameters=len(normalized["args"]),
        common=graph["source_sha256"],
    )


def _worker(records, args):
    import source_jit
    from triton.backends.compiler import GPUTarget

    src = args.root / "src/flag_gems"
    target = GPUTarget("npu", args.arch, 0)
    extension = None
    if args.loader == "source":
        extension, _ = source_jit.load(src / "utils/triton_lang_extension.py")
    previous = None
    replay = {}
    if args.profiles:
        rows = json.loads(args.profiles.read_bytes())
        replay = {r["i"]: r for r in rows}
        if len(rows) != len(replay):
            raise ValueError("duplicate profile identity")
    for i, info in records:
        path, line, symbol = info["file"], info["line"], info["symbol"]
        report = args.output / f"{i}.json"
        (args.output / "current.txt").write_text(str(i), encoding="ascii")
        record = dict(
            i=i,
            module=path,
            line=line,
            fn=symbol,
            loader=args.loader,
            phase="import",
            attempts=[],
        )
        if args.no_stage_memory:
            record["stage_memory"] = False
        try:
            if previous != path:
                source = src / path
                tree = ast.parse(source.read_bytes(), filename=path)
                effects = signatures(tree)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                funcs = {
                    n.lineno: n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef)
                }
                if args.loader == "source":
                    mod, functions = source_jit.load(source, extension)
                else:
                    mod = import_module("flag_gems." + path[:-3].replace("/", "."))
                previous = path
            record["source"] = digest
            fn = funcs[line]
            if fn.name != symbol:
                raise ValueError("inventory and source lines differ")
            if args.loader == "source":
                kernel = functions.get(line)
                if kernel is None:
                    raise ValueError("definition is nested or conditional")
                if isinstance(kernel, BaseException):
                    raise kernel
            else:
                kernel = _unwrap(mod, symbol)
                original = kernel.fn
                if Path(inspect.getsourcefile(original)).resolve() != source.resolve():
                    raise ValueError("different imported module")
                if (
                    not min([line] + [d.lineno for d in fn.decorator_list])
                    <= original.__code__.co_firstlineno
                    <= line
                ):
                    raise ValueError("different imported definition")
            if args.profiles and i not in replay:
                raise ValueError(f"missing replay profile for {i}")
            _one(
                fn,
                kernel,
                info,
                record,
                args.output,
                target,
                effects.get(line),
                args.fixture,
                replay.get(i),
                locations=args.locations,
                no_stage_memory=args.no_stage_memory,
                initial=args.initial,
            )
            if (
                record.get("replayed_common")
                and record["replayed_common"] != record["common"]
            ):
                record["phase"] = "changed"
                record["error"] = "replayed Common IR differs from the supplied profile"
        except Exception as exc:
            record["error"] = _reason(exc)
        report.write_text(json.dumps(record), encoding="utf-8")
        if i % 25 == 0:
            gc.collect()


def run(args):
    records = json.loads(args.kernels.read_text(encoding="utf-8"))
    selected = set(args.select or ())
    if args.initial and not args.profiles:
        raise ValueError("--initial needs a fixed replay profile")
    if args.no_stage_memory and not args.profiles:
        raise ValueError("--no-stage-memory needs a staged replay profile")
    if args.profiles and not args.worker:
        profiles = json.loads(args.profiles.read_bytes())
        if args.no_stage_memory and not all(
            p.get("common") and p.get("stage_memory", True) for p in profiles
        ):
            raise ValueError("missing staged Common IR digest")
        candidates = {r["i"] for r in profiles}
        if len(candidates) != len(profiles):
            raise ValueError("duplicate profile identity")
        if selected - candidates:
            raise ValueError("selected kernels are missing replay profiles")
        selected = selected or candidates
        if not selected or any(
            i < 0 or i >= len(records) or records[i]["dynamic"] for i in selected
        ):
            raise ValueError("invalid replay selection")
    cases = [
        (i, v)
        for i, v in enumerate(records)
        if not v["dynamic"] and (not selected or i in selected)
    ]
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise ValueError("empty kernel selection")
    if args.worker:
        return _worker(cases, args)
    args.output.mkdir(exist_ok=False, parents=True)

    def group(part):
        cmd = [
            sys.executable,
            str(Path(__file__)),
            "--worker",
            *(["--locations"] if args.locations else []),
            *(["--no-stage-memory"] if args.no_stage_memory else []),
            *(["--initial"] if args.initial else []),
            "--root",
            str(args.root),
            "--kernels",
            str(args.kernels),
            "--output",
            str(args.output),
            "--loader",
            args.loader,
            "--arch",
            args.arch,
            "--fixture",
            args.fixture,
            "--select",
            *(str(i) for i, _ in part),
        ]
        if args.profiles:
            cmd.extend(["--profiles", str(args.profiles)])
        with (args.output / f"group-{part[0][0]}.log").open("ab") as log:
            try:
                result = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
                )
                reason = f"exit code {result.returncode}"
            except subprocess.TimeoutExpired:
                reason = "worker timeout"
        remaining = [
            (i, info) for i, info in part if not (args.output / f"{i}.json").exists()
        ]
        marker = args.output / "current.txt"
        if (
            remaining
            and marker.is_file()
            and marker.read_text(encoding="ascii") == str(remaining[0][0])
        ):
            i, info = remaining.pop(0)
            failure = dict(
                i=i,
                module=info["file"],
                line=info["line"],
                fn=info["symbol"],
                loader=args.loader,
                phase="worker",
                error=reason,
            )
            (args.output / f"{i}.json").write_text(
                json.dumps(failure), encoding="utf-8"
            )
            if remaining:
                group(remaining)
            return
        if len(remaining) > 1:
            half = len(remaining) // 2
            group(remaining[:half])
            group(remaining[half:])
        elif remaining:
            i, info = remaining[0]
            failure = dict(
                i=i,
                module=info["file"],
                line=info["line"],
                fn=info["symbol"],
                loader=args.loader,
                phase="worker",
                error=reason,
            )
            (args.output / f"{i}.json").write_text(
                json.dumps(failure), encoding="utf-8"
            )

    results = []
    for start in range(0, len(cases), args.group):
        part = cases[start : start + args.group]
        group(part)
        results.extend(
            json.loads((args.output / f"{i}.json").read_text(encoding="utf-8"))
            for i, _ in part
        )
        print(len(results), Counter(x["phase"] for x in results), flush=True)
    if args.no_stage_memory:
        for result in results:
            result["stage_memory"] = False
    (args.output / "data.json").write_text(
        json.dumps(results, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", default="Ascend910B4-1")
    parser.add_argument("--loader", choices=("source", "imported"), default="source")
    parser.add_argument(
        "--fixture", choices=("base", "compact", "typed"), default="base"
    )
    parser.add_argument("--select", type=int, nargs="+")
    parser.add_argument(
        "--profiles",
        type=Path,
        help="replay saved data.json specializations with matching source digests",
    )
    parser.add_argument("--group", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--locations",
        action="store_true",
        help="retain MLIR source locations for the optional call-site audit",
    )
    parser.add_argument(
        "--initial",
        action="store_true",
        help="save verified pre-optimization IR for staging audits",
    )
    parser.add_argument(
        "--no-stage-memory",
        action="store_true",
        help="replay --profiles with automatic TLE memory staging disabled for A/B comparison",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    run(parser.parse_args())
