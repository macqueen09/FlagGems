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


"""Capture one typed specialization per discovered scalar body, without launching.

This exercises the real decorated functions with synthetic prototype arguments.
A successful capture verifies only AST -> Common IR -> SSA. Run the separate
FlagTree checker for lowering, SDK validation and source generation.
"""

import argparse
import gc
import hashlib
import json
import traceback
from collections import Counter
from importlib import import_module
from pathlib import Path

import torch
from triton.experimental.tle.agent.front import compile_module
from triton.experimental.tle.agent.reader import capture

from flag_gems.runtime.backend._ascend.tle.execution import triton_type
from flag_gems.runtime.backend._ascend.tle.pointwise import specialize
from flag_gems.utils.type_utils import type_promotion


def _dtype(t):
    return "bool" if t == torch.bool else triton_type(t)


def _prototype(op, default):
    body = op._scalar_fn
    fx = op.fx
    profile, samples = [], []
    wide = default == torch.float64
    for i, name in enumerate(body.arg_names):
        formal = fx.input_type(i)
        if fx.is_tensor(i):
            dt = torch.bool if name in ("mask", "condition") else default
            if wide and (
                name == "n"
                or "integral_fp64" in body.__name__
                and name in ("other", "y")
            ):
                dt = torch.int32
            if name in ("shift", "count", "bits"):
                dt = torch.int32
            samples.append(torch.empty(1, dtype=dt))
            profile.append((True, _dtype(dt)))
        else:
            is_flag = (
                formal is bool
                or name.isupper()
                and name != "Y"
                or name
                in (
                    "wrap_exponent",
                    "log_input",
                    "full",
                    "complex_input",
                    "real_output",
                    "conjugated",
                    "equal_nan",
                    "use_rounded_log",
                )
            )
            is_integral = (
                formal is int
                or default == torch.int32
                or name in ("n", "count", "shift", "bits", "quant_min", "quant_max")
            )
            value = False if is_flag else 1 if is_integral else 1.25
            if wide and name == "bits":
                value = 0x3FF0000000000017
            if wide and name == "n":
                value = 7
            samples.append(value)
            profile.append((False, value))
    results = []
    for index in range(fx.num_outputs()):
        *positions, rule = fx.output_type(index)
        _, dtype = type_promotion(*(samples[i] for i in positions), type_promotion=rule)
        results.append("fp64" if wide else _dtype(dtype))
    return profile, results


def _high_cost(graph):
    # Bound per-program verifier replay for scalar CFGs and long recurrences.
    ops = graph["ops"]
    if len(ops) > 1000 or any(a["name"] == "tt.map_elementwise" for a in ops):
        return True
    literals = {
        op["outputs"][0]: op["attrs"]["value"]
        for op in ops
        if op["name"] == "arith.constant"
    }
    for op in ops:
        if op["name"] == "scf.for":
            limit = literals.get(op["inputs"][1])
            if isinstance(limit, int) and limit >= 128:
                return True
    return False


def _attempt(op, dtype, record, sample, folder, locations=False):
    record["phase"] = "profile"
    profile, results = _prototype(op, dtype)
    for width in ((8,) if dtype == torch.float64 else (64, 8)):
        fn, sig, kw = specialize(op._scalar_fn, profile, results, sample, width)
        record.update(
            phase="frontend",
            dt=_dtype(dtype),
            signature=sig,
            cfg=kw["CFG"],
            results=results,
            size=sample,
            width=width,
            blocks=(sample + width - 1) // width,
        )
        module = compile_module(fn, sig, kw, agent_intrinsics=True)
        record["phase"] = "capture"
        text = module.str_nodebug()
        (folder / "common.mlir").write_bytes(text.encode())
        if locations:
            debug = str(module).encode()
            (folder / "locations.mlir").write_bytes(debug)
            record["locations_sha256"] = hashlib.sha256(debug).hexdigest()
        graph = capture(module)
        if width == 64 and _high_cost(graph):
            continue
        raw = json.dumps(graph).encode()
        (folder / "g.json").write_bytes(raw)
        record.update(
            common=graph["source_sha256"], graph_sha256=hashlib.sha256(raw).hexdigest()
        )
        record.update(
            phase="captured",
            ops=sorted({a["name"] for a in graph["ops"]}),
            fp64=any("f64" in t for t in graph["types"].values()),
        )
        return


def run(manifest, dest, sample, select=(), locations=False):
    records = []
    kernels = json.loads(manifest.read_text(encoding="utf-8"))
    cases = [k for k in kernels if k["dynamic"]]
    if not cases or sample <= 0:
        raise ValueError("empty body list or invalid sample length")
    dest.mkdir(exist_ok=True, parents=True)
    for i, info in enumerate(cases):
        if select and i not in select:
            continue
        path, symbol = info["file"], info["symbol"]
        folder = dest / str(i)
        folder.mkdir()
        record = dict(
            i=i, module=path, fn=symbol, line=info["line"], phase="import", attempts=[]
        )
        records.append(record)
        try:
            module = import_module("flag_gems." + path[:-3].replace("/", "."))
            record["source"] = hashlib.sha256(
                Path(module.__file__).read_bytes()
            ).hexdigest()
            op = getattr(module, symbol)
            record.update(
                args=op._scalar_fn.arg_names,
                mask=op.fx._is_tensor,
                outputs=op.fx.num_outputs(),
            )
            # Use the actual storage contract of double-only overloads. The
            # in-place float_power overloads have their own fp32 scalar bodies.
            wide = (
                "fp64" in symbol
                or symbol.startswith("float_power_")
                and symbol.endswith("_func")
                and symbol != "float_power_func"
            )
            types = [torch.float64] if wide else [torch.float32, torch.int32]
            if any(k in path for k in ("bitwise", "shift", "logical", "gcd")):
                types.reverse()
            for index, dtype in enumerate(types):
                try:
                    _attempt(op, dtype, record, sample, folder, locations)
                    break
                except Exception as exc:
                    record["attempts"].append(
                        dict(
                            dtype=str(dtype),
                            phase=record["phase"],
                            error=str(exc)[-300:],
                        )
                    )
                    if index == len(types) - 1 or record["phase"] == "capture":
                        raise
        except Exception as exc:
            (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            record.update(error=str(exc)[-480:])
        if len(records) % 25 == 0:
            print(len(records), Counter(x["phase"] for x in records))
            (dest / "data.json").write_text(
                json.dumps(records, indent=1), encoding="utf-8"
            )
            gc.collect()
    (dest / "data.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    print("total", len(records), Counter(r["phase"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=65)
    parser.add_argument("--select", type=int, nargs="*")
    parser.add_argument(
        "--locations",
        action="store_true",
        help="retain MLIR source locations for the optional call-site audit",
    )
    args = parser.parse_args()
    run(args.kernels, args.output, args.size, args.select, args.locations)
