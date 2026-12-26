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

"""Check registry implementations that require no generated Agent program.

Call the selected Python function directly. Compare views, not just tensor
values. Keep these records separate from successful Agent dispatches.
"""

import argparse
import json
import os
import traceback
from pathlib import Path

import torch

import flag_gems as fg
from flag_gems.runtime.backend._ascend.tle.execution import observe_launches, stats

METADATA = (
    "can_cast",
    "dim",
    "_has_compatible_shallow_copy_type",
    "_has_same_storage_numel",
    "is_same_size",
    "_shape_as_tensor",
    "sym_size.int",
    "_version",
)
VIEWS = (
    "adjoint",
    "atleast_1d",
    "atleast_1d.Sequence",
    "atleast_2d",
    "atleast_3d",
    "atleast_3d.Sequence",
    "matrix_H",
    "mH",
    "moveaxis.int",
    "moveaxis.intlist",
    "movedim.int",
    "movedim.intlist",
    "real",
    "squeeze",
    "squeeze.dim",
    "squeeze.dims",
    "squeeze_",
    "squeeze_.dim",
    "squeeze_.dims",
    "swapaxes",
    "swapaxes_",
    "swapdims",
    "swapdims_",
    "transpose_",
    "unflatten_dense_tensors",
)


def arguments(key, case, device):
    dense = torch.arange(40, dtype=torch.float32)
    if case and key in ("adjoint", "matrix_H", "mH", "real"):
        dense = torch.complex(dense, 2 - dense * 0.25)
    root = dense.to(device)
    x = root.as_strided((3, 4), (5, 1), 2)
    if case:
        x = x.T
    if key == "can_cast":
        args = (torch.float32, torch.int16) if case else (torch.int32, torch.float32)
    elif key == "_has_compatible_shallow_copy_type":
        args = x, root
    elif key in ("_has_same_storage_numel", "is_same_size"):
        args = (x, root[:12].clone()) if case else (x, x.T)
    elif key == "sym_size.int":
        args = x, -1
    elif key.startswith("atleast"):
        scalar = root[1]
        if key.endswith(".Sequence"):
            args = ([scalar, root[1:6], x] if case else [x, scalar],)
        else:
            args = (x if case else scalar,)
    elif key.startswith("squeeze"):
        z = x.unsqueeze(0).unsqueeze(2)
        if key.endswith(".dims"):
            args = z, [0, -2]
        elif key.endswith(".dim"):
            args = z, (1 if case else -2)
        else:
            args = (z,)
    elif key.startswith("move"):
        z = x.unsqueeze(1)
        args = (z, [2, 0], [0, 1]) if key.endswith("intlist") else (z, -1, 0)
    elif key.startswith("swap") or key == "transpose_":
        args = x, 0, -1
    elif key == "unflatten_dense_tensors":
        args = root[3:15], [x[:2, :2], root[:8]]
    else:
        args = (x,)
    return root, args


def layout(value, base):
    return dict(
        shape=list(value.shape),
        stride=list(value.stride()),
        offset=value.storage_offset(),
        conjugate=value.is_conj(),
        dtype=str(value.dtype),
        aliases=value.untyped_storage().data_ptr() == base.untyped_storage().data_ptr(),
    )


def check(got, want, actual, expected, key):
    if isinstance(want, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(want):
            raise AssertionError("different sequence layout")
        return [check(a, b, actual, expected, key) for a, b in zip(got, want)]
    if not isinstance(want, torch.Tensor):
        if type(got) is not type(want) or got != want:
            raise AssertionError(f"metadata {got} != {want}")
        return got
    target = "cpu" if key == "_shape_as_tensor" else "npu"
    if got.device.type != target:
        raise AssertionError(f"result on {got.device} instead of {target}")
    left, right = layout(got, actual), layout(want, expected)
    if left != right:
        raise AssertionError(f"layout mismatch {left} != {right}")
    torch.testing.assert_close(
        got.resolve_conj().cpu(), want.resolve_conj(), atol=0, rtol=0
    )
    return left


def trial(key, fn, case):
    cpu, args = arguments(key, case, "cpu")
    npu, params = arguments(key, case, "npu")
    name, _, overload = key.partition(".")
    schema = getattr(getattr(torch.ops.aten, name), overload or "default")
    before = (cpu._version, npu._version)
    want = schema(*args)
    previous = stats()
    with observe_launches() as events:
        got = fn(*params)
        torch.npu.synchronize()
    after = stats()
    if events or any(
        after.get(k, 0) != previous.get(k, 0) for k in ("agent_launch", "tle_launch")
    ):
        raise AssertionError("unexpected accelerator kernel on a view-only entry")
    delta = cpu._version - before[0]
    if npu._version - before[1] != delta:
        raise AssertionError("different in-place version change")
    result = check(got, want, npu, cpu, key)
    if name.endswith("_") and got is not params[0]:
        raise AssertionError("in-place call lost identity")
    torch.testing.assert_close(npu.cpu(), cpu, atol=0, rtol=0)
    return dict(case=case, result=result, version_delta=delta, agent_launches=0)


def run(args):
    if (
        torch.npu.device_count() != 1
        or fg.vendor_name != "ascend"
        or os.getenv("FLAGGEMS_TLE_ROUTE") != "agent"
    ):
        raise RuntimeError("select one idle Ascend device and enable the Agent route")
    if len(set(args.select)) != len(args.select):
        raise ValueError("duplicate keys")
    args.output.mkdir(exist_ok=False, parents=True)
    functions = {r[0]: r[1] for r in fg._FULL_CONFIG}
    results = []
    for key in args.select:
        row = dict(
            key=key,
            kind="view" if key in VIEWS else "metadata",
            phase="running",
            cases=[],
        )
        results.append(row)
        try:
            fn = functions[key]
            row["implementation"] = fn.__module__ + "." + fn.__qualname__
            for case in (0, 1):
                row["cases"].append(trial(key, fn, case))
            row["phase"] = "passed"
        except Exception as exc:
            row.update(phase="failed", error=str(exc)[-480:])
            (args.output / (key + ".err")).write_text(
                traceback.format_exc(), encoding="utf8"
            )
            if "5070" in str(exc):
                raise
        (args.output / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8"
        )
        print(key, row["phase"], row.get("error", "")[:120], flush=True)
    return all(r["phase"] == "passed" for r in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--select", nargs="+", choices=VIEWS + METADATA, default=VIEWS + METADATA
    )
    raise SystemExit(0 if run(parser.parse_args()) else 1)
