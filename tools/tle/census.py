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

"""Record the *selected* implementations on an Ascend system, in a disposable process.

Run before enable()/use_gems(). It changes the dispatch table of this process
only. Record success after lib.impl returns, not via all_registered_ops(),
which also counts attempts that subsequently raised.
"""

import argparse
import inspect
import json
import os
import sys
from pathlib import Path


def bound_functions(fn):
    """Keep function locations from factory closures, never argument values."""
    if not inspect.isfunction(fn):
        return []
    locations = set()
    pending = [fn]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for cell in current.__closure__ or ():
            try:
                bound = cell.cell_contents
            except ValueError:
                continue
            if type(bound).__name__ == "PointwiseDynamicFunction":
                bound = bound._scalar_fn
            if type(bound).__name__ == "JITFunction":
                bound = bound.fn
            if not inspect.isfunction(bound):
                continue
            code = bound.__code__
            _, marker, file = code.co_filename.replace("\\", "/").partition(
                "/flag_gems/"
            )
            if marker:
                locations.add(
                    (
                        file,
                        getattr(code, "co_qualname", bound.__qualname__),
                        code.co_firstlineno,
                    )
                )
                pending.append(bound)
    return sorted(locations)


def describe(fn):
    selected = getattr(fn, "_tle_implementation", fn)
    original = inspect.unwrap(selected)
    src = inspect.getsourcefile(original) if inspect.isfunction(original) else None
    callbacks = []
    if inspect.isfunction(original) and src and src.endswith("_foreach_binary.py"):
        # Factory wrappers rewrite __name__ and __qualname__. Inspect their
        # code position and resolve only the explicitly selected callback.
        name = inspect.getclosurevars(original).nonlocals.get("name")
        spec = original.__globals__.get("BINARY_OPS", {}).get(name)
        if spec is not None and getattr(spec.fn, "__name__", None):
            callbacks.append(spec.fn.__name__)
    return {
        "callable": getattr(fn, "__name__", type(fn).__name__),
        "qualname": getattr(original, "__qualname__", ""),
        "code_path": getattr(getattr(original, "__code__", None), "co_qualname", ""),
        "callbacks": callbacks,
        "bound_functions": bound_functions(original),
        "implementation": getattr(original, "__name__", type(selected).__name__),
        "line": (
            original.__code__.co_firstlineno if inspect.isfunction(original) else None
        ),
        "routed": selected is not fn,
        "module": getattr(original, "__module__", ""),
        "source": src.replace("\\", "/").partition("/flag_gems/")[-1] if src else "",
    }


def export_names(active, exports):
    """Test object identity while the module is live, including routed wrappers.

    Factories often return closures with identical locations and different
    captures. Never infer object identity from the shared code location.
    """
    selected = getattr(active, "_tle_implementation", active)
    exact, routed = [], []
    for name, fn in exports.items():
        if fn is active:
            exact.append(name)
        elif getattr(fn, "_tle_implementation", fn) is selected:
            routed.append(name)
    return dict(same_export=sorted(exact), same_implementation=sorted(routed))


def collect():
    import torch
    import torch_npu  # noqa: F401
    import triton

    import flag_gems as fg
    from flag_gems.runtime.op_registrar import GeneralOpRegistrar

    if fg.vendor_name != "ascend":
        raise ValueError("run the census on Ascend")
    from flag_gems.runtime.backend._ascend.ops.conv2d import supports_converged_conv2d

    features = {
        name: bool(getattr(fg.runtime.device, name))
        for name in ("support_fp64", "support_fp8")
        if hasattr(fg.runtime.device, name)
    }
    features["converged_conv2d"] = bool(supports_converged_conv2d())
    attempts = []
    exports = {
        k: v
        for k, v in vars(fg).items()
        if not k.startswith("__") and inspect.isfunction(v)
    }
    public = {name: describe(fn) for name, fn in exports.items()}

    class Census(GeneralOpRegistrar):
        def register_impl(self, key, fn, extra_dispatch_keys=()):
            active, _ = self._resolve_dispatch_impls(fn, extra_dispatch_keys)
            record = dict(key=key, **describe(active), **export_names(active, exports))
            name, _, suffix = key.partition(".")
            try:
                record["schema"] = str(
                    getattr(getattr(torch.ops.aten, name), suffix or "default")._schema
                )
            except AttributeError:
                record["schema"] = None
            try:
                super().register_impl(key, fn, extra_dispatch_keys)
            except Exception as error:
                record.update(registered=False, error=str(error))
            else:
                record["registered"] = True
            attempts.append(record)

    full = [dict(key=row[0], **describe(row[1])) for row in fg._FULL_CONFIG]
    fg.enable(registrar=Census)
    reg = fg.current_work_registrar
    return {
        "python": sys.version,
        "route": os.environ.get("FLAGGEMS_TLE_ROUTE", "off"),
        "public": public,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "triton_path": triton.__file__,
        "flag_gems_path": fg.__file__,
        "device": torch.npu.get_device_name(),
        "count": torch.npu.device_count(),
        "features": features,
        "exclude": sorted(set(reg.exclude_ops)),
        "full_config": full,
        "attempts": attempts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = collect()
    args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(
        "full",
        len(data["full_config"]),
        "attempts",
        len(data["attempts"]),
        "success",
        sum(row["registered"] for row in data["attempts"]),
    )
