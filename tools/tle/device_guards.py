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

"""Check hardware and API assumptions behind the Ascend coverage exclusions.

Keep the raw JIT rows even when the selected profile cannot call them.
A changed capability or a local fallback calls for a fresh coverage review.
"""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton.language as tl

import flag_gems as fg
from flag_gems.runtime.backend._ascend.ops.conv2d import supports_converged_conv2d
from flag_gems.utils import random_utils, triton_lang_helper
from flag_gems.utils.device_info import get_device_capability


def selected(value):
    original = getattr(value, "fn", value)
    return {
        "module": getattr(original, "__module__", None),
        "name": getattr(original, "__name__", type(original).__name__),
    }


def probe():
    if fg.vendor_name != "ascend" or torch.npu.device_count() != 1:
        raise RuntimeError("use one isolated Ascend device")
    device = fg.runtime.device
    x = torch.empty((2, 2), device="npu", dtype=torch.float16)

    def mod(name):
        return import_module("flag_gems.ops." + name)

    ctc = mod("ctc_loss")
    special = mod("igammac_")
    grouped = mod("group_gemm")
    mm = mod("mm")
    symbols = {
        "utils/random_utils.py:uint_to_uniform_float": (
            random_utils.uint_to_uniform_float,
            getattr(tl, "uint_to_uniform_float", None),
        ),
        "ops/ctc_loss.py:_debug_barrier": (
            ctc._debug_barrier,
            getattr(tl, "debug_barrier", None),
        ),
        "ops/igammac_.py:lgamma": (
            special.lgamma,
            getattr(triton_lang_helper.tl_extra_shim, "lgamma", None),
        ),
    }
    capability = tuple(get_device_capability())
    return dict(
        vendor=fg.vendor_name,
        model=torch.npu.get_device_name(),
        tensor_device=x.device.type,
        capability=capability,
        support_fp64=bool(device.support_fp64),
        support_fp8=bool(device.support_fp8),
        converged_conv2d=bool(supports_converged_conv2d()),
        cuda_mesh=bool(x.is_cuda),
        cuda_cluster=bool(mm.cluster_remote_mm_scenario(x, x, x, 4096, 4096, 4096)),
        cuda_hopper=device.vendor_name == "nvidia",
        cuda_tma=bool(grouped.supports_tma()),
        grouped_backward_allows_tma=x.device.type != "npu",
        bindings={
            name: dict(**selected(obj), external=obj is other and other is not None)
            for name, (obj, other) in symbols.items()
        },
    )


def review(info):
    expected_off = (
        "support_fp64",
        "converged_conv2d",
        "cuda_mesh",
        "cuda_cluster",
        "cuda_hopper",
        "cuda_tma",
        "grouped_backward_allows_tma",
    )
    changed = [k for k in expected_off if info[k]]
    changed.extend(k for k, v in info["bindings"].items() if not v["external"])
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = probe()
    data["review"] = review(data)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    print(data)
    if data["review"]:
        raise SystemExit(
            "Re-evaluate these exclusions before using the recorded coverage scope"
        )
