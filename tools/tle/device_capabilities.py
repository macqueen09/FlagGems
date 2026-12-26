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

"""Probe framework prerequisites without invoking a FlagGems replacement."""

import argparse
import json
from pathlib import Path

import torch


def csr(device):
    crow = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    col = torch.tensor([0, 1], dtype=torch.int64, device=device)
    values = torch.tensor([1.0, 2.0], device=device)
    x = torch.sparse_csr_tensor(crow, col, values, size=(2, 2), device=device)
    for y, t in (
        (x.values(), values),
        (x.crow_indices(), crow),
        (x.col_indices(), col),
    ):
        torch.testing.assert_close(y.cpu(), t.cpu())
    if x.layout != torch.sparse_csr or x.device.type != device:
        raise AssertionError("unexpected sparse storage")


def run(output):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate one NPU")
    rows = {}
    csr("cpu")
    rows["csr_cpu"] = True
    rows["soc"] = torch.npu.get_device_name(torch.npu.current_device())
    rows["native"] = {
        op: {
            key: torch._C._dispatch_has_kernel_for_dispatch_key("aten::" + op, key)
            for key in ("PrivateUse1", "SparseCsrPrivateUse1")
        }
        for op in (
            "_nested_view_from_buffer",
            "_nested_view_from_buffer_copy",
            "sparse_sampled_addmm",
        )
    }
    try:
        csr("npu")
        torch.npu.synchronize()
    except (RuntimeError, NotImplementedError) as exc:
        if "5070" in str(exc):
            raise
        rows.update(
            csr_npu=False,
            error=type(exc).__name__,
            reason=str(exc).splitlines()[0][:400],
        )
    else:
        rows["csr_npu"] = True
    print(rows)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
