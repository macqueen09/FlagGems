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

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.chunk_gated_delta_rule_fwd,
    pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend FLA kernels"),
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_chunk_gate_accumulator_dtype(dtype):
    from flag_gems.runtime.backend._ascend.fla.cumsum import chunk_local_cumsum

    g = torch.randn(2, 128, 4, generator=torch.Generator().manual_seed(0)).to(dtype)
    expected = g.float().reshape(2, 2, 64, 4).cumsum(2).reshape_as(g)
    result = chunk_local_cumsum(g.to(flag_gems.device), chunk_size=64)
    torch.testing.assert_close(result.cpu(), expected, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("width,packed", [(64, False), (128, False), (64, True)])
@pytest.mark.parametrize("stage", ["state", "output"])
def test_chunk_state_and_output_gates(width, packed, stage):
    from flag_gems.runtime.backend._ascend.fla.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
    )
    from flag_gems.runtime.backend._ascend.fla.chunk_o import chunk_fwd_o

    device = flag_gems.device
    b, t, heads = 2, 128, 4
    layout = (1, b * t, heads) if packed else (b, t, heads)
    cu = torch.tensor([0, t, 2 * t], device=device) if packed else None
    rng = torch.Generator().manual_seed(41)
    start = torch.randn(b, heads, width, width, generator=rng).half()
    values = torch.randn(*layout, width, generator=rng).half()
    # Zero keys and weights isolate gate decay at each chunk boundary.
    rate = -torch.arange(1, b * heads + 1).float().reshape(b, 1, heads) / 512
    time = torch.arange(t) + 1
    gates = (rate * ((time - 1) % 64 + 1)[:, None]).reshape(layout)
    zeros = torch.zeros_like(values, device=device)
    decay = rate[:, 0, :, None, None]
    midway = start.float() * (64 * decay).exp()
    expected = torch.stack([start.float(), midway], dim=1).half()
    expected = expected.reshape(layout[0], -1, heads, width, width)
    if stage == "state":
        state, new_values, final = chunk_gated_delta_rule_fwd_h(
            k=zeros,
            w=zeros,
            u=values.to(device),
            g=gates.to(device),
            initial_state=start.to(device),
            output_final_state=True,
            cu_seqlens=cu,
        )
        torch.testing.assert_close(state.cpu(), expected)
        torch.testing.assert_close(new_values.cpu(), values)
        torch.testing.assert_close(final.cpu(), start.float() * (t * decay).exp())
        return

    # Supply the reference states so that the output check is independent.
    q = torch.zeros_like(values)
    q[..., 0] = 1
    out = chunk_fwd_o(
        q=q.to(device),
        k=zeros,
        v=zeros,
        h=expected.to(device),
        g=gates.to(device),
        scale=1.0,
        cu_seqlens=cu,
    )
    first_row = expected[..., 0, :].repeat_interleave(64, dim=1)
    ref = first_row.float() * gates.unsqueeze(-1).exp()
    torch.testing.assert_close(out.cpu(), ref.half().reshape_as(out))
