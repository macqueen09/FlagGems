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

"""Independent CPU regression checks for mutated tiles and STFT metadata."""

import unittest

import numpy as np
from tensor_samples import cross_check


class TensorFormulaTests(unittest.TestCase):
    def test_qkv_rejects_pre_update_read(self):
        # Two batches, two heads. Reorder the formal pointers as a second
        # check that the oracle follows the recorded launch permutation.
        profile = dict(
            constants={"BS": 4, "D": 4},
            scalars=dict(zip(map(str, range(5, 11)), [0.5, 3, 2, 8, 4, 1])),
            grid=[12, 1, 1],
        )
        record = dict(fn="_tbqkv_tle_kernel", profile=profile)
        row = dict(permutation=[1, 0, 4, 2, 3])
        bias = np.arange(1, 25, dtype=np.float32)
        x = np.arange(144, dtype=np.float32)
        values = [bias, x, *[np.zeros(48, dtype=np.float32) for _ in range(3)]]
        good = [v.copy() for v in values]
        stale = [v.copy() for v in values]
        for batch, seq, part, head, lane in np.ndindex(2, 3, 3, 2, 4):
            channel = part * 8 + head * 4 + lane
            element = x[batch * 72 + seq * 24 + channel]
            ptr = row["permutation"].index(part + 2)
            slot = batch * 24 + head * 12 + seq * 4 + lane
            good[ptr][slot] = (element + bias[channel]) * (0.5 if part == 0 else 1)
            stale[ptr][slot] = element
        self.assertEqual(cross_check(record, row, values, good)["elements"], 144)
        with self.assertRaises(AssertionError):
            cross_check(record, row, values, stale)
        profile["grid"][0] -= 1
        with self.assertRaisesRegex(ValueError, "incomplete QKV"):
            cross_check(record, row, values, good)

    def test_windowed_impulse(self):
        row = dict(permutation=[0, 1, 2])
        x = np.zeros(8, dtype=np.float32)
        x[2] = 2
        window = np.arange(8, dtype=np.float32)
        for full in (True, False):
            freq = 8 if full else 5
            meta = [1, 8, 8, 4, 8, 0, 8, 1, 1] + [False] * 6
            meta += [True, 0, False, 0.5, freq, 3]
            record = dict(
                fn="_fused_real_full_stft" if full else "_fused_real_stft",
                profile=dict(constants=dict(META=meta)),
            )
            output = np.array([2, -2j, -2, 2j] * 2, dtype=np.complex64)[:freq]
            args = [x, window, np.zeros(2 * freq, dtype=np.float32)]
            expected = [x, window, output.view(np.float32)]
            self.assertEqual(
                cross_check(record, row, args, expected)["elements"], 2 * freq
            )
            output[1] = 2j
            with self.assertRaises(AssertionError):
                cross_check(record, row, args, expected)
