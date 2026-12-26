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

"""Exhaust small spatial domains without torch or an accelerator."""

import runpy
import unittest
from itertools import product
from pathlib import Path

path = (
    Path(__file__).resolve().parents[2]
    / "src/flag_gems/runtime/backend/_ascend/tle/geometry.py"
)
_geometry = runpy.run_path(str(path))
windows = _geometry["windows"]
adaptive = _geometry["adaptive"]


class Geometry(unittest.TestCase):
    def test_adjoint(self):
        for n, k, stride, pad, dilation in product(
            range(1, 13), range(1, 6), range(1, 4), range(3), range(1, 3)
        ):
            if n + 2 * pad <= (k - 1) * dilation:
                with self.assertRaises(ValueError):
                    windows((n,), k, stride, pad, dilation)
                continue
            g = windows((n,), k, stride, pad, dilation)
            (q,) = g.output
            forward = set()
            for cell, lane in product(range(q), range(k)):
                i = cell * stride + lane * dilation - pad
                if 0 <= i < n:
                    forward.add((cell, lane, i))
            adjoint = set()
            for i, lane in product(range(n), range(k)):
                cell, rem = divmod(i + pad - lane * dilation, stride)
                if not rem and 0 <= cell < q:
                    adjoint.add((cell, lane, i))
            self.assertEqual(forward, adjoint)
            extra = (n + 2 * pad - (k - 1) * dilation - 1) % stride
            transpose = windows(
                (q,), k, stride, pad, dilation, transpose=True, output_padding=extra
            )
            self.assertEqual(g, transpose)

    def test_adaptive(self):
        for n, m in product(range(1, 32), repeat=2):
            g = adaptive((n,), m)
            for q in range(m):
                lo, hi = q * n // m, ((q + 1) * n + m - 1) // m
                self.assertLessEqual(hi - lo, g.volume)
                for i in range(n):
                    a, b = i * m // n, ((i + 1) * m + n - 1) // n
                    self.assertEqual(lo <= i < hi, a <= q < b)

    def test_boundaries(self):
        self.assertEqual(windows((5, 3), (2, 3), padding="same").pad, (0, 1))
        self.assertEqual(
            windows((3,), 2, 2, 1, ceil_mode=True, pooling=True).output, (2,)
        )
        self.assertEqual(
            windows((4,), 2, 2, 1, ceil_mode=True, pooling=True).output, (3,)
        )
        self.assertEqual(windows((9,), 3, [], pooling=True).stride, (3,))
        for value in (0, -1):
            with self.assertRaises(ValueError):
                windows((4,), 2, value)
        with self.assertRaises(ValueError):
            windows((6,), 2, 1, 0, transpose=True, output_padding=1)
        with self.assertRaises(ValueError):
            windows((6,), 2, 2, "same")
        with self.assertRaises(OverflowError):
            windows((1 << 22, 1 << 10), (1, 1))
