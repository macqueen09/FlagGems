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

"""CPU tests for aligned pack and scatter tiles. No active accelerator required."""

import math
import runpy
import unittest
from itertools import product
from pathlib import Path

source = (
    Path(__file__).resolve().parents[2]
    / "src/flag_gems/runtime/backend/_ascend/tle/windows.py"
)
_layout = runpy.run_path(str(source))
partitions = _layout["partitions"]
contiguous_strides = _layout["contiguous_strides"]


def dot(point, steps):
    return sum(x * s for x, s in zip(point, steps))


def points(shape):
    return product(*(range(n) for n in shape))


class TransferTests(unittest.TestCase):
    def check(self, shape, steps, base, size):
        dense = contiguous_strides(shape)
        count = math.prod(shape)
        expected = [base + dot(point, steps) for point in points(shape)]
        actual = [None] * count
        for dims, (a, u, x), (b, v, y) in partitions(shape, steps, base, size):
            self.assertEqual(a * size % 32, 0)
            self.assertEqual(b * size % 32, 0)
            self.assertLessEqual((u + v) * size, 32768)
            self.assertLessEqual(math.prod(dims), 2048)
            self.assertLessEqual(a + u, max(expected) + 1)
            self.assertLessEqual(b + v, count)
            for p in points(dims):
                i = x + dot(p, steps)
                j = y + dot(p, dense)
                self.assertTrue(0 <= i < u and 0 <= j < v)
                self.assertIsNone(actual[b + j])
                actual[b + j] = a + i
        self.assertEqual(actual, expected)

    def test_full_partition(self):
        for size in (1, 2, 4, 8):
            for shape, steps, base in (
                ((65, 129), (1, 65), 3),
                ((7, 9, 115), (0, 1, 0), 2),
                ((5, 601), (20000, -3), 1800),
                ((5123,), (2,), 1),
                ((), (), 0),
            ):
                with self.subTest(shape=shape, itemsize=size):
                    self.check(shape, steps, base, size)

    def test_invalid_views(self):
        for args in (((4,), (-2,), 0, 4), ((2, 3), (1,), 0, 2), ((0,), (1,), 0, 4)):
            with self.assertRaises(ValueError):
                list(partitions(*args))
