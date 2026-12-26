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

"""Known values and scope checks for short random sequence comparisons."""

import unittest

from sample_stream import draws, first_word, midpoint


class ScalarStream(unittest.TestCase):
    def test_word_and_counter(self):
        self.assertEqual(first_word(0, 0), 0x6627E8D5)
        self.assertNotEqual(first_word(1, 3), first_word(1, (1 << 32) + 3))
        for name, step in (("geometric_", 256), ("exponential_", 512)):
            a, n = draws(name, 23, 0, [0.25] * 16)
            b, m = draws(name, 23, 4, [0.25] * 12)
            self.assertEqual((n, m), (step, step))
            self.assertEqual(a[4:], b)
            with self.assertRaises(ValueError):
                draws(name, 23, 0, [0.25] * (step + 1))

    def test_probability_edges(self):
        values, n = draws("bernoulli_.Tensor", 819, 4, [0.0, 1.0] * 8)
        self.assertEqual(values, [0.0, 1.0] * 8)
        self.assertEqual(n, 12)
        self.assertNotEqual(midpoint(23, 0, 1), midpoint(23, 4, 1))
        self.assertTrue(all(0 < midpoint(819, 4, i) < 1 for i in range(32)))
