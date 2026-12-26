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

"""Offline source wrappers must preserve pointer multiplicity and element type."""

import unittest

from fixtures import pointer_tile


class TestPointerTile(unittest.TestCase):
    def test_counter_and_dense_grid(self):
        sig = {"base": "*i32"}
        self.assertEqual(
            pointer_tile("base", {"shape": [4], "repeat": True}, sig),
            "(base + tl.zeros((4,), tl.int32))",
        )
        self.assertEqual(
            pointer_tile("base", {"shape": [2, 4], "transpose": True}, sig),
            "tl.trans(tl.reshape(base + tl.arange(0, 8), (2, 4)))",
        )

    def test_invalid_tiles(self):
        for bad in (
            dict(shape=[4]),
            dict(shape=[0, 2]),
            dict(shape=[2, 3]),
            dict(shape=[True, 1]),
            dict(shape=[4], repeat=True, transpose=True),
            dict(shape=[4], repeat=1),
            dict(shape=[256, 512]),
            dict(shape=[4, 4], transpose="False"),
        ):
            with (
                self.subTest(view=bad),
                self.assertRaisesRegex(ValueError, "invalid pointer"),
            ):
                pointer_tile("base", bad, {"base": "*i32"})
        for name, sig in (
            ("base", {}),
            ("base", {"base": "i32"}),
            ("base+1", {"base+1": "*i32"}),
        ):
            with self.assertRaisesRegex(ValueError, "invalid pointer"):
                pointer_tile(name, {"shape": [2, 2]}, sig)
