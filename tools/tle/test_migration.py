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

"""Reject opcode co-occurrence, ambiguous memory and stale SDK evidence."""

import unittest

from migration_candidates import candidates, features

F32 = "tensor<8xf32>"
I32 = "tensor<8xi32>"
MASK = "tensor<8xi1>"
PTR = "tensor<8x!tt.ptr<f32>>"


class TestMigration(unittest.TestCase):
    def setUp(self):
        self.g = dict(
            types=dict(a=F32, b=F32, c=F32, p=PTR, q="tensor<8x!tt.ptr<i32>>", i=I32),
            ops=[],
        )

    def emit(self, name, dst, src, ty=F32, block=0, **attrs):
        if dst:
            self.g["types"][dst] = ty
        self.g["ops"].append(
            dict(
                name=name,
                block=block,
                inputs=src.split(),
                outputs=[dst] if dst else [],
                attrs=attrs,
                line=len(self.g["ops"]) + 1,
            )
        )

    def found(self):
        return {(r["feature"], r["result"]) for r in candidates(self.g)}

    def test_matching_arithmetic_uses(self):
        self.emit("arith.mulf", "m", "a b")
        self.emit("arith.addf", "other", "a b")
        self.emit("arith.addf", "sum", "c m")
        self.emit("arith.addf", "out", "m a", block=1)
        self.emit("math.fma", "fused", "a b c")
        self.emit("arith.constant", "zero", "", value=0.0)
        self.emit("arith.constant", "negative_zero", "", value=-0.0)
        self.emit("arith.maximumf", "pos", "fused zero")
        self.emit("arith.maximumf", "neg", "negative_zero fused")
        self.assertEqual(
            self.found(),
            {("mla", "sum"), ("madd", "fused"), ("relu", "pos"), ("maddrelu", "pos")},
        )

    def test_condition_and_branches(self):
        self.emit("arith.constant", "zero", "", value={"bits": 0, "width": 32})
        self.emit("arith.mulf", "m", "a b")
        self.emit("arith.cmpf", "mask", "zero a", MASK, predicate="ogt")
        self.emit("arith.cmpf", "unused", "b a", MASK, predicate="olt")
        self.emit("arith.select", "leaky", "mask m a")
        self.emit("arith.select", "clipped", "mask a m")
        self.emit("arith.select", "wrong", "mask m b")
        self.assertEqual(
            self.found(),
            {
                ("cmp_mask", "mask"),
                ("lrelu", "leaky"),
                ("sel_mask", "leaky"),
                ("sel_mask", "clipped"),
                ("sel_mask", "wrong"),
            },
        )

    def test_one_writer_and_exact_offset(self):
        self.emit("tt.load", "id", "q", I32)
        self.emit("tile.alloc", "buf", "", "!tile.buffer")
        self.emit("tile.store_tensor", None, "id buf")
        self.emit("tile.to_tensor", "idx", "buf", I32)
        self.emit("arith.muli", "offset", "idx i", I32)
        self.emit("tt.addptr", "addr", "p offset", PTR)
        self.emit("tt.addptr", "plus", "addr i", PTR)
        self.emit("tt.addptr", "base", "p i", PTR)
        self.emit("tt.load", "gather", "plus")
        self.emit("tt.load", "other", "base")
        self.assertEqual(self.found(), {("gatherb", "gather")})
        self.emit("tile.store_tensor", None, "i buf")
        self.assertFalse(self.found())

    def test_repeated_ssa(self):
        self.emit("math.fma", "fused", "a b c")
        self.emit("math.fma", "fused", "a b c")
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.found()

    def test_sdk_prerequisites(self):
        report = dict(
            clean=True,
            same_inputs=True,
            lock_match=True,
            tests=[dict(after="ok")],
            changes=[
                dict(
                    kind="added",
                    after=True,
                    feature="VECTOR_OPS.mla",
                    review=dict(requires="check"),
                ),
                dict(kind="removed", feature="VECTOR_OPS.old"),
            ],
        )
        self.assertEqual(features(report), {"mla": "check"})
        for missing in ("same_inputs", "lock_match", "clean"):
            with self.assertRaisesRegex(ValueError, "matching"):
                features(dict(report, **{missing: False}))
        with self.assertRaisesRegex(ValueError, "did not pass"):
            features(dict(report, tests=[]))
