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

"""Negative controls for TLE frontend comparisons."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from audit_coverage import check_capture, digest
from audit_staging import (
    _dead_descriptor_offsets,
    _masked_transfers,
    audit,
    compare,
    initial_review,
    normalize,
    review_profiles,
)
from merge_captures import merge


def sample(staged):
    args = ["p", "q", "mask", "other"]
    ty = "tensor<8xf32>"
    graph = dict(
        schema=1,
        source_sha256=str(staged),
        args=args,
        entry=0,
        blocks=[args],
        types=dict(
            p="tensor<8x!tt.ptr<f32>>",
            q="tensor<8x!tt.ptr<f32>>",
            mask="tensor<8xi1>",
            other=ty,
            a=ty,
            b=ty,
        ),
        ops=[],
    )

    def op(name, inputs, outputs=(), **attrs):
        graph["ops"].append(
            dict(
                name=name,
                inputs=inputs.split(),
                outputs=list(outputs),
                block=0,
                regions=[],
                line=len(graph["ops"]),
                attrs=attrs,
            )
        )

    op("tt.load", "p mask other", ["a"], volatile=True)
    if staged:
        graph["types"].update(tile="!tile.buf<[8], f32, ub>", c=ty)
        op("tile.alloc", "", ["tile"], space="ub")
        op("tile.store_tensor", "a tile")
        op("tile.to_tensor", "tile", ["c"])
    op("arith.subf", "c other" if staged else "a other", ["b"])
    op("tt.store", "q b mask")
    op("tt.return", "")
    return graph


class StageTests(unittest.TestCase):
    def test_partial_copy_is_reported_separately(self):
        original, active = sample(True), sample(True)
        original["ops"] = [
            dict(name="tile.copy", block=0, inputs=keys, outputs=[], attrs={})
            for keys in (["p", "tile"], ["tile", "q"])
        ]
        active["ops"] = []

        def op(name, args, results, **attrs):
            active["ops"].append(
                dict(name=name, inputs=args, outputs=results, attrs=attrs, block=0)
            )

        op("tt.make_range", [], ["lane"], start=0, end=8)
        op("tt.splat", ["size"], ["limit"])
        op("arith.cmpi", ["lane", "limit"], ["mask"], predicate="slt")
        op("arith.constant", [], ["zero"], value=0)
        op("tt.load", ["p", "mask", "zero"], ["x"])
        op("tile.store_tensor", ["x", "tile"], [])
        op("tile.to_tensor", ["tile"], ["c"])
        op("tt.store", ["q", "c", "mask"], [])
        self.assertEqual(_masked_transfers(active, original), (1, 1))
        for index, key, value in [
            (0, "attrs", {"start": 1, "end": 9}),
            (2, "attrs", {"predicate": "sle"}),
            (3, "attrs", {"value": 7}),
            (4, "attrs", {"volatile": True}),
            (4, "inputs", ["p", "mask"]),
            (7, "inputs", ["q", "c", "limit"]),
            (7, "block", 2),
        ]:
            bad = copy.deepcopy(active)
            bad["ops"][index][key] = value
            self.assertIsNone(_masked_transfers(bad, original))
        original["ops"].reverse()
        self.assertIsNone(_masked_transfers(active, original))
        original["ops"].pop()
        self.assertIsNone(_masked_transfers(active, original))

    def test_immutable_copy(self):
        summary = compare(sample(True), sample(False))
        self.assertEqual(summary["status"], "normalized")
        self.assertEqual((summary["staged_paths"], summary["control_paths"]), (1, 0))

    def test_geometry_offsets_without_consumers(self):
        g = sample(False)
        g["types"].update(skip="i32")
        g["ops"].extend(
            [
                dict(
                    name="tt.advance",
                    inputs=["p", "offset"],
                    outputs=["next"],
                    block=0,
                    regions=[],
                    attrs={},
                ),
                dict(
                    name="arith.addi",
                    inputs=["base", "offset"],
                    outputs=["skip"],
                    block=0,
                    regions=[],
                    attrs={},
                ),
            ]
        )
        self.assertEqual(_dead_descriptor_offsets(g)[1], 1)
        g["ops"][-1]["attrs"]["overflow"] = True
        self.assertEqual(_dead_descriptor_offsets(g)[1], 0)
        g["ops"][-1]["attrs"] = {}
        g["ops"].append(dict(name="tt.return", inputs=["skip"], outputs=[], block=0))
        self.assertEqual(_dead_descriptor_offsets(g)[1], 0)

    def test_dot_hint_must_follow_the_same_load(self):
        staged, plain = sample(True), sample(False)
        mark = [[dict(line=17, dot_pad_only_k=True)]]
        staged["ops"][3]["attrs"]["annotations"] = mark
        self.assertEqual(compare(staged, plain)["status"], "review")
        plain["ops"][0]["attrs"]["annotations"] = [[dict(line=12, dot_pad_only_k=True)]]
        self.assertEqual(compare(staged, plain)["status"], "normalized")
        extra = copy.deepcopy(staged)
        extra["ops"][4]["inputs"][1] = "a"
        self.assertEqual(normalize(extra)[1], 0)
        for value in (False, 1, "yes"):
            mark[0][0]["dot_pad_only_k"] = value
            self.assertEqual(compare(staged, plain)["status"], "review")

    def test_fp8_retains_the_format(self):
        def fp8(staged):
            graph = sample(staged)
            graph["types"] = {
                k: t.replace("f32", "f8E4M3FN") for k, t in graph["types"].items()
            }
            return graph

        staged, plain = fp8(True), fp8(False)
        self.assertEqual(compare(staged, plain)["status"], "normalized")
        staged["types"]["tile"] = "!tile.buf<[8], f8E5M2, ub>"
        self.assertEqual(compare(staged, plain)["status"], "review")

    def test_operand_and_effect_changes(self):
        expected = sample(False)
        altered = sample(True)
        for pos, key, value in (
            (0, "inputs", ["p"]),
            (0, "attrs", {}),
            (0, "inputs", ["p", "mask", "b"]),
            (4, "inputs", ["other", "c"]),
            (5, "inputs", ["q", "b"]),
            (5, "inputs", ["p", "b", "mask"]),
            (3, "attrs", {"writable": True}),
            (3, "block", 1),
        ):
            with self.subTest(pos=pos, key=key, value=value):
                case = copy.deepcopy(altered)
                case["ops"][pos][key] = value
                self.assertEqual(compare(case, expected)["status"], "review")
        altered["types"]["tile"] = "!tile.buf<[4, 2], f32, ub>"
        self.assertEqual(normalize(altered)[1], 0)

    def test_alias_or_second_write(self):
        for pos in (2, 3):
            case = sample(True)
            op = copy.deepcopy(case["ops"][pos])
            if pos == 3:
                op["outputs"] = ["reused"]
                case["types"]["reused"] = case["types"]["c"]
            case["ops"].insert(pos, op)
            self.assertEqual(normalize(case)[1], 0)

    def test_extra_results_and_control_edges(self):
        first = sample(False)
        first["ops"][0]["outputs"].append("aux")
        first["types"]["aux"] = first["types"]["a"]
        second = copy.deepcopy(first)
        second["ops"][1]["inputs"][0] = "aux"
        self.assertEqual(compare(first, second)["status"], "review")
        second = copy.deepcopy(first)
        second["ops"][-1]["successors"] = [0]
        self.assertEqual(compare(first, second)["status"], "review")

    def test_initial_pair_matches_optimized_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def artifact(tag, auto):
                root = folder / tag
                dest = root / "3"
                dest.mkdir(parents=True)
                meta = dict(
                    i=3,
                    module="u",
                    line=2,
                    fn="v",
                    source="42",
                    loader="source",
                    profile={"width": 8},
                    phase="captured",
                    stage_memory=auto,
                )
                for early in (False, True):
                    stem = "initial" if early else "common"
                    text = (tag + stem).encode()
                    (dest / (stem + ".mlir")).write_bytes(text)
                    graph = sample(auto)
                    graph["source_sha256"] = digest(text)
                    raw = json.dumps(graph).encode()
                    (dest / ("initial.json" if early else "g.json")).write_bytes(raw)
                    meta["initial_graph" if early else "graph_sha256"] = digest(raw)
                    meta["initial_common" if early else "common"] = digest(text)
                meta["replayed_common" if auto else "control_common"] = digest(
                    b"oncommon"
                )
                file = root / "data.json"
                file.write_bytes(json.dumps([meta]).encode())
                return file

            left, right = artifact("on", True), artifact("off", False)
            records = audit(left, [right])
            records[0]["status"] = "review"
            review_profiles(left, records, folder)
            profile = json.loads((folder / "review-source.json").read_bytes())[0]
            self.assertEqual(profile["common"], records[0]["common"])
            self.assertEqual(profile["profile"], {"width": 8})
            pair = [(left, right)]
            report = initial_review(left, records, pair)
            self.assertEqual(report[0]["status"], "normalized")
            self.assertEqual(report[0]["copy_change"], 0)
            with self.assertRaisesRegex(ValueError, "missing"):
                initial_review(left, records, [])
            with self.assertRaisesRegex(ValueError, "stale"):
                initial_review(left, records, [(right, left)])
            with self.assertRaisesRegex(ValueError, "unexpected"):
                initial_review(left, records, pair * 2)
            (right.parent / "3" / "initial.mlir").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed initial module"):
                initial_review(left, records, pair)

    def test_reject_control_for_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = dict(i=1, phase="captured", stage_memory=False)
            file = folder / "example.json"
            file.write_text(json.dumps([record]), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "unstaged"):
                merge([file], folder / "merged")
            with self.assertRaisesRegex(ValueError, "unstaged"):
                check_capture(folder, {1: record})
            with self.assertRaisesRegex(ValueError, "missing staging"):
                audit(file, [])
