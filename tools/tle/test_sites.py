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

"""Coverage of location aliases, nested calls and stale evidence."""

import json
import tempfile
import unittest
from pathlib import Path

from audit_coverage import digest
from audit_sites import attribute, located_ops, mapped
from merge_captures import merge
from site_ops import recognizable


class TestCallSites(unittest.TestCase):
    def test_nested_permute_and_store(self):
        plain = "%0 = tt.trans %arg0\ntt.store %p, %0\n"
        debug = (
            '#loc = loc("/src/flag_gems/ops/a.py":5:25)\n'
            "%value = tt.trans %arg0 loc(#loc1)\n"
            "tt.store %p, %value loc(#loc1)\n"
            '#loc1 = loc("x"(#loc))\n'
        )
        store = ((5, 4), (5, 40), "store")
        permute = ((5, 16), (5, 39), "permute")
        graph = {
            1: [dict(name="tt.trans", attrs={})],
            2: [dict(name="tt.store", attrs={})],
        }
        direct, via, matched = attribute(
            [store, permute], "ops/a.py", located_ops(plain, debug), graph
        )
        self.assertEqual(direct[permute], [(1, "tt.trans"), (2, "tt.store")])
        self.assertEqual(matched[store], [(2, "tt.store")])
        self.assertEqual(matched[permute], [(1, "tt.trans")])
        self.assertFalse(via)

    def test_callee_and_caller_are_distinct(self):
        debug = (
            "tt.load %p loc(#loc2)\n"
            '#loc = loc("lib/triton/lang.py":12:10)\n'
            '#loc1 = loc("src/flag_gems/ops/a.py":7:12)\n'
            "#loc2 = loc(callsite(#loc at #loc1))\n"
        )
        span = ((7, 8), (7, 23), "load")
        ops = located_ops("tt.load %p", debug)
        direct, via, match = attribute(
            [span], "ops/a.py", ops, {1: [dict(name="tt.load", attrs={})]}
        )
        self.assertFalse(direct)
        self.assertEqual(via[span], [(1, "tt.load")])
        self.assertEqual(match[span], [(1, "tt.load")])

    def test_ambiguous_opcode_and_atomic_kind(self):
        inner, outer = ((7, 10), (7, 15), "load"), ((7, 8), (7, 23), "load")
        ops = [(1, "tt.load", (("ops/a.py", 7, 12),))]
        direct, _, matched = attribute(
            [inner, outer], "ops/a.py", ops, {1: [dict(name="tt.load", attrs={})]}
        )
        self.assertTrue(direct[inner])
        self.assertFalse(matched)
        self.assertTrue(recognizable("atomic_add", "tt.atomic_rmw", {"kind": "fadd"}))
        self.assertFalse(recognizable("atomic_add", "tt.atomic_rmw", {"kind": "max"}))
        self.assertFalse(recognizable("atomic_or", "agent.local_add", {}))
        self.assertTrue(recognizable("atomic_add", "agent.local_add", {}))

    def test_ascend_pipeline_and_external_identity(self):
        self.assertTrue(recognizable("tle.dsa.pipeline", "scf.for", {"num_stages": 2}))
        for attrs in ({}, {"num_stages": False}, {"num_stages": -1}):
            self.assertFalse(recognizable("tle.dsa.pipeline", "scf.for", attrs))
        self.assertFalse(
            recognizable("gems.fmod", "tt.extern_elementwise", {"symbol": "__hmf_tanf"})
        )
        self.assertTrue(
            recognizable(
                "gems.fmod", "tt.extern_elementwise", {"symbol": "__hmf_fmod_fp32"}
            )
        )
        self.assertTrue(recognizable("inline_asm_elementwise", "agent.trap_if", {}))
        self.assertFalse(recognizable("map_elementwise", "tt.reduce.return", {}))
        self.assertTrue(
            recognizable("map_elementwise", "tt.map_elementwise.return", {})
        )

    def test_region_location_is_attached_to_head(self):
        plain = '%0 = "tt.reduce"(%a) ({\n  tt.reduce.return %x\n}) : (i32) -> i32'
        debug = '#loc = loc("src/flag_gems/ops/b.py":13:10)\n' + plain + " loc(#loc)"
        self.assertEqual(
            list(located_ops(plain, debug)), [(1, "tt.reduce", (("ops/b.py", 13, 10),))]
        )

    def test_merge_keeps_only_the_selected_debug_dump(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            sources = []
            for name in ("old", "new"):
                folder = root / name / "4"
                folder.mkdir(parents=True)
                common = b"tt.load %p"
                locations = f"tt.load %p loc({name})".encode()
                (folder / "common.mlir").write_bytes(common)
                (folder / "locations.mlir").write_bytes(locations)
                graph = json.dumps(dict(ops=[], source_sha256=digest(common))).encode()
                (folder / "g.json").write_bytes(graph)
                entry = dict(
                    i=4,
                    module="ops/a.py",
                    fn="same",
                    line=22,
                    phase="captured",
                    source="source",
                    common=digest(common),
                    graph_sha256=digest(graph),
                    locations_sha256=digest(locations),
                )
                sources.append(folder.parent / "data.json")
                sources[-1].write_text(json.dumps([entry]))
            merge(sources, root / "out")
            self.assertEqual(
                (root / "out/4/locations.mlir").read_bytes(), b"tt.load %p loc(new)"
            )
            (root / "new/4/locations.mlir").write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "corrupt debug MLIR"):
                merge(sources, root / "bad")

    def test_stale_dump_and_mismatched_proof(self):
        with self.assertRaisesRegex(ValueError, "operation"):
            list(located_ops("tt.load %p", "tt.store %p, %v"))
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            common, debug = b"tt.load %p", b"tt.load %p loc(#loc)"
            graph = json.dumps(dict(ops=[], source_sha256=digest(common))).encode()
            (folder / "common.mlir").write_bytes(common)
            (folder / "locations.mlir").write_bytes(debug)
            (folder / "g.json").write_bytes(graph)
            item = dict(
                source="source",
                common=digest(common),
                graph_sha256=digest(graph),
                locations_sha256=digest(debug),
            )
            proof = dict(
                source="source", common=digest(common), graph="other", profile=""
            )
            with self.assertRaisesRegex(ValueError, "match coverage"):
                mapped(folder, item, "source", proof)
            (folder / "locations.mlir").write_bytes(debug + b"\n")
            with self.assertRaisesRegex(ValueError, "changed capture"):
                mapped(folder, item, "source", None)
