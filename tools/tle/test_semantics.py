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

"""Prevent aggregation of unlike evidence or unverified derivative claims."""

import json
import tempfile
import unittest
from pathlib import Path

from audit_semantics import framework_runs, graph_runs, match


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "results.json"
        self.label = "take_backward"
        self.op = {
            self.label: dict(tested_keys="take", conditional="", pending_strict="")
        }
        self.links = {
            self.label: dict(
                available="take",
                relationship="forward_for_backward",
                same_name_export="1",
                alias_exports="take",
                backward_names_in_linked_paths="helper.py:4:take_backward",
                conditional="",
                pending="",
            )
        }

    def graphs(self, data):
        self.file.write_text(json.dumps([data]), encoding="utf8")
        return list(graph_runs(self.root, [self.file], self.op, {"take"}))

    def test_forward_is_not_a_gradient(self):
        (entry,) = match(self.op, self.links, {"take"}, {"take"}, [], {})
        self.assertEqual(entry["aliases"], "take")
        self.assertEqual(entry["forward_only"], "take")
        for k in ("aten", "python", "graph", "graph_agent_backward"):
            self.assertEqual(entry[k], "")

    def test_standalone_adjoint_is_not_autograd(self):
        (entry,) = match(self.op, self.links, {"take"}, {self.label}, [], {})
        self.assertEqual(entry["python"], self.label)
        self.assertEqual(entry["graph"], "")
        self.op[self.label]["tested_keys"] = "take.out"
        with self.assertRaisesRegex(ValueError, "tested keys"):
            list(match(self.op, self.links, {"take"}, set(), [], {}))

    def test_graph_does_not_prove_backward_launch(self):
        result = dict(dtype="torch.float32", shape=[2], max_abs=0)
        samples = [
            dict(
                seed=seed,
                forward=dict(result=result, launches=0, receipts=[]),
                backward=dict(gradients=[result], launches=0, receipts=[]),
            )
            for seed in (23, 819)
        ]
        run = dict(
            key="take",
            id=self.label,
            phase="passed",
            trials=samples,
            forward=0,
            backward=0,
        )
        run["soc"] = "Other"
        graph = self.graphs(run)
        with self.assertRaisesRegex(ValueError, "device mismatch"):
            list(graph_runs(self.root, [self.file], self.op, {"take"}, "Test"))
        (entry,) = match(self.op, self.links, {"take"}, set(), graph, {})
        self.assertEqual(entry["graph"], "take")
        self.assertEqual(entry["graph_agent_backward"], "")
        samples[0]["backward"]["launches"] = 1
        with self.assertRaisesRegex(ValueError, "missing launch"):
            self.graphs(run)
        samples[0]["backward"]["launches"] = 0
        for t in samples:
            t["backward"].update(default_engine=[result], cpu_preserved=True)
        checked = self.graphs(run)[0]
        self.assertEqual(checked["default_engine"], 2)
        self.assertEqual(checked["cpu_preserved"], 2)
        samples[0]["backward"]["default_engine"] = []
        with self.assertRaisesRegex(ValueError, "default engine arity"):
            self.graphs(run)
        samples[0]["backward"]["gradients"] = []
        with self.assertRaisesRegex(ValueError, "no compared"):
            self.graphs(run)

    def test_framework_export_and_registered_key(self):
        (row,) = match(
            self.op, self.links, {"take"}, set(), [], {"take": dict(kind="python")}
        )
        self.assertEqual(row["framework"], "")
        (row,) = match(
            self.op, self.links, {"take"}, set(), [], {"take": dict(kind="registered")}
        )
        self.assertEqual(row["framework"], "take")
        (row,) = match(
            self.op, self.links, {"take"}, set(), [], {self.label: dict(kind="python")}
        )
        self.assertEqual(row["framework"], self.label)

    def test_framework_failures_are_not_silent(self):
        data = dict(
            key="view",
            phase="passed",
            cases=[dict(case=i, agent_launches=0) for i in range(2)],
        )
        self.file.write_text(json.dumps([data]), encoding="utf8")
        self.assertIn("view", framework_runs([self.file]))
        data["cases"][0]["agent_launches"] = 1
        self.file.write_text(json.dumps([data]), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "unexpected launch"):
            framework_runs([self.file])
