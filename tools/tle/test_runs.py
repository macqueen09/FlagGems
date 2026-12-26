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

"""Check that disjoint public suites cannot inflate each other's counts."""

import json
import tempfile
import unittest
from pathlib import Path

from audit_runs import collect, errors, timing


class SuiteTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "results.json"
        self.row = dict(
            key="avg",
            route="agent",
            phase="passed",
            trials=[dict(seed=s, launches=2, max_abs=[0]) for s in (1, 2)],
        )

    def read(self, group="aten", copies=1):
        self.file.write_text(json.dumps([self.row]), encoding="utf8")
        return collect({group: [self.file] * copies}, [1, 2], 0)

    def test_inventory(self):
        jobs, groups, metrics = self.read()
        self.assertEqual(groups, {"avg": "aten"})
        self.assertTrue(jobs["avg"]["valid"])
        self.assertEqual(metrics[0]["launches"], 4)
        with self.assertRaisesRegex(ValueError, "duplicate record"):
            self.read(copies=2)
        self.row["key"] += "/boundary"
        with self.assertRaisesRegex(ValueError, "wrong suite"):
            self.read()
        self.assertEqual(self.read("boundary")[1], {"avg/boundary": "boundary"})

    def test_seeds_and_results(self):
        trial = self.row["trials"][1]
        for key, bad in (
            ("seed", 1),
            ("max_abs", []),
            ("max_abs", [float("inf")]),
            ("launches", 0),
        ):
            before = trial[key]
            trial[key] = bad
            with self.assertRaises(ValueError):
                self.read()
            trial[key] = before
        self.row["phase"] = "failed"
        with self.assertRaises(ValueError):
            self.read()

    def test_exports(self):
        self.row["export"] = self.row.pop("key")
        self.row.pop("route")
        entry = dict(
            dtype="torch.float32",
            count=8,
            shape=[2, 4],
            max_abs=1e-6,
            atol=1e-5,
            rtol=0,
        )
        for trial in self.row["trials"]:
            trial.pop("max_abs")
            trial["checks"] = [entry]
        self.assertIn("export/avg", self.read("export")[0])
        for change in (
            dict(shape=[0]),
            dict(count=4),
            dict(max_abs=float("nan")),
            dict(atol=-1),
        ):
            with self.assertRaises(ValueError):
                errors({"checks": [dict(entry, **change)]}, True)

    def test_warm_timings(self):
        with self.assertRaisesRegex(ValueError, "missing timing"):
            timing(self.row, 2)
        sample = dict(
            seed=1,
            repetitions=2,
            timed_launches=[2, 2],
            event_ms=[0.1, 0.1],
            event_median_ms=0.1,
            wall_ms=[1, 2],
            wall_median_ms=1.5,
        )
        self.row["timing"] = sample
        self.assertEqual(timing(self.row, 2)["wall_median_ms"], 1.5)
        for change in (
            dict(repetitions=3),
            dict(wall_median_ms=0),
            dict(timed_launches=[0, 2]),
            dict(timed_launches=[1]),
            dict(wall_ms=[1, -1]),
            dict(seed=8),
            dict(triton_median_ms=float("inf")),
        ):
            with self.assertRaises(ValueError):
                timing(dict(self.row, timing=dict(sample, **change)), 2)
