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

"""Negative controls for the cross-version compiler replay gate."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_replay import compare, digest, prepare, read


def snapshot(root, i, mode, text, version=1, parameter=8):
    root.mkdir()
    folder = root / str(i)
    folder.mkdir()
    common = text.encode()
    (folder / "common.mlir").write_bytes(common)
    graph = json.dumps(dict(source_sha256=digest(common), schema=version)).encode()
    (folder / "g.json").write_bytes(graph)
    row = dict(
        i=i,
        fn="kernel",
        line=8,
        loader=mode,
        module="ops/demo.py",
        source=digest(b"code"),
        common=digest(common),
        graph_sha256=digest(graph),
        profile=dict(constants=dict(N=parameter)),
        phase="captured",
        ops=["tt.store"],
    )
    path = root / "data.json"
    path.write_text(json.dumps([row]), encoding="utf-8")
    return path


class TestReplay(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = snapshot(self.root / "before", 1, "source", "base")
        self.after = snapshot(self.root / "after", 1, "source", "revision")
        self.out = self.root / "out"

    def test_prepare_and_replay(self):
        self.assertEqual(prepare(self.base, self.out), dict(source=1))
        (row,) = read(self.out / "source.json")
        self.assertNotIn("common", row)
        self.assertEqual(row["profile"]["constants"]["N"], 8)
        data = compare(self.base, [self.after], self.root / "delta")
        self.assertEqual(data["comparison"], dict(common_changed=1))
        identical = compare(self.base, [self.base], self.root / "identical")
        self.assertEqual(identical["comparison"], dict(unchanged=1))
        self.assertEqual(identical["strict"], 0)

    def test_staging_profiles(self):
        self.assertEqual(
            prepare(self.base, self.out, staging_controls=True), dict(source=1)
        )
        (row,) = read(self.out / "source.json")
        self.assertEqual(row["common"], digest(b"base"))

    def test_reader_delta(self):
        other = snapshot(self.root / "reader", 1, "source", "base", version=2)
        self.assertEqual(
            compare(self.base, [other], self.out)["comparison"], dict(reader_changed=1)
        )

    def test_no_mixed_replay_or_missing_evidence(self):
        with self.assertRaisesRegex(ValueError, "duplicate replay"):
            compare(self.base, [self.after, self.after], self.out)
        for i, source, parameter in (
            (3, "source", 8),
            (1, "imported", 8),
            (1, "source", 4),
        ):
            other = snapshot(
                self.root / f"{i}-{source}", i, source, "base", parameter=parameter
            )
            with self.assertRaisesRegex(
                ValueError, "selection changed|unmatched replay"
            ):
                compare(self.base, [other], self.out)
        (self.after.parent / "1" / "common.mlir").write_text(
            "tampered", encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "capture content changed"):
            compare(self.base, [self.after], self.out)

    def test_failed_proof_is_not_a_success(self):
        (row,) = read(self.after)
        row["phase"] = "verify"
        profile = json.dumps(row["profile"], separators=(",", ":")).encode()
        row["profile_sha256"] = digest(profile)
        proof = self.root / "proof.json"
        proof.write_text(json.dumps([row]), encoding="utf-8")
        status = compare(self.base, [self.after], self.out, [proof])
        self.assertEqual(status["strict"], 0)
        self.assertEqual(len(read(self.out / "retest.json")), 1)
