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

"""Evidence joins must reject stale sources, invalid proofs and missing events."""

import tempfile
import unittest
from pathlib import Path

from audit_coverage import digest
from audit_launches import link, location, source


class TestLaunchEvidence(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.addCleanup(source.cache_clear)
        self.root = Path(context.name)
        raw = b"def helper(x):\n    return x\n\n@jit\ndef example(x):\n    return helper(x)\n"
        (self.root / "example.py").write_bytes(raw)
        self.kernel = dict(
            file="example.py", symbol="example", line=4, sha256=digest(raw)
        )
        self.adapters = {
            ("example.py", "example", 5): dict(dynamic=False),
            ("example.py", "helper", 1): dict(dynamic=False),
        }

    def jobs(self):
        r = dict(
            kernel=self.kernel,
            soc="test",
            symbol="launch_test",
            count=2,
            verification="valid",
            **{key: "0" * 64 for key in ("common", "schedule", "cpp", "so")},
        )
        return {
            "op": dict(
                run="a", valid=True, trials=[dict(seed=11, launches=2, receipts=[r])]
            )
        }

    def test_helper_and_launch_have_distinct_evidence(self):
        events, adapters, missing = link(self.root, self.jobs(), self.adapters)
        self.assertEqual([row["status"] for row in adapters], ["direct", "referenced"])
        self.assertEqual(events[0]["launches"], 2)
        self.assertFalse(missing)

    def test_hash_and_location_required(self):
        for change in [dict(line=1), dict(sha256="0" * 64), dict(file="../example.py")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                location(self.root, dict(self.kernel, **change))

    def test_generated_source_is_verified_offline(self):
        code = "@jit\ndef kernel():\n    pass\n"
        origin = dict(
            symbol="kernel", line=1, generated=code, sha256=digest(code.encode())
        )
        path, symbol, line = location(self.root, origin)
        self.assertTrue(path.startswith("generated/"))
        self.assertEqual((symbol, line), ("kernel", 2))
        for change in [dict(line=5), dict(generated=code + "\n"), dict(symbol="other")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                location(self.root, dict(origin, **change))

    def test_generated_launch_belongs_to_flag_gems(self):
        from runpy import run_path

        tool = (
            Path(__file__).resolve().parents[2]
            / "src/flag_gems/runtime/backend/_ascend/tle/generated.py"
        )
        check = run_path(str(tool))["generated_path"]
        cache = self.root / "gems"
        module = "_gen_module_rank_2"
        path = cache / "tile_rank_2.py"
        fn = "_tile_flaggems_jit_function"
        self.assertEqual(check(module, str(path), fn, cache, self.root), "code_cache")
        self.assertIsNone(
            check(module, str(self.root / path.name), fn, cache, self.root)
        )
        self.assertIsNone(check(module, str(cache / "other.py"), fn, cache, self.root))
        self.assertIsNone(check("other.module", str(path), fn, cache, self.root))

    def test_no_partial_verification(self):
        for change in [dict(count=1), dict(verification="inconclusive"), dict(so="")]:
            jobs = self.jobs()
            jobs["op"]["trials"][0]["receipts"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                link(self.root, jobs, self.adapters)


if __name__ == "__main__":
    unittest.main()
