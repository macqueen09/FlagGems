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

"""Evidence checks for ordinary JIT kernels."""

import unittest

from audit_trials import verify, verify_trial

HASH = "a" * 64


def sample():
    return dict(
        seed=121,
        reads=[4, 0],
        writes=[0, 3],
        input_digest=[HASH, HASH],
        reference_digest=[HASH, HASH],
        outputs=[
            dict(
                port=1,
                checked=4,
                matched=4,
                untouched=1,
                max_abs=0.0,
                rtol=0.0,
                atol=0.0,
                digest=HASH,
            )
        ],
    )


class TestTrials(unittest.TestCase):
    def test_output_and_red_zones(self):
        t = sample()
        r = verify_trial(t, "valid")
        self.assertEqual((r["kind"], r["written"], r["preserved"]), ("numerical", 3, 1))
        for update in (
            dict(matched=3),
            dict(untouched=0),
            dict(max_abs=float("nan")),
            dict(digest="invalid"),
        ):
            with self.assertRaises(ValueError):
                verify_trial(dict(t, outputs=[dict(t["outputs"][0], **update)]), "bad")
        with self.assertRaisesRegex(ValueError, "unverified output"):
            verify_trial(dict(t, outputs=[]), "bad")

    def test_assertions_and_inactive_pages(self):
        t = sample()
        t["writes"] = [0, 0]
        t["outputs"][0]["untouched"] = 4
        t["inactive"] = True
        self.assertEqual(verify_trial(t, "page")["kind"], "preservation")
        u = dict(t, outputs=[], inactive=False)
        with self.assertRaisesRegex(ValueError, "vacuous"):
            verify_trial(u, "empty")
        self.assertEqual(
            verify_trial(dict(u, assertions=1), "assert")["kind"], "assertions"
        )

    def test_must_join_same_compilation(self):
        common = dict(module="ops/x.py", schedule=HASH, cpp=HASH, library=HASH)
        device = dict(
            common,
            i=2,
            fn="k",
            phase="passed",
            architecture="device",
            guard=64,
            source=HASH,
            common=HASH,
            graph_sha256=HASH,
            profile_sha256=HASH,
            trials=[sample(), dict(sample(), seed=122)],
        )
        proof = dict(
            common,
            strict="1",
            dynamic="0",
            device_matches_proof="1",
            device_trials="2",
            source=HASH,
            common=HASH,
            graph=HASH,
            profile=HASH,
            function="k",
            role="kernel",
        )
        native = dict(common, fn="k", phase="compiled", kind="AIV")

        def run(record):
            return verify(record, native, proof, "device", [121, 122], 64)

        self.assertEqual(len(run(device)), 2)
        for change in (
            dict(guard=63),
            dict(library="b" * 64),
            dict(trials=[sample()]),
            dict(profile_sha256="b" * 64),
        ):
            with self.assertRaises(ValueError):
                run(dict(device, **change))
