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

"""Different ATen schemas and closures cannot share a passing test by name."""

import unittest

from audit_coverage import alias_records
from audit_endpoints import bindings, relationship
from census import describe, export_names


def factory(value):
    def wrapper():
        return value

    return wrapper


class TestExports(unittest.TestCase):
    def test_forward_registration_is_not_an_adjoint(self):
        class Graph:
            qual = {}

            def walk(self, seeds):
                return seeds

        self.assertEqual(relationship("add", {"add"}), "same_name")
        self.assertEqual(relationship("foo_backward", {"bar_backward"}), "backward")
        self.assertEqual(relationship("foo_backward", set()), "unlinked")
        catalog = dict(unsafe_index_put_backward={"for": "_unsafe_index_put"})
        common = dict(available=True, roots="", adapter_jits="", generators="")
        forward = dict(
            namespace="aten", key="_unsafe_index_put", upstream={1}, **common
        )
        grad = dict(
            namespace="python", key="unsafe_index_put_backward", upstream={2}, **common
        )
        proof = {1: {"guard": "", "strict": "1"}, 2: {"guard": "", "strict": "0"}}
        (row,) = bindings(Graph(), catalog, [forward, grad], "agent", proof)
        self.assertEqual(row["relationship"], "forward_for_backward")
        self.assertEqual(row["available"], "_unsafe_index_put")
        self.assertEqual(row["linked_jit"], "1")
        self.assertEqual(row["named_extra"], "2")
        self.assertEqual(row["pending"], "2")
        self.assertFalse(row["backward_names_in_linked_paths"])

    def test_identity_not_closure_location(self):
        left, right = factory(1), factory(2)
        routed = factory(3)
        routed._tle_implementation = left
        names = export_names(left, dict(visible=left, other=right, adapter=routed))
        self.assertEqual(names["same_export"], ["visible"])
        self.assertEqual(names["same_implementation"], ["adapter"])
        self.assertEqual(describe(left)["line"], describe(right)["line"])

    def test_alias_is_separate_from_declared_key(self):
        fn = factory(0)
        public = dict(sample=describe(fn))
        attempt = dict(
            registered=True,
            schema="example",
            **describe(fn),
            **export_names(fn, {"sample": fn}),
        )
        attempts = [dict(key=key, **attempt) for key in ("test.Op", "test.Other")]
        census = dict(public=public, attempts=attempts)
        item = {"registered": "test.Op", "for": "test.Op", "aliases": ""}
        catalog = dict(sample=item)
        tests = {"test.Other": {"valid": True}}
        (result,) = alias_records(catalog, census, tests)
        self.assertEqual(result["other_key"], "test.Other")
        self.assertEqual(result["other_key_tested"], 1)
        self.assertEqual(item["registered"], "test.Op")
        attempts[0]["line"] += 1
        with self.assertRaisesRegex(ValueError, "changed export"):
            list(alias_records(catalog, census, tests))
