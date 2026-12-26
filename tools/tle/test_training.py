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

"""Protect backend and CPU derivative registrations during TLE substitution."""

import ast
import runpy
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
configuration = runpy.run_path(
    str(HERE.parents[1] / "src/flag_gems/runtime/backend/_ascend/tle/training.py")
)
preserve = configuration["preserve_formula"]
ENGINE = "AutogradPrivateUse1"
FALL = object()


class Training(unittest.TestCase):
    def test_only_remove_forward_only_replacement(self):
        def op():
            pass

        guard = object()
        native = object()
        explicit = (ENGINE, native)
        extra = (
            ENGINE,
            ("Autograd", FALL),
            (ENGINE, FALL),
            explicit,
            "SparsePrivateUse1",
        )
        item = ("bmm", op, guard, extra)
        self.assertEqual(
            preserve(item, ENGINE, FALL),
            ("bmm", op, guard, (explicit, "SparsePrivateUse1")),
        )

    def test_do_not_touch_other_overloads_and_custom_nodes(self):
        for key in (
            "narrow_copy",
            "sum.out",
            "sort.values",
            "other",
            "_indices",
            "diagflat",
        ):
            item = (key, None, None, (ENGINE,))
            self.assertIs(preserve(item, ENGINE, FALL), item)
        plain = ("sum", None)
        self.assertIs(preserve(plain, ENGINE, FALL), plain)

    def test_every_listed_key_has_a_gradient_scenario(self):
        source = ast.parse((HERE / "device_autograd.py").read_text(encoding="utf8"))
        cases = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in source.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("CONTROLS", "CATALOG")
        }
        covered = set(cases["CATALOG"]) | set(cases["CONTROLS"])
        self.assertFalse(configuration["NATIVE_FORMULAS"] - covered)
        self.assertFalse(set(cases["CONTROLS"]) & set(cases["CATALOG"]))
