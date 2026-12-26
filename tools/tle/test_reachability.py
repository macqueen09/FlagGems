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

"""Regression cases for factory wrappers and calls that originate in another file."""

import tempfile
import unittest
from pathlib import Path

from audit_coverage import guard
from census import bound_functions
from reachability import Graph


class TestGraph(unittest.TestCase):
    def test_nested_factory_and_cycle(self):
        ns = {}
        # Two callbacks share a cell and point back to the factory result.
        exec(
            compile(
                """def factory():
    def top():
        return middle()
    def middle():
        return leaf(), top
    def leaf():
        return 17
    return top
""",
                "src/flag_gems/nested.py",
                "exec",
            ),
            ns,
        )
        result = bound_functions(ns["factory"]())
        self.assertEqual({f for f, _, _ in result}, {"nested.py"})
        self.assertEqual({line for _, _, line in result}, {2, 4, 6})

    def test_resolve_wrapped_and_imported_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src/flag_gems/ops"
            src.mkdir(parents=True)
            (src / "foo.py").write_text(
                """@jit
def scalar(x):
    return x
wrapped = pointwise_dynamic()(scalar)
def foo(x):
    return wrapped(x)
""",
                encoding="utf8",
            )
            (src / "bar.py").write_text(
                """def entry(x):
    import importlib
    generic = importlib.import_module("flag_gems.ops.foo")
    return generic.foo(x)
""",
                encoding="utf8",
            )
            graph = Graph(root, ["ops/foo.py", "ops/bar.py"])
            paths = graph.walk(
                graph.root({"source": "ops/bar.py", "callable": "entry"})
            )
            self.assertEqual(
                graph.jits.intersection(paths), {("ops/foo.py", 2, "scalar")}
            )

    def test_exports_default_callbacks_and_generators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src/flag_gems/ops"
            src.mkdir(parents=True)
            (src / "example.py").write_text(
                """@jit
def backing(x):
    return x
def forward(x, fn=backing):
    return fn(x)
class Generator:
    def __call__(self, x):
        import importlib
        return importlib.util.spec_from_file_location("case", x)
generate = Generator()
def run(x):
    from flag_gems import compute
    return generate(compute(x))
""",
                encoding="utf8",
            )
            path = "ops/example.py"
            exported = {"compute": dict(source=path, callable="forward")}
            graph = Graph(root, [path], exported)
            paths = graph.walk(graph.root(dict(source=path, callable="run")))
            self.assertEqual(graph.jits.intersection(paths), {(path, 2, "backing")})
            self.assertTrue(any("source_generator" in graph.flags[n] for n in paths))

    def test_host_review_never_overrides_observed_jit(self):
        from host_paths import category

        entry = dict(jit_indices="", adapter_jits="", generators="")
        self.assertEqual(category("can_cast", entry), "metadata")
        self.assertEqual(category("unknown", entry), "needs_review")
        self.assertEqual(
            category("can_cast", dict(entry, jit_indices="0")), "source_jit"
        )
        self.assertEqual(
            category("pad", dict(entry, generators="a:1:x")), "generated_source"
        )
        self.assertEqual(
            category("pad", dict(entry, adapter_jits="a:1:f")), "adapter_jit"
        )

    def test_conv2d_feature_is_specific_and_observed(self):
        file = "runtime/backend/_ascend/ops/conv2d.py"
        row = dict(file=file, symbol="core1_pack_row_128_flat")
        self.assertEqual(
            guard(row, {"converged_conv2d": False}), "requires_converged_conv2d"
        )
        self.assertEqual(guard(row, {}), "")
        self.assertEqual(guard(row, {"converged_conv2d": True}), "")
        fp32 = dict(file=file, symbol="fp32_tiled_reuse")
        self.assertEqual(guard(fp32, {"converged_conv2d": False}), "")

    def test_cuda_mesh_guard_does_not_cover_the_npu_fallback(self):
        for prefix in ("", "runtime/backend/_ascend/"):
            src = prefix + "deprecated/moe_align_block_size.py"
            kernel = {"file": src, "symbol": "moe_align_block_size_tle_cluster_fused"}
            self.assertEqual(guard(kernel, {}), "cuda_mesh")
            self.assertFalse(
                guard(dict(kernel, symbol="moe_align_block_size_stage1"), {})
            )
            self.assertFalse(
                guard(dict(kernel, file="ops/moe_align_block_size.py"), {})
            )

    def test_subscripted_dispatch_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src/flag_gems/ops"
            src.mkdir(parents=True)
            (src / "conv.py").write_text(
                """@jit
def first():
    pass
@jit
def second():
    pass
@jit
def key():
    pass
def bind():
    return first
_BINDERS = (bind, second)
_TABLE = {key: second}
def entry(i):
    return _BINDERS[i](), _TABLE[i]()
""",
                encoding="utf8",
            )
            graph = Graph(root, ["ops/conv.py"])
            paths = graph.walk(
                graph.root({"source": "ops/conv.py", "callable": "entry"})
            )
            self.assertEqual(
                {r[2] for r in graph.jits.intersection(paths)}, {"first", "second"}
            )


if __name__ == "__main__":
    unittest.main()
