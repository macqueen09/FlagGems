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

"""Exercise cached wrapper dispatch without importing a device runtime."""

import ast
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

SRC = Path(__file__).resolve().parents[2] / "src/flag_gems"
OPS = SRC / "runtime/backend/_ascend/ops"


def functions(path, names, **env):
    module = ast.parse(path.read_text(encoding="utf-8"))
    module.body = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in module.body} != set(names):
        raise AssertionError(f"missing launch entry in {path}")
    for node in module.body:
        node.decorator_list = []
    exec(compile(module, str(path), "exec"), env)
    return [env[name] for name in names]


class LaunchRoute(unittest.TestCase):
    def setUp(self):
        self.lib = SimpleNamespace(backend_cache_token=None)
        (self.active,) = functions(
            SRC / "utils/libentry.py", ["backend_launch_active"], LibEntry=self.lib
        )
        module = ModuleType("flag_gems.utils.libentry")
        module.backend_launch_active = self.active
        mocked_modules = patch.dict(sys.modules, {module.__name__: module})
        mocked_modules.start()
        self.addCleanup(mocked_modules.stop)
        self.cache = Mock()
        self.cache.get.side_effect = AssertionError("native cache was inspected")
        self.launch = Mock()
        self.kernel = {(3,): self.launch}

    def test_scope_is_queried_on_every_call(self):
        self.assertFalse(self.active())
        modes = iter(("off", "agent", "tle", "off"))
        self.lib.backend_cache_token = lambda: next(modes)
        self.assertEqual([self.active() for _ in range(4)], [False, True, True, False])

    def test_matrix_rank_binds_current_operands(self):
        (fast,) = functions(
            OPS / "linalg_matrix_rank.py",
            ["_fast_launch"],
            _FAST_LAUNCH_CACHE=self.cache,
        )
        for route in ("agent", "tle"):
            self.lib.backend_cache_token = lambda: route
            fast(self.kernel, (3,), 9, BLOCK=32)
            self.launch.assert_called_with(9, BLOCK=32)
        self.assertEqual(self.launch.call_count, 2)

    def test_rrelu_skips_graph_and_restores_options_on_failure(self):
        restore = Mock()
        graph, fast = functions(
            OPS / "rrelu_with_noise.py",
            ["_try_graph", "_fast_launch"],
            _FAST_LAUNCH_CACHE=self.cache,
            _pop_all_blocks_parallel=lambda: "saved",
            _restore_all_blocks_parallel=restore,
            torch_device_fn=SimpleNamespace(device=nullcontext),
        )
        self.lib.backend_cache_token = lambda: "agent"
        self.assertIsNone(graph(None, None, 0.1, 0.2, True, None, object()))
        self.launch.side_effect = RuntimeError("binding failed")
        with self.assertRaisesRegex(RuntimeError, "binding failed"):
            fast(self.kernel, (3,), (), 0, 123, WIDE=False)
        self.launch.assert_called_once_with(123, WIDE=False)
        restore.assert_called_once_with("saved")

    def test_renorm_does_not_publish_a_native_plan(self):
        plan = Mock()
        (call,) = functions(
            OPS / "renorm_.py", ["renorm_"], _plan=plan, _PLAN=self.cache, logger=Mock()
        )
        self.lib.backend_cache_token = lambda: "tle"
        x = object()
        call(x, 2, 1, 1.25)
        plan.assert_called_once_with(x, 2.0, 1, 1.25, None)

    def test_sparse_and_comparison_wrappers_pass_tensors_not_addresses(self):
        self.lib.backend_cache_token = lambda: "agent"
        first, second = object(), object()
        (sparse,) = functions(
            SRC / "ops/_coalesce.py",
            ["_kx2_launch"],
            _KX2_LAUNCH_CACHE=self.cache,
            backend_launch_active=self.active,
        )
        sparse(None, 0, self.kernel, (3,), (first, second), (11,), (("B", 4),))
        self.launch.assert_called_once_with(first, second, 11, B=4)
        (greater,) = functions(
            OPS / "greater_.py",
            ["_launch_flat"],
            _DIRECT=True,
            _LAUNCHERS=self.cache,
            backend_launch_active=self.active,
        )
        greater(self.kernel, (), (3,), 8, first, second, 9)
        self.launch.assert_called_with(first, second, 9, 8)


if __name__ == "__main__":
    unittest.main()
