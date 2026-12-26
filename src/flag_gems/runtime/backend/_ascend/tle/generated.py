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

"""Identify kernels emitted by FlagGems' rank-specific Python generators.

The generated modules are loaded by filename and have no package prefix.
Match the producing cache and the module family in addition to a function.
Do not claim arbitrary Triton programs based on their function name.
"""

from pathlib import Path

CACHE_MODULES = (
    "_gen_module_",
    "_fused_adamw_flat_",
    "_any_dims_gen_module_rank_",
    "_gather_sparse_backward_gen_rank_",
    "_ascend_index_fill_",
    "ascend_strided_index_",
)

CACHE_FILES = (
    "_fused_adamw_flat_",
    "any_dims_rank_",
    "_gather_sparse_backward_rank_",
    "gather_rank_",
    "index_",
    "constant_pad_rank_",
    "repeat_rank_",
    "scatter_rank_",
    "scatter_add_rank_",
    "tile_rank_",
    "unsafe_index_",
    "ascend_index_",
    "ascend_strided_index_",
)


def generated_path(module, filename, symbol, cache, cwd):
    path = Path(filename)
    if (
        symbol == "_pinv_reg_kernel"
        and filename.startswith("<flag_gems_pinv_reg_")
        and filename.endswith(">")
    ):
        return "pinv"
    if path.suffix != ".py" or not path.is_absolute():
        return None
    if module.startswith(
        ("dynamic_mod_gather_rank_", "dynamic_collapsed_mod_collapsed_pat_")
    ):
        if symbol.startswith(("_gather_kernel_", "_gather_collapsed_kernel_")):
            if path.resolve().parent == (Path(cwd) / "__triton_cache__").resolve():
                return "gather"
    if module.startswith(CACHE_MODULES) and path.name.startswith(CACHE_FILES):
        if path.resolve().parent == Path(cache).resolve():
            return "code_cache"
    return None


def is_generated(kernel):
    fn = getattr(kernel, "fn", None)
    code = getattr(fn, "__code__", None)
    if code is None:
        return False
    module = kernel.module or ""
    if not module.startswith(
        CACHE_MODULES + ("dynamic_mod_", "dynamic_collapsed_mod_")
    ):
        if code.co_name != "_pinv_reg_kernel":
            return False
    from flag_gems.utils.code_cache import code_cache_dir

    return (
        generated_path(
            module, code.co_filename, code.co_name, code_cache_dir(), Path.cwd()
        )
        is not None
    )
