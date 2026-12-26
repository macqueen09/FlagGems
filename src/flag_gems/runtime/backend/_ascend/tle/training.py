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

"""Keep ATen's derivative when installing a forward-only NPU implementation.

Some upstream functions install an autograd fallthrough or replace the backend
autograd key because they build their own node. Reusing that registration with
a plain launch loses the node. Restrict the change to reviewed exact overloads,
never to all entries for a name. In particular, narrow_copy supplies a missing
formula and composite operators can require their own autograd registration.
"""

NATIVE_FORMULAS = frozenset("""
    acos add.Tensor addbmm addmv addr amax amin asin atan baddbmm block_diag
    bmm col2im frac im2col index_add index_copy kthvalue
    linalg_vector_norm mul.Tensor mv nanmedian nanmedian.dim nansum polar
    prod prod.dim_int roll scatter.src scatter_add scatter_reduce.two silu sort
    sort.stable stack std.correction std_mean.correction sum sum.dim_IntList
    take trunc var_mean.correction
    """.split())


def preserve_formula(item, backend_autograd, fallthrough):
    if len(item) != 4 or item[0] not in NATIVE_FORMULAS:
        return item

    def keep(spec):
        if isinstance(spec, tuple):
            key, impl = spec
            return key not in (backend_autograd, "Autograd") or impl is not fallthrough
        return spec != backend_autograd

    return (*item[:3], tuple(spec for spec in item[3] if keep(spec)))
