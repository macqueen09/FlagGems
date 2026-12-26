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

"""Review categories for catalog entries without a static JIT body.

Consult only after resolving concrete code, public registry, closures and
source generators. A reviewed dependency is not a device success assertion.
Leave new or changed IDs explicitly unclassified for review.
"""

GROUPS = {
    "autograd_or_batch_transform": "_fw_primal _make_dual _remove_batch_dim _unpack_dual",
    "metadata": """
    can_cast dim has_compatible_shallow_copy_type has_same_storage_numel
    is_same_size shape_as_tensor sym_size version
    """,
    "view_or_reordering": """
    adjoint atleast_1d atleast_2d atleast_3d matrix_H mH moveaxis movedim real
    squeeze squeeze_ squeeze__dim squeeze__dims swapaxes swapaxes_ swapdims
    swapdims_ transpose_ unflatten_dense_tensors
    """,
    "native_allocation_or_storage": """
    _pin_memory copy_from_and_resize copy_from_and_resize_out empty_affine_quantized
    empty_per_channel_affine_quantized pin_memory resize_ resize_as_ set_
    set_source_Tensor set_source_Tensor_storage_offset
    """,
    "sparse_storage": """
    _indices coalesced_ col_indices dense_dim dimI dimV nnz resize_as_sparse_
    sparse_bsc_tensor sparse_bsr_tensor sparse_compressed_tensor_with_dims
    sparse_coo_tensor_with_dims sparse_dim sparse_resize_and_clear_ values
    """,
    "nested_storage": """
    nested_compute_contiguous_strides_offsets nested_tensor_from_tensor_list
    nested_tensor_size nested_tensor_storage_offsets nested_tensor_strides
    nested_view_from_buffer nested_view_from_buffer_copy nested_view_from_jagged
    """,
    "framework_linear_algebra": """
    _linalg_eigvals linalg_eigvals linalg_eigvals_out linalg_ldl_factor_ex
    """,
    "composite_or_framework": """
    addbmm_ histogram select_backward slow_conv_transpose2d_backward
    slow_conv_transpose3d_backward thnn_fused_lstm_cell_backward_impl to_sparse_backward
    """,
}
DEPENDENCIES = {key: group for group, keys in GROUPS.items() for key in keys.split()}


def category(name, selected):
    if selected["jit_indices"]:
        return "source_jit"
    if selected["adapter_jits"]:
        return "adapter_jit"
    if selected.get("generators"):
        return "generated_source"
    return DEPENDENCIES.get(name, "needs_review")
