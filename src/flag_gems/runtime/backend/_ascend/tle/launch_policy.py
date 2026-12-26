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

"""Agent launch specializations for masked FlagGems kernels."""

_COPY_ABI = {
    ("flag_gems.ops.select_scatter", "copy_storage_kernel"),
    ("flag_gems.ops.slice_scatter", "_copy_storage"),
    ("flag_gems.ops.slice_scatter", "slice_scatter_kernel"),
}
_ASSIGN_ABI = {
    ("flag_gems.ops.select_scatter", "assign_kernel"),
    ("flag_gems.ops.select_scatter", "_dense_select_forward"),
    ("flag_gems.ops.slice_scatter", "assign_kernel"),
}


# These kernels mask each tile against the two logical extents. Removing
# padding from a single-tile axis keeps its stride and launch dimensions.
# In scaled softmax the omitted keys already carry the neutral value.
_MASKED_RECTANGLES = {
    ("flag_gems.ops.mv", "mv_backward_kernel"): ("M", "N", "BLOCK_M", "BLOCK_N"),
    ("flag_gems.ops.index_select", "index_select_kernel"): (
        "M",
        "index_len",
        "BLOCK_M",
        "BLOCK_N",
    ),
    ("flag_gems.ops.index_fill", "index_fill_contiguous_kernel"): (
        "outer_index_len",
        "inner_size",
        "BLOCK_M",
        "BLOCK_N",
    ),
    ("flag_gems.ops.scaled_softmax", "scaled_softmax_forward_kernel"): (
        "query_seq_len",
        "key_seq_len",
        "BLOCK_Q",
        "BLOCK_K",
    ),
    ("flag_gems.ops.scaled_softmax", "scaled_softmax_backward_kernel"): (
        "query_seq_len",
        "key_seq_len",
        "BLOCK_Q",
        "BLOCK_K",
    ),
    ("flag_gems.fused.geglu", "geglu_kernel"): (
        "M",
        "H",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_H",
    ),
    ("flag_gems.fused.geglu", "dgeglu_kernel"): (
        "M",
        "H",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_H",
    ),
    ("flag_gems.fused.swiglu", "swiglu_kernel"): (
        "M",
        "H",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_H",
    ),
    ("flag_gems.fused.swiglu", "dswiglu_kernel"): (
        "M",
        "H",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_H",
    ),
    ("flag_gems.fused.reglu", "reglu_kernel"): ("M", "N_OUT", "BLOCK_M", "BLOCK_N"),
    ("flag_gems.fused.reglu", "dreglu_kernel"): ("M", "N", "BLOCK_M", "BLOCK_N"),
}


# Use exact module + kernel ABIs. The Ascend backend may be loaded by the
# vendor importer or through its fully qualified Python package name.
_ASCEND_OPS = ("_ascend.ops", "flag_gems.runtime.backend._ascend.ops")
_MASKED_MATMULS = {
    (f"{base}.{module}", name)
    for base in _ASCEND_OPS
    for module, name in (
        ("matmul_bias_activation", "_mba_kernel"),
        ("matmul_bias_activation", "_mba_kernel_bt"),
        ("matmuladd", "_mm_add_bias_ragged_kernel"),
    )
}
_NORMALIZED_SCAN = {(f"{base}.cumsum", "block_cumsum_kernel") for base in _ASCEND_OPS}


_MASKED_AXES = {
    (f"{base}.binary_cross_entropy_with_logits", name): ("N", "BLOCK")
    for base in _ASCEND_OPS
    for name in ("_bce_none_kernel", "_bce_reduce_kernel")
}
_MASKED_AXES.update(
    {
        ("flag_gems.ops.roll", name): ("numel", "BLOCK")
        for name in (
            "_roll_flat_kernel",
            "_roll_single_dim_kernel",
            "_roll_multi_dim_kernel",
            "_roll_last_dim_kernel",
        )
    }
)
# The caller has already reserved the original random counter range.
# While N fits in one block, only the first random word at each original
# counter is visible. Beyond that, changing BLOCK would reorder the stream.
_MASKED_AXES.update(
    {
        (f"{base}.{module}", name): (axis, "BLOCK")
        for base in _ASCEND_OPS
        for module, name, axis in (
            ("geometric", "_geometric_kernel", "N"),
            ("exponential_", "fused_exponential_kernel", "N"),
            ("bernoulli", "_bernoulli_kernel", "n"),
        )
    }
)

_MASKED_AXES.update(
    {
        ("flag_gems.ops.embedding_dense_backward", name): ("EMBED_DIM", "BLOCK_D")
        for name in (
            "_embedding_dense_backward_kernel",
            "_embedding_dense_backward_kernel_scale_by_freq",
        )
    }
)
_MASKED_AXES.update(
    {
        (
            "flag_gems.ops.embedding_dense_backward",
            "_embedding_dense_backward_count_kernel",
        ): ("N", "BLOCK_N"),
        ("flag_gems.ops.scatter", "gather_kernel"): ("N", "B"),
        ("flag_gems.ops.scatter_add", "gather_kernel"): ("N", "B"),
        (
            "flag_gems.ops.soft_margin_loss_backward",
            "_soft_margin_loss_backward_kernel",
        ): ("n_elements", "BLOCK_SIZE"),
    }
)


# Each program in these loops uses a per-lane mask. Only reduce a tile
# if one program can still cover the entire logical range. The inverse
# COO-to-CSR search intentionally writes a full padded buffer.
_MASKED_AXES.update(
    {
        (f"{base}.{module}", symbol): (axis, "BLOCK")
        for base in _ASCEND_OPS
        for module, symbol, axis in (
            ("isfinite", "_isfinite_kernel", "n_elements"),
            ("rrelu_with_noise", "fused_rrelu_with_noise_train_kernel", "N"),
            ("rrelu_with_noise", "rrelu_with_noise_eval_kernel", "N"),
            ("smooth_l1_loss_backward", "_sl1_backward_strided", "n"),
            ("bitwise_xor_tensor_", "_bitwise_xor_masked_kernel", "n"),
        )
    }
)
_MASKED_AXES.update(
    {
        ("flag_gems.ops.convert_indices_from_csr_to_coo", "_csr_to_coo_kernel"): (
            "total",
            "BLOCK",
        ),
        ("flag_gems.ops._fused_adamw_", "_fused_adamw_kernel"): ("n", "BLOCK_SIZE"),
    }
)

_MASKED_AXES.update(
    {
        (f"{base}.cross_out", "_cross_general_kernel"): ("vectors", "BLOCK_I")
        for base in _ASCEND_OPS
    }
)
_MEMBERSHIP = {
    (f"{base}.isin", name)
    for base in (*_ASCEND_OPS, "flag_gems.ops")
    for name in ("isin_by_comparation_kernel", "isin_by_search_kernel")
}
_MASKED_AXES.update(
    {
        (f"{base}.count_nonzero", name): (axis, "BLOCK_SIZE")
        for base in (*_ASCEND_OPS, "flag_gems.ops")
        for name, axis in (
            ("count_nonzero_kernel_1", "numel"),
            ("count_nonzero_kernel", "N"),
            ("count_nonzero_combin_kernel_1", "N"),
        )
    }
)
_DIAGFLAT_ZERO = {(f"{base}.diagflat", "_zero_fill_kernel") for base in _ASCEND_OPS}
# The general path reconstructs addresses for each vector from device
# stride metadata. Avoid a full padded SSA footprint for five vectors.
_MASKED_AXES.update(
    {
        (f"{base}.cross", symbol): (axis, tile)
        for base in _ASCEND_OPS
        for symbol, axis, tile in (
            ("_cross_general_kernel", "batch", "BLOCK"),
            ("_cross_contig_kernel", "num_vectors", "BLOCK_SIZE"),
            ("_cross_contig_small_kernel", "num_vectors", "BLOCK_SIZE"),
            ("_cross_lastdim_broadcast_kernel", "num_vectors", "BLOCK_SIZE"),
            ("_cross_lastdim_broadcast_small_kernel", "num_vectors", "BLOCK_SIZE"),
            ("_cross_dim1_3d_kernel", "INNER_SIZE", "BLOCK_SIZE"),
            ("_cross_dim1_small_inner_kernel", "num_batches", "BATCH_BLOCK_SIZE"),
        )
    }
)

_MASKED_AXES.update(
    {
        ("flag_gems.ops.linalg_cross", f"_linalg_cross_{kind}_kernel"): (
            "num_vectors",
            "BLOCK_SIZE",
        )
        for kind in (
            "real",
            "complex",
            "complex_contiguous",
            "real_strided",
            "complex_strided",
            "real_lastdim_broadcast",
            "complex_lastdim_broadcast",
            "real_dim1_3d",
            "complex_dim1_3d",
            "backward",
            "backward_contiguous",
        )
    }
)

_WEIGHT_NORMS = {
    ("flag_gems.ops.weightnorm", f"weight_norm_{part}kernel_{axis}")
    for part in ("", "bwd_")
    for axis in ("first", "last")
}
_CROSS_ENTROPY = {
    f"{base}.deprecated.cross_entropy_loss"
    for base in ("_ascend", "flag_gems.runtime.backend._ascend")
}
_CROSS_ENTROPY_TILES = {
    f"celoss_{mode}_{direction}"
    for mode in ("indices", "indices_smooth", "probability")
    for direction in ("kernel", "bwd")
}


def _trim_dot(bound, axes):
    # Preserve all program counts and the number of reduction steps. Only
    # remove masked lanes and keep the minimum tile of a matrix instruction.
    for extent, tile in axes:
        size, width = bound[extent], bound[tile]
        if 0 < size <= width:
            bound[tile] = _tile(width, max(16, size))


def _trim_rectangle(bound, names):
    rows, cols, tile_m, tile_n = names
    for length, tile in ((rows, tile_m), (cols, tile_n)):
        if 0 < bound[length] <= bound[tile]:
            bound[tile] = _tile(bound[tile], bound[length])


def physical_parameters(module, symbol, bound):
    """Only the original and output of clone_preserve_strides span all storage."""
    if (module, symbol) in _COPY_ABI and bound.get("PRESERVE_STORAGE", True):
        return ("INP", "OUT")
    return ()


def _tile(width, count):
    return min(width, 1 << (max(count, 1) - 1).bit_length())


def _flat_adamw_tile(bound, dims):
    # Start indices count programs, not elements. Only change the tile
    # if each tensor still consumes exactly its original single program.
    count = sum(k.startswith("N") and k[1:].isdigit() for k in bound)
    if count < 2 or dims != (count, 1, 1):
        return
    sizes = [bound.get(f"N{i}") for i in range(count)]
    width = bound["BLOCK_SIZE"]
    if all(
        type(n) is int and 0 < n <= width and bound.get(f"Start{i}") == i
        for i, n in enumerate(sizes)
    ):
        bound["BLOCK_SIZE"] = _tile(width, max(sizes))


def _index_grid(bound):
    return tuple(
        (bound[dim] + bound[tile] - 1) // bound[tile]
        for dim, tile in (("M", "BLOCK_SIZE0"), ("N", "BLOCK_SIZE1"))
    ) + (1,)


def specialize_tiles(module, symbol, bound, dims, generated):
    """Trim inactive lanes in known masked loops before packing constexprs.

    LibEntry passes a callable on the first launch and precomputed dimensions
    when reusing a plan. Use the original dimensions in both cases. The generic
    index-put kernel needs one program per tile. The Ascend variant uses loops
    to distribute the work across its original capped grid.
    """
    key = (module, symbol)
    if key in _MASKED_AXES:
        axis, tile = _MASKED_AXES[key]
        if 0 < bound[axis] <= bound[tile]:
            bound[tile] = _tile(bound[tile], bound[axis])
            if symbol == "rrelu_with_noise_eval_kernel":
                bound["UNROLL"] = 1
        if (
            symbol == "count_nonzero_kernel"
            and module != "flag_gems.ops.count_nonzero"
            and dims[0] > 32
            and dims[1:] == (1, 1)
        ):
            # This kernel computes tasks_per_worker from num_programs.
            return (32, 1, 1)
    elif key in _DIAGFLAT_ZERO and dims[1:] == (1, 1) and bound["total"] > 0:
        # This loop strides by num_programs. A single logical program gives
        # each full DMA a static address and leaves the final masked store
        # intact. The compiler still verifies every accessed output element.
        bound["BLOCK"] = _tile(bound["BLOCK"], bound["total"])
        return (1, 1, 1)
    elif key in _MEMBERSHIP and dims[1:] == (1, 1) and dims[0] > 32:
        # Each CTA owns pid + j * num_programs. Recompute the loop bound
        # when limiting this grid so the final rows are still reached.
        tasks = (bound["M"] + bound["BLOCK_M"] - 1) // bound["BLOCK_M"]
        if 0 < tasks <= dims[0] * bound["tiles_per_cta"]:
            bound["tiles_per_cta"] = (tasks + 31) // 32
            return (32, 1, 1)
    elif symbol == "_cross_flat_kernel" and module in {
        f"{base}.cross_out" for base in _ASCEND_OPS
    }:
        # Keep STEP divisible by three. It is the inter-program stride.
        if 0 < bound["n_elem"] <= bound["STEP"]:
            bound["BLOCK"] = _tile(bound["BLOCK"], bound["n_elem"])
    elif (
        generated
        and module.startswith("_fused_adamw_flat_")
        and symbol == "_flat_adamw"
    ):
        _flat_adamw_tile(bound, dims)
    elif key == ("flag_gems.ops.nllloss", "_gradient"):
        count = bound["N"] * bound["C"] * bound["D"]
        if 0 < count <= bound["B"]:
            bound["B"] = _tile(bound["B"], count)
    elif key == ("flag_gems.fused.rwkv_mm_sparsity", "rwkv_mm_sparsity_kernel"):
        # The upstream wrapper rounds the reduction width to the next
        # power of two, but the kernel uses k_size as its load mask.
        k = bound["k_ptr"]
        v = bound["v_ptr"]
        n = k.numel()
        if (
            k.ndim != 1
            or tuple(v.shape) != (n, bound["v_cols"])
            or not k.is_contiguous()
            or not v.is_contiguous()
            or bound["k_size"] not in (n, 1 << (max(1, n) - 1).bit_length())
        ):
            raise ValueError("invalid sparse RWKV product")
        bound["k_size"] = n
        # A 16-row predicate depends on all 16 live input values.
        # Split the reduction to keep each dynamic mask within the SDK
        # footprint budget. The loop still sees the true, unpadded K.
        bound["blk_size"] = _tile(min(bound["blk_size"], 8), n)
    elif key == ("flag_gems.ops._fused_rms_norm", "_fused_rms_norm_grad_dw_kernel"):
        _trim_rectangle(bound, ("M", "N", "ROW_BLOCK_SIZE", "COL_BLOCK_SIZE"))
    elif key in _WEIGHT_NORMS:
        _trim_rectangle(bound, ("M", "N", "BLOCK_ROW_SIZE", "BLOCK_COL_SIZE"))
    elif module in _CROSS_ENTROPY and symbol in _CROSS_ENTROPY_TILES:
        _trim_rectangle(bound, ("C", "D", "BLOCK_C", "BLOCK_D"))
    elif module in _CROSS_ENTROPY and symbol == "sum_and_scale":
        if 0 < bound["N"] <= bound["BLOCK_N"]:
            bound["BLOCK_N"] = _tile(bound["BLOCK_N"], bound["N"])
    elif key == ("flag_gems.ops.addmv", "addmv_backward_kernel"):
        # Matrix stores and vector reductions use independent launch tiles.
        _trim_rectangle(bound, ("M", "N", "BLOCK_M", "BLOCK_N"))
        _trim_rectangle(bound, ("M", "N", "REDUCE_M", "REDUCE_N"))
    elif key == ("flag_gems.ops.addr", "addr_backward_kernel"):
        # Both vector branches bind the same SSA accumulator. Keep their
        # types equal and preserve the three regions of the original grid.
        width = bound["BLOCK_M"]
        rows, cols = bound["M"], bound["N"]
        if (
            width == bound["BLOCK_N"]
            and 0 < min(rows, cols)
            and max(rows, cols) <= width
        ):
            bound["BLOCK_M"] = bound["BLOCK_N"] = _tile(width, max(rows, cols))
    elif key in _MASKED_RECTANGLES:
        _trim_rectangle(bound, _MASKED_RECTANGLES[key])
    elif (
        generated
        and module.startswith("_gen_module_rank_")
        and symbol == "_index_put_jit_function"
    ):
        # Generic index_put packs M and N into one grid-stride loop. Keep
        # num_n_tiles and the flattened tile numbering exactly unchanged.
        _trim_rectangle(bound, ("M", "N", "BLOCK_SIZE0", "BLOCK_SIZE1"))
    elif module == "flag_gems.ops.grouped_mm_backward" and symbol in (
        "_dmat1_kernel",
        "_dmat2_kernel",
    ):
        # Each group is a subinterval of M. An already aligned K or N
        # remains aligned because its full tile cannot shrink.
        _trim_dot(bound, (("M", "BM"), ("N", "BN"), ("K", "BK")))
    elif module == "flag_gems.ops.euclidean_dist_backward":
        if symbol == "_euclidean_dist_backward_dist_kernel":
            _trim_dot(bound, (("N", "BM"), ("M", "BN"), ("D", "BK")))
        elif symbol == "_euclidean_dist_backward_grad_kernel":
            # Both directions share this tile. Check both row counts before
            # shrinking either axis to preserve SPLIT and both loop bounds.
            largest = max(bound["M"], bound["N"])
            for tile in ("BM", "BN"):
                if 0 < largest <= bound[tile]:
                    bound[tile] = _tile(bound[tile], max(16, largest))
            _trim_dot(bound, (("D", "BD"),))
    elif key == ("flag_gems.ops.diag_embed_backward", "_diag_embed_backward_kernel"):
        if 0 < bound["n_total"] <= bound["BLOCK"]:
            bound["BLOCK"] = _tile(bound["BLOCK"], bound["n_total"])
    elif key in _MASKED_MATMULS:
        _trim_dot(bound, (("M", "BLOCK_M"), ("N", "BLOCK_N"), ("K", "BLOCK_K")))
    elif key == (
        "flag_gems.ops._scaled_dot_product_attention_math",
        "_sdpa_math_kernel",
    ):
        _trim_dot(bound, (("Q_CTX", "BLOCK_M"), ("KV_CTX", "BLOCK_N")))
    elif (
        key in _NORMALIZED_SCAN
        and bound["NORMALIZE"]
        and not bound["OUTPUT_SUMS"]
        and dims[0] == 1
        and bound["t"] == 1
        and 0 < bound["K"] <= bound["TILE"]
    ):
        bound["TILE"] = _tile(bound["TILE"], bound["K"])
    elif key == ("flag_gems.ops.trace_backward", "trace_backward_kernel"):
        # ATen uses a flattened interval of stride columns + 1. Preserve
        # the wrapper's actual element count, including tall matrices.
        if 0 < bound["num_diag"] <= bound["BLOCK_SIZE"]:
            bound["BLOCK_SIZE"] = _tile(bound["BLOCK_SIZE"], bound["num_diag"])
    elif key in _COPY_ABI or key in _ASSIGN_ABI:
        block = "BLOCK" if symbol == "_dense_select_forward" else "B"
        if 0 < bound["N"] <= bound[block]:
            bound[block] = _tile(bound[block], bound["N"])
    elif (
        generated
        and module.startswith("_gather_sparse_backward_gen_rank_")
        and symbol == "_gather_sparse_backward_kernel"
        and 0 < bound["nnz"] <= bound["BLOCK_SIZE"]
    ):
        bound["BLOCK_SIZE"] = _tile(bound["BLOCK_SIZE"], bound["nnz"])
    elif (
        generated
        and module.startswith("_gen_module_unsafe_index_put_")
        and symbol == "_unsafe_index_put_jit_function"
    ):
        capped = module.startswith("_gen_module_unsafe_index_put_ascend_")
        if not capped and dims != _index_grid(bound):
            return dims
        for name, dim in (("BLOCK_SIZE0", "M"), ("BLOCK_SIZE1", "N")):
            bound[name] = _tile(min(32, bound[name]), bound[dim])
        if not capped:
            return _index_grid(bound)
    return dims


def word_window(shape, strides, origin, capacity):
    """Return the bounded half-open span and logical origin in typed words."""
    if len(shape) != len(strides) or any(size < 0 for size in shape):
        raise ValueError("invalid view shape or rank")
    if not 0 <= origin <= capacity:
        raise ValueError("view origin outside storage")
    if any(size == 0 for size in shape):
        return origin, origin, 0
    first, last = origin, origin
    for size, stride in zip(shape, strides):
        delta = (size - 1) * stride
        first += min(delta, 0)
        last += max(delta, 0)
    if first < 0 or last >= capacity:
        raise ValueError("strided view outside storage")
    return first, last + 1, origin - first
