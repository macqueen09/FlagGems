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

"""Concrete data for bounded Common IR tensor fixtures.

Only use with the captured profiles that pass the CPU replay. Shape, index
range and storage checks are repeated before any device code is invoked.
"""

from math import prod

import numpy as np

_FLAT_CONV = {
    "core5_nchw_flat_bm256_dot": (3, 16, (0, 8, 16)),
    "core2_nchw_flat_bm256_dot": (4, 32, (0, 8, 16, 21)),
}


def _pairs(items, run, descending=True):
    groups = np.arange(items.size, dtype=np.int32).reshape(-1, run)
    scores = (items if descending else -items).reshape(-1, run)
    order = np.argsort(-scores, axis=1, kind="stable")
    out = np.empty((items.size, 2), dtype=np.float32)
    out[:, 0] = np.take_along_axis(scores, order, axis=1).ravel()
    out[:, 1] = np.take_along_axis(groups, order, axis=1).ravel().view(np.float32)
    return out.ravel()


def sample(record, metadata, access, seed):
    from tensor_reference import TYPES

    p = record["profile"]
    symbols = [k for k, ty in p["signature"].items() if ty.startswith("*")]
    if "descriptor" in p:
        desc = p["descriptor"]
        entries = [key for key in desc["fields"] if isinstance(key, str)]
        base = desc["index"] - sum(int(k) < desc["index"] for k in p["scalars"])
        symbols[base] = entries[0]
        symbols.extend(entries[1:])
    layout = [
        symbols[k] if k < len(symbols) else f"result{k}"
        for k in metadata.get("permutation", record["permutation"])
    ]
    rng = np.random.default_rng(seed)
    arrays = {}
    for key, ty, sh, mode in zip(
        layout, metadata["logical"], metadata["shapes"], access, strict=True
    ):
        dtype = TYPES[ty.removeprefix("!tt.ptr<").removesuffix(">")]
        n = prod(sh)
        if mode == "w":
            data = np.full(n, -59, dtype=dtype)
        elif dtype is np.bool_:
            data = rng.integers(0, 2, n).astype(dtype)
        elif np.dtype(dtype).kind == "i":
            data = rng.integers(1, 6, n, dtype=dtype)
        else:
            data = rng.uniform(0.125, 0.875, n).astype(dtype)
            if seed % 2 == 0:
                data[::3] *= -1
        if ty == "!tt.ptr<bf16>":
            # BF16 values represented exactly in the NumPy oracle.
            word = data.view(np.uint32)
            word[:] = (word + 32767 + ((word >> 16) & 1)) & np.uint32(0xFFFF0000)
        arrays[key] = data
    fn = record["fn"]
    extents = p.get("storage_elements", {})
    if fn in ("_attn_fwd_inner", "_attn_fwd_d256_inner") and "q_load_mask" in arrays:
        arrays["q_load_mask"][:] = 1
    if fn in ("_locked_multiply", "_atomic_min_propagate_nan"):
        # Make compare-and-swap ownership deterministic and include successful
        # updates. Inactive lanes in the lock helper alias the sentinel.
        lane = "out_offsets" if "out_offsets" in arrays else "offsets"
        n = arrays[lane].size
        arrays[lane][:] = rng.permutation(n)
        arrays["mask"][:] = 1
        if fn == "_locked_multiply":
            arrays["lock_ptr"][:] = 0
        else:
            base = arrays["base_ptr"]
            base[:n] = rng.uniform(-2, 8, n).astype(np.float32).view(np.int32)
    if fn == "cudnn_grid_sampler_backward_kernel" and arrays["grid_ptr"].size == 4:
        # Different corners keep simultaneous atomic destinations disjoint.
        arrays["grid_ptr"][:] = [-1, -1, 1, 1] if seed % 2 else [1, 1, -1, -1]
        arrays["grad_input_ptr"][:] = 0
        arrays["grad_grid_ptr"][:] = 0
    if fn in ("global_cumsum_flat_kernel", "global_cumsum_consecutive_kernel"):
        # Flat unique scatters every lane, so test distinct sorted elements
        # and a random inverse permutation. Consecutive unique also tests ties.
        mask = arrays["ne_result_ptr"]
        if fn == "global_cumsum_flat_kernel":
            mask[:] = 1
            mask[0] = 0
        else:
            mask[:] = rng.integers(0, 2, mask.size)
            mask[0] = 1
        data = arrays.get("sorted_data_ptr", arrays.get("data_ptr"))
        data[:] = np.cumsum(mask) + rng.uniform(-2, 2)
        if "tile_sum_ptr" in arrays:
            arrays["tile_sum_ptr"][:] = 0
        if "sorted_indices_ptr" in arrays:
            arrays["sorted_indices_ptr"][:] = rng.permutation(mask.size)
    if fn == "kernel_bucket_sort_topk" and extents.get("inputs") == 8:
        # Distinct first bytes, ties resolved in byte two, then ties in
        # both leading bytes. No case needs a third refinement.
        choices = (
            1.0 + np.arange(8, dtype=np.float32) * 2.0**-15,
            [32, 8, 2, 0.5, 0.125, 0.03125, 0.0, -1],
            1.0 + np.arange(8, dtype=np.float32) * 0.125,
            [0.5, 0.125, 0.03125, 0.0, -1, -4, -16, -64],
        )
        arrays["inputs"][:] = rng.permutation(choices[seed % 4])
        arrays["starts"][0] = seed % 3
        arrays["ends"][0] = 8 - (seed // 2) % 2
        arrays["indices"][:] = -59
        arrays["s_input_ids"][:] = -59
    if (
        fn in ("_sparse_decode_kernel", "triton_flash_mla_sparse_fwd")
        and extents.get("kv") == 1024
    ):
        for key in ("q", "kv"):
            v = arrays[key]
            v[:] = rng.integers(-4, 5, v.size) / 32
        arrays["indices"][:] = ([0, 1], [1, 0], [1, -1], [-1, 0])[seed % 4]
    if fn == "_process_bins" and p["scalars"].get("6") == 0x407FFC00:
        # One direct position and one tie avoid ordering colliding returns.
        bits = np.uint32(0x3F800000) + np.array([1023, 1020, 1019, 1017], np.uint32)
        arrays["logits"][:] = rng.permutation(bits.view(np.float32))
        arrays["in_range"][:] = 1
        arrays["in_range"][seed % 4] = 0
        arrays["ones"][:] = 1
        arrays["offs"][:] = rng.permutation(4)
        arrays["found_topk_values_ptrs"][:] = 0
        arrays["s_histogram_ptr"][:] = 0
        take = (arrays["logits"] > bits.view(np.float32)[1]) & (arrays["in_range"] != 0)
        arrays["s_histogram_ptr"][3] = np.count_nonzero(take)
    if fn == "_cp_gather_indexer_quant_cache_kernel" and extents.get("k_fp8_ptr") == 32:
        arrays["cu_seqlen_ptr"][:] = [0, 4]
        arrays["block_table_ptr"][0] = 0
        arrays["kv_cache_ptr"][:] = rng.integers(-128, 128, 32, dtype=np.int16).astype(
            np.int8
        )
    if fn == "_combine_topk_swa_indices_kernel" and extents.get("combined_ptr") == 8:
        arrays["query_start_loc_ptr"][:] = [seed % 3, seed % 3 + 2]
        arrays["seq_lens_ptr"][0] = 2 + seed % 4
        arrays["gather_lens_ptr"][0] = 2 + seed % 3
        arrays["topk_ptr"][:] = rng.integers(0, 4, 4)
    if (
        fn == "_compute_global_topk_indices_and_lens_kernel"
        and extents.get("global_indices_ptr") == 8
    ):
        arrays["token_to_req_indices_ptr"][:] = [0, 1]
        arrays["local_indices_ptr"][:] = [2, 0, 7, -1, -1, 4, 0, 3]
        arrays["block_table_ptr"][:] = rng.permutation(4)
        arrays["is_valid_token_ptr"][:] = [1, seed % 2]
    if fn == "_fp8_mqa_logits_kernel" and extents.get("Q") == 256:
        for key in ("Q", "K", "WEIGHTS"):
            v = arrays[key]
            v[:] = rng.integers(-8, 9, v.size) / 16
        arrays["K_SCALES"][:] = rng.integers(1, 5, 16) / 4
        arrays["CU_SEQLEN_KS"][:] = np.arange(16) % 3
        arrays["CU_SEQLEN_KE"][:] = 16 - np.arange(16) % 4
    if fn == "triton_sparse_mla_fwd_tle" and extents.get("kv") == 128:
        n = p["constants"]["SQ"]
        for key in ("q", "kv"):
            v = arrays[key]
            v[:] = rng.integers(-8, 9, v.size) / 32
        indices = arrays["indices"].reshape(n, 4)
        for j, v in enumerate(indices):
            v[:] = rng.permutation(4) % n
            v[-((seed + j) % 3 + 1)] = -1
    if fn == "_dense_decode_kernel" and extents.get("KV_cache") == 128:
        arrays["Block_table"][0] = 0
        arrays["Seq_lens"][0] = 1 + seed % 4
        for key in ("Q_ptr", "KV_cache"):
            v = arrays[key]
            v[:] = rng.integers(-8, 9, v.size) / 32
    if fn == "triton_lighting_indexer_k_tiled" and extents.get("q_index") in (64, 256):
        arrays["cu_bg_seqlens"][0] = 0
        arrays["cu_ed_seqlens"][0] = p["constants"]["K"]
        for key in ("q_index", "k_index", "weights"):
            v = arrays[key]
            v[:] = rng.integers(-4, 5, v.size) / 16
    if fn == "flash_mla_attn_kernel" and extents.get("Kv_cache") == 128:
        arrays["Req_to_tokens"].fill(0)
        arrays["B_seq_len"][0] = 1 + seed % 4
        for key in ("Q_ptr", "Kv_cache"):
            v = arrays[key]
            v[:] = rng.integers(-8, 9, v.size) / 32
    if fn == "sparse_attn_triton_kernel" and extents.get("KV") == 64:
        # The generic kernel skips a -1 sentinel. The Ascend kernel clamps
        # negative positions and drops positions past the end of the cache.
        asc = "/_ascend/" in record["module"]
        choices = (
            [1, 3, 0, 2],
            [0, 1, -1, 2],
            [2, 1, 1, 0],
            [0, 2, 3, 4 if asc else -1],
        )
        arrays["topk_idxs"][:] = choices[seed % 4]
        for key in ("Q", "KV", "attn_sink"):
            v = arrays[key]
            v[:] = rng.integers(-8, 9, v.size) / 32
    if fn == "fused_moe_kernel_gptq_awq" and extents.get("a_ptr") == 16:
        arrays["sorted_token_ids_ptr"].fill(1)
        arrays["sorted_token_ids_ptr"][seed % 16] = 0
        arrays["expert_ids_ptr"][0] = -1 if seed % 4 == 0 else 0
        arrays["num_tokens_post_padded_ptr"][0] = 16
        arrays["b_scale_ptr"][:] = rng.integers(1, 5, 16) / 32
        arrays["a_ptr"][:] = rng.integers(-4, 5, 16) / 8
        arrays["topk_weights_ptr"][0] = 0.75
    if fn in {
        "core1_nhwc_wxt_rows4_preload_dot",
        "core4_wxt_m128_rows4_k64_64_32_batch_dot",
    }:
        # Dyadic inputs give a bit-exact independent convolution reference.
        for key in ("XP", "WP", "WP64", "WP32"):
            if key in arrays:
                buf = arrays[key]
                buf[:] = rng.integers(-4, 5, buf.size) / 32
    if fn == "core3_parity_bank_wx_aic_dot":
        for key in ("BANK", "WP"):
            buf = arrays[key]
            buf[:] = rng.integers(-4, 5, buf.size) / 32
    if fn in _FLAT_CONV:
        # Products and their entire sum are exactly representable in FP32.
        for key in ("XP", "WP"):
            v = arrays[key]
            v[:] = rng.integers(-4, 5, v.size) / 32
    if fn == "_xlogy_tle" and p.get("storage_elements") == {"Y": 23, "OUT": 23}:
        # Two programs share a seven-element tail. Include 1 (log exactly zero)
        # and values on either side of it in each program.
        y = arrays["Y"]
        y[:] = rng.uniform(0.5, 2, y.size)
        y[::5] = 1
        y[[1, 16]] = 0.5
        y[[2, -1]] = 2
    if fn == "_scale_from_u64_bf16":
        # The helper ABI passes live scalar operands through one-word GM slots.
        exponent = (1, 120, 127, 132)[seed % 4]
        next(iter(arrays.values()))[0] = np.asarray(
            (exponent << 56) | 0x123456789ABCDE, dtype=np.uint64
        ).view(np.int64)
    if fn == "_trsm_update_register":
        n = p["constants"]["BM"]
        for key in ("a_cols", "rr", "col_offs"):
            arrays[key][:] = rng.permutation(n)
        # Exercise masked columns with nonzero destination data.
        arrays["col_mask"][:] = (np.arange(n) + seed) % 3 != 0
    if (
        fn in ("_apply_kernel_compact", "_apply_kernel")
        and record["module"] == "ops/_sparse_semi_structured_apply.py"
        and arrays["mask_ptr"].size == 32
    ):
        # Two selected entries per four adjacent elements in both directions.
        row, col = np.indices((16, 16))
        selected = (row + col + seed) % 4 < 2
        bits = selected.reshape(2, 2, 2, 2, 2, 2, 4).transpose(0, 4, 1, 5, 2, 3, 6)
        arrays["mask_ptr"][:] = np.packbits(bits.ravel(), bitorder="little").view(
            np.int8
        )
    if (
        fn in ("_radix_scatter", "_radix_fused_local_scatter")
        and p["constants"]["TILES"] == 1
    ):
        arrays["offsets"][:] = 0
        if fn == "_radix_scatter":
            # One tile already sorted by the packed high digit.
            arrays["indices_local"][:] = 8 * np.arange(8) + rng.permutation(8)
    if fn == "_pack_weight_slice_co_ci":
        # The original caller supplies separate input/output channel tiles.
        # Sample distinct lanes so the transpose writes each output only once.
        for symbol, extent in (("c", "CG"), ("n", "CO")):
            indices = arrays[symbol]
            indices[:] = rng.choice(
                p["constants"][extent], size=indices.size, replace=False
            )
    if fn == "topk_fp8_row_radix_tle_kernel":
        # E4M3FN encodes positive finite powers 2**-3 .. 2**3.
        words = rng.choice(
            np.array([32, 40, 48, 56, 64, 72, 80], np.uint8), len(arrays["X"])
        )
        words[::4] |= np.uint8(128)
        arrays["X"][:] = words.view(np.int8)
        arrays["Scale"][:] = 0.5
    if (
        fn in ("histc_kernel", "histc_kernel_simple")
        and "inp_ptr" in arrays
        and metadata["shapes"] == [[7], [4]]
    ):
        arrays["inp_ptr"][:] = (
            [-0.5, -0.1, 0.5, 0.125, 0.0, float("nan"), -1.0]
            if seed % 2 == 0
            else [0.0] * 5 + [0.5, 0.5]
        )
        arrays["out_ptr"][:] = np.arange(4) if seed >= 123 else 0
    if fn == "transform_exponential_f64" and "u" in arrays:
        arrays["u"][:] = np.abs(arrays["u"])
        if seed % 2 == 0:
            arrays["u"][0] = 1
    if (
        fn == "_tsqr_tree_kernel"
        and p["constants"].get("IBN") == 4
        and "Rblocks" in arrays
    ):
        blocks = arrays["Rblocks"].reshape(-1, 4, 4)
        blocks[:] = np.triu(blocks) + np.eye(4, dtype=blocks.dtype)
    if fn == "_compute_tiled_matmul" and "mask_c" in arrays:
        # The checked write-only ABI requires complete output coverage.
        arrays["mask_c"][:] = 1
    if fn == "topk_kernel_radix_tle" and seed % 2 == 0:
        # Cross the K-th value tie with lower indices taking priority.
        arrays["X"][::3] = arrays["X"][1::3].max() + 1
    if "descriptor" in p:
        if fn in ("_varlen_copy_kernel", "block_diag_varlen_general_kernel"):
            data = [1, 1, 2, 3]
            if fn == "_varlen_copy_kernel":
                for k, v in zip(
                    ("row_off_ptr", "col_off_ptr", "rows_ptr", "cols_ptr"), data
                ):
                    arrays[k][:] = v
            else:
                arrays["meta_ptr"][:] = data
        if fn == "_flatten_general_kernel":
            arrays["shapes"][:] = [3, 2]
            arrays["strides"][:] = [2, 1]
        if fn == "_inf_tie_count_kernel":
            arrays["source"][:3] = [1, -1, np.nan]
            arrays["norm"][:] = 1
            arrays["count_ptr"][:] = [0, seed % 5]
        if fn == "foreach_maximum_backward_kernel":
            arrays["source"][:3] = [0.5, 0.25, 0.75]
        if fn == "foreach_norm_backward_kernel":
            arrays["norm"][:] = np.linalg.norm(arrays["source"])
        if fn.endswith("_p4") or fn == "_binary_wide_body":
            for key, data in arrays.items():
                if key != "dest" and data.dtype == np.int64:
                    data.view(np.float16)[:] = rng.uniform(-1, 1, data.size * 4)
    if fn == "_argsort_narrow_tiles":
        data = arrays["inp"]
        data[:] = rng.integers(-32768, 32768, data.size, dtype=np.int16)
        data[::4] = -17
        data[:6] = [32767, -32768, 0, 0, 32767, -32768]
    if fn == "_store_stride_two_row":
        arrays["c"][:] = np.arange(4)
        arrays["live"][:] = 1
        arrays["live"][2::5] = 0
    if fn in (
        "index_copy_tv_kernel",
        "index_put_tv_kernel",
        "index_put_accumulate_tv_kernel",
        "index_select_tv_kernel",
        "embedding_tv_kernel",
    ):
        arrays["indices" if "indices" in arrays else "index"][:] = rng.permutation(
            [0, 5, 2]
        )
    if "tgt_ptr" in arrays:
        classes = p["scalars"][str(list(p["signature"]).index("C"))]
        arrays["tgt_ptr"][:] = np.arange(arrays["tgt_ptr"].size) % classes
        if seed % 2 == 0:
            arrays["tgt_ptr"][1::3] = 8
    if fn == "_gs2d_kernel":
        arrays["meta_ptr"][:] = [1, 4, 4, 16, 16, 4, 1, 16, 8, 2, 1, 2, 4]
    if fn == "_gs3d_kernel":
        arrays["meta_ptr"][:] = [1, 3, 4, 4, 48, 48, 16, 4, 1, 24, 12, 6, 3, 1, 2, 2, 2]
    if fn == "_write_grad" and "offsets" in arrays:
        arrays["offsets"][:] = rng.permutation(arrays["offsets"].size)
        arrays["mask"][:] = 1
        if seed % 2 == 0:
            arrays["mask"][::2] = 0
    if fn == "scatter_reduce_amax_2d_kernel":
        arrays["index_ptr"][:] = rng.permutation(arrays["index_ptr"].size)
    if fn == "_any_kernel" and "dst" in arrays:
        arrays["dst"][:] = 0
        arrays["src"][:] = False
        if seed % 2:
            arrays["src"][-1] = True
    if fn in ("_kernel_H32_D128", "_kernel_H64_D128"):
        arrays["block_table_ptr"][:] = 0
        arrays["context_lens_ptr"][:] = (64, 17, 0, 63)[(seed - 1) % 4]
    if fn == "_fused_qkv_kernel":
        arrays["slot_mapping_ptr"][:] = (0, 1, -1, 1)[(seed - 1) % 4]
        arrays["position_ids_ptr"][:] = seed % 2
        phase = rng.uniform(-np.pi, np.pi, (2, 32)).astype(np.float32)
        arrays["cos_sin_cache_ptr"][:] = np.column_stack(
            (np.cos(phase), np.sin(phase))
        ).ravel()
    if fn == "_ub_bilinear2d_kernel" and arrays["ptr_i"].size == 8:
        arrays["ptr_i"][:] = rng.integers(-16, 17, 8) / 16.0
    if fn == "_index_add_contiguous_suffix_kernel" and arrays["index"].size == 3:
        arrays["index"][:] = np.array(
            ([0, 1, 1], [1, 0, 0], [1, 1, 1], [0, 0, 0])[seed % 4]
        )
        for key in ("src", "out"):
            arrays[key][:] = rng.integers(-16, 17, arrays[key].size) / 16.0
    if (
        fn == "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
        and "/fla/" in record["module"]
    ):
        for key in ("w", "k", "v", "h0"):
            if key in arrays:
                buf = arrays[key]
                buf[:] = rng.integers(-4, 5, buf.size) / 32.0
        gate = arrays["g"]
        gate[:] = -np.cumsum(rng.integers(1, 5, gate.size)) / 64.0
    if fn == "solve_tril_16x16_kernel":
        # The kernel inverts I + L. Each input block contains only L.
        a = rng.uniform(-0.125, 0.125, (2, 16, 16))
        arrays["A"][:] = np.tril(a, -1).ravel()
    if fn == "_fold_local" and arrays["src"].size == 36:
        arrays["src"][:] = rng.integers(-16, 17, 36) / 16.0
    if fn == "merge_16x16_to_64x64_inverse_kernel":
        a = np.eye(64) + np.tril(rng.uniform(-0.08, 0.08, (64, 64)), -1)
        arrays["A"][:] = a.ravel()
        arrays["Ad"][:] = np.linalg.inv(
            np.array([a[i : i + 16, i : i + 16] for i in range(0, 64, 16)])
        ).ravel()
    if fn == "_gru_timeloop_hsplit_kernel":
        for name in ("u_ptr", "hx_ptr", "w_hh_ptr"):
            arrays[name][:] = rng.uniform(-0.35, 0.35, arrays[name].size)
    if fn == "_sturm_norm_sqrt_w4_sym_kernel":
        # Positive definite tridiagonal, with squared off-diagonal entries.
        tri = rng.uniform(1, 3, 7)
        tri[1::2] = rng.uniform(0.01, 0.125, 3) ** 2
        arrays["E2H"][:] = tri
        arrays["E2L"][:] = tri - arrays["E2H"].astype(np.float64)
        arrays["O"][:] = 0.0
    if fn == "_hash_slot_kernel":
        arrays["key_ptr"][:] = rng.permutation([1, 2, 3, 4])
        arrays["table_ptr"][:] = -1
        if seed % 2 == 0:
            arrays["table_ptr"][0] = 6
    if fn == "_inverse_solve_kernel" and "GOOD" in arrays:
        arrays["STATE"][:] = 0
        arrays["GOOD"][:] = seed % 2
        a = np.tril(arrays["A"][:16].reshape(4, 4))
        a[np.diag_indices(4)] += 2
        arrays["A"][:16] = a.ravel()
        arrays["I"][:16] = np.linalg.inv(a).ravel()
    if fn == "matmul_kernel" and record["module"].endswith("/matmul_int8.py"):
        for key in ("a_ptr", "b_ptr"):
            arrays[key][:] = rng.integers(-32, 32, arrays[key].size, dtype=np.int8)
    if fn == "_row_select":
        arrays["Index"][:] = np.arange(arrays["Index"].size)
        arrays["Q"][:] = rng.permutation(
            np.arange(16, 16 + arrays["Q"].size, dtype=np.int8)
        )
        arrays["S"][:] = 0.5 if seed % 2 else -2
    if fn == "_sort_stream":
        arrays["Src"][:] = _pairs(arrays["X"], 8, p["constants"]["DESC"])
    if fn != "sort_kernel" and ("WorkGM" in arrays or "SortGM" in arrays):
        packed = arrays.get("WorkGM", arrays.get("SortGM"))
        size = min(packed.size // 2, 32)
        scores = (
            rng.permutation(size).astype(np.float32)
            if seed % 2
            else rng.integers(-3, 5, size).astype(np.float32)
        )
        packed[: 2 * size] = _pairs(scores, 8)
    if fn.startswith("_chol_"):
        for key in ("l_ptr", "a_ptr"):
            arrays[key] *= 0.125
            arrays[key][::17] = 2.0
    if fn.startswith("cholesky_solve"):
        arrays["L_ptr"][:] = np.abs(arrays["L_ptr"]) + 1
    return list(arrays.values())


def inactive(record, row, arrays):
    """Only an empty MQA context may leave all output tensors untouched."""
    if record["fn"] not in ("_kernel_H32_D128", "_kernel_H64_D128"):
        return False
    return int(arrays[row["permutation"].index(3)][0]) == 0


def cross_check(record, row, arrays, expected):
    """Also check selected SSA results against independent CPU array formulas."""
    fn = record["fn"]
    profile = record["profile"]
    params = profile["constants"]
    extents = profile.get("storage_elements", {})
    pos = row["permutation"].index
    if fn in ("_fused_real_stft", "_fused_real_full_stft", "_fused_stft"):
        meta = params["META"]
        if meta[:9] == [1, 8, 8, 4, 8, 0, 8, 1, 1] and meta[9:16] == [False] * 6 + [
            True
        ]:
            # One complete window. Slice the full spectrum for one-sided output.
            count = meta[19]
            values = arrays[pos(0)][:8].astype(np.float64) * arrays[pos(1)][:8]
            want = np.fft.fft(values)[:count] * meta[18]
            actual = expected[pos(2)][: 2 * count].view(np.complex64)
            np.testing.assert_allclose(actual, want, rtol=2e-5, atol=1e-6)
            return dict(oracle="windowed_fft", elements=2 * count)
    if (
        fn in ("_attn_fwd_inner", "_attn_fwd_d256_inner")
        and params["STAGE"] == 3
        and params["BLOCK_M"]
        == params["HEAD_DIM"]
        == params["BLOCK_N"]
        == params["KV_CTX"]
        == 16
        and not params["HAS_ATTN_MASK"]
        and not params["fp8_v"]
    ):
        scale = profile["scalars"][str(list(profile["signature"]).index("qk_scale"))]
        acc, norm, maximum = (arrays[pos(i)] for i in range(3))
        q, k, v = (
            arrays[pos(i)].reshape(16, 16).astype(np.float32) for i in range(3, 6)
        )
        score = (q @ k.T) * np.float32(scale * np.log2(np.e))
        peak = np.maximum(maximum, score.max(1))
        weights = np.exp2(score - peak[:, None])
        alpha = np.exp2(maximum - peak)
        prob = weights.astype(np.float16).astype(np.float32)
        update = acc.reshape(16, 16) * alpha[:, None] + prob @ v
        normalizer = norm * alpha + weights.sum(1)
        for j, want in enumerate((update.ravel(), normalizer, peak)):
            np.testing.assert_allclose(expected[pos(8 + j)], want, rtol=2e-5, atol=2e-6)
        return dict(oracle="online_attention_update", elements=288)
    if fn == "_locked_multiply":
        want = arrays[pos(0)].copy()
        want[arrays[pos(2)]] *= arrays[pos(3)]
        np.testing.assert_array_equal(expected[pos(0)], want)
        np.testing.assert_array_equal(expected[pos(1)], arrays[pos(1)])
        return dict(
            oracle="multiply_and_release", elements=want.size + arrays[pos(1)].size
        )
    if fn == "_atomic_min_propagate_nan":
        want = arrays[pos(0)].copy().view(np.float32)
        ids = arrays[pos(1)]
        want[ids] = np.minimum(want[ids], profile["scalars"]["2"])
        np.testing.assert_array_equal(expected[pos(0)], want.view(np.int32))
        return dict(oracle="disjoint_minimum", elements=want.size)
    if fn in ("global_cumsum_flat_kernel", "global_cumsum_consecutive_kernel"):
        flat = fn == "global_cumsum_flat_kernel"
        x = arrays[pos(2)]
        unique, starts, inverse = np.unique(x, return_index=True, return_inverse=True)
        back = inverse.copy()
        if flat:
            back[arrays[pos(3)]] = inverse
        size = unique.size
        idx = 4 if flat else 3
        np.testing.assert_array_equal(expected[pos(idx)][:size], unique)
        np.testing.assert_array_equal(expected[pos(idx + 1)][: x.size], back)
        np.testing.assert_array_equal(expected[pos(idx + 2)][:size], starts)
        return dict(oracle="unique_runs_and_inverse", elements=2 * size + x.size)
    if fn == "_tbqkv_tle_kernel":
        # A second read of the same UB tile must observe the bias/scale write.
        # Compare the whole Q, K and V payloads with an independent formula.
        scale, length, heads, width, depth, blocks = (
            profile["scalars"][str(i)] for i in range(5, 11)
        )
        programs = profile["grid"][0]
        batch, tail = divmod(programs, 3 * heads * blocks)
        if tail or not batch or heads * depth != width:
            raise ValueError("incomplete QKV reference geometry")
        size = batch * length * width
        x = arrays[pos(0)][: 3 * size].reshape(batch, length, 3, width)
        bias = arrays[pos(1)][: 3 * width].reshape(3, width)
        values = (x.astype(np.float32) + bias).reshape(batch, length, 3, heads, depth)
        values[:, :, 0] *= np.float32(scale)
        for part in range(3):
            dst = expected[pos(2 + part)]
            want = values[:, :, part].transpose(0, 2, 1, 3).ravel().astype(dst.dtype)
            np.testing.assert_allclose(dst[:size], want, rtol=1e-5, atol=1e-6)
        return dict(oracle="qkv_bias_scale_after_tile_update", elements=3 * size)
    if fn == "kernel_bucket_sort_topk" and extents.get("inputs") == 8:
        lo = int(arrays[pos(3)][0])
        hi = int(arrays[pos(4)][0])
        want = np.argsort(-arrays[pos(0)][lo:hi])[:2] + lo
        np.testing.assert_array_equal(np.sort(expected[pos(1)]), np.sort(want))
        return dict(oracle="descending_slice_topk", elements=2)
    if fn == "_splitkv_combine_kernel" and extents.get("o_part_ptr") == 66048:
        values = arrays[pos(0)].reshape(-1, 512)[[0, 128]].astype(np.float64)
        scores = arrays[pos(1)][[0, 128]].astype(np.float64)
        lse = np.logaddexp(*scores)
        ref = (np.exp(scores - lse) @ values).astype(np.float32)
        word = ref.view(np.uint32)
        word[:] = (word + 32767 + ((word >> 16) & 1)) & np.uint32(0xFFFF0000)
        np.testing.assert_allclose(
            expected[pos(3)], ref.astype(np.float16), rtol=1e-3, atol=2e-5
        )
        np.testing.assert_allclose(expected[pos(4)], lse, rtol=1e-5, atol=1e-6)
        return dict(oracle="split_kv_two_partitions", elements=513)
    if (
        fn in ("_sparse_decode_kernel", "triton_flash_mla_sparse_fwd")
        and extents.get("kv") == 1024
    ):
        decode = fn == "_sparse_decode_kernel"
        q = arrays[pos(0)].astype(np.float64)
        kv = arrays[pos(1)].astype(np.float64).reshape(-1, 512)
        ids = arrays[pos(4 if decode else 2)]
        keys = kv[ids[(ids >= 0) & (ids < len(kv))]]
        score = (keys @ q) * params["sm_scale"]
        largest = score.max()
        exps = np.exp(score - largest)
        weights = exps.astype(np.float32)
        word = weights.view(np.uint32)
        word[:] = (word + 32767 + ((word >> 16) & 1)) & np.uint32(0xFFFF0000)
        ref = (weights @ keys) / exps.sum()
        np.testing.assert_allclose(
            expected[pos(7 if decode else 5)], ref, rtol=0.005, atol=2e-5
        )
        np.testing.assert_allclose(
            expected[pos(8 if decode else 7)],
            largest + np.log(exps.sum()),
            rtol=1e-5,
            atol=1e-6,
        )
        if not decode:
            np.testing.assert_allclose(expected[pos(6)], largest, rtol=1e-5, atol=1e-6)
        return dict(oracle="sparse_mla_bf16", elements=513 if decode else 514)
    if fn == "_process_bins" and profile["scalars"].get("6") == 0x407FFC00:
        valid = arrays[pos(1)] != 0
        values = arrays[pos(0)]
        cutoff = np.array([0x3F800000 + 1020], np.uint32).view(np.float32)[0]
        direct = valid & (values > cutoff)
        tied = valid & (values == cutoff)
        keep = np.concatenate((arrays[pos(3)][direct], arrays[pos(3)][tied]))
        histogram = arrays[pos(7)].copy()
        histogram[3] = keep.size
        np.testing.assert_array_equal(expected[pos(4)], [direct.sum()])
        np.testing.assert_array_equal(expected[pos(7)], histogram)
        out = arrays[pos(9)].copy()
        out[: keep.size] = keep
        np.testing.assert_array_equal(expected[pos(9)], out)
        return dict(oracle="radix_prefix_and_tie", elements=9)
    if fn == "_cp_gather_indexer_quant_cache_kernel" and extents.get("k_fp8_ptr") == 32:
        np.testing.assert_array_equal(expected[pos(2)], arrays[pos(0)])
        np.testing.assert_array_equal(expected[pos(3)], arrays[pos(1)])
        return dict(oracle="byte_and_scale_gather", elements=36)
    if fn == "_combine_topk_swa_indices_kernel" and extents.get("combined_ptr") == 8:
        seq = int(arrays[pos(4)][0])
        first = seq - int(arrays[pos(5)][0])
        rows = np.full((2, 4), -1, np.int32)
        lengths = []
        for j in range(2):
            end = seq - 1 + j
            top = min(end // 2, 2)
            start = max(end - 2, 0)
            recent = np.arange(start, end) + 4 - first
            rows[j, :top] = arrays[pos(2)][2 * j : 2 * j + top]
            rows[j, top : top + recent.size] = recent
            lengths.append(top + recent.size)
        np.testing.assert_array_equal(expected[pos(0)], rows.ravel())
        np.testing.assert_array_equal(expected[pos(1)], lengths)
        return dict(oracle="topk_sliding_window", elements=10)
    if (
        fn == "_compute_global_topk_indices_and_lens_kernel"
        and extents.get("global_indices_ptr") == 8
    ):
        local = arrays[pos(2)].reshape(2, 4)
        table = arrays[pos(4)].reshape(2, 2)
        idx = table[arrays[pos(3)][:, None], np.maximum(local, 0) // 4]
        slots = np.where(local < 0, -1, 4 * idx + local % 4)
        lengths = (local >= 0).sum(1) * (arrays[pos(5)] != 0)
        np.testing.assert_array_equal(expected[pos(0)], slots.ravel())
        np.testing.assert_array_equal(expected[pos(1)], lengths)
        return dict(oracle="paged_global_indices", elements=10)
    if fn == "_fused_q_kv_rmsnorm_kernel" and extents.get("q_ptr") == 8:
        for start in (0, 3):
            x = arrays[pos(start)].astype(np.float64)
            result = (
                x
                * arrays[pos(start + 2)]
                / np.sqrt(np.mean(x * x) + profile["scalars"]["10"])
            )
            np.testing.assert_allclose(
                expected[pos(start + 1)], result, rtol=2e-5, atol=2e-6
            )
        return dict(oracle="independent_q_kv_rms", elements=16)
    if fn == "_fp8_mqa_logits_kernel" and extents.get("Q") == 256:
        q, k = [arrays[pos(i)].astype(np.float64).reshape(16, 16) for i in (0, 1)]
        values = (
            np.maximum(q @ k.T * arrays[pos(2)][None, :], 0) * arrays[pos(3)][:, None]
        )
        offsets = np.arange(16)
        mask = (offsets >= arrays[pos(4)][:, None]) & (
            offsets < arrays[pos(5)][:, None]
        )
        np.testing.assert_allclose(
            expected[pos(6)],
            np.where(mask, values, -np.inf).ravel(),
            rtol=1e-5,
            atol=1e-6,
        )
        return dict(oracle="scaled_mqa_fp16", elements=values.size)
    if fn == "triton_lighting_indexer_k_tiled" and extents.get("q_index") in (64, 256):
        q = arrays[pos(0)].astype(np.float64).reshape(-1, 16)
        k = arrays[pos(1)].astype(np.float64).reshape(-1, 16)
        values = np.maximum(q @ k.T, 0) * arrays[pos(4)][:, None]
        np.testing.assert_allclose(
            expected[pos(5)], values.sum(0), rtol=1e-3, atol=1e-5
        )
        return dict(oracle="weighted_index_scores", elements=k.shape[0])
    if fn == "triton_sparse_mla_fwd_tle" and extents.get("kv") == 128:
        n = params["SQ"]
        q = arrays[pos(0)].astype(np.float64).reshape(n, 16, 32)
        kv = arrays[pos(1)].astype(np.float64).reshape(4, 32)
        ix = arrays[pos(2)].reshape(n, 4)
        out = expected[pos(3)].reshape(n, 16, 16)
        lse = expected[pos(4)].reshape(n, 16)
        for batch, idx in enumerate(ix):
            cache = kv[idx[(idx >= 0) & (idx < n)]]
            score = (q[batch] @ cache.T) * params["sm_scale"]
            probs = np.exp(score - score.max(1, keepdims=True))
            logsum = np.log2(np.exp(score).sum(1))
            weight = probs.astype(np.float32)
            words = weight.view(np.uint32)
            words[:] = (words + 32767 + ((words >> 16) & 1)) & np.uint32(0xFFFF0000)
            ref = weight @ cache[:, :16] / probs.sum(1, keepdims=True)
            np.testing.assert_allclose(out[batch], ref, rtol=0.005, atol=5e-4)
            np.testing.assert_allclose(lse[batch], logsum, rtol=0.005, atol=5e-4)
        return dict(oracle="sparse_mla_kv_and_log2", elements=out.size + lse.size)
    if fn == "_dense_decode_kernel" and extents.get("KV_cache") == 128:
        q = arrays[pos(0)].astype(np.float64).reshape(16, 32)
        length = int(arrays[pos(3)][0])
        kv = arrays[pos(1)].astype(np.float64).reshape(4, 32)[:length]
        score = q @ kv.T * profile["scalars"]["16"]
        weight = np.exp(score - score.max(1, keepdims=True))
        z = weight.astype(np.float16).astype(np.float64) @ kv[:, :16]
        np.testing.assert_allclose(
            expected[pos(4)],
            (z / weight.sum(1, keepdims=True)).ravel(),
            rtol=0.001,
            atol=1.5e-4,
        )
        np.testing.assert_allclose(
            expected[pos(5)], np.log(np.exp(score).sum(1)), rtol=1e-5, atol=2e-6
        )
        return dict(oracle="dense_mla_tail", elements=z.size + 16)
    if fn == "flash_mla_attn_kernel" and extents.get("Kv_cache") == 128:
        pos = row["permutation"].index
        q = arrays[pos(0)].astype(np.float64).reshape(16, 32)
        length = int(arrays[pos(3)][0])
        kv = arrays[pos(1)].astype(np.float64).reshape(4, 32)[:length]
        scores = (q @ kv.T) * profile["scalars"]["5"]
        prob = np.exp(scores - scores.max(axis=1, keepdims=True))
        # The value product consumes a half-precision cast of the unnormalized scores.
        ref = (prob.astype(np.float16).astype(np.float64) @ kv[:, :16]) / prob.sum(
            axis=1, keepdims=True
        )
        np.testing.assert_allclose(
            expected[pos(4)], ref.ravel(), rtol=0.001, atol=0.00015
        )
        return {"oracle": "paged_mla_tail", "elements": ref.size, "length": length}
    if fn == "sparse_attn_triton_kernel" and extents.get("KV") == 64:
        pos = row["permutation"].index
        idx = arrays[pos(4)]
        if "/_ascend/" in record["module"]:
            idx = np.maximum(0, idx[idx < 4])
        else:
            idx = idx[idx != -1]
        kv = arrays[pos(1)].astype(np.float64).reshape(4, 16)[idx]
        q = arrays[pos(0)].astype(np.float64).reshape(16, 16)
        sink = arrays[pos(3)][:, None]
        scores = (q @ kv.T) * 0.25
        peak = scores.max(axis=1, keepdims=True)
        prob = np.exp(scores - peak)
        denom = prob.sum(axis=1, keepdims=True) + np.exp(sink - peak)
        # The source rounds the unnormalized probabilities and the result to BF16.
        ref = (prob @ kv) / denom
        heads = profile["scalars"][str(list(profile["signature"]).index("H_ACTUAL"))]
        n = heads * 16
        np.testing.assert_allclose(
            expected[pos(2)][:n], ref[:heads].ravel(), rtol=0.009, atol=0.00065
        )
        np.testing.assert_array_equal(expected[pos(2)][n:], arrays[pos(2)][n:])
        return {"oracle": "sparse_attention_sink", "elements": n, "valid": idx.size}
    if fn == "fused_moe_kernel_gptq_awq" and extents.get("a_ptr") == 16:
        pos = row["permutation"].index
        expert = int(arrays[pos(7)][0])
        a = arrays[pos(0)].astype(np.float32)
        b = arrays[pos(1)].astype(np.float32).reshape(16, 16)
        scale = arrays[pos(3)].astype(np.float32)
        zp = arrays[pos(4)].astype(np.float32)
        routed = arrays[pos(5)][0]
        ref = ((b - zp[:, None]) @ a) * scale * routed if expert >= 0 else np.zeros(16)
        np.testing.assert_array_equal(expected[pos(2)], ref.astype(np.float16))
        return {"oracle": "w8a16_expert", "elements": ref.size, "expert": expert}
    if (
        fn
        in {
            "core1_nhwc_wxt_rows4_preload_dot",
            "core4_wxt_m128_rows4_k64_64_32_batch_dot",
        }
        and params.get("B") == 1
    ):
        pos = row["permutation"].index
        h, w = params["HO"], params["WO"]
        if fn == "core1_nhwc_wxt_rows4_preload_dot":
            stride, cin, cout, k = 1, 64, 32, 3
            wt = arrays[pos(1)].reshape(k, k, cout, cin)
            dest = pos(2)
        else:
            stride, cin, cout, k = 2, 32, 64, 5
            # Recover spatial taps independently of the dot order.
            paired = arrays[pos(1)].reshape(5, 2, 64, 2, 32)
            paired = paired.transpose(0, 1, 3, 2, 4).reshape(5, 4, 64, 32)
            tail = arrays[pos(2)].reshape(5, 1, 64, 32)
            wt = np.concatenate((paired, tail), axis=1)
            dest = pos(3)
        x = arrays[pos(0)].astype(np.float32).reshape(-1, params["XW"], cin)
        ref = np.zeros((cout, h, w), dtype=np.float32)
        for iy in range(k):
            for ix in range(k):
                window = x[iy : iy + stride * h : stride, ix : ix + stride * w : stride]
                ref += np.einsum("oc,yxc->oyx", wt[iy, ix].astype(np.float32), window)
        np.testing.assert_array_equal(expected[dest], ref.astype(np.float16).ravel())
        return {
            "oracle": "nhwc_cross_correlation",
            "elements": ref.size,
            "stride": stride,
        }
    if fn == "core4_pack_4rows_1024_flat" and params.get("B") == 1:
        pos = row["permutation"].index
        x = arrays[pos(0)].reshape(32, 210, 210)
        # Only the top/left halo and 210 x 210 live pixels are written.
        # Five columns of row padding and the last guard row retain the caller's data.
        out = arrays[pos(1)].copy().reshape(-1, 216, 32)
        out[:211, :211] = np.pad(x.transpose(1, 2, 0), ((1, 0), (1, 0), (0, 0)))
        np.testing.assert_array_equal(expected[pos(1)], out.ravel())
        return {
            "oracle": "channel_last_left_halo",
            "elements": out.size,
            "preserve": out.size - 211 * 211 * 32,
        }
    if (
        fn == "core1_pack_row_128_flat"
        and params.get("B") == 1
        and params.get("XW") == 130
    ):
        pos = row["permutation"].index
        x = arrays[pos(0)].reshape(64, params["HI"], 128)
        ref = np.pad(x, ((0, 0), (1, 1), (1, 1))).transpose(1, 2, 0)
        np.testing.assert_array_equal(expected[pos(1)], ref.ravel())
        return {"oracle": "channel_last_halo", "elements": ref.size}
    if fn == "core2_unpad_slots_to_29x29" and params.get("B") == 1:
        pos = row["permutation"].index
        slots = arrays[pos(0)].reshape(32, 32, 32)
        ref = np.concatenate((slots[:, :24, :29], slots[:, -5:, :29]), axis=1)
        np.testing.assert_array_equal(expected[pos(1)], ref.ravel())
        return {"oracle": "overlap_crop", "elements": ref.size}
    if (
        fn == "core3_parity_bank_wx_aic_dot"
        and params.get("B") == 1
        and params.get("XH") == 20
    ):
        pos = row["permutation"].index
        bank = arrays[pos(0)].astype(np.float32).reshape(2, 5, 10, 8, 32)
        weights = arrays[pos(1)].astype(np.float32).reshape(5, 5, 32, 32)
        # Reconstruct the windows from the even/odd planes.
        result = np.zeros((32, 8, 8), np.float32)
        for ky, plane in enumerate(weights):
            rows = slice(ky // 2, ky // 2 + 8)
            result += np.einsum("xoc,xywc->oyw", plane, bank[ky % 2, :, rows])
        np.testing.assert_array_equal(
            expected[pos(2)], result.ravel().astype(np.float16)
        )
        return {"oracle": "parity_bank_convolution", "elements": result.size}
    if fn in _FLAT_CONV and params.get("B") == 1 and params.get("G", 1) == 1:
        side, out_channels, starts = _FLAT_CONV[fn]
        pos = row["permutation"].index
        x = arrays[pos(0)].astype(np.float32).reshape(16, -1)
        w = arrays[pos(1)].astype(np.float32).reshape(side, side, out_channels, 16)
        # These intermediate kernels produce complete 256-column slots.
        # Include the right halo and the overlapping last 4x4 slot, which
        # are cropped only by the downstream unpack kernel.
        slots = []
        for start in starts:
            ref = np.zeros((out_channels, 256), np.float32)
            for y, plane in enumerate(w):
                for dx, weights in enumerate(plane):
                    first = (start + y) * 32 + dx
                    ref += weights @ x[:, first : first + 256]
            slots.append(ref)
        ref = np.stack(slots, axis=1).astype(np.float16)
        np.testing.assert_array_equal(expected[pos(2)], ref.ravel())
        return {"oracle": "flat_convolution_slots", "elements": ref.size, "side": side}
    if fn == "_xlogy_tle" and profile.get("storage_elements") == {"Y": 23, "OUT": 23}:
        pos = row["permutation"].index
        y = arrays[pos(0)].astype(np.float64)
        reference = float(profile["scalars"]["3"]) * np.log(y)
        np.testing.assert_allclose(expected[pos(1)], reference, rtol=3e-5, atol=1e-6)
        return {"oracle": "xlogy_masked_tail", "elements": y.size}
    if fn == "core4_pack_weights_k64_64_32":
        # [out, in, y, x] -> two concatenated x pairs and the last column.
        # Recover the argument order from the verified physical permutation.
        pos = row["permutation"].index
        w = arrays[pos(0)].reshape(64, 32, 5, 5)
        pairs = w[:, :, :, :4].reshape(64, 32, 5, 2, 2).transpose(2, 3, 0, 4, 1)
        tail = w[:, :, :, 4].transpose(2, 0, 1)
        np.testing.assert_array_equal(expected[pos(1)], pairs.ravel())
        np.testing.assert_array_equal(expected[pos(2)], tail.ravel())
        return {"oracle": "packed_5x5_weights", "elements": w.size}
    if fn == "_ub_bilinear2d_kernel" and profile.get("storage_elements") == {
        "ptr_i": 8,
        "ptr_o": 35,
    }:
        src = arrays[row["permutation"].index(1)].reshape(2, 4)
        # Two separable linear interpolations between the original corners.
        horizontal = np.array(
            [np.interp(np.linspace(0, 3, 7), np.arange(4), x) for x in src]
        )
        reference = np.array(
            [np.interp(np.linspace(0, 1, 5), [0, 1], x) for x in horizontal.T]
        ).T
        np.testing.assert_array_equal(
            expected[row["permutation"].index(0)], reference.ravel()
        )
        return {"oracle": "corner_aligned_bilinear2d", "elements": 35}
    if fn == "_index_add_contiguous_suffix_kernel" and profile.get(
        "storage_elements"
    ) == {"index": 3, "out": 32, "src": 48}:
        index, src, out = (arrays[row["permutation"].index(k)] for k in (1, 2, 0))
        result = out.reshape(2, 16).copy()
        alpha = float(profile["scalars"]["7"])
        np.add.at(result, index, src.reshape(3, 16) * alpha)
        np.testing.assert_array_equal(
            expected[row["permutation"].index(0)], result.ravel()
        )
        return {"oracle": "repeated_row_index_add", "elements": int(result.size)}
    if (
        fn == "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
        and "/fla/" in record["module"]
    ):
        # Independently replay one dense, single-head gated delta update.
        t, k, v = params["BT"], params["K"], params["V"]
        if (
            params["H"] != 1
            or params["Hg"] != 1
            or params["IS_VARLEN"]
            or params["K"] != 128
        ):
            raise ValueError("expected a single-head delta-rule fixture")
        symbols = [
            key for key, ty in profile["signature"].items() if ty.startswith("*")
        ]
        names = [symbols[i] for i in row["permutation"]]
        src = dict(zip(names, arrays, strict=True))
        ref = dict(zip(names, expected, strict=True))
        state = np.zeros((k, v), dtype=np.float32)
        if params["USE_INITIAL_STATE"]:
            state = src["h0"].reshape(k, v).astype(np.float32)
        weight = src["w"].reshape(t, k).astype(np.float32)
        update = src["v"].reshape(t, v).astype(np.float32)
        keys = src["k"].reshape(t, k).astype(np.float32)
        np.testing.assert_array_equal(
            ref["h"].reshape(k, v), state.astype(ref["h"].dtype)
        )
        update -= weight @ state.astype(np.float16).astype(np.float32)
        count = state.size
        if params["SAVE_NEW_VALUE"]:
            np.testing.assert_array_equal(
                ref["v_new"], update.astype(ref["v_new"].dtype).ravel()
            )
            count += update.size
        if params["USE_G"]:
            gate = src["g"]
            update *= np.exp(gate[-1] - gate)[:, None]
            state = state * np.exp(gate[-1])
        if params["STORE_FINAL_STATE"]:
            state += keys.T @ update.astype(np.float16).astype(np.float32)
            np.testing.assert_allclose(ref["ht"], state.ravel(), rtol=5e-5, atol=3e-6)
            count += state.size
        return {"oracle": "gated_delta_rule", "elements": count}
    if fn == "solve_tril_16x16_kernel":
        lower = arrays[0].reshape(2, 16, 16).astype(np.float64)
        reference = np.linalg.inv(np.eye(16) + lower)
        np.testing.assert_allclose(expected[1], reference.ravel(), rtol=6e-4, atol=1e-7)
        return {"oracle": "block_unit_triangular_inverse", "elements": 512}
    if fn == "_fold_local" and arrays[0].size == 36 and arrays[1].size == 16:
        # Transpose of one-cell reflection padding, including both corners.
        axis = np.pad(np.arange(4), (1, 1), mode="reflect")
        result = np.zeros((4, 4), dtype=np.float32)
        np.add.at(result, (axis[:, None], axis[None, :]), arrays[0].reshape(6, 6))
        np.testing.assert_array_equal(expected[1], result.ravel())
        return {"oracle": "reflection_pad2d_backward", "elements": 16}
    if fn == "_scale_from_u64_bf16":
        exponent = (int(arrays[0][0]) >> (8 * params["i"])) & 255
        np.testing.assert_array_equal(
            expected[1][0], np.float32(2.0 ** (exponent - 127))
        )
        return {"oracle": "packed_exponent_to_bf16"}
    if fn == "_trsm_update_register":
        a, x, col, rr, j, mask, b = arrays
        n = params["BM"]
        rows = n + rr
        product = a.reshape(2 * n, 2 * n)[np.ix_(rows, col)].astype(
            np.float64
        ) @ x.reshape(n, n).astype(np.float64)
        changed = b.copy().reshape(2 * n, n)
        at = np.ix_(rows, j[mask != 0])
        changed[at] -= product[:, mask != 0].astype(a.dtype)
        np.testing.assert_array_equal(expected[-1], changed.ravel())
        return {"oracle": "trsm_double_dot_half_store"}
    if fn == "_lu_trailing_update_par":
        n = params["PANEL"]
        lu = arrays[0].copy().reshape(2 * n, 2 * n)
        product = lu[n:, :n].astype(np.float64) @ lu[:n, n:].astype(np.float64)
        lu[n:, n:] -= product.astype(lu.dtype)
        np.testing.assert_array_equal(expected[0], lu.ravel())
        return {"oracle": "lu_double_dot_trailing_update"}
    if (
        fn in ("_apply_kernel_compact", "_apply_kernel")
        and record["module"] == "ops/_sparse_semi_structured_apply.py"
        and arrays[1].size == 32
    ):
        # Decode directly from the documented 8-byte record per 8 x 8 tile.
        i, j = np.indices((16, 16))
        address = (
            (2 * (i // 8) + j // 8) * 8
            + 4 * ((i // 4) % 2)
            + 2 * ((j // 4) % 2)
            + (i // 2) % 2
        )
        bit = 4 * (i % 2) + j % 4
        keep = ((arrays[1][address] >> bit) & 1).astype(bool)
        for dim in (0, 1):
            np.testing.assert_array_equal(keep.sum(axis=dim), 8)
        values = arrays[0].reshape(16, 16)
        np.testing.assert_array_equal(expected[2], values[keep])
        np.testing.assert_array_equal(expected[3], values.T[keep.T])
        return {"oracle": "sparse_both_orientations"}
    if fn == "_pack_weight_slice_co_ci":
        co, cg, taps = params["CO"], params["CG"], params["TAPS"]
        w, ci, oc, packed = arrays
        dest = packed.copy().reshape(taps, co, cg)
        idx = np.ix_(params["FIRST"] + np.arange(params["COUNT"]), oc, ci)
        dest[idx] = w.reshape(co, cg, taps).transpose(2, 0, 1)[idx]
        np.testing.assert_array_equal(expected[-1], dest.ravel())
        return {"oracle": "pack_convolution_weights"}
    if fn == "topk_fp8_row_radix_tle_kernel":
        words = arrays[0].view(np.uint8)
        # Sample payloads are exact signed powers of two.
        np.testing.assert_array_equal(words & 7, 0)
        exponents = ((words & 127) >> 3).astype(np.int32) - 7
        values = np.exp2(exponents) * np.where(words & 128, -1.0, 1.0) * arrays[1][0]
        order = np.argsort(-values, kind="stable")[: params["K"]]
        np.testing.assert_array_equal(expected[3], order)
        np.testing.assert_array_equal(expected[2], values[order])
        return {"oracle": "scaled_fp8_topk"}
    if fn in (
        "sort_rows_packed_kernel",
        "sort_rows_kernel",
        "_short_bf16",
    ) and not params.get("DESC"):
        order = np.argsort(arrays[0], kind="stable")
        np.testing.assert_array_equal(expected[1], arrays[0][order])
        np.testing.assert_array_equal(expected[2], order)
        return {"oracle": "stable_arg_sort"}
    if (
        fn == "_sort_pack"
        and params.get("INDEX_BITS") == 16
        and not params["DESC"]
        and arrays[0].dtype == np.float16
    ):
        bits = arrays[0].view(np.uint16).astype(np.uint32)
        rank = bits ^ np.where(arrays[0] < 0, 65535, 32768).astype(np.uint32)
        np.testing.assert_array_equal(
            expected[-1].view(np.uint32), (rank << 16) | arrays[1].astype(np.uint32)
        )
        return {"oracle": "half_order_word"}
    if (
        fn == "_sort_tiles"
        and params.get("FIRST")
        and record["module"].endswith("/stable_radix_sort.py")
    ):
        bits = arrays[0].view(np.uint32) >> 16
        ranks = bits ^ np.where(bits >= 32768, 65535, 32768).astype(np.uint32)
        digits = ranks & 255
        packed = (
            (digits << 24)
            | (np.arange(len(digits), dtype=np.uint32) << 8)
            | (ranks >> 8)
        )
        np.testing.assert_array_equal(expected[1].view(np.uint32), np.sort(packed))
        np.testing.assert_array_equal(
            expected[2], np.bincount(digits.astype(np.int32), minlength=256)
        )
        return {"oracle": "bfloat16_histogram"}
    if (
        fn in ("_radix_fused_local_scatter", "_radix_scatter")
        and params.get("TILES") == 1
        and params.get("LAST")
    ):
        indices = (
            arrays[0] % params["BLOCK"]
            if fn == "_radix_scatter"
            else np.argsort(arrays[0], kind="stable")
        )
        np.testing.assert_array_equal(expected[-1], indices)
        return {"oracle": "radix_destination"}
    if (
        fn == "_radix_local_sort"
        and params.get("TILES") == 1
        and params.get("BYTE_ONLY")
    ):
        digits = arrays[0].astype(np.int32) + 128
        keys = params["BLOCK"] * digits + np.arange(len(digits))
        np.testing.assert_array_equal(expected[1], np.sort(keys))
        np.testing.assert_array_equal(expected[2], np.bincount(digits, minlength=256))
        return {"oracle": "byte_digit_histogram"}
    if fn == "duplicate_keys_shuffle_kernel":
        np.testing.assert_array_equal(np.sort(expected[0]), np.sort(arrays[0]))
        return {"oracle": "permutation"}
    if fn in ("histc_kernel", "histc_kernel_simple") and row["shapes"] == [[7], [4]]:
        counts = np.histogram(arrays[0], bins=4, range=(-0.5, 0.5))[0]
        np.testing.assert_array_equal(expected[1], arrays[1] + counts)
        return {"oracle": "histogram", "samples": int(counts.sum())}
    if (
        fn in ("var_mean_welford_kernel", "var_mean_welford_kernel_simple")
        and len(arrays) == 3
    ):
        m, n, ddof = (profile["scalars"][str(k)] for k in (3, 4, 5))
        if n > ddof and m * n == arrays[0].size:
            data = arrays[0].reshape(m, n).astype(np.float64)
            np.testing.assert_allclose(
                expected[1], np.var(data, axis=1, ddof=ddof), rtol=2e-5, atol=1e-6
            )
            np.testing.assert_allclose(
                expected[2], np.mean(data, axis=1), rtol=2e-5, atol=1e-6
            )
            return {"oracle": "welford", "rows": m, "width": n, "correction": ddof}
    if fn == "fused_exponential_kernel_f64" and params["BLOCK"] == 1:
        from device_distributions import counter_words, fp32

        n, scale, eps, seed, offset = (profile["scalars"][str(k)] for k in range(1, 6))
        values = []
        for k in range(2):
            a, b, c, d = counter_words(seed, offset + k)
            for v in ((a << 32) | c, (b << 32) | d):
                folded = min(v, 2**64 - 1 - v)
                values.append(fp32(fp32(folded) * fp32(1.0842020432385337e-19)))
        x = np.asarray(values[:n], dtype=np.float64)
        frac, shift = np.frexp(
            np.clip(x, np.finfo(float).tiny, 1 - np.finfo(float).eps)
        )
        z = 2 * frac - 1
        approx = z - z * z / 2 + z**3 / 3 - z**4 / 4 + (shift - 1) * np.log(2.0)
        np.testing.assert_allclose(
            expected[-1],
            -scale * np.where(x >= 1.0 + eps, eps, approx),
            rtol=2e-12,
            atol=2e-14,
        )
        return {
            "oracle": "counter_and_log",
            "ideal_max_abs": float(np.max(np.abs(expected[-1] + scale * np.log(x)))),
        }
    if fn == "transform_exponential_f64":
        x, _ = arrays
        if set(profile["scalars"]) == {"1", "2"}:
            scale, eps = profile["scalars"]["1"], profile["scalars"]["2"]
            # This upstream helper explicitly uses a fourth-order log1p
            # approximation. Track its difference from log separately.
            frac, shift = np.frexp(
                np.clip(x, np.finfo(float).tiny, 1.0 - np.finfo(float).eps)
            )
            z = 2 * frac - 1
            approx = z - z**2 / 2 + z**3 / 3 - z**4 / 4 + (shift - 1) * np.log(2.0)
            result = -scale * np.where(x >= 1.0 + eps, eps, approx)
            np.testing.assert_allclose(expected[-1], result, rtol=2e-12, atol=2e-14)
            return {
                "oracle": "fourth_order_log",
                "ideal_max_abs": float(
                    np.max(np.abs(expected[-1] + scale * np.log(x)))
                ),
            }
    if fn == "_tsqr_tree_kernel" and params.get("BRM") == 8 and params.get("IBN") == 4:
        x = arrays[0].reshape(8, 4).astype(np.float64)
        q = expected[2].reshape(8, 4).astype(np.float64)
        r = expected[1].reshape(4, 4).astype(np.float64)
        np.testing.assert_allclose(q @ r, x, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-5)
        np.testing.assert_array_equal(np.tril(r, -1), np.zeros_like(r))
        return {"oracle": "stacked_qr"}
    if fn == "_compute_tiled_matmul" and params.get("TILES") == 1 and len(arrays) == 4:
        a, b, mask, prev = arrays
        n = params["TILE_BLOCK"]
        product = a.astype(np.float32).reshape(n, n) @ b.astype(np.float32).reshape(
            n, n
        )
        ref = np.where(mask != 0, product.ravel(), prev).astype(prev.dtype)
        np.testing.assert_allclose(expected[-1], ref, rtol=1e-3, atol=1e-3)
        return {"oracle": "masked_matmul"}
    if (
        fn == "_table_kernel"
        and record["module"].endswith("/foreach_addcdiv_scalar_.py")
        and "descriptor" in profile
    ):
        a, b, dst = (arg.astype(np.float32) for arg in arrays)
        value = profile["scalars"]["2"]
        result = dst + value * a / b
        np.testing.assert_allclose(
            expected[-1], result.astype(expected[-1].dtype), rtol=1e-3, atol=1e-3
        )
        return {"oracle": "list_addcdiv"}
    if (
        fn
        in (
            "_powv",
            "_pow_fused",
            "_pow_flat",
            "_pow_strided",
            "_foreach_pow_flat_same",
        )
        and params.get("MODE") == 2
    ):
        if fn == "_powv":
            pairs = [(arrays[0], expected[-1])]
        else:
            pairs = zip(arrays, expected, strict=True)
        for src, dst in pairs:
            np.testing.assert_array_equal(
                dst, np.square(src.astype(np.float32)).astype(dst.dtype)
            )
        return {"oracle": "list_square"}
    if fn == "_exact3d_bwd_gather_kernel" and row["shapes"] == [[3], [2]]:
        # Sampled 1x1x2 to 1x1x3 nearest-exact interpolation.
        dz = arrays[0]
        np.testing.assert_allclose(
            expected[1], np.array([dz[0], dz[1] + dz[2]]), atol=1e-6
        )
        return {"oracle": "nearest_exact_adjoint"}
    if fn not in (
        "_kernel_H32_D128",
        "_kernel_H64_D128",
        "_fused_qkv_kernel",
        "topk_kernel_radix_tle",
        "_hash_slot_kernel",
        "_inverse_solve_kernel",
        "matmul_kernel",
        "merge_16x16_to_64x64_inverse_kernel",
        "_gru_timeloop_hsplit_kernel",
        "_sturm_norm_sqrt_w4_sym_kernel",
        "slice_scatter_kernel",
        "_copy_storage",
        "copy_storage_kernel",
    ):
        return {}
    if fn == "matmul_kernel" and not record["module"].endswith("/matmul_int8.py"):
        return {}
    order = row.get("permutation", record["permutation"])
    names = [k for k, t in record["profile"]["signature"].items() if t.startswith("*")]
    src = {names[i]: x for i, x in zip(order, arrays, strict=True)}
    out = {names[i]: x for i, x in zip(order, expected, strict=True)}
    if fn in ("copy_storage_kernel", "_copy_storage", "slice_scatter_kernel"):
        physical = src["INP"].copy()
        params = record["profile"]["constants"]
        base = params["BASE"]
        if fn == "slice_scatter_kernel":
            # Compare every backing element, including left padding, row gaps
            # and the storage after the last row of the logical tensor.
            ii = base + np.arange(4)[:, None] * params["IS"][0] + np.arange(4)
            physical[ii[1::2]] = src["SRC"].reshape(2, 4)
        np.testing.assert_array_equal(out["OUT"], physical)
        return {
            "oracle": "storage_scatter",
            "origin": base,
            "elements": int(physical.size),
        }
    if fn == "merge_16x16_to_64x64_inverse_kernel":
        reference = np.linalg.inv(src["A"].reshape(64, 64).astype(np.float64))
        np.testing.assert_allclose(out["Ai"], reference.ravel(), rtol=2e-5, atol=1e-6)
        return {"oracle": "triangular_inverse", "elements": 4096}
    if fn == "_gru_timeloop_hsplit_kernel":
        x = src["u_ptr"].reshape(2, 16, 48).astype(np.float32)
        w = src["w_hh_ptr"].reshape(16, 48).astype(np.float32)
        h = src["hx_ptr"].reshape(16, 16).astype(np.float32)
        sequence = []
        for step in x:
            r, z, n = np.split(step, 3, axis=1)
            wr, wz, wn = np.split(h @ w, 3, axis=1)
            reset = 1 / (1 + np.exp(-r - wr))
            carry = 1 / (1 + np.exp(-z - wz))
            h = (1 - carry) * np.tanh(n + reset * wn) + carry * h
            h = h.astype(np.float16).astype(np.float32)
            sequence.append(h)
        np.testing.assert_allclose(
            out["out_ptr"], np.stack(sequence).ravel(), rtol=2e-3, atol=5e-4
        )
        np.testing.assert_array_equal(out["final_h_ptr"], out["out_ptr"][-256:])
        return {"oracle": "gru_gates", "steps": 2}
    if fn == "_sturm_norm_sqrt_w4_sym_kernel":
        coeff = src["E2H"].astype(np.float64) + src["E2L"]
        off = np.sqrt(coeff[1::2])
        matrix = np.diag(coeff[::2]) + np.diag(off, 1) + np.diag(off, -1)
        reference = np.sqrt(np.linalg.eigvalsh(matrix)[-1])
        np.testing.assert_allclose(out["O"], reference, rtol=3e-6, atol=1e-6)
        return {
            "oracle": "symmetric_eigenvalue",
            "iterations": record["profile"]["constants"]["BISECT_ITERS"],
        }
    if fn == "_hash_slot_kernel":
        table = src["table_ptr"].copy()
        slots = []
        for item in src["key_ptr"]:
            pos = ((int(item) * 6364136223846793005) >> 61) & 7
            while table[pos] not in (-1, item):
                pos = (pos + 1) % table.size
            table[pos] = item
            slots.append(pos)
        np.testing.assert_array_equal(out["table_ptr"], table)
        np.testing.assert_array_equal(out["slot_ptr"], slots)
        return {
            "oracle": "linear_probe",
            "occupied": int(np.sum(src["table_ptr"] != -1)),
        }
    if fn == "_inverse_solve_kernel":
        a = src["A"][:16].reshape(4, 4).astype(np.float64)
        b = src["B"][:16].reshape(4, 4)[:, 0]
        np.testing.assert_allclose(
            out["X"][:4], np.linalg.solve(a, b), rtol=3e-5, atol=1e-6
        )
        np.testing.assert_array_equal(out["STATE"][:2], [1, 1])
        return {"oracle": "triangular_solve", "inverse": bool(src["GOOD"][0])}
    if fn == "matmul_kernel":
        lhs = src["a_ptr"].astype(np.int32).reshape(4, 4)
        rhs = src["b_ptr"].astype(np.int32).reshape(4, 4)
        np.testing.assert_array_equal(out["c_ptr"], (lhs @ rhs).ravel())
        return {"oracle": "int8_matmul"}
    if fn == "topk_kernel_radix_tle":
        x = src["X"]
        k = record["profile"]["constants"]["K"]
        rank = np.argsort(-x, kind="stable")[:k]
        np.testing.assert_array_equal(out["Yi"], rank)
        np.testing.assert_array_equal(out["Yv"], x[rank])
        return {"oracle": "stable_sort"}
    if fn == "_fused_qkv_kernel":
        slot = int(src["slot_mapping_ptr"][0])
        pos = int(src["position_ids_ptr"][0])
        cos, sin = src["cos_sin_cache_ptr"].reshape(2, 2, 32)[pos]

        def rotate(x):
            v = x.copy()
            a, b = x[448::2], x[449::2]
            v[448::2] = a * cos - b * sin
            v[449::2] = a * sin + b * cos
            return v

        q = src["q_ptr"]
        norm = np.sqrt(np.mean(q.astype(np.float64) ** 2) + 1e-6)
        np.testing.assert_allclose(
            out["q_ptr"], rotate(q / norm), rtol=0.0041, atol=2e-6
        )
        ref = src["k_cache_ptr"].reshape(2, 512).copy()
        if slot >= 0:
            ref[slot] = rotate(src["kv_ptr"])
        np.testing.assert_allclose(
            out["k_cache_ptr"], ref.ravel(), rtol=0.0041, atol=2e-6
        )
        return {"oracle": "rms_rope_cache", "slot": slot, "position": pos}
    size = int(src["context_lens_ptr"][0])
    q = src["q_ptr"].astype(np.float64).reshape(-1, 128)
    k = src["kv_cache_ptr"].astype(np.float64).reshape(-1, 128)
    ref = np.maximum(k @ q.T, 0) @ src["weights_ptr"]
    logits = out["logits_ptr"]
    np.testing.assert_allclose(logits[:size], ref[:size], rtol=3e-5, atol=3e-5)
    np.testing.assert_array_equal(logits[size:], src["logits_ptr"][size:])
    return {"oracle": "paged_relu_dot", "length": size}
