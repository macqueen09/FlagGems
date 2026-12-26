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

"""Small dense callers for layout-sensitive convolution, linear algebra and sorting kernels."""


def refine_layout(f, name, path):
    def set_args(**args):
        for key, val in args.items():
            f.value(key, val)

    if (
        name
        in (
            "conv2d_forward_kernel",
            "conv2d_backward_kernel_weight",
            "conv2d_relu_forward_kernel",
            "conv_transpose2d_kernel",
        )
        and "input_pointer" in f.signature
    ):
        # One dense NCHW 4x4 tile of 16 channels, one 1x1 filter per
        # channel pair. A gradient tile addresses the original strides.
        set_args(
            in_n=1,
            in_c=16,
            input_c=16,
            input_height=4,
            input_width=4,
            out_c=16,
            out_height=4,
            out_width=4,
            input_n_stride=256,
            input_c_stride=16,
            input_height_stride=4,
            input_width_stride=1,
            weight_n_stride=16,
            weight_c_stride=1,
            weight_height_stride=1,
            weight_width_stride=1,
            weight_ic_stride=16,
            weight_oc_stride=1,
            output_n_stride=256,
            output_c_stride=16,
            output_height_stride=4,
            output_width_stride=1,
            weight_c=16,
            weight_height=1,
            weight_width=1,
            stride_height=1,
            stride_width=1,
            padding_height=0,
            padding_width=0,
            dilation_height=1,
            dilation_width=1,
            in_c_per_group=16,
            out_c_per_group=16,
            groups=1,
            BLOCK_NI_HO_WO=16,
            BLOCK_CI=16,
            BLOCK_CO=16,
            BLOCK_NO=16,
            BLOCK_CI_HK_WK=16,
        )
        for field in f.signature:
            if field.endswith("_pointer"):
                f.pointer(field, "fp16")
    if name == "_pack_spatial_rows":
        set_args(
            N=1,
            C=8,
            CT=8,
            GROUPS=1,
            I0=1,
            I1=4,
            I2=4,
            K0=1,
            K1=1,
            K2=1,
            P0=0,
            P1=0,
            P2=0,
            D0=1,
            D1=1,
            D2=1,
            INPUT_GRAD=False,
            TRANSPOSED=False,
            MARGIN=0,
            PITCH=16,
            ROWS=8,
            BLOCK=16,
            BCI=8,
        )
    if name == "_precompute_weights_kernel" and "start_ptr" in f.signature:
        set_args(
            output_size=4,
            input_size=8,
            scale=2.0,
            support=6.0,
            invscale=0.5,
            MAX_KSIZE=13,
            BLOCK_KSIZE=16,
        )
        for key, v in (("scale", 2.0), ("support", 6.0), ("invscale", 0.5)):
            f.scalar(key, "fp32", v)
        f.pointer("start_ptr", "i32")
    if name in ("_resident_solve_kernel", "_resident_solve_fused_kernel"):
        strides = (16, 4, 1)
        set_args(
            N=4,
            K=4,
            BATCH=(1,),
            A_STRIDES=strides,
            B_STRIDES=strides,
            ORIGINAL_STRIDES=strides,
            COEFFICIENT_STRIDES=strides,
            UPPER=False,
            UNIT=False,
            ROWS=4,
            COLS=4,
            ITEMS=1,
            STREAMED=False,
            ROW_MAJOR_RHS=False,
        )
    if name == "_lu_factor_trailing_update_no_pivot_kernel":
        set_args(
            k0=0, m=8, n=8, row_offset=0, col_offset=0, PANEL=4, BLOCK_M=4, BLOCK_N=4
        )
    if name == "_bidiag_la_p_kernel":
        set_args(K=4, ROWS=4, J=0, BATCH=1, NPROG=1, CHUNK=4, MAX_ROWS=4)
    if name in (
        "_mr_rrqr_init_kernel",
        "_mr_rrqr_panel_kernel",
        "_mr_rrqr_vtv_kernel",
        "_mr_rrqr_update_kernel",
        "_mr_bidiag_lapply_kernel",
        "_mr_tridiag_apply_kernel",
    ):
        # These producers use a fixed 64x64 tiled workspace even for a
        # small matrix. Include a slack tile for unmasked panel accesses.
        pitch = 128 if name == "_mr_tridiag_apply_kernel" else 64
        set_args(
            M=4,
            N=4,
            ROWS=4,
            J=0,
            J0=0,
            B=1,
            K=4,
            RS=pitch,
            WPITCH=pitch * 128,
            APITCH=128,
            TALL=True,
            HERMITIAN=False,
            SCPITCH=4096,
            NRC=1,
            RB0=0,
            NRT=1,
        )
        f.pointer("NRM2", "fp32")
    if name == "_jacobi_eigenvalues_kernel":
        set_args(
            stride_gb=16,
            stride_gn1=4,
            stride_gn2=1,
            stride_eb=4,
            stride_en=1,
            N=4,
            MAX_ITER=2,
        )
    if name in ("_sqrth_eigh_kernel", "_sqrth_eigh_large_kernel"):
        set_args(N=4, ORDER=4, COMPLEX=False, F64=False, SWEEPS=2, TILE=4)
    if name == "_newton_big_kernel":
        set_args(
            n=16,
            npad=16,
            sr=16,
            sc=1,
            d0=1,
            d1=1,
            d2=1,
            d3=1,
            t0=256,
            t1=256,
            t2=256,
            t3=256,
            npair=1,
            TM=16,
            TN=16,
            TK=16,
            EXACT=True,
        )
    if name == "_argsort_normal_encode":
        f.pointer("inp", "i16")
        set_args(
            N=4, SHAPE=(1,), STRIDES=(4,), AXIS_STRIDE=1, BLOCK=4, LOG_BLOCK=2, CHUNK=4
        )
    if name == "_argsort_integer_unpack":
        set_args(N=8, B=8, ROWS=1, INNER=1, T=8, WIDE=False, DENSE=True)
        f.pointer("inp", "i32")
        f.pointer("out", "i32")
    if name == "_argsort_narrow_tiles":
        set_args(
            N=256,
            ROWS=1,
            SHAPE=(1,),
            STRIDES=(256,),
            OUT_STRIDES=(256,),
            AXIS_STRIDE=1,
            OUT_AXIS_STRIDE=1,
            BLOCK=256,
            LOG_BLOCK=8,
            ROW_BLOCK=1,
            DESC=False,
            FINAL=False,
            PACKED=False,
            INDEX_BITS=16,
            WARPS=1,
        )
        f.pointer("inp", "i16")
        f.pointer("values_out", "i16")
        f.pointer("indices_out", "i32")
    if name == "rnn_tanh_recurrent_chunk_ascend_kernel":
        set_args(
            start_step=0,
            hx_stride_state=16,
            hx_stride_b=16,
            hx_stride_h=1,
            weight_hh_stride_h0=16,
            weight_hh_stride_h1=1,
            output_feature_size=16,
            state_index=0,
            seq_len=2,
            batch_size=1,
            hidden_size=16,
            direction=0,
            FIRST_CHUNK=True,
            FINAL_CHUNK=True,
            STEPS=2,
            BLOCK_B=16,
            BLOCK_H=16,
        )
    if name == "rnn_tanh_packed_forward_step_vector_kernel":
        set_args(
            row_offset=0,
            active_batch=1,
            max_batch=1,
            input_size=4,
            hidden_size=4,
            input_stride_row=4,
            input_stride_i=1,
            weight_ih_stride_h=4,
            weight_ih_stride_i=1,
            weight_hh_stride_h0=4,
            weight_hh_stride_h1=1,
            bias_ih_stride=1,
            bias_hh_stride=1,
            output_feature_size=4,
            state_index=0,
            dropout_p=0.0,
            dropout_seed=7,
            dropout_base=0,
            direction=0,
            HAS_BIAS=True,
            APPLY_DROPOUT=False,
            BLOCK_H=4,
        )
    if name in (
        "uniform_kernel",
        "alpha_dropout_forward_kernel",
        "_normal_fused_kernel",
        "log_normal_kernel",
    ):
        set_args(
            N=32,
            philox_seed=171,
            philox_offset=0,
            BLOCK=8,
            UNROLL=4,
            FAST_RNG=False,
            RANGE_IDENTITY=False,
            NEEDS_CLAMP=True,
        )
        for key, value in (
            ("from_", -1.5),
            ("to", 2.0),
            ("mean", 0.0),
            ("std", 1.0),
            ("a", 1.1),
            ("b", 0.2),
        ):
            f.scalar(key, "fp32", value)
        f.scalar("philox_seed", "i64", 171)
        f.scalar("philox_offset", "i64", 0)
    if name == "_scatter_bucket_reduce_kernel":
        f.profile["storage_elements"] = dict(
            local_index=4, local_src=4, bounds=1, inp=4, out=4
        )
        set_args(
            groups=1,
            WIDTH=4,
            CHUNK=4,
            BUCKET_SIZE=4,
            SLOTS=4,
            LOG=False,
            REDUCE=0,
            INCLUDE_SELF=True,
        )
    if name == "_dropout_backward_strided_kernel":
        f.pointer("mask_strides_ptr", "i32")
    if name in ("scatter_reduce_prod_kernel", "scatter_reduce_prod_2d_kernel"):
        f.pointer("mask_ptr", "i8")
        f.pointer("claim_ptr", "i32")
        set_args(
            N=4,
            out_numel=4,
            idx_ncols=2,
            src_ncols=2,
            out_ncols=2,
            out_stride_dim=2,
            src_stride_dim=2,
            src_shape_dim=2,
            out_shape_dim=2,
            src_stride_0=2,
            src_stride_1=1,
            idx_stride_0=2,
            out_stride_0=2,
            src_shape_0=2,
            src_shape_1=2,
            DIM=0,
            BLOCK=4,
            LOOP=4,
        )
    if name == "_reflection_pad3d_slab":
        set_args(
            D=1,
            H=2,
            W=2,
            OD=1,
            OH=4,
            OW=4,
            FRONT=0,
            TOP=1,
            LEFT=1,
            rows=4,
            height_tiles=1,
            tiles=1,
            width_reciprocal=1,
            width_shift=2,
            src_step=1,
            dst_step=1,
            step_reciprocal=1,
            step_shift=0,
            REUSE=False,
            WHOLE_PLANE=True,
            STRIDED_OUT=False,
            WIDE=False,
            BLOCK=16,
        )

    if (
        name in ("_attn_fwd_inner", "_attn_fwd_d256_inner")
        and "K_block_ptr" in f.signature
    ):
        set_args(
            BLOCK_M=16,
            BLOCK_N=16,
            KV_CTX=16,
            HEAD_DIM=16,
            HEAD_DIM_ACTUAL=16,
            stride_k_seqlen=16,
            stride_v_seqlen=16,
            stride_attn_mask_kv_seqlen=1,
            start_m=0,
            STAGE=3,
            HAS_ATTN_MASK=False,
            PRE_LOAD_V=True,
            fp8_v=False,
        )
        f.scalar("qk_scale", "fp32", 0.25)
        for key in ("offs_m", "offs_n"):
            f.constants.pop(key, None)
            f.signature.pop(key, None)
            f.tiles.pop(key, None)
            f.static[key] = {"iota": 16}
        for key in ("K_block_ptr", "V_block_ptr"):
            f.pointer(key, "fp16")
            # The generic caller constructs K in D,N order. Its Ascend
            # counterpart transposes the loaded data inside the callee.
            f.profile.setdefault("pointer_tiles", {})[key] = dict(
                shape=[16, 16],
                transpose=key == "K_block_ptr" and path == "ops/attention.py",
            )
        f.tile("q_load_mask", "i1", 16)
        f.tile("query", "fp16", 16, 16)
        f.tile("acc", "fp32", 16, 16)
        for key in ("l_i", "m_i"):
            f.tile(key, "fp32", 16)
    if name in (
        "_attn_bwd_dkdv",
        "_attn_bwd_dq",
        "_attn_bwd_d256_dkdv",
        "_attn_bwd_d256_dq",
        "_attn_bwd_d256",
    ):
        set_args(
            BLOCK_M1=16,
            BLOCK_N1=16,
            BLOCK_M2=16,
            BLOCK_N2=16,
            BLOCK_DMODEL=16,
            MASK=False,
            start_n=0,
            start_m=0,
            num_steps=1,
            H=1,
            Q_CTX=16,
            KV_CTX=16,
            kv_head_num=1,
            GROUP_HEAD=1,
            stride_tok=16,
            stride_d=1,
            stride_z=256,
            stride_h=256,
            kv_stride_z=256,
            kv_stride_h=256,
            GRAD_KV=0,
        )
        for key in ("Q", "K", "DO", "V", "DQ", "DK", "DV"):
            f.pointer(key, "fp16")
        for key in ("key", "query", "do", "value"):
            f.tile(key, "fp16", 16, 16)
        for key in ("dk", "dv", "dq"):
            f.tile(key, "fp32", 16, 16)
        f.tile("m", "fp32", 16, 1)
    if name in ("_attn_bwd_d256_materialize", "_attn_bwd_d256_cached_grad"):
        set_args(head_id=0, H=1, KV_HEADS=1, S=16, sm_scale=0.0625, BLOCK=16)
        f.pointer("M", "fp32")
        f.pointer("Delta", "fp32")
    if name == "_aten_flash_delta":
        f.bind("base", {"iota": 16, "step": 16})
        set_args(DIM=16, BM=16)
        f.tile("rows", "i1", 16)
        for key in ("o", "do"):
            f.tile(key, "fp32", 16, 16)
    if name == "_df64_mul_ds":
        for key in ("a_h", "a_l", "b_h", "b_l"):
            f.tile(key, "fp32", 4)
    if name == "bitonic_sortbykey_kernel":
        for key in ("y_ptr", "index_ptr", "chunk_x", "chunk_index"):
            f.pointer(key, "i32")
        set_args(N=4, BLOCK_SIZE=4, DESCENDING=False)
    if name == "radix_sortbykey_scatter_kernel":
        for key in ("key_out", "value_out", "key_in", "value_in"):
            f.pointer(key, "i32")
        set_args(
            n_elements=16,
            bit_offset=0,
            passes=1,
            p=0,
            num_portions=1,
            portion_size=16,
            portion_id=0,
            bit_mask=3,
            bins_segment=4,
            max_tiles_per_portion=1,
            bins=4,
            BLOCK_SIZE=16,
        )

    if (
        name in ("log_normal_kernel", "fused_exponential_kernel")
        and "UNROLL" in f.signature
    ):
        # Match the int32 count/iteration arguments of the small public
        # call. The Philox seed and initial offset still occupy 64 bits.
        f.scalar("N", "i32", 32)
        f.scalar("UNROLL", "i32", 4)
        f.scalar("philox_seed", "i64", 171)
        f.scalar("philox_offset", "i64", 12)
        set_args(BLOCK=8)
    if name == "_any_kernel" and path.endswith("/_is_any_true.py"):
        f.pointer("src", "i1")
        f.pointer("dst", "i32")
        set_args(n=8, SHAPE=(2, 4), STRIDES=(4, 1), CONTIG=True, ATOMIC=True, BLOCK=8)
    if name == "_argsort_pack_key":
        f.tile("values", "fp16", 8)
        f.tile("indices", "i32", 8)
        set_args(INDEX_BITS=8, DESC=False)
    if name == "_locked_multiply":
        f.pointer("out_ptr", "fp32")
        f.tile("mask", "i1", 4)
        f.tile("out_offsets", "i32", 4)
        f.tile("src_value", "fp32", 4)
        set_args(out_numel=4, BLOCK=4)
    if name == "_scatter_bucket_reduce_kernel":
        f.profile["storage_elements"] = dict(
            local_index=4, local_src=4, bounds=1, inp=4, out=4
        )
        set_args(
            groups=1,
            WIDTH=4,
            CHUNK=4,
            BUCKET_SIZE=4,
            SLOTS=2,
            LOG=1,
            REDUCE="sum",
            INCLUDE_SELF=True,
        )
    if name in ("binomial_inverse", "poisson_inverse"):
        f.scalar("seed", "i64", 171)
        f.scalar("mean_bound", "fp32", 1.0)
        for k in ("c0", "c1", "z"):
            f.tile(k, "i32", 4)
        for k in ("count", "pe", "lam"):
            f.tile(k, "fp32", 4)
        set_args(CAP=8)
    if name == "put_backward_kernel":
        set_args(
            N=8,
            K=8,
            WRITE_SELF=True,
            NEED_SOURCE=True,
            ELEMS_PER_SLOT=1,
            GRAD_SHAPE=(2, 4),
            GRAD_STRIDES=(4, 1),
            GRAD_CONTIGUOUS=True,
            BLOCK_SIZE=8,
            INDEX_BLOCK_SIZE=8,
        )
    if name == "_cheb_t_small_n_kernel":
        f.scalar("total", "i32", 8)
        f.pointer("n_ptr", "i32")
        set_args(BLOCK=8)
    if name == "_laguerre_polynomial_l":
        f.tile("x", "fp32", 4)
        f.tile("n", "fp32", 4)
        f.tile("valid", "i1", 4)
    if name == "_group_dx_hw1_fp64":
        for k in ("X", "DY", "MEAN", "RSTD", "W", "DX"):
            f.pointer(k, "fp64")
        set_args(
            C=4,
            GROUPS=1,
            SH=(1, 4),
            XS=(4, 1),
            GS=(4, 1),
            MS=(1, 1),
            RS=(1, 1),
            WS=(4, 1),
            B=4,
        )
    if name == "_inv_ex_backward_kernel":
        for k in ("INV", "G", "OUT"):
            f.pointer(k, "fp32")
        set_args(N=4, BLOCK_N=4, USE_DOT=False, IS64=False)
    if name == "fft_ifftshift_kernel":
        for k in ("in_ptr_u8", "out_ptr_u8"):
            f.pointer(k, "u8")
        for k in ("sizes_ptr", "in_strides_ptr", "out_strides_ptr", "adds_ptr"):
            f.pointer(k, "i64")
        set_args(NDIMS=1, ELEMENT_SIZE=1, BLOCK_SIZE=8, n_elements=8)
    if name == "grouped_mm_kernel" and "offs" in f.signature:
        f.pointer("offs", "i32")
        set_args(
            num_groups=1,
            M=4,
            N=2,
            K=4,
            stride_am=4,
            stride_ak=1,
            stride_bk=2,
            stride_bn=1,
            stride_cm=2,
            stride_cn=1,
            BLOCK_M=16,
            BLOCK_N=16,
            BLOCK_K=16,
            GROUP_M=1,
        )
        f.profile["storage_elements"] = dict(A=16, B=8, C=8, offs=1)
        f.profile["dynamic_iterations"] = 1
    if name == "_dmat2_kernel":
        set_args(
            M=4,
            N=4,
            K=4,
            G=1,
            stride_m1m=4,
            stride_m1k=1,
            stride_gm=4,
            stride_gn=1,
            stride_og=16,
            stride_ok=4,
            stride_on=1,
            BK=16,
            BN=16,
            BM=16,
            EVEN_K=False,
            EVEN_N=False,
        )
        f.profile["storage_elements"] = dict(
            m1_ptr=16, go_ptr=16, d2_ptr=16, offs_ptr=1
        )
        f.profile["dynamic_iterations"] = 1
    if name == "_ssum_scatter":
        set_args(nnz=4, DENSE_NUM=1, SPARSE_DIM=1, KEEP_MASK=1, BLOCK=4)

    if name == "_ssst_kernel":
        # One 4x4 tile owns two bytes of a complete eight-byte mask.
        f.pointer("x_ptr", "fp16")
        for k in ("packed_ptr", "packed_t_ptr"):
            f.pointer(k, "fp16")
        for k in ("qbuf_ptr", "qbuf_t_ptr"):
            f.pointer(k, "i16")
        f.pointer("masks_ptr", "u8")
        set_args(
            ld=4,
            rows=4,
            cols=4,
            spm=2,
            rows_t=4,
            width_t=2,
            qb_stride=1,
            qbt_stride=1,
            sm0=8,
            sm1=8,
            PATCH=1,
            IS_ABS=False,
        )
        f.profile["storage_elements"] = {"masks_ptr": 8}
    if name == "_w_strided_kernel" and "xs7" in f.signature:
        set_args(numel=8, degree=3, N_MODE=2, BLOCK=8)
        for i in range(8):
            f.value(f"d{i}", (2, 4)[i - 6] if i >= 6 else 1)
            f.value(f"xs{i}", (1, 2)[i - 6] if i >= 6 else 0)
            f.value(f"ns{i}", (4, 1)[i - 6] if i >= 6 else 0)
        for k in ("X", "N", "OUT"):
            f.pointer(k, "fp32")
    if name == "act_quant_triton_kernel":
        f.pointer("X_ptr", "fp32")
        f.pointer("Y_ptr", "fp8e4nv")
        f.pointer("S_ptr", "fp32")
        set_args(
            M=3,
            N=32,
            stride_xm=32,
            stride_ym=32,
            stride_sm=1,
            n_blocks=1,
            BLOCK_M=4,
            BLOCK_N=32,
            ROUND_SCALE=True,
        )
    if name == "_stage_deepseek_v4_mega_moe_inputs_kernel":
        f.pointer("hidden_states", "bf16")
        f.pointer("x_fp8", "fp8e4nv")
        f.pointer("x_sf", "i32")
        f.pointer("topk_ids", "i32")
        f.pointer("topk_idx_out", "i64")
        set_args(
            hidden_stride_m=128,
            x_stride_m=128,
            x_sf_stride_m=1,
            hidden_size=128,
            top_k=8,
            BLOCK_K=128,
            GROUP_K=32,
            BLOCK_TOPK=8,
        )
    if name == "fused_qnorm_rope_kv_insert_kernel":
        f.pointer("q", "bf16")
        f.pointer("kv", "bf16")
        f.pointer("k_cache", "u8")
        for key in ("slot_mapping", "position_ids"):
            f.pointer(key, "i64")
        set_args(
            num_tokens=1,
            num_tokens_insert=1,
            num_heads=1,
            cache_block_size=1,
            kv_block_stride=584,
        )
        f.profile["grid"] = (2, 1, 1)
        f.profile["storage_elements"] = dict(
            q=512, kv=512, k_cache=584, slot_mapping=1, position_ids=1, cos_sin_cache=64
        )
    if name == "_fused_inv_rope_fp8_quant_per_head":
        f.pointer("fp8_ptr", "fp8e4nv")
        f.pointer("scale_ptr", "i32")
        f.pointer("positions_ptr", "i32")
        set_args(
            num_tokens=1,
            heads_per_group=1,
            fp8_max=448.0,
            eps=1.0e-10,
            QUANT_GROUP_SIZE=16,
            CHUNKS_PER_HEAD=4,
            ROPE_START=8,
            HALF_ROPE=4,
            TMA_ALIGNED_SCALES=True,
            o_stride_token=64,
            o_stride_head=64,
            cache_stride_pos=8,
            fp8_stride_group=64,
            fp8_stride_token=64,
            scale_stride_group=4,
            scale_stride_k=4,
        )
        f.profile["storage_elements"] = dict(
            cos_sin_cache_ptr=8, o_ptr=64, fp8_ptr=64, positions_ptr=1, scale_ptr=4
        )
    if name == "_kx2_cell_addr64":
        f.scalar("i", "i32", 2)
        f.scalar("key", "i64", 3)
        f.scalar("numel", "i32", 16)
        set_args(K=4)
    if name == "_std_mean_ascend_cached_rows_kernel":
        for key in ("inp", "out_std", "out_mean"):
            f.pointer(key, "fp32")
        set_args(M=3, N=7, BLOCK_M=4, BLOCK_N=8, ROWS_PER_PROGRAM=4)
        f.scalar("denominator", "fp32", 6.0)
    if name in ("_combinations4_kernel", "_unrank_kernel"):
        # C(5,4) and C(6,5), without replacement.
        count = 5 if name == "_combinations4_kernel" else 6
        set_args(n=count, total=count, r=count - 1, WR=False, LOGM=3, BLOCK=8)
    if name == "_input_gradient" and "I2" in f.constants:
        set_args(
            N=1,
            CI=2,
            CO=2,
            GROUPS=1,
            I0=1,
            I1=2,
            I2=2,
            OUTPUT_SHAPE0=1,
            OUTPUT_SHAPE1=2,
            OUTPUT_SHAPE2=2,
            K0=1,
            K1=1,
            K2=1,
            IS=4,
            OS=4,
            KS=1,
            TRANSPOSED=False,
            BM=8,
            BR=2,
            PROGRAM0=0,
        )
        for axis in range(3):
            set_args(**{f"STRIDE{axis}": 1, f"PAD{axis}": 0, f"DIL{axis}": 1})
        for what, strides in (
            ("GS", (8, 4, 4, 2, 1)),
            ("DS", (8, 4, 4, 2, 1)),
            ("WS", (2, 1, 1, 1, 1)),
        ):
            for i, st in enumerate(strides):
                f.value(what + str(i), st)
    if name == "_eig_kernel" and "MAXIT" in f.signature:
        set_args(N=2, MAXIT=3, BLOCK=2)
    if name == "_gram_jacobi_sym_kernel":
        set_args(K=2, SWEEPS=1, BLOCK_K=2)
    if name == "_scatter_reduce_sorted_output_kernel":
        set_args(
            n=4,
            width=4,
            line_width=4,
            steps=3,
            REDUCE="sum",
            INCLUDE_SELF=True,
            ROWS=4,
            BLOCK=4,
        )
        f.pointer("keys", "i64")
        f.profile["storage_elements"] = dict(keys=4, values=4, inp=4, out=4)
    if name == "_gen_kernel" and "MAX_D" in f.constants:
        set_args(
            osn=64,
            osc=64,
            osd=16,
            osh=4,
            osw=1,
            gsn=8,
            gsc=8,
            gsd=4,
            gsh=2,
            gsw=1,
            C=1,
            OD=4,
            OH=4,
            OW=4,
            ID=2,
            IH=2,
            IW=2,
            row0=0,
            MAX_D=2,
            MAX_H=2,
            MAX_W=2,
            BLOCK_W=2,
            MODE=0,
        )
        for k in ("sc_d", "sc_h", "sc_w"):
            f.scalar(k, "fp32", 0.5)
        f.profile["grid"] = (1, 2, 2)
        f.profile["storage_elements"] = dict(go=64, gi=8)

    def table(slot, axis, fields, **sizes):
        f.profile["descriptor"] = dict(index=slot, row=[axis, 0, 1], fields=fields)
        f.profile["storage_elements"] = sizes

    if name == "_norm_stage1_kernel" and "meta_ptr" in f.signature:
        set_args(ORD=2, ROOT=True, INF_MODE=0, G=1, BLOCK=8)
        table(0, 0, ["source", 7], source=7, out_ptr=1)
    if name == "_flatten_weight_kernel" and "seg_ptr" in f.signature:
        set_args(BLOCK=8)
        table(0, 0, ["source", 2, 5], source=5, out_ptr=9)
    if name == "foreach_maximum_backward_kernel":
        set_args(NT=1, SCALAR_BY_VALUE=True, BLOCK=8, scalar_value=0.5)
        table(0, 1, ["source", "grad", "dest", 7], source=7, grad=7, dest=7)
    if name == "foreach_norm_backward_kernel":
        set_args(
            NT=1,
            IS32=True,
            IS64=False,
            IS16=False,
            ORD=2,
            IS_INF=False,
            IS_NEGINF=False,
            TIE_COUNT=1,
            BLOCK=8,
        )
        f.constants["DT"] = {"tl_dtype": "fp32"}
        table(
            0,
            1,
            ["grad", "source", "dest", "norm", 7],
            grad=1,
            source=7,
            dest=7,
            norm=1,
        )
    if name == "_inf_tie_count_kernel":
        set_args(NT=1, N_TILES=1, BLOCK=8)
        table(0, 0, [None, "source", None, "norm", 7], source=7, norm=1, count_ptr=2)
    if name == "_f64_norm_kernel":
        set_args(NT=1, ORD=2, IS_INF=False, IS_NEGINF=False, G=1, BLOCK=8)
        table(0, 0, ["source", "dest", 7], source=7, dest=1)
    if "block_diag.py" in path and "ptrs" in f.signature:
        if name in ("_uniform_copy2d_tiled_kernel", "_fused_square_kernel"):
            set_args(B=4, BR=2, total_cols=4)
            tiled = name == "_uniform_copy2d_tiled_kernel"
            f.profile["grid"] = (2, 1, 1) if tiled else (1, 1, 2)
            table(1, 1 if tiled else 0, ["source"], source=16, out_ptr=16)
        if name == "_uniform_copy_kernel":
            set_args(total_cols=3, block_rows=2, block_cols=3, block_numel=6, BLOCK=8)
            table(1, 1, ["source"], source=6, out_ptr=6)
        if name == "_varlen_copy_kernel":
            set_args(total_cols=5, BLOCK=8)
            table(
                1,
                1,
                ["source"],
                source=6,
                out_ptr=20,
                row_off_ptr=1,
                col_off_ptr=1,
                rows_ptr=1,
                cols_ptr=1,
            )

    if name == "_max_stage1_kernel" and "meta_ptr" in f.signature:
        set_args(NEG_INF=-3.4e38, G=1, BLOCK=8)
        table(0, 0, ["source", 7], source=7, part_ptr=1)
    if name == "_zero_list_kernel" and "meta_ptr" in f.signature:
        set_args(BLOCK=8)
        table(0, 0, ["dest", 7], dest=7)
    if name == "_uniform_copy2d_kernel" and "ptrs" in f.signature:
        set_args(B=4, total_cols=4)
        f.profile["grid"] = (4, 1, 1)
        table(1, 1, ["source"], source=16, out_ptr=16)
    if name == "block_diag_varlen_uniform_kernel":
        set_args(block_rows=2, block_cols=3, total_cols=3, BLOCK_SIZE=8)
        table(1, 1, ["source"], source=6, out_ptr=6)
    if name == "block_diag_varlen_general_kernel":
        set_args(total_cols=5, BLOCK_SIZE=8)
        table(1, 1, ["source"], source=6, out_ptr=20, meta_ptr=4)
    if (
        name in ("_flatten_general_kernel", "_flatten_contig_kernel")
        and "meta" in f.signature
    ):
        set_args(N=1, BLOCK=8, LOG2N=0)
        if "MAX_DIM" in f.constants:
            set_args(MAX_DIM=2)
            table(
                1, 0, [0, 6, 0, 1, "source"], source=6, out_ptr=6, shapes=2, strides=2
            )
        else:
            table(1, 0, [0, 6, 0, 1, "source"], source=6, out_ptr=6)
    if "utils/foreach.py" in path and "meta_ptr" in f.signature:
        set_args(NT=1, BLOCK=8)
        if "t" in f.signature:
            set_args(t=0)
        if "SCALAR_BY_VALUE" in f.constants:
            set_args(SCALAR_BY_VALUE=True, scalar_value=0.5)
        if "SWAP" in f.constants:
            set_args(SWAP=False)
        if "B_SCALAR" in f.constants:
            set_args(B_SCALAR=False)
        packed = name.endswith("_p4") or name == "_binary_wide_body"
        width = 2 if packed else 8
        if "ternary" in name:
            table(
                0, 0, ["a", "b", "c", "dest", 8], a=width, b=width, c=width, dest=width
            )
        elif "binary" in name and "scalar" not in name:
            table(0, 0, ["a", "b", "dest", 8], a=width, b=width, dest=width)
        else:
            table(
                0,
                0,
                ["source", "dest", 8],
                source=16 if "_c2" in name else width,
                dest=16 if "c2c" in name else width,
            )
    if name == "_lerp_kernel" and "waux" in f.signature:
        set_args(NT=1, n=7, tiles=1, BLOCK=8, MODE=0, EVEN=False)
        table(
            0, 1, ["dest", "source", "end", "weight"], dest=7, source=7, end=7, weight=7
        )

    if "cholesky_inverse.py" in path:
        if name == "_triinv16":
            f.tile("D", "fp32", 16, 16)
            f.tile("rowok", "i1", 16)
            set_args(NSTEP=2)
        if name == "_fused_kernel":
            set_args(n=4, K=1, NSTEP=2, sb_in=16, sb_out=16, ar=4, ac=1)
        if name in ("_dinv_kernel", "_trtri_kernel", "_trtri_row_kernel"):
            set_args(n=17, sb_in=289, ar=17, ac=1, K=2)
            if "NSTEP" in f.constants:
                set_args(NSTEP=4)
            if "Iblk" in f.constants:
                set_args(Iblk=1)
            if "MP" in f.signature:
                set_args(MP=32)
            f.profile["grid"] = (2, 1, 1)
        if name == "_xtx_kernel":
            set_args(n=17, MP=32, sb_out=289, K=2)
            f.profile["grid"] = (4, 1, 1)
    if name == "_ascend_flash_bwd_dq_wide_k":
        for key in ("Q", "K", "V", "DQ", "DO", "O"):
            f.pointer(key, "fp16")
        for key in ("DELTA", "LSE"):
            f.pointer(key, "fp32")
        set_args(
            HQ=1,
            HK=1,
            DIM=16,
            BD=16,
            BM=16,
            BN=64,
            LSE_SCALE=1.442695,
            LB=4,
            LH=4,
            LT=1,
            WL=-1,
            WR=-1,
            TOP_LEFT_CAUSAL=False,
            VARLEN=False,
            PADDED_LSE=False,
            DROPOUT=False,
            WIDE_SEQUENCE_INDICES=True,
            WRITE_DELTA=True,
            ASCEND_LEGACY_COMPILER=False,
            FULL_PRECISION=False,
            sq_max=4,
            sk_max=4,
            total_q=4,
        )
        f.scalar("threshold", "i32", 0)
        for key, val in dict(
            scale=0.25, scale_log2=0.36067376, drop_scale=1.0, keep_prob=1.0
        ).items():
            f.scalar(key, "fp32", val)

    if name in (
        "_mr_rrqr_panel_kernel",
        "_mr_rrqr_vtv_kernel",
        "_mr_rrqr_update_kernel",
    ):
        set_args(J0=0, B=2, K=18, RS=16, WPITCH=512, TILE=16)
        for key in ("W", "V", "T", "SCR", "TAU", "PIV", "NRM2"):
            if key in f.signature:
                f.pointer(key, "fp32")
        if "SCPITCH" in f.signature:
            set_args(SCPITCH=256)

    if (
        name in ("_mode_histogram16", "_mode_histogram16_select")
        and "BINS" in f.constants
    ):
        set_args(M=1, BINS=128)
        f.pointer("STATE", "i32")
        f.pointer("H", "i32")
        if "X" in f.signature:
            set_args(N=32, B=32)
            f.pointer("X", "fp16")
            f.profile["storage_elements"] = dict(X=32, H=128, STATE=3)
        else:
            set_args(B=128)
            f.pointer("V", "fp16")
            f.profile["storage_elements"] = dict(H=128, V=1, STATE=3)

    if name == "_panel_mcta_kernel" and "PHASE" in f.constants:
        set_args(
            m=7,
            j0=0,
            nb=2,
            base=0,
            nc=2,
            ld=8,
            sWb=16,
            sVb=16,
            sTauB=2,
            sTauN=1,
            RM=4,
            PW=2,
            PHASE=1,
            STEP=0,
        )
        f.profile["grid"] = (1, 2, 1)
        f.profile["storage_elements"] = dict(
            Wc=16, Vc=16, TAU=2, ABUF=4, XBUF=4, WBUF=8, CTR=1
        )

    if path.endswith("ops/_linalg_det.py"):
        if name in ("_det_register_kernel", "_det_backward_kernel"):
            set_args(N=3, BLOCK_N=4)
            if "EPS" in f.signature:
                f.scalar("EPS", "fp32", 2**-23)
        if name == "_det_singular_adjugate":
            set_args(N=3)
            f.tile("w", "fp32", 4, 4)
            f.bind("rows", {"iota": 4, "step": 1})
        if name == "_det_blocked_kernel":
            set_args(N=4, BLOCK=2)
        if name == "_det_panel_kernel":
            set_args(N=4, PANEL=2, BLOCK=2, COMPLETE_LU=True)

    if name == "_dmat1_kernel":
        set_args(
            M=4,
            N=4,
            K=4,
            G=1,
            stride_gm=4,
            stride_gn=1,
            stride_g=16,
            stride_mk=4,
            stride_mn=1,
            stride_om=4,
            stride_ok=1,
            BM=16,
            BK=16,
            BN=16,
            BG=1,
            EVEN_K=False,
            EVEN_N=False,
        )
        f.profile["storage_elements"] = dict(
            go_ptr=16, m2_ptr=16, d1_ptr=16, offs_ptr=1
        )
