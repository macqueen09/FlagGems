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

"""Small concrete layouts that exercise the original full kernel bodies.

Only shapes, strides, argument types and supported specialization knobs
are chosen here. Dynamic inputs remain typed parameters of the schedule.
"""


def refine_small(f, name, path, alt=False):
    def set_args(**args):
        for key, val in args.items():
            f.value(key, val)

    def sizes(**args):
        physical = f.profile.setdefault("storage_elements", {})
        physical.update(
            {k: n for k, n in args.items() if f.signature.get(k, "").startswith("*")}
        )

    def pointers(ty, *names):
        for key in names:
            f.pointer(key, ty)

    if name == "_ub_bilinear2d_kernel" and path.endswith("ops/upsample_bilinear2d.py"):
        pointers("fp32", "ptr_i", "ptr_o")
        set_args(
            IH=2,
            IW=4,
            OH=5,
            OW=7,
            NCB=1,
            NCHUNK=1,
            ROWS=5,
            BAND=4,
            BLOCK_W=8,
            SEG=8,
            MASK_W=True,
            ALIGN_CORNERS=True,
            DTYPE={"tl_dtype": "fp32"},
        )
        f.scalar("rsh", "fp32", 0.25)
        f.scalar("rsw", "fp32", 0.5)
        sizes(ptr_i=8, ptr_o=35)
    if name == "_fold_local" and path.endswith("ops/reflection_pad2d_backward.py"):
        # A full 4 x 4 plane and one mirrored cell on each boundary.
        pointers("fp16", "src", "dst")
        set_args(
            planes=1,
            c=1,
            h=4,
            w=4,
            oh=6,
            ow=6,
            left=1,
            right=1,
            top=1,
            bottom=1,
            sn=36,
            sc=36,
            sh=6,
            sw=1,
            pack=1,
            rows=4,
            slabs=1,
            tiles=1,
            PACKED=True,
            OVERLAP=False,
            CORNERS=64,
            BLOCK=16,
            LOAD=128,
        )
        sizes(src=36, dst=16)
    if path == "ops/_sparse_semi_structured_apply.py" and name in (
        "_apply_kernel_compact",
        "_apply_kernel",
    ):
        # Each mask record describes an 8 x 8 submatrix. Both output
        # orientations must be live to exercise the two packing paths.
        pointers("fp16", "in_ptr", "out0_ptr", "out1_ptr")
        pointers("i8", "mask_ptr")
        set_args(M=16, K=16, stride_im=16, stride_ik=1, BM=16, BK=16)
        sizes(in_ptr=256, mask_ptr=32, out0_ptr=128, out1_ptr=128)
    if path.endswith("ops/_linalg_solve_ex.py"):
        if name == "_linalg_solve_ex_kernel":
            set_args(
                BLOCK_N=4,
                BLOCK_K=2,
                LEFT=True,
                n=3,
                nrhs=2,
                a_batch_stride=9,
                a_row_stride=3,
                lu_batch_stride=9,
                lu_row_stride=3,
                piv_batch_stride=3,
                b_batch_stride=6,
                b_row_stride=2,
                b_col_stride=1,
                x_batch_stride=6,
                x_row_stride=2,
                x_col_stride=1,
            )
            f.pointer("INFO", "i32")
            sizes(A=9, LU=9, PIVOTS=3, INFO=1, B=6, X=6)
        if name == "_grad_a":
            f.tile("s", "fp32", 4, 2)
            f.tile("xt", "fp32", 4, 2)
            set_args(TRANS=True)
        if name in (
            "_linalg_solve_ex_backward_fast_kernel",
            "_linalg_solve_ex_backward_general_kernel",
        ):
            set_args(D0=1, D1=1, N=3, NRHS=2, BLOCK_N=4, BLOCK_K=2, TRANS=True)
            f.pointer("PIV", "i32")
            for key, cols in dict(LU=3, PIV=1, GX=2, XS=2, GA=3, GB=2).items():
                for suffix in ("_B0", "_B1", "_B2"):
                    f.value(key + suffix, 3 * cols)
                f.value(key + "_R", cols)
                f.value(key + "_C", 1)
            sizes(LU=9, PIV=3, GX=6, XS=6, GA=9, GB=6)
    if name in ("_svd_backward_coeff_kernel", "_svd_backward_fused_kernel"):
        set_args(MP=4, NP=4, KP=4, KC=4, M=4, N=3, K=3, BM=4, BN=4)
        pointers(
            "fp32",
            "U_ptr",
            "S_ptr",
            "Vh_ptr",
            "gU_ptr",
            "gS_ptr",
            "gVh_ptr",
            "C_ptr",
            "gA_ptr",
        )
    if name in ("sample_dirichlet_kernel", "standard_gamma_kernel"):
        set_args(
            N=1, K=4, BLOCK_K=4, n_elements=4, BLOCK_SIZE=4, MAX_ITER=3, MAX_ITERS=3
        )
        f.scalar("TINY", "fp32", 2.0**-126)
        f.scalar("philox_seed", "i64", 427)
        f.scalar("philox_offset", "i64", 16)
    if name == "_sparse_addmm_scatter_kernel":
        set_args(BLOCK=4)
        f.pointer("crow_ptr", "i32")
        sizes(crow_ptr=2, col_ptr=4, val_ptr=4, cursor_ptr=4, row_ptr=4, t_val_ptr=4)
    if name == "_group_lse" and "ORDER" in f.signature:
        set_args(F64=False, VIA32=False, BLOCK_D=2, Dn=2)
        sizes(V=8, OUT=2, START=2, ORDER=4)
    if name == "_bwd_fast_dense" and "o_vals" in f.signature:
        set_args(
            F64=False, BLOCK_ROWS=2, BLOCK_CI=2, CHUNK=2, R=3, INNER=2, OI=2, ROWS=1
        )
    if name == "_dense_kernel" and "g_key" in f.signature:
        set_args(
            RANK=2,
            MATCH=True,
            STEPS=3,
            BLOCK_N=4,
            BLOCK_R=2,
            y_nnz=4,
            g_nnz=4,
            D=4,
            INNER=2,
            OUTER=1,
            CN=2,
        )
        pointers("i64", "g_key", "fx_ptr")
    if name == "_sparse_contig_kernel" and "gid_ptr" in f.signature:
        set_args(B_R=4, B_D=2, ACC64=False, nnz=4, stride_r=2, m=2)
        f.pointer("gid_ptr", "i32")
        sizes(gid_ptr=4, v_ptr=8, o_ptr=8)
    if name in ("_ssbd_sparse_small", "_ssbd_dense_last"):
        set_args(
            NNZ=4,
            N=4,
            NG=4,
            SD=2,
            LOCAL=4,
            BLOCK=4,
            STEPS=3,
            D=2,
            WIDTH=2,
            GROUPS=1,
            ROWS=2,
        )
        elements = 4 if name == "_ssbd_sparse_small" else 8
        sizes(OIDX=8, GIDX=8, Y=elements, G=elements, OUT=elements, STRIDES=2)
    if name == "_mask_coalesced_2d":
        set_args(NX=4, NG=4, XS0=4, XS1=1, GS0=4, GS1=1, VS=1, BLOCK=4)
        pointers("i64", "X", "G")
        sizes(X=8, G=8, V=4, OUT=4)
    if name == "_check_indices_kernel" and "comp" in f.signature:
        set_args(
            cdim=2,
            dim=4,
            nnz=4,
            cs=1,
            ps=1,
            BLOCK=4,
            BSHAPE=(1,),
            CSTRIDES=(3,),
            PSTRIDES=(4,),
        )
        pointers("i32", "comp", "plain", "verdict_ptr")
        sizes(comp=3, plain=4, verdict_ptr=1)
    if name.startswith("_ctc_loss_") and "STATE_COUNT_MAX" in f.constants:
        set_args(
            T=3,
            N=1,
            C=3,
            MAX_TARGET=1,
            STATE_COUNT_MAX=3,
            BLANK=0,
            TARGET_1D=True,
            REDUCTION=0,
            ZERO_INFINITY=False,
            BLOCK_S=4,
        )
        f.pointer("target_offsets", "i32")
        sizes(
            log_probs=9,
            targets=1,
            input_lengths=1,
            target_lengths=1,
            target_offsets=2,
            neg_log_likelihood=1,
            log_alpha=9,
            grad_output=1,
            grad_input=9,
            scratch_alpha=8,
            scratch_beta=8,
            contrib=1,
        )
    if name == "cudnn_grid_sampler_backward_kernel":
        set_args(BLOCK_P=2, BLOCK_C=2, C=2, num_out=2, H_in=2, W_in=2, num_p_blocks=1)
        sizes(
            grad_input_ptr=8,
            grad_grid_ptr=4,
            grad_output_ptr=4,
            input_ptr=8,
            grid_ptr=4,
        )
    if path.endswith("ops/cudnn_rnn.py") and name in (
        "_rnn_kernel",
        "_rnn_packed_kernel",
        "_lstm_kernel",
        "_lstm_packed_kernel",
        "_gru_kernel",
        "_gru_packed_kernel",
    ):
        set_args(
            seq_len=2,
            num_steps=2,
            max_batch=1,
            batch_size=1,
            batch_first=False,
            input_dim=2,
            hidden_size=2,
            hidden_out=2,
            proj_size=1,
            nonlinearity=1,
            has_proj=True,
            BLOCK_SIZE=2,
        )
        sizes(batch_sizes_ptr=2, input_offsets_ptr=3, output_offsets_ptr=3)
    if name == "_embedding_bag_forward_kernel":
        set_args(
            num_indices=4,
            num_offsets=2,
            num_bags=1,
            embedding_dim=2,
            num_weights=4,
            stride_w0=2,
            block_l=4,
            block_d=2,
            index_block=4,
            padding=-1,
        )
        f.pointer("error", "i32")
        sizes(
            weight=8,
            indices=4,
            offsets=2,
            per_sample_weights=4,
            output=2,
            offset_to_bag=4,
            bag_size=2,
            max_indices=2,
            error=1,
        )
    if name == "conv_double_backward_weight_kernel":
        set_args(
            input_n_stride=16,
            input_c_stride=4,
            input_height_stride=2,
            input_width_stride=1,
            weight_n_stride=4,
            weight_c_stride=1,
            weight_height_stride=1,
            weight_width_stride=1,
            output_n_stride=16,
            output_c_stride=4,
            output_height_stride=2,
            output_width_stride=1,
            input_height=2,
            input_width=2,
            weight_height=1,
            weight_width=1,
            input_c=4,
            in_n=1,
            stride_height=1,
            stride_width=1,
            out_height=2,
            out_width=2,
            out_c=4,
            padding_height=0,
            padding_width=0,
            dilation_height=1,
            dilation_width=1,
            BLOCK_NO=4,
            BLOCK_CI_HK_WK=4,
            BLOCK_CO=4,
        )
    if name in ("_fused_dropout_kernel_1d", "_fused_dropout_kernel_ascend_32"):
        set_args(
            BLOCK=2,
            N=7,
            SHAPE=(1, 7),
            X_STRIDES=(7, 1),
            Y_STRIDES=(7, 1),
            P=0.75,
            FLAT=True,
        )
        f.pointer("M", "u8")
    if name == "sample_dirichlet_kernel":
        set_args(COMPUTE_DTYPE={"tl_dtype": "fp32"})
        f.pointer("tiny_ptr", "fp32")
    if name == "_upsample_nearest_exact2d_backward_kernel":
        set_args(
            N=1,
            C=1,
            OH=4,
            OW=4,
            IH=2,
            IW=2,
            CAND_H=2,
            CAND_W=2,
            BLOCK_SIZE=4,
            scale_h=2.0,
            scale_w=2.0,
            USE_SCALES_H=False,
            USE_SCALES_W=False,
        )
    if name == "_upsample_nearest_exact3d_backward_strided_kernel":
        set_args(
            numel=8,
            C=1,
            OD=4,
            OH=4,
            OW=4,
            ID=2,
            IH=2,
            IW=2,
            go_stride_n=64,
            go_stride_c=64,
            go_stride_d=16,
            go_stride_h=4,
            go_stride_w=1,
            gi_stride_n=8,
            gi_stride_c=8,
            gi_stride_d=4,
            gi_stride_h=2,
            gi_stride_w=1,
            BLOCK_SIZE=4,
            MAX_D=2,
            MAX_H=2,
            MAX_W=2,
        )
        for key in ("scale_d", "scale_h", "scale_w"):
            f.scalar(key, "fp32", 2.0)
    if (
        name.startswith(("grid_sample_3d_nearest_", "grid_sample_3d_trilinear_"))
        and "BLOCK_W" in f.constants
    ):
        set_args(
            align_corners=True,
            N=1,
            C=1,
            D_in=2,
            H_in=2,
            W_in=2,
            D_out=2,
            H_out=2,
            W_out=2,
            BLOCK_D=2,
            BLOCK_H=2,
            BLOCK_W=2,
        )
    if name in (
        "gcd_kernel_i16",
        "gcd_kernel_i32",
        "gcd_kernel_i64",
        "lcm_kernel_i32",
        "lcm_kernel_i64",
    ):
        set_args(BLOCK=4, n_elements=4)
        pointers(name.rsplit("_", 1)[-1], "x_ptr", "y_ptr", "out_ptr", "lut_ptr")
    if name == "igamma_kernel_":
        set_args(BLOCK_SIZE=4, n_elements=4)
    if name == "_small" and "GROUPS" in f.constants and "HW" in f.constants:
        set_args(
            N=2,
            C=2,
            HW=2,
            GROUPS=1,
            HAS_W=True,
            MASK=(True, True, True),
            BN=2,
            BG=1,
            BD=2,
            BH=2,
        )
    if name in ("_cholesky_ex_backward_kernel", "_cholesky_ex_backward_solve_kernel"):
        set_args(
            N=3,
            BLOCK_N=4,
            NEWTON_ITERS=2,
            IS64=False,
            sl0=9,
            sl1=3,
            sl2=1,
            sg0=9,
            sg1=3,
            sg2=1,
            so0=9,
            so1=3,
            so2=1,
        )
    if name == "mm_kernel_syrk":
        set_args(
            BLOCK_M=4,
            BLOCK_K=4,
            M=4,
            K=4,
            stride_am=4,
            stride_ak=1,
            stride_cm=4,
            stride_cn=1,
        )
    if (
        name in ("_mode_sort_histogram", "compute_global_hist_kernel")
        and "num_bits_per_pass" in f.constants
    ):
        f.pointer("arr_ptr", "i8")
        f.pointer("out_ptr", "i32")
        set_args(
            TILE_N=4,
            TILE_R=4,
            num_bits_per_pass=2,
            num_passes=4,
            m=1,
            n=8,
            tiles_n_per_cta=2,
        )
    if name == "sparse_sampled_addmm_kernel":
        set_args(
            BLOCK_M=4,
            BLOCK_N=4,
            BLOCK_K=4,
            IS_FP64=False,
            MANUAL_DOT=True,
            M=4,
            N=4,
            K=4,
            nnz_per_batch=4,
            stride_mat1_b=16,
            stride_mat1_m=4,
            stride_mat1_k=1,
            stride_mat2_b=16,
            stride_mat2_k=4,
            stride_mat2_n=1,
        )
    if name in (
        "_flash_attn_bwd_dq_fused",
        "_flash_attn_bwd_dkv",
        "_flash_attn_bwd_varlen_dq_fused",
        "_flash_attn_bwd_varlen_dkv",
        "_cudnn_attn_bwd_dq_dual_dim",
        "_cudnn_attn_bwd_dkv_dual_dim",
    ):
        # One head. Cumulative counts remain device data in the varlen callers.
        set_args(
            BLOCK_M=4,
            BLOCK_N=4,
            HEAD_DIM=4,
            HEAD_DIM_QK=4,
            HEAD_DIM_V=4,
            IS_CAUSAL=False,
            IS_DROPOUT=False,
            HAS_WINDOW=True,
            HAS_ALIBI=True,
            HAS_BIAS=True,
            DO_BIAS_GRAD=True,
            sm_scale=0.5,
            group_size=1,
            window_size_left=2,
            window_size_right=1,
            dropout_p=0.0,
            drop_scale=1.0,
            seed=1,
            base_offset=0,
            drop_stride_b=16,
            drop_stride_h=16,
            drop_stride_m=4,
            max_seqlen_q=4,
            max_seqlen_k=4,
            H_q=1,
            H_k=1,
            seqlen_q=4,
            seqlen_k=4,
            dim_qk=4,
            dim_v=4,
            stride_lb=4,
            stride_lh=4,
            stride_db=4,
            stride_dh=4,
            stride_bb=16,
            stride_bh=16,
            stride_bm=4,
            stride_bn=1,
        )
        for operand in "qkvo":
            for axis, stride in dict(b=16, h=16, m=4, d=1).items():
                f.value("stride_" + operand + axis, stride)
        f.scalar("drop_scale", "fp32", 1.0)
        f.scalar("dropout_p", "fp32", 0.0)
        pointers("i32", "cu_seq_q", "cu_seq_k")
        pointers("fp32", "L", "D", "alibi_slopes")
        sizes(
            Q=16,
            K=16,
            V=16,
            dOut=16,
            Out=16,
            L=4,
            D=4,
            dQ=16,
            dK=16,
            dV=16,
            AttnBias=16,
            dBias=16,
            cu_seq_q=2,
            cu_seq_k=2,
            alibi_slopes=1,
        )
    if name in (
        "_aten_flash_bwd_dq",
        "_aten_flash_bwd_dkv",
        "_aten_flash_bwd_small",
        "_ascend_compensated_flash_bwd_dq",
        "_ascend_compensated_flash_bwd_dkv",
        "_ascend_flash_bwd_dense_dq",
        "_ascend_flash_bwd_dense_dkv",
    ):
        pointers("fp16", "Q", "K", "V", "O", "DO", "DQ", "DK", "DV")
        pointers("fp32", "DELTA", "LSE")
        pointers("i32", "CQ", "CK")
        f.pointer("RNG", "i64")
        set_args(
            HQ=1,
            HK=1,
            DIM=4,
            BD=4,
            BM=4,
            BN=4,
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
            D=4,
            s=4,
            heads=1,
            wl=-1,
            wr=-1,
        )
        f.scalar("s", "i32", 4)
        f.scalar("threshold", "i32", 0)
        for key, val in dict(
            scale=0.5, scale_log2=0.72134752, drop_scale=1.0, keep_prob=1.0
        ).items():
            f.scalar(key, "fp32", val)
    if name in (
        "_det_register_kernel",
        "_slogdet_register_kernel",
        "_slogdet_complex_kernel",
        "_logdet_register_kernel",
    ):
        set_args(BLOCK_N=4, N=3, block_n=4, n=3)
    if name == "_det_panel_kernel":
        set_args(PANEL=2, BLOCK=4, N=4)
    if name == "_det_batch_kernel":
        set_args(N=4, BM=2, n_batch=2, n_iter=1)
    if name == "_eig_bwd_kernel":
        set_args(N=3, BLOCK=4, HAS_GV=True, HAS_GW=True)
    if name == "_jacobi_eigh_tile_kernel":
        set_args(N=3, SWEEPS=3, BLOCK_N=4, COMPUTE_V=True)
    if name == "_complex_eigh_pick_kernel":
        set_args(N=2, REAL_N=4, BLOCK_N=4)
    if name == "_eigvalsh_jacobi_kernel":
        set_args(
            NP=3, N=4, SWEEPS=3, UPLO_L=True, THRESH=2**-20, s_b=9, s_r=3, s_c=1, s_o=3
        )
    if name == "_inv_kernel" and "ISBF16" in f.constants:
        set_args(
            R=0,
            IS64=False,
            IS16=False,
            ISBF16=False,
            BLOCK_N=4,
            N=3,
            str_r=3,
            str_c=1,
            str_or=3,
            str_oc=1,
            d0=1,
            d1=1,
            d2=1,
            d3=1,
            e0=9,
            e1=9,
            e2=9,
            e3=9,
        )
        f.scalar("tiny", "fp32", 2**-126)
    if name == "_gj_inv_kernel" and "RIGHT0" in f.constants:
        set_args(
            n=3,
            BLOCK_N=4,
            RIGHT0=4,
            a_row=3,
            a_col=1,
            l0=1,
            l1=1,
            l2=1,
            l3=1,
            s0=9,
            s1=9,
            s2=9,
            s3=9,
        )
        f.pointer("INFO", "i32")
    if name in ("linalg_ldl_solve_real_kernel", "linalg_ldl_solve_complex_kernel"):
        parts = 2 if "complex" in name else 1
        # Both pivot sweeps strictly advance through a two-row system.
        f.profile["dynamic_iterations"] = 2
        set_args(
            n=2,
            nrhs=2,
            HERM=True,
            BLOCK_NRH=2,
            ld_batch_stride=4 * parts,
            ld_row_stride=2 * parts,
            ld_col_stride=parts,
            piv_batch_stride=2,
            piv_row_stride=1,
            x_batch_stride=4 * parts,
            x_row_stride=2 * parts,
            x_col_stride=parts,
        )
        sizes(LD=4 * parts, pivots=2, X=4 * parts)
    if name in (
        "_linalg_lu_fused_kernel",
        "_linalg_lu_factor_kernel",
        "_linalg_lu_factor_kernel_with_info",
        "_linalg_lu_factor_ex_kernel",
        "_lu_factor_kernel",
        "_lu_factor_kernel_df64",
    ):
        set_args(M=4, N=3, K=3, BLOCK_M=4, BLOCK_N=4, PIVOT=True)
        pointers("i32", "PIVOTS", "INFO")
    if name == "_lu_bwd_fused_kernel":
        set_args(
            BLOCK=4,
            M=4,
            N=4,
            D=4,
            PIVOT=True,
            LG_MASK=True,
            GU_MASK=True,
            OUT_L=True,
            OUT_U=True,
            L_SIGN=1,
            U_SIGN=-1,
        )
    if name in (
        "_lu_factor_panel_kernel",
        "_lu_factor_swap_right_and_solve_kernel",
        "_lu_factor_panel_swap_right_and_solve_kernel",
        "_lu_factor_panel_solve_no_pivot_kernel",
        "_lu_factor_fused_iter_no_pivot_kernel",
        "_lu_factor_fused_iter_pivot_kernel",
    ):
        set_args(
            K0=0,
            M=4,
            N=4,
            K=4,
            PANEL=2,
            BLOCK_M=4,
            BLOCK_B=2,
            BLOCK_N=2,
            RIGHT_BLOCK_N=2,
            TRAIL_BLOCK_M=2,
            TRAIL_BLOCK_N=2,
            LEFT_BLOCK_N=2,
            APPLY_LEFT=False,
            FUSE_NEXT_PANEL=False,
        )
        f.pointer("LU", "fp32")
        sizes(LU=16, PIVOTS=4)
    if name == "_blocked_panel_kernel" and "PIVOTS_ptr" in f.signature:
        set_args(
            panel=2,
            PIVOT=True,
            MAX_CHUNKS=2,
            TILE_M=4,
            MAX_M_TILES=1,
            TILE_N=2,
            k0=0,
            m=4,
            n=4,
            K=4,
        )
        sizes(LU_ptr=16, PIVOTS_ptr=4)
    if name == "_lu_factor_ex_square_backward_kernel":
        set_args(PIVOT=True, BLOCK=4, K=4)
        for key in ("lu", "g", "o"):
            for axis, stride in dict(b=16, m=4, n=1).items():
                f.value("stride_" + key + "_" + axis, stride)
    if name == "linalg_lu_solve_blocked_kernel":
        set_args(
            N=4,
            nrhs=2,
            BLOCK_K=2,
            BLOCK_M=4,
            BLOCK_RHS=2,
            IS_DOUBLE=False,
            batch_stride_lu=16,
            stride_lu_row=4,
            stride_lu_col=1,
            batch_stride_x=8,
            stride_x_row=2,
            stride_x_col=1,
        )
    if name == "_matrix_exp_small_kernel":
        set_args(BLOCK_N=4, N=3)
        f.scalar("THETA", "fp32", 0.5)
    if name == "_sturm_sigmas_kernel":
        set_args(BISECT_ITERS=8, SLOTS=4, SPP=2, K=4)
    if name == "_single_tile_kernel_df64":
        set_args(BLOCK=4, M=4, n=4, batch_stride=16)
    if name == "_grid_sync_kernel" and "TILE_BLOCK" in f.constants:
        set_args(TILE_BLOCK=2, TILES=2, M=4, n=4, batch_stride=16)
    if name == "_lu_panel_par":
        set_args(K0=0, M=4, N=4, PANEL=2, R=4, GROUP=1, COL_BLOCK=2)
    if name == "_jacobi_pinv_kernel":
        set_args(
            m=4,
            n=2,
            k=2,
            NUM_SWEEPS=3,
            BLOCK_M=4,
            BLOCK_N=2,
            BLOCK_K=2,
            a_batch_stride=8,
            out_batch_stride=8,
        )
        f.scalar("atol_val", "fp32", 0.0)
        f.scalar("rtol_val", "fp32", 2**-20)
    if name == "_pinv_backward_fused_kernel":
        set_args(
            BLOCK=4,
            m=4,
            n=3,
            g_batch_stride=12,
            a_batch_stride=12,
            p_batch_stride=12,
            out_batch_stride=12,
        )
    if name == "_polar_backward_kernel":
        set_args(BLOCK_M=4, BLOCK_N=4, M=4, N=3)
    if name == "_qr_fused_kernel":
        set_args(
            BM=4,
            BN=4,
            BQ=4,
            BK=4,
            m=4,
            n=3,
            k=3,
            qcols=3,
            rrows=3,
            put_Q=1,
            sWb=12,
            sWm=3,
            sWn=1,
            sQb=12,
            sQm=3,
            sQn=1,
            sRb=9,
            sRm=3,
            sRn=1,
        )
    if name in ("_larft_kernel", "_larfb_kernel"):
        set_args(
            RM=4,
            IBN=2,
            TN=4,
            INVERT=False,
            UPPER=True,
            SOLVE=False,
            M=4,
            ib=2,
            P=4,
            sVb=8,
            sVm=2,
            sVn=1,
            sTauB=2,
            sTauN=1,
            sMb=4,
            sMm=2,
            sMn=1,
            sTb=4,
            sTm=2,
            sTn=1,
            sCb=16,
            sCm=4,
            sCn=1,
        )
    if name in (
        "_qr_backward_tall_fused_kernel",
        "_qr_backward_wide_fused_kernel",
        "_qr_backward_tall_solve_kernel",
    ):
        if "wide" in name:
            set_args(BM=2, BK=4, M=2, N=4)
        else:
            set_args(BM=4, BN=2, M=4, N=2)
    if name in ("linalg_solve_kernel", "linalg_solve_ex_kernel"):
        set_args(
            BLOCK_N=4,
            BLOCK_K=2,
            n=3,
            nrhs=2,
            a_batch_stride=9,
            a_row_stride=3,
            lu_batch_stride=9,
            lu_row_stride=3,
            b_batch_stride=6,
            b_row_stride=2,
            x_batch_stride=6,
            x_row_stride=2,
        )
        f.pointer("INFO", "i32")
    if name in ("_inverse_gj_kernel", "_newton_full_kernel"):
        set_args(
            n=3,
            BLOCK=4,
            sr=3,
            sc=1,
            d0=1,
            d1=1,
            d2=1,
            d3=1,
            t0=9,
            t1=9,
            t2=9,
            t3=9,
            ITERS=3,
        )
    if name == "_tensorinv_blocked_kernel":
        set_args(n=4, BLOCK=2)
    if name == "_tensorinv_fused_kernel":
        set_args(n=3, BLOCK_N=4)
    if name == "_onesided_jacobi_svd_kernel":
        set_args(BATCH=1, M=4, N=2, K=2, BLOCK_R=4, MAX_SWEEPS=3)
    if name == "_bidiag_svd_kernel":
        set_args(K=4, BLOCK=4, ROWS=4, BATCH=1, NPROG=1, TRANSPOSED_LOAD=False)
    if name == "_bidiag_svd_rect_kernel":
        set_args(K=2, RB=4, KB=2, ROWS=4, BATCH=1, NPROG=1)
    if name in ("_sturm_norm_kernel", "_sturm_norm_sqrt_kernel"):
        set_args(K=4, BISECT_ITERS=8, N=4)
    if name == "_tridiag_rj4":
        set_args(K=4, K2=2, GL=1, BATCH=1, NPROG=1, EXT=False)
    if name in ("_lstm_step_combine_kernel", "_lstm_cell_combine_kernel"):
        set_args(
            HAS_BIAS=True,
            HAS_BIH=True,
            HAS_BHH=True,
            BLOCK_B=2,
            BLOCK_H=2,
            seq_idx=1,
            out_feature_offset=0,
            hidden_size=2,
            batch_size=2,
            gi_stride_b=8,
            gi_stride_n=1,
            gh_stride_b=8,
            gh_stride_n=1,
            c_stride_b=2,
            c_stride_k=1,
            b_ih_stride=1,
            b_hh_stride=1,
            out_stride_s=4,
            out_stride_b=2,
            out_stride_f=1,
            B=2,
            H=2,
            s_gb=8,
            s_gn=1,
            s_cb=2,
            s_ck=1,
            s_ob=2,
            s_on=1,
        )
    if name in ("max_pool3d_forward_kernel", "quantized_max_pool3d_forward_kernel"):
        set_args(
            kernel_d=2,
            kernel_h=2,
            kernel_w=2,
            stride_d=1,
            stride_h=1,
            stride_w=1,
            padding_d=0,
            padding_h=0,
            padding_w=0,
            dilation_d=1,
            dilation_h=1,
            dilation_w=1,
            BLOCK_H=2,
            BLOCK_W=2,
            in_stride_n=27,
            in_stride_c=27,
            in_stride_d=9,
            in_stride_h=3,
            in_stride_w=1,
            out_stride_n=8,
            out_stride_c=8,
            out_stride_d=4,
            out_stride_h=2,
            out_stride_w=1,
            in_c=1,
            in_d=3,
            in_h=3,
            in_w=3,
            out_d=2,
            out_h=2,
            out_w=2,
        )
    if name == "mkldnn_rnn_layer_forward_kernel":
        set_args(
            BLOCK_H=2,
            BLOCK_IN=2,
            seq_len=2,
            batch_size=1,
            input_size=2,
            hidden_size=2,
            s_in_t=2,
            s_in_b=2,
            s_wih_r=2,
            s_whh_r=2,
            s_hx_b=2,
            s_cx_b=2,
            s_out_t=2,
            s_out_b=2,
            s_hy_b=2,
            s_cy_b=2,
        )
    if (
        name
        in (
            "_normal_fused_kernel",
            "randn_kernel",
            "log_normal_kernel_small",
            "log_normal_kernel",
            "_log_normal_kernel_impl",
        )
        and "philox_seed" in f.signature
    ):
        set_args(BLOCK=4, N=15, philox_seed=121, philox_offset=16)
    if name == "_ne_flat_big":
        set_args(BLOCK=4, CAP=2, CAST=0, n=8)
        f.pointer("o_ptr", "i1")
    if name == "quantized_projection_kernel":
        set_args(BLOCK_M=4, BLOCK_N=4, BLOCK_K=4, out_cols=4, in_cols=4, rows=3)
        pointers("fp32", "x_scale_ptr", "weight_scale_ptr", "bias_ptr", "out_ptr")
        pointers("i32", "x_sum_ptr", "weight_zp_ptr")
    if name in ("persistent_quantized_gru_kernel", "persistent_fp_gru_kernel"):
        set_args(
            hidden_size=2,
            PACKED=False,
            REVERSE=False,
            BLOCK_H=2,
            BLOCK_K=2,
            seq_len=2,
            batch_size=1,
            output_features=2,
            direction_offset=0,
        )
        if name == "persistent_quantized_gru_kernel":
            f.pointer("weight_ptr", "i8")
            f.pointer("weight_zp_ptr", "i32")
    if name.startswith("rnn_tanh_") and "state_index" in f.signature:
        set_args(
            direction=0,
            HAS_BIAS=True,
            APPLY_DROPOUT=False,
            BLOCK_B=2,
            BLOCK_I=2,
            BLOCK_H=2,
            seq_len=2,
            batch_size=2,
            input_size=2,
            hidden_size=2,
            input_stride_t=4,
            input_stride_b=2,
            input_stride_i=1,
            hx_stride_state=4,
            hx_stride_b=2,
            hx_stride_h=1,
            weight_ih_stride_h=2,
            weight_ih_stride_i=1,
            weight_hh_stride_h0=2,
            weight_hh_stride_h1=1,
            bias_ih_stride=1,
            bias_hh_stride=1,
            output_feature_size=2,
            state_index=0,
            grad_stride_t=4,
            grad_stride_b=2,
            grad_stride_h=1,
        )
    if name == "scaled_grouped_mm_kernel":
        # Each group has a single M/N tile and a single K step.
        f.profile["dynamic_iterations"] = 1
        set_args(
            M=4,
            N=4,
            K=4,
            NUM_GROUPS=2,
            stride_ag=16,
            stride_am=4,
            stride_ak=1,
            stride_bg=16,
            stride_bk=4,
            stride_bn=1,
            stride_cg=16,
            stride_cm=4,
            stride_cn=1,
            stride_sag=4,
            stride_sbg=4,
            A_IS_2D=False,
            B_IS_2D=False,
            BIAS_MODE=2,
            E4M3=True,
            FNUZ=False,
            BLOCK_M=4,
            BLOCK_N=4,
            BLOCK_K=4,
        )
        f.pointer("Offs", "i32")
        pointers("fp32", "ScaleA", "ScaleB", "Bias")
        pointers("u8", "A", "B")
        f.pointer("C", "bf16")
        sizes(Offs=1, A=32, B=32, C=32, ScaleA=8, ScaleB=8, Bias=8)
        f.profile["grid"] = (2, 1, 1)
    if name == "smm_coo_kernel":
        set_args(BLOCK_N=4, BLOCK_NNZ=4, nrows=2, N=4, stride_bk=4, stride_bn=1)
    if name == "_small4_square_svd_kernel":
        set_args(BATCH=2, BLOCK_B=2, SWEEPS=3)
    if name == "_serial_cyclic_jacobi_kernel":
        set_args(ROWS=4, BLOCK_R=4, BLOCK_K=4, K=4, ROUND=4, SWEEPS=2, TAIL_STEPS=0)
    if name == "sample_gamma_marsaglia_tsang":
        set_args(MAX_ITER=3, COMPUTE_DTYPE={"tl_dtype": "fp32"})
        f.tile("alpha", "fp32", 4)
        f.scalar("seed", "i64", 23)
        for key in ("c0", "c1", "z"):
            f.tile(key, "u32", 4)
    if name == "_gw_dot_kernel" and "SGO_N" in f.constants:
        set_args(
            SGO_N=16,
            SGO_CO=4,
            SGO_HO=2,
            SGO_WO=1,
            SX_N=16,
            SX_CI=4,
            SX_H=2,
            SX_W=1,
            SP_PID=16,
            SP_CO=4,
            SGB_PID=4,
            HAS_B=True,
            KH=1,
            KW=1,
            SH=1,
            SW=1,
            PH=0,
            PW=0,
            BLOCK_M=4,
            BLOCK_N=4,
            BLOCK_K=4,
            CO=4,
            CI=4,
            N=1,
            HO=2,
            WO=2,
            H=2,
            W=2,
        )
    if name in ("_conv2d_fwd_dot_kernel", "_conv2d_fwd_fma_kernel"):
        set_args(
            K_H=1,
            K_W=1,
            SH=1,
            SW=1,
            PH=0,
            PW=0,
            HAS_BIAS=True,
            PREC_IEEE=True,
            BLOCK_M=4,
            BLOCK_N=4,
            BLOCK_K=4,
            N=1,
            C_IN=4,
            C_OUT=4,
            H=2,
            W=2,
            H_OUT=2,
            W_OUT=2,
            M=4,
            XSN=16,
            XSC=4,
            XSH=2,
            XSW=1,
            W_SKH=1,
            W_SKW=1,
            W_SK=1,
            W_SN=4,
            B_SN=1,
            OSN=16,
            OSC=4,
            OSH=2,
            OSW=1,
        )
    if name in (
        "adaptive_max_pool2d_forward_kernel",
        "avg_pool2d_forward_kernel",
        "avg_pool2d_backward_kernel",
        "avg_pool3d_forward_kernel",
        "avg_pool3d_backward_kernel",
    ):
        volume = "3d" in name
        full = 64 if volume else 16
        reduced = 8 if volume else 4
        set_args(
            BLOCK_H=2,
            BLOCK_W=2,
            in_stride_n=full,
            in_stride_c=full,
            in_stride_d=16,
            in_stride_h=4,
            in_stride_w=1,
            in_c=1,
            in_d=4,
            in_h=4,
            in_w=4,
            out_d=2,
            out_h=2,
            out_w=2,
            out_stride_n=reduced,
            out_stride_c=reduced,
            out_stride_d=4,
            out_stride_h=2,
            out_stride_w=1,
            kernel_h=2,
            kernel_w=2,
            kernel_d=2,
            stride_h=2,
            stride_w=2,
            stride_d=2,
            padding_h=0,
            padding_w=0,
            padding_d=0,
            dilation_h=1,
            dilation_w=1,
            dilation_d=1,
            COUNT_INCLUDE_PAD=False,
            divisor_override=0,
        )
    if name == "_kernel_direct" and "OUT_PER_BLOCK" in f.constants:
        set_args(
            OUT_PER_BLOCK=2,
            CHAN_PER_BLOCK=2,
            RETURN_INDICES=True,
            in_n=1,
            in_c=2,
            in_d=4,
            in_h=4,
            in_w=4,
            out_d=2,
            out_h=2,
            out_w=2,
            MAX_WIN_D=2,
            MAX_WIN_H=2,
            MAX_WIN_W=2,
        )
    if name == "_d_reduce_kernel" and "RETURN_INDICES" in f.constants:
        set_args(BLOCK_M=4, BLOCK_K=4, M=4, N=4, K=4)
    if name == "_addbmm_kernel":
        set_args(
            BLOCK_SIZE_M=4,
            BLOCK_SIZE_N=4,
            BLOCK_SIZE_K=4,
            B=2,
            M=4,
            N=4,
            K=4,
            stride_bias_m=4,
            stride_bias_n=1,
            stride_b1_b=16,
            stride_b1_m=4,
            stride_b1_k=1,
            stride_b2_b=16,
            stride_b2_k=4,
            stride_b2_n=1,
            stride_out_m=4,
            stride_out_n=1,
        )
    if name == "aminmax_backward_kernel":
        set_args(
            M=2,
            N=4,
            batch_rank=1,
            reduce_rank=1,
            inner=2,
            tiles=1,
            signs=0,
            HAS_NEG=False,
            BLOCK_I=2,
            WIDE=False,
            SINGLE=True,
            BLOCK_N=4,
        )
        f.pointer("metadata", "i64")
    if name == "argmin_kernel_1":
        set_args(BLOCK_SIZE=4, M=4)
        pointers("fp32", "inp", "mid_value")
        f.pointer("mid_index", "i32")
    if name == "argmin_split_K_kernel_merged":
        set_args(M=2, N=4, K=2, BLOCK_M=2, BLOCK_N=4, BLOCK_K=2)
    if name in ("_radix_prefix", "_radix_bucket_prefix"):
        set_args(TILES=2, TILE_BLOCK=2, BUCKET_BLOCK=4, TILE_GROUP=2, WARPS=1)
    if name == "_fused" and path.endswith("ops/batch_norm.py"):
        set_args(
            N=1,
            C=1,
            HW=4,
            SH=(1, 1, 2, 2),
            XS=(4, 4, 2, 1),
            GS=(4, 4, 2, 1),
            TX=4,
            TRAIN=True,
        )
    if name == "channel_kernel" and "sbb" in f.constants:
        set_args(
            M=4,
            N=4,
            K=4,
            ab=16,
            am=4,
            ak=1,
            bb=16,
            bk=4,
            bn=1,
            sab=4,
            sam=1,
            sbb=4,
            sbn=1,
            cb=16,
            cm=4,
            cn=1,
            BM=4,
            BN=4,
            BK=4,
            G=1,
        )
    if name == "bmm_w8a8_fp8_kernel":
        set_args(
            M=4,
            N=4,
            K=4,
            NUM_K_TILES=1,
            BLOCK_M=4,
            BLOCK_K=4,
            BLOCK_N=4,
            stride_ab=16,
            stride_am=4,
            stride_ak=1,
            stride_bb=16,
            stride_bk=4,
            stride_bn=1,
            stride_asb=4,
            stride_asm=1,
            stride_ask=1,
            stride_bsb=4,
            stride_bsk=1,
            stride_bsn=1,
            stride_ob=16,
            stride_om=4,
            stride_on=1,
            TILE_M=4,
            TILE_N=4,
            TILE_K=4,
            GROUP_M=1,
        )
        pointers("fp8e4nv", "A", "B")
        pointers("fp32", "A_SCALE", "B_SCALE")
    if name == "cholesky_solve_complex_blocked_kernel":
        set_args(
            N=4,
            nrhs=2,
            BLOCK_K=2,
            BLOCK_M=4,
            BLOCK_RHS=2,
            upper=False,
            storage_conj=False,
            IS_DOUBLE=False,
            batch_stride_L=32,
            batch_stride_B=16,
            stride_L_row=8,
            stride_L_col=2,
            stride_B_row=4,
            stride_B_col=2,
        )

    if name == "_coalesce_hist":
        set_args(n=4, S=4, D1=2, D2=2, D3=2, D4=2, BLOCK=4, WRITE_KEY=True)
        pointers("i32", "bits_ptr", "cnt_ptr", "key_out_ptr")
    if (
        name in ("conv2d_backward_kernel_weight", "_conv2d_forward_kernel")
        and "BLOCK_CO" in f.constants
    ):
        set_args(
            in_n=1,
            input_c=4,
            weight_c=4,
            input_height=2,
            input_width=2,
            weight_height=1,
            weight_width=1,
            output_height=2,
            output_width=2,
            out_c=4,
            out_height=2,
            out_width=2,
            groups=1,
            stride_height=1,
            stride_width=1,
            padding_height=0,
            padding_width=0,
            dilation_height=1,
            dilation_width=1,
            input_n_stride=16,
            input_c_stride=4,
            input_height_stride=2,
            input_width_stride=1,
            output_n_stride=16,
            output_c_stride=4,
            output_height_stride=2,
            output_width_stride=1,
            weight_n_stride=4,
            weight_c_stride=1,
            weight_height_stride=1,
            weight_width_stride=1,
            BLOCK_NO=4,
            BLOCK_CI_HK_WK=4,
            BLOCK_CO=4,
            BLOCK_NI_HO_WO=4,
            BLOCK_CI=4,
        )
    if name == "_conv_transpose2d_stride2_pad1_3x3_kernel":
        set_args(
            batch_size=1,
            input_height=2,
            input_width=2,
            output_channels=2,
            output_height=3,
            output_width=3,
            compact_height=2,
            compact_width=2,
            input_n_stride=8,
            input_c_stride=4,
            input_height_stride=2,
            input_width_stride=1,
            weight_ci_stride=18,
            weight_co_stride=9,
            weight_height_stride=3,
            weight_width_stride=1,
            output_n_stride=18,
            output_c_stride=9,
            output_height_stride=3,
            output_width_stride=1,
            input_channels=2,
            BLOCK_NHW=4,
            BLOCK_CI=2,
            BLOCK_CO=2,
        )
    if name in (
        "fractional_max_pool2d_forward_kernel",
        "fractional_max_pool3d_forward_kernel",
    ):
        volume = 64 if "3d" in name else 16
        set_args(
            in_stride_n=volume,
            in_stride_c=volume,
            in_stride_d=16,
            in_stride_h=4,
            in_stride_w=1,
            in_c=1,
            in_d=4,
            in_h=4,
            in_w=4,
            out_d=2,
            out_h=2,
            out_w=2,
            alpha_d=2.0,
            alpha_h=2.0,
            alpha_w=2.0,
            kernel_d=2,
            kernel_h=2,
            kernel_w=2,
            BLOCK_H=2,
            BLOCK_W=2,
        )
        pointers("i64", "indices_ptr")
        for axis in "dhw":
            f.scalar("alpha_" + axis, "fp32", 2.0)
    if name == "index_fill_contiguous_kernel":
        set_args(
            outer_index_len=2,
            index_len=2,
            dim_size=3,
            inner_size=2,
            num_blocks_n=1,
            total_blocks=1,
            VALUE_IS_TENSOR=True,
            INT64_OFFSETS=False,
            BLOCK_M=2,
            BLOCK_N=2,
        )
        pointers("i64", "index")
        sizes(out=6, index=2, value=1)
    if name == "_sqrth_eigh_kernel":
        set_args(N=2, ORDER=2, COMPLEX=False, F64=False, SWEEPS=2)
    if name in ("first_wave", "first_wave_for_bf16"):
        set_args(
            M=4,
            N=4,
            K=4,
            stride_am=4,
            stride_ak=1,
            stride_bk=4,
            stride_bn=1,
            stride_cm=4,
            stride_cn=1,
            iters_per_pid=2,
            iters_remaining=0,
            iters_per_tile=2,
            BLOCK_M=4,
            BLOCK_N=4,
            BLOCK_K=2,
            GROUP_M=1,
            EVEN_K=True,
        )
        f.profile["dynamic_iterations"] = 2
        if name == "first_wave_for_bf16":
            pointers("bf16", "A", "B", "C")
    if name == "_multilabel_margin_loss_forward_backward_kernel":
        set_args(
            n_classes=4,
            x_row_stride=4,
            x_class_stride=1,
            target_row_stride=4,
            target_class_stride=1,
            is_target_row_stride=4,
            is_target_class_stride=1,
            grad_row_stride=4,
            grad_class_stride=1,
            grad_output_stride=1,
            mean_divisor=1,
            ACC_FP64=False,
            BLOCK_T=2,
            BLOCK=4,
        )
    if name == "nanmedian_radix_select_kernel":
        set_args(
            N=4, M=1, BLOCK_N=4, RADIX_BITS_=2, USE_ISNAN=True, USE_HISTOGRAM=False
        )
    if name == "_conv_bwd_w_kernel":
        set_args(
            N=1,
            IC=2,
            H=2,
            W=2,
            OC=2,
            OH=2,
            OW=2,
            PH=0,
            PW=0,
            SH=1,
            SW=1,
            KH=1,
            KW=1,
            sgn=8,
            sgc=4,
            sgh=2,
            sgw=1,
            sxn=8,
            sxc=4,
            sxh=2,
            sxw=1,
            NSPLIT=1,
            BLOCK_SP=4,
            BLOCK_OC=2,
            BLOCK_IC=2,
        )
    if name == "quantile_bitonic_kernel":
        set_args(
            M=4, Q=2, Q_STRIDE=1, BLOCK_Q=2, BLOCK_M=4, interpolation=0, WIDE=False
        )
    if name in ("recurrent_quantized_gate_kernel", "recurrent_fp_gate_kernel"):
        set_args(
            active_batch=1,
            batch_size=1,
            input_row_offset=0,
            output_features=4,
            direction_offset=0,
            hidden_size=4,
            BLOCK_N=4,
            BLOCK_K=4,
        )
        if name.startswith("recurrent_quantized"):
            pointers("i8", "qh_ptr", "weight_ptr")
        pointers("i32", "h_sum_ptr", "weight_zp_ptr")
    if name == "quantized_lstm_step_kernel":
        set_args(
            batch_size=2,
            input_size=4,
            hidden_size=4,
            HAS_BIAS=True,
            BLOCK_M=2,
            BLOCK_N=4,
            BLOCK_K=4,
        )
        for key in f.signature:
            if key.startswith("stride_"):
                f.value(key, 4 if key.endswith("_row") else 1)
    if name == "quantized_max_pool2d_kernel":
        set_args(
            in_stride_n=16,
            in_stride_c=16,
            in_stride_h=4,
            in_stride_w=1,
            out_stride_n=4,
            out_stride_c=4,
            out_stride_h=2,
            out_stride_w=1,
            in_c=1,
            in_h=4,
            in_w=4,
            out_h=2,
            out_w=2,
            kernel_h=2,
            kernel_w=2,
            stride_h=2,
            stride_w=2,
            padding_h=0,
            padding_w=0,
            dilation_h=1,
            dilation_w=1,
            BLOCK_H=2,
            BLOCK_W=2,
        )
        pointers("i8", "input_ptr", "output_ptr")
    if name == "randint_kernel" and "philox_seed" in f.signature:
        set_args(N=7, high=103, philox_seed=151, philox_offset=12, BLOCK=2)
        pointers("i64", "out_ptr")
    if name == "rnn_relu_forward_kernel":
        set_args(
            seq_len=2,
            batch_size=1,
            input_size=4,
            hidden_size=4,
            batch_first=False,
            BLOCK_SIZE=4,
        )
    if name == "_sct2d_grad_weight":
        set_args(
            Cin=2,
            Hin=2,
            Win=2,
            Cout=2,
            Hout=2,
            Wout=2,
            N=1,
            gs0=8,
            gs1=4,
            gs2=2,
            gs3=1,
            xs0=8,
            xs1=4,
            xs2=2,
            xs3=1,
            sh=1,
            sw=1,
            ph=0,
            pw=0,
            dh=1,
            dw=1,
            KH=1,
            KW=1,
            BLOCK=4,
            ACC64=False,
        )
    if name.startswith("_laguerre_") and "tiles_per_program" in f.signature:
        set_args(
            numel=4,
            tiles_per_program=1,
            X_SCALAR=False,
            N_SCALAR=False,
            USE_FP64=False,
            BLOCK_SIZE=4,
            NDIM=2,
            SHAPE=(2, 2),
            X_STRIDES=(2, 1),
            TENSOR_STRIDES=(2, 1),
            N_STRIDES=(2, 1),
            OUT_STRIDES=(2, 1),
            SCALAR_IS_X=False,
        )
        f.scalar("scalar", "fp32", 3.0)
        f.profile["dynamic_iterations"] = 4
    if name in ("special_zeta_flat_kernel", "special_zeta_strided_kernel"):
        set_args(
            BLOCK=2,
            n_elements=2,
            X_IS_TENSOR=True,
            Q_IS_TENSOR=True,
            FP64=False,
            NDIM=1,
        )
        pointers("fp32", "x", "q", "out")
    if name == "_small_jacobi_svd_kernel":
        set_args(M=3, N=2, K=2, ROWS=3, TALL=True, BLOCK_R=4, BLOCK_K=2, SWEEPS=2)
    if name == "_hier_block_jacobi_pair_a_kernel":
        set_args(
            STEP=1,
            K=4,
            K_BLOCKS=2,
            ROUND_BLOCKS=2,
            ROWS=4,
            TILE_B=2,
            TILE_COLS=4,
            BLOCK_R=4,
            LOCAL_SWEEPS=2,
        )
    if name == "_complex_svd_pick_orthonormal_v_kernel":
        set_args(ROWS=4, K=2, REAL_K=4, BLOCK_ROWS=4, BLOCK_K=2)
    if name in ("topk_single_stage_kernel", "topk_stage2_kernel"):
        set_args(sort_dim=4, k=2, N=4, BLOCK_SIZE=4, DESCENDING=True)
    if name.startswith(
        (
            "_upsample_bicubic2d_backward_",
            "_upsample_bilinear2d_backward_",
            "_nearest2d_backward_",
        )
    ):
        set_args(
            N=1,
            C=1,
            NC=1,
            numel=4,
            PLANES=1,
            IH=2,
            IW=2,
            OH=4,
            OW=4,
            ID=1,
            OD=1,
            S0=16,
            S1=16,
            S2=4,
            S3=1,
            D0=4,
            D1=4,
            D2=2,
            D3=1,
            DS0=8,
            DS1=8,
            DS2=2,
            DS3=1,
            SS0=16,
            SS1=16,
            SS2=4,
            SS3=1,
            GS0=16,
            GS1=16,
            GS2=4,
            GS3=1,
            IS0=4,
            IS1=4,
            IS2=2,
            IS3=1,
            H=4,
            W=2,
            SOURCE_H=4,
            SOURCE_W=4,
            ALIGN=False,
            ALIGN_CORNERS=False,
            CHANNELS_LAST=False,
            HORIZONTAL=True,
            SCALE=0.5,
            SH=0.5,
            SW=0.5,
            SCALE_H=0.5,
            SCALE_W=0.5,
            BLOCK=2,
            PATCH=4,
            B=2,
            L=4,
            R=4,
            RH=4,
            RW=4,
            ROWS=1,
            K=4,
            KH=4,
            KW=4,
            WIDE=4,
            NARROW=2,
            DOUBLE=False,
            FP64=False,
            INDEX64=False,
            H_STEPS=2,
            W_STEPS=2,
        )
    if name == "upsample_bilinear2d_kernel" and "BLOCK_X" in f.constants:
        set_args(
            N=1, C=1, IH=2, IW=2, OH=4, OW=4, ALIGN_CORNERS=False, BLOCK_X=2, BLOCK_Y=2
        )
        f.scalar("reciprocal_scale_h", "fp32", 0.5)
        f.scalar("reciprocal_scale_w", "fp32", 0.5)
    if name == "upsample_trilinear3d_kernel":
        set_args(
            N=1,
            C=1,
            OD=4,
            OH=4,
            OW=4,
            ID=2,
            IH=2,
            IW=2,
            BLOCK_SIZE=4,
            SAME_D=False,
            SAME_H=False,
            SAME_W=False,
            USE_INT32_IDX=True,
        )
        for axis in "dhw":
            f.scalar("scale_" + axis, "fp32", 0.5)
            f.scalar("bias_" + axis, "fp32", -0.25)
    if name in ("_kernel_H32_D128", "_kernel_H64_D128"):
        set_args(next_n=1, max_ctx=2, stride_bt=1)
        pointers("i32", "context_lens_ptr", "block_table_ptr")
    if name == "_fused_qkv_kernel" and "CACHE_BLOCK_SIZE" in f.constants:
        set_args(
            stride_q_tok=128,
            stride_q_head=128,
            stride_kv_tok=128,
            stride_cache_block=256,
            stride_cache_token=128,
            stride_cos_sin_pos=128,
            num_q_items=1,
            total_items=2,
            NUM_HEADS=1,
            CACHE_BLOCK_SIZE=2,
        )
        f.scalar("eps", "fp32", 1.0e-6)

    if name == "_matrix_rank_fused_jacobi_kernel":
        set_args(
            BATCH_COUNT=1,
            M=4,
            N=2,
            K=2,
            ROWS=4,
            TALL=True,
            HERMITIAN=False,
            IS_FP64=False,
            ROUND=2,
            PAIRS=1,
            BLOCK_R=4,
            BLOCK_P=1,
            BLOCK_K=2,
            BLOCK_C=2,
            REL_EPS=1e-6,
            ABS_EPS=1e-7,
            SWEEPS=2,
        )
        f.pointer("OUT", "i64")
    if name == "_matrix_rank_gram_kernel":
        set_args(PM=16, PN=16, TALL=True, BLOCK_M=16, TILE=16)
        pointers("fp32", "A", "G")
    if name == "_matrix_rank_small_fused_kernel":
        set_args(
            M=2, N=2, K=2, HERMITIAN=True, BLOCK=2, BISECT_ITERS=8, TOL_TENSOR=True
        )
        f.scalar("ATOL_VAL", "fp32", 1.0e-5)
        f.scalar("RTOL_VAL", "fp32", 1.0e-5)
        f.pointer("OUT", "i64")
    if name == "_mr_rrqr_panel_reg_kernel":
        set_args(J0=0, B=2, K=4, RS=8, WPITCH=64, NB=1, TILE=8)
        pointers("fp32", "W", "V", "PIV", "TAU")
    if name == "_mr_rrqr_count_kernel":
        set_args(K=4, RS=8, WPITCH=64, BLOCK_K=8, ITER=3, TILE=8)
        pointers("fp32", "W", "PIV", "ATOL", "RTOL", "FROB", "X", "Y")
        f.pointer("OUT", "i64")
    if name in ("_mr_bidiag_lapply_kernel", "_mr_tridiag_apply_kernel"):
        pitch = 32 if "tridiag" in name else 16
        set_args(
            K=12,
            J=0,
            TILE=16,
            RS=pitch,
            WPITCH=pitch * 32,
            APITCH=32,
            RB0=0,
            NRT=1,
            NRC=1,
        )
        pointers("fp32", "W", "V", "TAU", "ACC", "CSCA")
    if name == "_panel_kernel" and "R_TILE" in f.constants:
        set_args(
            m=4,
            j0=0,
            nb=2,
            ld=4,
            sWb=8,
            sVb=8,
            sTauB=2,
            sTauN=1,
            sRb=4,
            sRm=2,
            sRn=1,
            RM=4,
            PW=2,
            WRITE_R=True,
            R_TILE=4,
        )

    if name in (
        "_binary_narrow_body",
        "_binary_scalar_narrow_body",
        "_ternary_narrow_body",
    ):
        pointers("fp32", "a_raw", "b_raw", "c_raw", "out_raw")
        set_args(
            BLOCK=4,
            n_elements=4,
            ALPHA=1.0,
            B_SCALAR=False,
            SCALAR_BY_VALUE=True,
            SWAP=False,
        )
        f.scalar("scalar_value", "fp32", 0.25)
    if (name in ("_box_sum_kernel", "_aap3d_bwd_kernel") and "Di" in f.signature) or (
        name == "_down_full_kernel" and "Do" in f.signature
    ):
        set_args(
            Do=2,
            Ho=2,
            Wo=2,
            Di=4,
            Hi=4,
            Wi=4,
            rD=2,
            rH=2,
            DOB=1,
            planeNC=1,
            planeHW=4,
            spatial_in=64,
            RT=2,
            RH=2,
            BW=2,
            RW=2,
            PROG_D=1,
            sN=8,
            sC=8,
            sD=4,
            sH=2,
            sW=1,
            maxd=2,
            maxh=2,
            maxw=2,
            spatial=64,
            BLOCK=4,
        )
        f.scalar("divf", "fp32", 0.125)
    if name == "_stride_two_rows":
        set_args(
            NC=2,
            ID=4,
            IH=4,
            IW=4,
            OD=2,
            OH=2,
            OW=2,
            PITCH=8,
            INCLUDE_PAD=False,
            SCALE=0.125,
            PACKED=False,
            BC=2,
            BW=2,
            ROW_PAIRS=1,
        )
    if name == "_w4a8_matmul":
        set_args(M=4, N=4, K=4, GROUP=4, HAS_BIAS=True, BM=4, BN=4, BK=4)
        pointers("i8", "Q")
        pointers("u8", "Packed")
    if name in ("_truncate_pairs", "_truncate_dma"):
        set_args(numel=8, block=4, fragments=2, wide=False)
        if name == "_truncate_dma":
            pointers("fp16", "x", "y")
    if name == "_tiny_adaptive_pool_kernel":
        set_args(
            in_n=1,
            in_c=1,
            in_d=4,
            in_h=4,
            in_w=4,
            out_d=2,
            out_h=2,
            out_w=2,
            total_output=8,
            MAX_WIN_D=2,
            MAX_WIN_H=2,
            MAX_WIN_W=2,
            MAX_WIN_HW=4,
            RETURN_INDICES=True,
            BLOCK_SIZE=4,
        )
    if name in ("_pool2d_row_kernel", "_pool2d_batch_kernel", "_hpool_idx_kernel"):
        set_args(
            batch=2,
            ih=4,
            iw=4,
            oh=2,
            ow=2,
            BLOCK_HW=4,
            N_HCHUNKS=1,
            BLOCK_W=2,
            BLOCK_IN=2,
            BLOCK_OH=2,
            N_OH_BLOCKS=1,
            N_WBLOCKS=1,
            RETURN_INDICES=True,
            IDX_FP32=False,
            FOLD_D=False,
            D_PACK=1,
            MAX_WIN_H=2,
            BLOCK_B=2,
            H=4,
            W=4,
            OUT_H=2,
            OUT_W=2,
            BLOCK_H=4,
            IW=4,
            ADD_D=False,
        )
    if name in ("_addbmm_reg_kernel", "_bmm_grad_kernel"):
        set_args(
            n=4, m=4, nk=4, nb=2, mn=4, nn=4, kk=4, BM=4, BN=4, BK=4, HAS_SELF=True
        )
        for item in ("A", "B", "S", "X", "Y"):
            for suffix, step in (("b", 16), ("r", 4), ("c", 1)):
                f.value("s" + item + "_" + suffix, step)
        for key in ("alpha", "beta", "scale"):
            f.scalar(key, "fp32", 0.5)
    if name == "_addmm_small_finish":
        set_args(N=8, UNIT=8, BETA_IS_ZERO=False)
        f.scalar("alpha", "fp32", 0.75)
        f.scalar("beta", "fp32", 0.5)
    if name == "alpha_dropout_inplace_kernel":
        set_args(
            N=8,
            NUM_CHUNKS=1,
            thr8=31,
            seed=23,
            BLOCK=8,
            NATIVE_AFFINE=False,
            MASKED=True,
        )
        f.scalar("a", "fp32", 1.15)
        f.scalar("b", "fp32", 0.15)
    if name in (
        "_ascend_fp32_merge_tiles",
        "_ascend_fp32_merge_pass",
        "_argsort_int64_merge_tiles",
        "_argsort_int64_merge_pass",
    ):
        set_args(
            N=16,
            TILES=2,
            RUN=8,
            LOG_RUN=3,
            SHAPE=(1,),
            STRIDES=(16,),
            AXIS_STRIDE=1,
            OUT_STRIDES=(16,),
            OUT_AXIS_STRIDE=1,
            BLOCK=8,
            LOG_BLOCK=3,
            DESC=False,
            WARPS=1,
            FINAL=False,
        )
        sizes(keys_in=16, indices_in=16, cached_cuts=2, high_in=16, low_in=16)
        pointers(
            "i32",
            "high_out",
            "low_out",
            "keys_out",
            "keys_in",
            "indices_in",
            "cached_cuts",
            "indices_out",
        )
        if "fp32" in name:
            pointers("fp32", "inp")
    if name == "_bernoulli_kernel" and "key_lo" in f.signature:
        set_args(
            n=4,
            key_lo=11,
            key_hi=17,
            cutoff=12345,
            BLOCK=4,
            SCALAR=False,
            NEGATIVE=False,
            RANK=0,
            ENDPOINT=False,
        )
    if name in (
        "_bilinear_dot_kernel",
        "_bilinear_flat_kernel",
        "_bilinear_vec_kernel",
    ):
        set_args(
            M=2, K1=4, K2=4, N=2, BM=2, BN=2, BK1=4, BK2=4, HAS_BIAS=True, UPCAST=True
        )
    if name == "_or_strided_kernel":
        set_args(
            n=4,
            s0=1,
            s1=1,
            s2=2,
            s3=2,
            ast0=1,
            ast1=1,
            ast2=1,
            ast3=2,
            bst0=1,
            bst1=1,
            bst2=2,
            bst3=1,
            NDIM=2,
            BLOCK=4,
        )
    if name == "bmm_int8_vector_loop":
        set_args(M=2, N=2, K=4, BN=1)
    if name == "bmm_split_k_kernel":
        set_args(M=4, N=4, K=4, BATCH=1, BM=4, BN=4, BK=2, CORES=2, SPLIT_K=2)

    if name == "_prepare_prefix":
        set_args(n=4, rank=1, linear_stride=1, BLOCK=4, NEGATE=False)
    if name == "_score_intervals":
        set_args(
            parts=1,
            n=4,
            bins=4,
            min_bins=2,
            qmax=7,
            side=2,
            BLOCK=4,
            RESIDENT=False,
            FAST=False,
            DENSE=True,
        )
    if name == "_search_small_bounds":
        set_args(n=4, bins=4, min_bins=2, qmax=7, BLOCK=4, SIDE=2, FULL=False)
    if name == "_conv_tbc_kernel_mt":
        set_args(M=4, N=4, B=1, T=4, pad=1, NCIN=4, KW=3, BLOCK_M=4, BLOCK_N=4, TILES=1)
    if name == "_direct_conv3d_kernel":
        set_args(
            OC=2,
            OD=2,
            OH=2,
            OW=2,
            in_n_stride=16,
            in_c_stride=8,
            in_d_stride=4,
            in_h_stride=2,
            in_w_stride=1,
            w_c_stride=1,
            out_n_stride=16,
            out_c_stride=8,
            out_d_stride=4,
            out_h_stride=2,
            out_w_stride=1,
            KD=1,
            KH=1,
            KW=1,
            SD=1,
            SH=1,
            SW=1,
            DD=1,
            DH=1,
            DW=1,
            C_IN=2,
            GROUPS=1,
            BLOCK_OC=2,
            BLOCK_W=2,
            BLOCK_C=2,
            NEED_CMASK=False,
            USE_DOT=True,
        )
    if name in ("scan_part_max_abc_loop_kernel", "scan_part_min_abc_loop_kernel"):
        set_args(B=6, C=2, loop_num=2, BLOCK_SIZE=4)
    if name == "_dropout_kernel" and "thr" in f.signature:
        set_args(N=8, seed=77, BLOCK=8, thr=200000)
        f.scalar("scale", "fp32", 1.25)
    if name in ("_embedding_bag_sum_kernel", "_embedding_bag_max_kernel"):
        is_sum = "sum" in name
        set_args(
            padding=-1,
            num_indices=4,
            num_offsets=3,
            num_bags=2,
            embedding_dim=4,
            num_weights=4,
            stride_w0=4,
            stride_w1=1,
            stride_i=1,
            stride_o=1,
            stride_p=1,
            mode=0 if is_sum else 2,
            has_per_sample=is_sum,
            block_l=4,
            block_d=4,
            ascend_abi=True,
            bag_size_b=True,
            search_steps=2,
            index_block=4,
            async_assert=False,
            serial_max=False,
            key_max=False,
            reciprocal_mean=False,
            skip_pad_scale=False,
        )
        f.bind("max_indices" if is_sum else "per_sample_weights", None)
        f.pointer("error", "i32")
        f.profile["dynamic_iterations"] = 2
        sizes(
            weight=16,
            indices=4,
            offsets=3,
            per_sample_weights=4,
            output=8,
            offset_to_bag=4,
            bag_size=2,
            max_indices=8,
            error=2,
        )
    if name == "embedding_spmdm_fwd_kernel":
        set_args(
            num_embeddings=4,
            embedding_dim=4,
            bag_size=2,
            stride_table_row=4,
            stride_table_dim=1,
            stride_indices_batch=2,
            stride_indices_bag=1,
            stride_weights_batch=2,
            stride_weights_bag=1,
            stride_output_batch=4,
            stride_output_dim=1,
            HAS_WEIGHTS=True,
            NUM_BAG_BLOCKS=1,
            BLOCK_BAG=2,
            BLOCK_D=4,
        )
    if name == "_quantize_strided" and "outer_dims" in f.signature:
        set_args(
            outer_dims=1,
            spacing=2,
            s_step=1,
            z_step=1,
            x_channel=2,
            y_channel=2,
            m_channel=2,
            x_step=1,
            y_step=1,
            m_step=1,
            channels=2,
            width=2,
            tiles=2,
            tiles_per_row=1,
            quant_min=-128,
            quant_max=127,
            BLOCK=2,
            WIDE_OFFSETS=False,
        )
        pointers("i32", "Z")
        f.pointer("M", "i1")
    if name == "fake_quantize_per_tensor_affine_cachemask_kernel":
        set_args(
            n_elements=4,
            num_tiles=1,
            q_lo=-127,
            q_hi=127,
            BLOCK_SIZE=4,
            GRID_STRIDE=False,
        )
        f.scalar("scale", "fp32", 0.125)
        f.scalar("inv_scale", "fp32", 8.0)
    if name == "_attention_dropout":
        set_args(
            keep_threshold=127, encode_sign=False, NUM_HEADS=1, BLOCK_M=2, BLOCK_N=4
        )
        f.tile("probabilities", "fp32", 2, 4)
        f.tile("row_idx", "i32", 2)
        f.scalar("seed", "i64", 127)
        f.scalar("offset", "i64", 5)
        for k, v in dict(col_start=0, k_len=4, bid=0, hid=0).items():
            f.scalar(k, "i32", v)
    if name == "_geometric_kernel":
        set_args(N=8, seed=22, offset=11, SHAPE=(2, 4), STRIDES=(4, 1), BLOCK=4)
        f.scalar("scale", "fp32", -2.0)
    if name in (
        "grouped_gemm_int8_kernel",
        "_grouped_matmul_nd_kernel",
        "_grouped_matmul_panel_kernel",
    ):
        set_args(
            M=4,
            N=4,
            K=4,
            GROUPS=2,
            GROUP_LIST_TYPE=0,
            PANEL_M=4,
            BLOCK_THRESHOLD=4,
            ROW_MODE=False,
            BLOCK_M=4,
            BLOCK_N=4,
            BLOCK_K=4,
            ALIGNED=True,
        )
        pointers("i64", "group_list")
        f.profile["dynamic_iterations"] = 2
    if name == "_gru_timeloop_kernel":
        set_args(
            out_feature_offset=0,
            hidden_size=4,
            seq_len=2,
            state_idx=0,
            u_stride_s=12,
            u_stride_b=12,
            u_stride_f=1,
            w_hh_stride_r=4,
            w_hh_stride_c=1,
            b_hh_stride=1,
            hx_stride_s=4,
            hx_stride_b=4,
            hx_stride_f=1,
            out_stride_s=4,
            out_stride_b=4,
            out_stride_f=1,
            final_h_stride_s=4,
            final_h_stride_b=4,
            final_h_stride_f=1,
            batch_size=1,
            HAS_BIAS=True,
            REVERSE=False,
            PACKED=False,
            DIVISIBLE=True,
            BLOCK_B=1,
            BLOCK_H=4,
            BLOCK_K=4,
        )

    if name.startswith("index_fill_contiguous_scalar_small_inner"):
        set_args(
            outer_size=1,
            index_len=2,
            dim_size=4,
            inner_size=2,
            HAS_NEGATIVE=True,
            BLOCK_I=2,
            BLOCK_OUTER=1,
            BLOCK_N=2,
            SPAN=2,
        )
        f.scalar("value", "fp32", 1.25)
        sizes(out=8, index=2)
    if name == "isin_by_comparation_kernel" and "tiles_per_cta" in f.signature:
        set_args(M=4, N=6, tiles_per_cta=1, BLOCK_M=4, BLOCK_N=4, invert=False)
    if name == "_jacobi8_norm_kernel":
        set_args(
            ROWS=4,
            BLOCK_R=4,
            LDS=8,
            TALL=True,
            MODE=0,
            SWEEPS=2,
            BATCH=1,
            NPROG=1,
            TOTAL=32,
        )
    if name == "_mm_add_bias_ragged_kernel":
        set_args(
            M=3,
            N=3,
            K=4,
            stride_am=4,
            stride_ak=1,
            stride_bk=3,
            stride_bn=1,
            stride_bm=3,
            stride_bnb=1,
            NUM_TILES=1,
            NUM_PID_M=1,
            NUM_PID_N=1,
            BLOCK_M=4,
            BLOCK_N=4,
            BLOCK_K=4,
            GROUP_M=1,
        )
    if name == "_mm_panel_cube_kernel":
        set_args(panel_start=0, M=4, N=4, K=4, BM=4, BN=4, BK=4, PANELS=1)
    if name in ("mm_int8_vector_full", "direct_mm_kernel"):
        set_args(
            M=4,
            N=4,
            K=4,
            PADDED_M=4,
            AM=4,
            AK=1,
            BKS=4,
            BNS=1,
            ASM=4,
            ASK=1,
            BSK=4,
            BSN=1,
            OM=4,
            ON=1,
            BM=4,
            BN=4,
            BK=4,
            CORES=1,
            SCALED=True,
        )
        pointers("fp32", "SA", "SB")
        if name == "mm_int8_vector_full":
            set_args(BN=1, BK=1024)
    if name == "multi_margin_loss_backward_kernel":
        set_args(N=2, C=4, P=1, REDUCTION=1, HAS_WEIGHT=True, BLOCK_N=2, BLOCK_C=4)
        f.scalar("margin", "fp32", 1.0)
    if name == "multinomial_with_replacement":
        set_args(K=4, N=2, NBLOCK=2)
        f.scalar("philox_seed", "i64", 127)
        f.scalar("philox_offset", "i64", 11)
        f.pointer("out_ptr", "i64")
    if name.startswith("nanmedian_ascend_") and "histogram_count" in name:
        set_args(
            M=1,
            N=8,
            BLOCK_N=4,
            NUM_CHUNKS=2,
            SPLITS=2,
            CHUNKS_PER_SPLIT=1,
            HISTOGRAM_BINS=256,
            DIGIT_POS=3,
        )
        pointers("i32", "state", "partial_counts")
    if name.startswith("nanmedian_ascend_float_") and "topk_gather" in name:
        set_args(M=2, N=4, K=2, BLOCK_N=4, ROWS_PER_PROGRAM=1)
        sizes(top_values=4, top_indices=4)
    if name == "_nonzero_write2d_kernel":
        set_args(n_elements=8, num_tiles=1, LOG2_N=2, SPLIT=1, TILE=8)
        pointers("i64", "out0", "out1")
    if name.startswith("_nonzero_static_write_"):
        set_args(
            size=4,
            numel=8,
            num_blocks=2,
            num_count_groups=1,
            ndim=2,
            D1=4,
            D2=1,
            D3=1,
            fill_value=-1,
            total_out=8,
            IS_COMPLEX=False,
            IS_BFLOAT16=False,
            BLOCK_SIZE=4,
            SCAN_GROUP_SIZE=2,
            SELECT_MAX_NNZ=4,
            PREFIX_BLOCK_SIZE=2,
            COUNT_GROUP_BLOCKS=2,
            QUEUE_CAPACITY_PER_WORKER=2,
            FALLBACK_COUNTS_OFFSET=4,
            FALLBACK_IDS_OFFSET=8,
            FALLBACK_PREFIX_OFFSET=12,
        )
        f.profile["dynamic_iterations"] = 2
        sizes(x_ptr=8, workspace_ptr=32, out_ptr=8)
    if name in ("_ne_tensor_kernel", "_ne_tensor_kernel_aligned"):
        set_args(n=4, BLOCK=4)
    if name == "trigamma_kernel":
        set_args(n_elements=4, BLOCK=4, T=1)
    if name == "_rad2deg_strided_kernel":
        set_args(n_elements=4, NDIM=2, BLOCK=4, s6=2, s7=2, t6=1, t7=2)
    if name == "duplicate_keys_shuffle_kernel":
        set_args(n_elements=4, philox_seed=713, philox_offset=3, BLOCK_SIZE=4)
        f.profile["dynamic_iterations"] = 4
    if name == "_reflection_pad3d_columns":
        set_args(
            D=2,
            H=2,
            W=2,
            OD=4,
            OH=4,
            OW=4,
            FRONT=1,
            TOP=1,
            LEFT=1,
            tiles=1,
            width_tiles=1,
            columns=4,
            src_step=1,
            dst_step=1,
            step_reciprocal=1,
            step_shift=0,
            BULK=2,
            SINGLE=True,
            STRIDED_OUT=False,
            WIDE=False,
            BLOCK=4,
        )
    if name in ("rnn_tanh_forward_vector_kernel", "rnn_tanh_bptt_vector_kernel"):
        set_args(
            seq_len=2,
            batch_size=1,
            input_size=4,
            hidden_size=4,
            input_stride_t=4,
            input_stride_b=4,
            input_stride_i=1,
            hx_stride_state=4,
            hx_stride_b=4,
            hx_stride_h=1,
            weight_ih_stride_h=4,
            weight_ih_stride_i=1,
            weight_hh_stride_h0=4,
            weight_hh_stride_h1=1,
            bias_ih_stride=1,
            bias_hh_stride=1,
            output_feature_size=4,
            state_index=0,
            dropout_seed=127,
            dropout_base=0,
            direction=0,
            HAS_BIAS=True,
            APPLY_DROPOUT=False,
            BLOCK_H=4,
            grad_stride_t=4,
            grad_stride_b=4,
            grad_stride_h=1,
        )
        f.scalar("dropout_p", "fp32", 0.0)
    if name == "fused_rrelu_with_noise_train_kernel":
        set_args(N=4, key=122, off_lo=1, BLOCK=4, WIDE=False)
        f.scalar("lower", "fp32", 0.125)
        f.scalar("span", "fp32", 0.125)
    if name == "_smm_main":
        set_args(
            col_stride=1,
            col_off=0,
            val_stride=1,
            N=4,
            stride_bk=4,
            stride_bn=1,
            LBS=2,
            BJ=2,
            BN=4,
            EVEN_N=True,
            HAS_BP=True,
        )
        pointers("i32", "lrank", "out_i0", "out_i1")
        f.profile["dynamic_iterations"] = 2
    if name == "_take_rows_kernel":
        set_args(n_index=2, n_in=16, NROWS=2, W=8, BLOCK=4, CHECK=True)
        sizes(in_ptr=16, idx_ptr=2, out_ptr=2)
    if name == "_merge_stage" and "pairs" in f.signature:
        set_args(B=64, KEEP=8, PREFIX=False, STAGE=0)
        f.tile("pairs", "fp32", 128)
    if name == "_row_select" and "Q" in f.signature:
        set_args(N=16, K=2, M=1, C=1, DESC=True)
    if name == "upsample_bicubic2d_aa_kernel":
        set_args(N=1, C=1, OH=4, OW=4, IH=2, IW=2, BLOCK_X=2, BLOCK_Y=2)
        f.scalar("reciprocal_scale_h", "fp32", 0.5)
        f.scalar("reciprocal_scale_w", "fp32", 0.5)
    if name == "_resample_axis_kernel" and "PLANES" in f.signature:
        set_args(PLANES=1, M=4, N=4, K=4, A_PLANE=16, B_PLANE=16, BM=4, BN=4, BK=4)
    if (
        name.startswith("upsample_linear1d_backward")
        and "ROWS_PER_BLOCK" in f.constants
    ):
        set_args(
            rows=1,
            in_w=2,
            out_w=4,
            align_corners=False,
            WINDOW=4,
            BLOCK_W=2,
            ROWS_PER_BLOCK=1,
        )
    if name == "_nearest2d_backward_channels_last":
        set_args(
            N=1,
            C=2,
            IH=2,
            IW=2,
            OH=4,
            OW=4,
            SCALE_H=0.5,
            SCALE_W=0.5,
            H_STEPS=2,
            W_STEPS=2,
            PIXELS=2,
            BLOCK=2,
            PATCH=4,
        )
    if name == "_upsample_nearest3d_backward_kernel":
        set_args(ID=2, IH=2, IW=2, OD=4, OH=4, OW=4, MAXW=2, BLOCK_W=2, WBLOCKS=1)
        f.profile["dynamic_iterations"] = 2
        sizes(go_ptr=64, gi_ptr=8)
        for key in ("s_d", "s_h", "s_w"):
            f.scalar(key, "fp32", 2.0)

    if name in ("_kernel_H32_D128", "_kernel_H64_D128"):
        heads = 32 if "H32" in name else 64
        set_args(next_n=1, max_ctx=64, stride_bt=1)
        pointers("bf16", "q_ptr", "kv_cache_ptr")
        pointers("fp32", "weights_ptr", "logits_ptr")
        pointers("i32", "context_lens_ptr", "block_table_ptr")
        sizes(
            q_ptr=heads * 128,
            kv_cache_ptr=64 * 128,
            weights_ptr=heads,
            context_lens_ptr=1,
            block_table_ptr=1,
            logits_ptr=64,
        )
    if name == "_fused_qkv_kernel" and "CACHE_BLOCK_SIZE" in f.constants:
        set_args(
            stride_q_tok=512,
            stride_q_head=512,
            stride_kv_tok=512,
            stride_cache_block=1024,
            stride_cache_token=512,
            stride_cos_sin_pos=64,
            num_q_items=1,
            total_items=2,
            NUM_HEADS=1,
            CACHE_BLOCK_SIZE=2,
        )
        f.scalar("eps", "fp32", 1.0e-6)
        pointers("bf16", "q_ptr", "kv_ptr", "k_cache_ptr")
        pointers("fp32", "cos_sin_cache_ptr")
        pointers("i64", "position_ids_ptr", "slot_mapping_ptr")
        sizes(
            q_ptr=512,
            kv_ptr=512,
            k_cache_ptr=1024,
            slot_mapping_ptr=1,
            position_ids_ptr=1,
            cos_sin_cache_ptr=128,
        )
        f.profile["dynamic_iterations"] = 1
        f.profile["grid"] = (2, 1, 1)

    if name == "_argmax_groups_kernel":
        set_args(SIZE=8, B=4, G=2)
        pointers("fp32", "inp", "partial")
    if name in ("_argsort_normal_narrow_sort", "_argsort_medium_lsd_local"):
        set_args(
            N=7,
            SHAPE=(1,),
            STRIDES=(7,),
            AXIS_STRIDE=1,
            OUT_STRIDES=(7,),
            OUT_AXIS_STRIDE=1,
            BLOCK=8,
            LOG_BLOCK=3,
            DESC=True,
            WARPS=1,
        )
        f.pointer("inp", "fp16" if "narrow" in name else "fp32")
    if name in ("_ascend_fp32_partition_batch", "_argsort_int64_partition_batch"):
        set_args(N=16, RUN=8, TILE=8, BATCH=2, STEPS=4, LOG_RUN=3)
        pointers("i32", "keys", "cuts", "high", "low_words")
        sizes(keys=16, high=16, low_words=16, cuts=2)
    if name == "_lae_strided_kernel":
        set_args(n=4, NDIM=2, BLOCK=4)
        sizes(a_ptr=4, b_ptr=4, o_ptr=4, meta_ptr=8)
    if name == "_sort_rows_kernel":
        set_args(
            N=7,
            ROWS=1,
            SHAPE=(1,),
            STRIDES=(7,),
            OUT_STRIDES=(7,),
            AXIS=1,
            OUT_AXIS=1,
            B=8,
            LOG_B=3,
            R=1,
            DESC=True,
        )
        f.pointer("indices_out", "i64")

    if name == "_argsort_row_lsd_low":
        set_args(
            N=8,
            SHAPE=(1,),
            STRIDES=(8,),
            AXIS_STRIDE=1,
            BLOCK=8,
            LOG_BLOCK=3,
            DESC=False,
            WARPS=1,
        )
        pointers("i32", "inp", "permutation")
    if name == "_argsort_integer_pack":
        set_args(
            N=7, B=8, ROWS=1, WORDS=4, AXIS=1, SHAPE=(1,), STRIDES=(7,), DESC=True, T=8
        )
        f.pointer("inp", "i32")
        f.pointer("words", "i32")

    if name == "_standard_gamma_grad_func":
        for key in ("self_grad", "output"):
            f.tile(key, "fp32", 4)
    if name == "_sqrt" and "diff" in f.signature:
        f.tile("diff", "fp32", 4)
    if name.startswith("_butterfly_stage_"):
        shape = (8,) if name.endswith("1d") else (2, 8)
        f.tile("x", "fp32", *shape)
        set_args(BLOCK_SIZE=8, STRIDE=2, ROWS=2)
    if (
        name in ("isin_by_comparation_impl", "isin_by_comparation_kernel")
        and "tiles_per_cta" not in f.signature
    ):
        set_args(global_pid=0, M=4, N=4, BLOCK_M=4, BLOCK_N=4, invert=False)
        f.pointer("out_ptr", "i1")
    if name == "_choose_digit":
        set_args(k=4, shift=24, SHARDS=1, FIRST_SHIFT=24)
        pointers("i32", "State", "Hist")
    if (
        name in ("digit_hist_kernel", "radix_sort_kernel")
        and "digit_hist" in f.signature
    ):
        set_args(
            n_elements=8,
            bits_per_pass=2,
            bins=4,
            passes=1,
            bins_segment=2,
            BLOCK_SIZE=8,
            bit_offset=0,
        )
        pointers(
            "i32",
            "key",
            "key_in",
            "value_in",
            "key_out",
            "value_out",
            "digit_hist",
            "d_lookback",
        )
        f.scalar("bit_mask", "i32", 3)
    if name in ("_renorm_norm", "_renorm_last_kernel", "_renorm_tile_kernel"):
        set_args(P_MODE=2, M=4, P=4, Q=2, BM=4, U=1, BQ=2, sM=4, sP=1, sQ=16)
        f.scalar("p", "fp32", 2.0)
        f.scalar("inv_p", "fp32", 0.5)
        f.scalar("maxnorm", "fp32", 2.0)
        if name == "_renorm_norm":
            f.tile("acc", "fp32", 4)
        f.pointer("x_ptr", "fp32")
    if path.endswith("ops/triangular_solve.py") and name in (
        "_panel_solve_kernel",
        "_prepare_inverse_kernel",
        "_inverse_solve_kernel",
    ):
        set_args(
            BATCH=(1,),
            A_STRIDES=(16, 4, 1),
            B_STRIDES=(16, 4, 1),
            C_STRIDES=(16, 4, 1),
            O_STRIDES=(16, 4, 1),
            N=4,
            K=4,
            ROWS=4,
            PANEL=4,
            UPPER=False,
            UNIT=False,
            COPY=True,
            FLAT=True,
        )
        pointers("fp32", "A", "B", "X", "COEFFICIENT", "ORIGINAL", "I")
        pointers("i32", "GOOD", "STATE")
    if name in ("_where_bwd_kernel", "_xlogy_bwd_kernel"):
        set_args(
            n_out=2,
            fsize=2,
            ocount=(2,),
            ostep=(1,),
            gstep=(2, 1),
            sstep=(2, 1),
            pstep=(2, 1),
            cstep=(2, 1),
            fcount=(2,),
            ORDER=(0,),
            PDIM=1,
            ODIM=1,
            LEAD=1,
            SWAP=False,
            GRAD_SELF=True,
            ACC64=False,
            LEN=2,
            LANES=2,
        )
        pointers("fp32", "s_ptr", "o_ptr", "out_ptr", "g_ptr")
        f.pointer("c_ptr", "i1")
    if name == "argmax_column_kernel":
        set_args(
            M=1,
            N=4,
            K=2,
            BN=4,
            BK=2,
            SPLIT=1,
            CHUNK=4,
            SM=8,
            SN=2,
            SK=1,
            INDEX64=False,
            OFFSET64=False,
        )
    if name == "sort_merge_kernel":
        set_args(
            N=8,
            RUN=4,
            BLOCK=8,
            STEPS=3,
            LOG_BLOCK=3,
            SHAPE=(1,),
            STRIDES=(8,),
            AXIS=1,
            OUT_STRIDES=(8,),
            OUT_AXIS=1,
            INDEX_BITS=4,
            KEY_MODE=0,
            FINAL=False,
            DESC=False,
            BITONIC_64=True,
        )
        pointers("i64", "keys", "next_keys", "indices_out")
    if name in ("chunk_local_cumsum_scalar_kernel", "solve_tril_16x16_kernel"):
        set_args(
            B=1,
            H=1,
            BLOCK_T=8,
            REVERSE=True,
            HAS_SCALE=True,
            IS_VARLEN=False,
            HEAD_FIRST=True,
            CHUNK_SIZE=4,
            BT=16,
            LARGE_BLOCK_T=32,
            T=32,
        )
        f.bind("cu_seqlens", None)
        f.bind("chunk_indices", None)
    if name in ("_tern_tile", "_tern_fused", "_tern_flat", "_tern_strided"):
        set_args(MODE=1, EVEN=True, INTMATH=False, BLOCK=4, n=4, pid=0)
        f.scalar("value", "fp32", 0.5)
        pointers("fp32", "sp", "ap", "bp", "op")
    if name in ("_expm1_single", "_expm1_fused_uni", "_expm1_fused"):
        set_args(n=4, BLOCK=4, ACC={"tl_dtype": "fp32"}, MASKED=True)
    if name == "matmul_kernel" and path.endswith("/matmul_int8.py"):
        set_args(
            M=4,
            N=4,
            K=4,
            stride_am=4,
            stride_ak=1,
            stride_bk=4,
            stride_bn=1,
            stride_cm=4,
            stride_cn=1,
            BLOCK_SIZE_M=16,
            BLOCK_SIZE_N=16,
            BLOCK_SIZE_K=32,
        )
        pointers("i8", "a_ptr", "b_ptr")
        f.pointer("c_ptr", "i32")
    if name == "_exact3d_bwd_down_pack_kernel":
        f.pointer("giw_ptr", "i32")
        f.pointer("go_ptr", "fp32")
    if name == "var_mean_welford_kernel_simple":
        set_args(M=2, N=4, correction=1, BLOCK_M=2, BLOCK_N=4)
        pointers("fp32", "X", "Mean", "Var")

    if name == "_hash_slot_kernel":
        set_args(nnz=4, nslots=8, SHIFT=61, BLOCK=4)
        pointers("i64", "key_ptr", "slot_ptr", "table_ptr")
        sizes(key_ptr=4, slot_ptr=4, table_ptr=8)
        f.profile["dynamic_iterations"] = 4
    if name == "merge_16x16_to_64x64_inverse_kernel":
        set_args(H=1, BT=64, T=64, IS_VARLEN=False)
        f.bind("cu_seqlens", None)
        f.bind("chunk_indices", None)
        f.pointer("A", "fp32")
        f.pointer("Ad", "fp32")
        f.pointer("Ai", "fp32")
        sizes(A=4096, Ad=1024, Ai=4096)
    if name == "_fht_fused_generic":
        set_args(
            ROWS_PER_PROGRAM=2, DIM=2, LOG_N=1, OUTPUT_BF16=False, OUTPUT_FP16=True
        )
    if name == "_top_k_per_row_job":
        set_args(
            row_start=0,
            row_end=6,
            stride1=1,
            vocab_size=8,
            skip_elems=0,
            TOPK=8,
            BLOCK_SIZE=8,
            USE_RADIX_FINAL=False,
            HAS_TLE=True,
            MULTIPLE_BLOCKS_PER_ROW=True,
            MERGE_BLOCKS=False,
        )
    if name == "_gru_timeloop_hsplit_kernel":
        set_args(
            u_stride_s=768,
            hx_stride_s=256,
            out_stride_s=256,
            final_h_stride_s=256,
            w_hh_stride_r=48,
            w_hh_stride_c=1,
            BLOCK_B=16,
            BLOCK_H=16,
            BLOCK_K=16,
            seq_len=2,
            hidden_size=16,
        )

    if name == "_sturm_norm_sqrt_w4_sym_kernel":
        set_args(K=4, BATCH=1, NPROG=1, NGROUPS=1, MODE=0, BISECT_ITERS=30)
        pointers("fp32", "E2H", "E2L", "O")
    if name in ("copy_storage_kernel", "_copy_storage") and path.endswith(
        ("select_scatter.py", "slice_scatter.py")
    ):
        base = 0 if alt else 3
        set_args(N=13, BASE=base, B=16)
        sizes(INP=13, OUT=13)
        f.profile["storage_offsets"] = [base, base]
    if name == "slice_scatter_kernel":
        base, pitch, n = (0, 4, 16) if alt else (3, 5, 24)
        set_args(
            N=n,
            SHAPE=(4, 4),
            IS=(pitch, 1),
            SS=(4, 1),
            DIM=0,
            START=1,
            STOP=4,
            STEP=2,
            PRESERVE_STORAGE=True,
            BASE=base,
            ORDER=(0, 1),
            HAS_SRC=True,
            B=32,
        )
        sizes(INP=n, SRC=8, OUT=n)
        f.profile["storage_offsets"] = [base, 0, base]

    if name == "_diagflat_tile_kernel":
        set_args(m=8, offset=1, sstride=1, BR=8, BC=8)
        sizes(src_ptr=7, dst_ptr=64)
    if name == "_fq_strided_kernel":
        set_args(
            n=8,
            gx=1,
            RANK=2,
            BLOCK=8,
            s0=2,
            s1=4,
            p0=4,
            p1=1,
            a0=1,
            a1=2,
            b0=4,
            b1=1,
            c0=4,
            c1=1,
            zp=2,
            qmin=-8,
            qmax=7,
            NONFINITE_FIX=True,
        )
        f.scalar("scale", "fp32", 0.125)
        f.scalar("inv_scale", "fp32", 8.0)
        f.pointer("m_ptr", "i8")
    if name == "_gt_gen":
        set_args(
            s_off=0,
            o_off=0,
            cols=4,
            ncb=1,
            nprog=1,
            n0=1,
            n1=1,
            a0=4,
            b0=4,
            RANK=1,
            UNIFORM=False,
            LOOP=False,
            CMP={"tl_dtype": "fp32"},
            OUT={"tl_dtype": "fp32"},
            S_LC=1,
            O_LC=1,
            BLOCK=4,
        )
        pointers("fp32", "s_ptr", "o_ptr")
    if name == "linear_transpose_kernel":
        set_args(
            N=8,
            K=4,
            stride_sn=4,
            stride_sk=1,
            stride_dk=8,
            stride_dn=1,
            BLOCK_SIZE_N=8,
            BLOCK_SIZE_K=4,
        )
    if name in ("max_backward_tile_kernel", "mode_backward_tile_kernel"):
        set_args(reduction=4, inner=8, chunk=4, tiles=1, BJ=8, BR=4)
    if name == "_mul_contiguous_tile":
        set_args(block=0, n_elements=7, BLOCK_SIZE=8)
    if name == "nanmedian_float_sorted_gather_kernel":
        set_args(N=8)
        sizes(
            sorted_values=8,
            sorted_indices=8,
            valid_counts=1,
            out_values=1,
            out_indices=1,
        )
    if name == "_narrow_kernel":
        set_args(
            DIM=4,
            POST=2,
            START=1,
            LENGTH=2,
            CONTIGUOUS=True,
            N=8,
            BLOCK=8,
            GSHAPE=(2, 2),
            GS=(2, 1),
        )
    if name == "bitonic_sortbykey_kernel":
        pointers("i32", "y_ptr", "chunk_x", "chunk_index", "index_ptr")
        set_args(N=8, BLOCK_SIZE=8, DESCENDING=False)
    if name == "renorm_backward_kernel":
        set_args(
            DIM=0,
            SHAPE=(1, 8),
            SELF_STRIDES=(8, 1),
            GRAD_STRIDES=(8, 1),
            OUT_STRIDES=(8, 1),
            N=8,
            BLOCK_SIZE=8,
        )
        f.scalar("maxnorm", "fp32", 1.5)
        f.scalar("p_val", "fp32", 2.0)
    if name in (
        "upsample_bicubic2d_aa_kernel",
        "general_interpolate_bicubic2d_aa_kernel",
    ):
        set_args(N=1, C=1, OH=4, OW=4, IH=2, IW=2, BLOCK_X=4, BLOCK_Y=4)
        for key in ("reciprocal_scale_h", "reciprocal_scale_w"):
            f.scalar(key, "fp32", 0.5)
        sizes(ptr_i=4, ptr_o=16)
    if name == "_upsample_nearest3d_backward_kernel":
        set_args(
            OD=4,
            OH=4,
            OW=4,
            ID=2,
            IH=2,
            IW=2,
            N_TILES_Y=1,
            N_C=1,
            MAX_D=2,
            MAX_H=2,
            MAX_W=2,
            BLOCK_SIZE=8,
        )
        for key in ("reciprocal_scale_d", "reciprocal_scale_h", "reciprocal_scale_w"):
            f.scalar(key, "fp32", 2.0)
        sizes(grad_output_ptr=64, grad_input_ptr=8)
    if name == "_exact3d_bwd_gather_kernel":
        set_args(
            total=2,
            C=1,
            Di=1,
            Hi=1,
            Wi=2,
            Do=1,
            Ho=1,
            Wo=3,
            sgo_n=3,
            sgo_c=3,
            sgo_d=3,
            sgo_h=3,
            sgo_w=1,
            sgi_n=2,
            sgi_c=2,
            sgi_d=2,
            sgi_h=2,
            sgi_w=1,
            BLOCK=2,
            IS_FP64=False,
        )
        for axis in "dhw":
            f.scalar("s_" + axis, "fp32", 2.0 / 3 if axis == "w" else 1.0)
            f.scalar("r_" + axis, "fp32", 1.5 if axis == "w" else 1.0)
        sizes(go_ptr=3, gi_ptr=2)
    if path.endswith("/foreach_addcdiv_scalar_.py"):
        if name == "_table_kernel":
            set_args(n_entries=1, BLOCK=8)
            pointers("i64", "tab")
            f.scalar("value", "fp32", 0.375)
            f.profile["descriptor"] = dict(
                index=0, row=[0, 0, 1], fields=["dst", "a", "b", 7]
            )
            f.profile["storage_elements"] = dict(dst=7, a=7, b=7)
        if name == "_small_kernel":
            set_args(numel=7, BLOCK=8)
            for stem in ("s", "a", "b"):
                for i in range(16):
                    f.pointer(stem + str(i), "fp16")
            f.scalar("value", "fp32", 0.375)
    if name == "_copy_batch_kernel":
        set_args(
            BLOCK=8,
            DST_DT={"tl_dtype": "fp16"},
            DST_BOOL=False,
            NT=2,
            I64=False,
            n0=5,
            n1=7,
        )
    if name == "_pow_tile" and "foreach_pow" in path:
        set_args(
            n=7,
            pid=0,
            blk=0,
            MODE=0,
            FLAGS=0,
            RPOW=False,
            BASE=1.0,
            EVEN=False,
            BLOCK=8,
        )
    if name == "_pow_strided" and "foreach_pow" in path:
        set_args(n=8, s0=2, s1=4, t0=1, t1=2, NDIM=2, MODE=0, UPCAST=True, BLOCK=8)
        f.scalar("exponent", "fp32", 0.5)
    if name == "_foreach_pow_flat_same":
        set_args(n=7, MODE=0, FLAGS=0, BLOCK=8)
        for i in range(16):
            f.pointer("x" + str(i), "fp32")
    if name == "_panel_qr_kernel":
        set_args(
            M=4,
            N=2,
            NC=4,
            stride_ab=8,
            stride_am=2,
            stride_an=1,
            stride_bb=8,
            stride_bm=2,
            stride_br=1,
            stride_rb=16,
            stride_rc=16,
            stride_ri=4,
            stride_rj=1,
            BLOCK_M=4,
            BLOCK_NC=4,
        )
        sizes(A_ptr=8, B_ptr=8, R_ptr=16)
    if name == "_reduce_qr_kernel":
        set_args(
            n_blocks=2,
            NC=4,
            G=2,
            BLOCK_S=8,
            BLOCK_NC=4,
            stride_ib=32,
            stride_ic=16,
            stride_ii=4,
            stride_ij=1,
            stride_ob=16,
            stride_oc=16,
            stride_oi=4,
            stride_oj=1,
        )
        sizes(RIN_ptr=32, ROUT_ptr=16)
    if name == "_underdet_kernel":
        set_args(
            M=2,
            N=4,
            NRHS=2,
            BLOCK_R=4,
            BLOCK_M=2,
            BLOCK_NRHS=2,
            stride_ab=8,
            stride_am=4,
            stride_an=1,
            stride_bb=4,
            stride_bm=2,
            stride_br=1,
            stride_xb=8,
            stride_xn=2,
            stride_xr=1,
        )
        f.scalar("RCOND", "fp32", 1e-5)
        f.pointer("INFO_ptr", "i32")
        sizes(A_ptr=8, B_ptr=4, X_ptr=8, INFO_ptr=1)
    if name == "_df64_dot":
        for key in ("ah", "al", "bh", "bl"):
            f.tile(key, "fp32", 16, 16)
    if name == "_compute_tiled_matmul":
        set_args(M=16, TILE_BLOCK=16, TILES=1)
        for key in ("rm", "rn", "offs_k"):
            f.tile(key, "i32", 16)
        f.tile("mask_c", "i1", 16, 16)
        sizes(A_base=256, B_base=256, C_base=256)
    if name == "_df64_mul_ds":
        for key in ("a_h", "a_l", "b_h", "b_l"):
            f.tile(key, "fp32", 4)
    if name == "_trsm_update_register":
        # Retain both casts and the full FP64 K reduction. A software
        # double FMA expands to dozens of scalar operations per lane.
        set_args(
            stride_a_n=8,
            stride_b_k=4,
            blk_start=0,
            blk_sz=4,
            M_REM=4,
            rem_s=4,
            bound=8,
            BM=4,
        )
        f.tile("x_all", "fp32", 4, 4)
        for key in ("a_cols", "rr", "col_offs"):
            f.tile(key, "i32", 4)
        f.tile("col_mask", "i1", 4)
        pointers("fp16", "A_ptr", "B_ptr")
        sizes(A_ptr=64, B_ptr=32)
    if name == "_lu_trailing_update_par":
        set_args(K0=0, M=16, N=16, PANEL=8, BLOCK_M=8, BLOCK_N=8, BLOCK_B=8)
        f.pointer("LU_ptr", "fp32")
        sizes(LU_ptr=256)
    if name == "_scale_from_u64_bf16":
        # The packed word has exactly eight exponent bytes.
        f.scalar("scales_u64", "i64", 0x7F7E7D7C7B7A7978)
        set_args(i=7)
    if name == "_matrix_rank_fused_jacobi_kernel" and "SCALAR_TOL" in f.signature:
        set_args(
            M=4,
            N=2,
            K=2,
            ROWS=4,
            TALL=True,
            HERMITIAN=False,
            IS_FP64=False,
            ROUND=2,
            PAIRS=1,
            BLOCK_R=4,
            BLOCK_P=1,
            BLOCK_K=2,
            REL_EPS=1e-6,
            ABS_EPS=1e-7,
            SWEEPS=2,
            SCALAR_TOL=True,
        )
        f.scalar("ATOL_S", "fp32", 1e-6)
        f.scalar("RTOL_S", "fp32", 1e-5)
        f.pointer("OUT", "i64")
        sizes(A=8, A_WORK=8, ATOL=1, RTOL=1, SCALE=1, OUT=1)
    if name in (
        "_matrix_rank_herm_tridiag_pad_init_kernel",
        "_matrix_rank_herm_tridiag_rank2k_kernel",
        "_matrix_rank_herm_tridiag_apply_kernel",
        "_matrix_rank_bidiag_bf_init_kernel",
        "_matrix_rank_bidiag_lstep_kernel",
        "_matrix_rank_bidiag_lapply_kernel",
        "_matrix_rank_bidiag_rapply_kernel",
    ):
        set_args(
            K=4,
            M=4,
            N=4,
            ROWS=4,
            J=0,
            RS=128,
            WPITCH=16384,
            APITCH=128,
            UPITCH=128,
            NT=1,
            NTR=1,
            NRT=1,
            NRC=1,
            RB0=0,
            TALL=True,
            T0=2,
            PE=2,
            NB_P=16,
            PVP=2048,
        )
        pointers("fp32", "W", "PV", "PW")
        sizes(
            A=16,
            W=16384,
            D=4,
            SCALE=1,
            PV=2048,
            PW=2048,
            V=128,
            ACC=128,
            CSCA=1,
            TAU=4,
            U=128,
        )
    if name == "_tsqr_tree_kernel":
        set_args(
            n=4, num_blocks=2, grp=2, write_Q=1, sRb=16, sRm=4, sRn=1, BRM=8, IBN=4
        )
        pointers("fp32", "Rblocks", "R_out", "Qt")
        sizes(Rblocks=32, R_out=16, Qt=32)
    if name == "_tsqr_apply_kernel":
        set_args(
            m=16,
            n=4,
            br=8,
            k_max=4,
            grp=2,
            num_blocks=2,
            sQb=64,
            sQm=4,
            sQn=1,
            sRAb=16,
            sRAm=4,
            sRAn=1,
            BM=8,
            IBN=4,
            TWO_LEVEL=False,
            FOLD_TREE=False,
            BRMt=8,
        )
        f.pointer("Rblocks", "fp32")
        sizes(V_local=64, TAU_local=8, Qt=32, Qt2=16, Q=64, Rblocks=32, Racc=16)
    if name == "_tcompose_pair_kernel":
        set_args(
            m=16,
            k=16,
            ib=8,
            sVb=256,
            sVm=16,
            sVn=1,
            sTib=256,
            sTim=16,
            sTin=1,
            RM=16,
            IBN=16,
        )
        sizes(V=256, TIN=256)
    if name == "_foreach_pow_flat_same":
        f.profile["grid"] = (16, 1, 1)
        sizes(**{"x" + str(i): 7 for i in range(16)})
    if name == "_exact3d_bwd_gather_kernel":
        # At most 1 * 1 * 3 contributions in the chosen 1x1x2 -> 1x1x3 example.
        f.profile["dynamic_iterations"] = 3
    if name == "_compute_tiled_matmul":
        for key in ("rm", "rn", "offs_k"):
            f.bind(key, {"iota": 16})
    if name in ("transform_exponential_f64", "fused_exponential_kernel_f64"):
        f.scalar("inv_lambd", "fp64", 0.5)
        f.scalar("eps_minus", "fp64", -(2.0**-53))
        if name == "transform_exponential_f64":
            f.tile("u", "fp64", 2)
        else:
            f.pointer("out_ptr", "fp64")
            set_args(N=4, BLOCK=1, philox_seed=23, philox_offset=0)
            sizes(out_ptr=4)
    if name in ("_fallback_pow", "_fallback_asin"):
        f.tile("x", "fp32", 4)
        if name == "_fallback_pow":
            f.bind("exponent", 2)
    if name == "topk_fp8_row_radix_tle_kernel":
        set_args(
            K=4,
            K_PAD=4,
            RADIX_BITS=2,
            BLOCK_N=16,
            stride_xm=16,
            stride_ym=4,
            n_cols=16,
            stride_sm=1,
        )
        f.pointer("X", "fp8e4nv")
        f.pointer("Scale", "fp32")
        f.pointer("Yi", "i64")
        f.pointer("Yv", "fp32")
        sizes(X=16, Scale=1, Yi=4, Yv=4)
    if path.endswith("/foreach_pow_scalar_.py"):
        if name in ("_powv", "_pow_flat", "_pow_fused", "_pow_strided"):
            set_args(MODE=2, UPCAST=True, BLOCK=8)
            f.scalar("exponent", "fp32", 2.0)
        if name == "_powv":
            f.tile("x", "fp32", 8)
        if name == "_pow_flat":
            set_args(n=7)
            f.bind("offs", {"iota": 8})
            sizes(p=7)
        if name == "_pow_fused":
            set_args(K=4, n0=8, n1=7, n2=6, n3=5)
            sizes(p0=8, p1=7, p2=6, p3=5)
    if name == "_foreach_pow_flat_same":
        set_args(MODE=2, FLAGS=1)
        f.scalar("p", "fp32", 2.0)
    if name in ("_radix_local_sort", "_radix_scatter", "_radix_fused_local_scatter"):
        set_args(
            N=8,
            TILES=1,
            SHAPE=(1,),
            STRIDES=(8,),
            AXIS_STRIDE=1,
            OUT_STRIDES=(8,),
            OUT_AXIS_STRIDE=1,
            BLOCK=8,
            LOG_BLOCK=3,
            KEY_BITS=8,
            SHIFT=0,
            DESC=False,
            FIRST=True,
            LAST=True,
            BYTE_ONLY=True,
            WARPS=1,
        )
        pointers("i8", "inp", "digits_local")
        pointers(
            "i32",
            "keys_current",
            "indices_current",
            "keys_local",
            "indices_local",
            "offsets",
            "counts",
        )
        sizes(
            inp=8,
            keys_current=8,
            indices_current=8,
            keys_local=8,
            indices_local=8,
            digits_local=8,
            counts=256,
            offsets=256,
            out=8,
        )
    if name == "_short_bf16":
        pointers("bf16", "X", "Values")
        f.pointer("Indices", "i64")
        set_args(width=8, TILE=8, descending=0)
        sizes(X=8, Values=8, Indices=8)
    if name == "_sort_tiles" and path.endswith("/stable_radix_sort.py"):
        f.pointer("X", "bf16")
        f.pointer("Ordered", "i32")
        f.pointer("Histogram", "i32")
        set_args(width=8, tiles=1, TILE=8, FIRST=True, HIST_ONLY=False, descending=0)
        sizes(X=8, Ordered=8, Histogram=256)
    if name == "_sort_pack":
        f.tile("values", "fp16", 8)
        f.tile("indices", "i32", 8)
        set_args(DESC=False, KEY_MODE=0, INDEX_BITS=16)
    if name in ("sort_rows_packed_kernel", "sort_rows_kernel"):
        pointers("fp16", "inp", "values_out")
        f.pointer("indices_out", "i64")
        set_args(
            N=8,
            ROWS=1,
            SHAPE=(1,),
            STRIDES=(8,),
            AXIS=1,
            OUT_STRIDES=(8,),
            OUT_AXIS=1,
            BLOCK=8,
            LOG_BLOCK=3,
            ROW_BLOCK=1,
            DESC=False,
            INDEX_BITS=16,
            KEY_MODE=0,
            MINMAX=False,
            FINAL=True,
            PACKED=True,
        )
        sizes(inp=8, values_out=8, indices_out=8)
    if name == "duplicate_keys_shuffle_kernel":
        set_args(n_elements=8, BLOCK_SIZE=8)
        f.scalar("philox_seed", "i64", 23)
        f.scalar("philox_offset", "i64", 0)
        f.pointer("value_in", "i64")
        sizes(value_in=8)
    if name in ("_gru_persistent_kernel", "_gru_gemv_kernel"):
        # A one-step, one-program GRU with double-buffered state.
        f.profile["dynamic_iterations"] = 1
        f.pointer("barrier_ptr", "i32")
        set_args(
            seq_len=1,
            batch_size=1,
            hidden_size=8,
            COMPUTE_DTYPE={"tl_dtype": "fp32"},
            NUM_PROGRAMS=1,
            BLOCK_N=8,
            BLOCK_B=16,
            BLOCK_H=16,
            BLOCK_K=16,
            PACKED=False,
            HOIST=True,
            HAS_BIAS=True,
            REVERSE=False,
            out_feature_offset=0,
            u_stride_s=24,
            u_stride_b=24,
            u_stride_f=1,
            w_hh_stride_r=8,
            w_hh_stride_c=1,
            b_hh_stride=1,
            out_stride_s=8,
            out_stride_b=8,
            out_stride_f=1,
        )
        sizes(
            u_ptr=24,
            h_ptr=16,
            w_hh_ptr=192,
            b_hh_ptr=24,
            out_ptr=8,
            barrier_ptr=1,
            batch_sizes_ptr=1,
        )
    if name in (
        "rnn_tanh_recurrent_chunk_ascend_kernel",
        "rnn_tanh_recurrent_persistent_kernel",
        "rnn_tanh_packed_forward_step_dot_kernel",
        "rnn_tanh_packed_forward_step_vector_kernel",
        "rnn_tanh_packed_bptt_step_vector_kernel",
        "rnn_tanh_forward_dot_kernel",
        "rnn_tanh_bptt_dot_kernel",
    ):
        h = 4 if "vector" in name else 8
        f.profile["dynamic_iterations"] = 1
        set_args(
            seq_len=1,
            batch_size=1,
            active_batch=1,
            max_batch=1,
            row_offset=0,
            start_step=0,
            input_size=h,
            hidden_size=h,
            output_feature_size=h,
            input_stride_t=h,
            input_stride_b=h,
            input_stride_row=h,
            input_stride_i=1,
            hx_stride_state=h,
            hx_stride_b=h,
            hx_stride_h=1,
            weight_ih_stride_h=h,
            weight_ih_stride_i=1,
            weight_hh_stride_h0=h,
            weight_hh_stride_h1=1,
            bias_ih_stride=1,
            bias_hh_stride=1,
            grad_stride_t=h,
            grad_stride_b=h,
            grad_stride_h=1,
            state_index=0,
            direction=0,
            FIRST_CHUNK=True,
            FINAL_CHUNK=True,
            STEPS=1,
            BLOCK_B=16,
            BLOCK_I=16,
            BLOCK_H=4 if "vector" in name else 16,
            HAS_BIAS=True,
            APPLY_DROPOUT=False,
            dropout_p=0.0,
            dropout_seed=37,
            dropout_base=0,
        )
        sizes(
            input_ptr=h,
            hx_ptr=h,
            hidden_ptr=h,
            weight_ih_ptr=h * h,
            weight_hh_ptr=h * h,
            bias_ih_ptr=h,
            bias_hh_ptr=h,
            linear_ptr=h,
            output_ptr=h,
            previous_ptr=h,
            grad_output_ptr=h,
            grad_hidden_ptr=h,
            grad_hidden_work_ptr=h,
            layer_output_ptr=h,
            dpre_ptr=h,
            grad_hx_ptr=h,
            dh_read_ptr=h,
        )
    if path.endswith("/convolution_backward.py") and name in (
        "_input_gradient_dot_compact",
        "_input_gradient_vector_compact",
        "_input_gradient_compact",
        "_weight_gradient_dot_compact",
        "_weight_gradient_compact",
        "_merge_weight_gradient_compact",
        "_bias_gradient_compact",
    ):
        # Compact wrappers pass tuple-encoded strides and element types
        # to exactly the same JIT functions as the combined dispatch.
        space = (1, 1, 1, 1, 1, 2, 2, 1, 2, 2, 1, 1, 1)
        steps = (1, 1, 1, 0, 0, 0, 1, 1, 1)
        spatial = (4, 4, 4, 2, 1)
        weights = (1,) * 5
        types = ({"tl_dtype": "fp32"}, {"tl_dtype": "i32"})
        tile = 16 if "_dot_" in name else 4
        pointers("fp32", "GO", "W", "DX", "X", "Y", "DW", "DB", "PARTIAL")
        if name.startswith("_input_gradient"):
            meta = (
                space
                + (4, 4, 1)
                + steps
                + spatial
                + weights
                + spatial
                + (False,)
                + types
                + (tile, tile)
            )
        elif name.startswith("_weight_gradient"):
            meta = (
                space
                + (4, 1)
                + steps
                + spatial
                + spatial
                + weights
                + types
                + (tile, tile, 1)
            )
        elif name.startswith("_merge"):
            meta = (1, 2, 1, 1, 1, 1) + weights + (types[1], 4)
        else:
            meta = (1, 1, 2, 2, 4) + spatial + (1,) + types + (4,)
        set_args(META=meta)
        sizes(GO=4, W=1, DX=4, X=4, Y=4, DW=1, DB=1, PARTIAL=2)
    if name == "_pack_weight_slice_co_ci":
        f.tile("c", "i32", 4)
        f.tile("n", "i32", 4)
        set_args(CG=4, CO=4, TAPS=4, FIRST=0, COUNT=4)
        sizes(W=64, WP=64)
    if path.endswith("/conv2d.py") and name in (
        "core4_pack_weights_k64_64_32",
        "core1_pack_row_128_flat",
        "core1_nhwc_wxt_rows4_preload_dot",
        "core2_nchw_flat_bm256_dot",
        "core2_unpad_slots_to_29x29",
        "core3_parity_bank_wx_aic_dot",
        "core4_pack_4rows_1024_flat",
        "core4_read_w64_s2",
        "core4_wxt_m128_rows4_k64_64_32_batch_dot",
        "core5_nchw_flat_bm256_dot",
    ):
        pointers(
            "fp16",
            "X",
            "XP",
            "W",
            "WP",
            "WP64",
            "WP32",
            "Y",
            "Y_PAD",
            "Y_SLOTS",
            "BANK",
        )
        set_args(B=1)
        if name.startswith("core1_"):
            set_args(CG=64, HI=4, WI=128, XH=6, XW=130, HO=4, WO=128, BN=32)
        if name.startswith("core3_"):
            set_args(CG=32, BN=32, XH=20, HO=8, WO=8, KW=5, TAPS=25)
        if name == "core4_pack_weights_k64_64_32":
            # The native binder assigns one group of four output channels per program.
            f.profile["grid"] = (16, 1, 1)
        if name.startswith("core4_"):
            set_args(
                CG=32, CO=64, HI=210, WI=210, XH=211, XW=216, HO=104, WO=104, KY=1, S=1
            )
    if (
        path.endswith("/histc.py")
        and name in ("histc_kernel", "histc_kernel_simple")
        and "inp_ptr" in f.signature
    ):
        pointers("fp32", "inp_ptr", "out_ptr")
        set_args(bins=4, n_elements=7, BLOCK_SIZE=8, min_val=-0.5, max_val=0.5)
        sizes(inp_ptr=7, out_ptr=4)
    if name == "var_mean_welford_kernel_simple":
        pointers("fp32", "X", "Var", "Mean")
        set_args(M=3, N=5, correction=1, BLOCK_M=4, BLOCK_N=4)
        sizes(X=15, Var=3, Mean=3)
    if name == "var_mean_welford_kernel" and path.endswith("_ascend/ops/var_mean.py"):
        set_args(correction=1)
    if name == "var_mean_kernel_2" and path.endswith("_ascend/ops/var_mean.py"):
        set_args(correction=1)
    if name == "core2_nchw_flat_bm256_dot":
        set_args(B=1, CI=16, CO=32, XH=33, WI=32)
    if name == "core2_unpad_slots_to_29x29":
        set_args(B=1, CO=32, HO=29, WO=29)
    if name == "core5_nchw_flat_bm256_dot":
        set_args(B=1, G=1, CG=16, NP=16, XH=28, XW=32, HO=24)
    if name in (
        "fused_exponential_kernel_f32",
        "fused_exponential_kernel_f32_unroll8",
        "fused_exponential_kernel_f32_small",
    ):
        f.pointer("out_ptr", "fp32")
        f.scalar("inv_lambd", "fp32", 0.5)
        f.scalar("eps_minus", "fp32", -(2.0**-24))
        f.scalar("philox_seed", "i64", 23)
        f.scalar("philox_offset", "i64", 0)
        n = 16 if name.endswith("_unroll8") else 8
        set_args(N=n, BLOCK=2)
        sizes(out_ptr=n)
    if name in ("transform_exponential_f32_precise", "transform_exponential_f32_fast"):
        f.tile("u", "fp32", 4)
        f.scalar("inv_lambd", "fp32", 0.5)
        f.scalar("eps_minus", "fp32", -(2.0**-24))
    if name == "welford_func" and path.endswith("_ascend/ops/var_mean.py"):
        for key in ("mean_x", "mean_y", "M_x", "M_y"):
            f.tile(key, "fp32", 2)
        for key in ("count_x", "count_y"):
            f.tile(key, "i32", 2)
    if name in ("_attn_bwd_dkdv", "_attn_bwd_dq", "_attn_bwd") and path.endswith(
        "/attention.py"
    ):
        f.profile["dynamic_iterations"] = 1
        set_args(
            BLOCK_M1=16,
            BLOCK_N1=16,
            BLOCK_M2=16,
            BLOCK_N2=16,
            BLOCK_DMODEL=16,
            BLOCK_DMODEL_ACTUAL=16,
            BLK_SLICE_FACTOR=1,
            GROUP_HEAD=1,
            H=1,
            kv_head_num=1,
            Q_CTX=16,
            KV_CTX=16,
            IS_CAUSAL=False,
            MASK=False,
            start_m=0,
            start_n=0,
            num_steps=1,
            stride_z=256,
            stride_h=256,
            stride_tok=16,
            stride_d=1,
            kv_stride_z=256,
            kv_stride_h=256,
            dk_stride_z=256,
            dk_stride_h=256,
            dk_stride_tok=16,
        )
        pointers("fp16", "Q", "K", "V", "DO", "DQ", "DK", "DV")
        pointers("fp32", "M", "D")
        for key in ("key", "value", "query", "do"):
            f.tile(key, "fp16", 16, 16)
        for key in ("dk", "dv", "dq"):
            f.tile(key, "fp32", 16, 16)
        f.tile("m", "fp32", 16, 1)
        if name == "_attn_bwd":
            sizes(Q=256, K=256, V=256, DO=256, DQ=256, DK=256, DV=256, M=16, D=16)
    if name == "flash_fwd_splitkv_combine_kernel":
        set_args(
            out_split_stride=32,
            lse_split_stride=4,
            out_b_stride=32,
            out_s_stride=8,
            out_h_stride=8,
            n_splits=2,
            q_total=4,
            head_size=8,
            BLOCK_M=4,
            BLOCK_K=8,
            MAX_N_SPLITS=2,
            num_heads=1,
            seqlen_q=4,
        )
        sizes(out_ptr=32, lse_ptr=4, out_splits_ptr=64, lse_splits_ptr=8)
    if name == "flash_varlen_fwd_kernel":
        f.profile["dynamic_iterations"] = 1
        set_args(
            q_row_stride=16,
            k_row_stride=16,
            v_row_stride=16,
            o_row_stride=16,
            q_head_stride=16,
            k_head_stride=16,
            v_head_stride=16,
            o_head_stride=16,
            q_batch_stride=256,
            k_batch_stride=256,
            v_batch_stride=256,
            o_batch_stride=256,
            b=1,
            bk=1,
            seqlen_q=16,
            seqlen_k=16,
            seqlen_q_rounded=16,
            seqlen_k_rounded=16,
            total_q=16,
            is_cu_seqlens_q=False,
            is_cu_seqlens_k=False,
            is_seqused_k=False,
            h=1,
            hk=1,
            h_hk_ratio=1,
            d=16,
            d_rounded=16,
            is_softcap=False,
            scale_softmax=0.25,
            scale_softmax_log2=0.36067376022224085,
            is_dropout=False,
            p_dropout=0.0,
            rp_dropout=1.0,
            p_dropout_in_uint8_t=255,
            return_softmax=False,
            is_causal=False,
            is_local=False,
            window_size_left=-1,
            window_size_right=-1,
            seqlenq_ngroups_swapped=False,
            is_paged=False,
            is_alibi=False,
            block_size=16,
            BLOCK_M=16,
            BLOCK_N=16,
            BLOCK_K=16,
        )
        pointers("fp16", "q_ptr", "k_ptr", "v_ptr", "o_ptr")
        f.pointer("softmax_lse_ptr", "fp32")
        sizes(q_ptr=256, k_ptr=256, v_ptr=256, o_ptr=256, softmax_lse_ptr=16)
    if name == "grouped_gemm_kernel" and "g_lds" in f.signature:
        f.pointer("g_lds", "i32")
        set_args(
            M=16,
            N=16,
            K=16,
            group_size=1,
            GROUP_M=1,
            alpha=1.0,
            beta=0.5,
            BLOCK_M=16,
            BLOCK_N=16,
            BLOCK_K=16,
        )
        sizes(
            group_a_ptrs=1,
            group_b_ptrs=1,
            group_c_ptrs=1,
            group_out_ptrs=1,
            group_gemm_sizes=3,
            g_lds=3,
        )
    if (
        name
        in (
            "chunk_scaled_dot_kkt_fwd_kernel",
            "recompute_w_u_fwd_kernel",
            "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
        )
        and "/fla/" in path
    ):
        f.profile["dynamic_iterations"] = 1
        set_args(
            T=16,
            B=1,
            H=1,
            Hg=1,
            K=16,
            V=16,
            BT=16,
            BK=16,
            BV=16,
            IS_VARLEN=False,
            USE_G=False,
        )
        if name == "chunk_gated_delta_rule_fwd_kernel_h_blockdim64":
            set_args(
                K=128,
                V=8,
                USE_G=True,
                USE_INITIAL_STATE=True,
                STORE_FINAL_STATE=True,
                SAVE_NEW_VALUE=True,
            )
            pointers("fp32", "ht", "h0")
            pointers("fp16", "h", "v_new")
            sizes(h=1024, v=128, k=2048, w=2048, g=16, v_new=128, ht=1024, h0=1024)
        pointers("fp16", "k", "v", "A", "u", "w")
        pointers("fp32", "beta", "g_cumsum", "g")
    if name == "fused_recurrent_gated_delta_rule_fwd_kernel" and "/fla/" in path:
        set_args(
            N=1,
            T=2,
            B=1,
            H=1,
            HV=1,
            K=4,
            V=4,
            BK=4,
            BV=4,
            stride_init_state_token=16,
            stride_final_state_token=16,
            stride_indices_seq=2,
            stride_indices_tok=1,
            USE_INITIAL_STATE=False,
            INPLACE_FINAL_STATE=False,
            IS_BETA_HEADWISE=False,
            USE_QK_L2NORM_IN_KERNEL=False,
            IS_VARLEN=False,
            IS_CONTINUOUS_BATCHING=False,
            IS_SPEC_DECODING=False,
            IS_KDA=False,
        )
    if name == "solve_tril_16x16_kernel" and "/fla/" in path:
        set_args(H=1, BT=16, T=32, LARGE_BLOCK_T=32, IS_VARLEN=False)
        sizes(A=512, Ad=512)
        f.profile["dynamic_iterations"] = 1
    if name == "write_zeros_to_output" and path.endswith("fused_moe.py"):
        f.bind("BLOCK_SIZE_M", 4)
        f.bind("BLOCK_SIZE_N", 8)
        f.bind("compute_type", {"dtype": "fp16"})
        set_args(stride_cm=8, stride_cn=1, pid_n=0, N=8)
        f.bind("offs_token", {"iota": 4})
        f.tile("token_mask", "i1", 4)
        f.pointer("c_ptr", "fp16")
    if name == "moe_align_block_size_stage2":
        set_args(num_experts=4)
        f.pointer("tokens_cnts_ptr", "i32")
        sizes(tokens_cnts_ptr=20)
    if name == "flash_mla_attn_kernel":
        f.profile["dynamic_iterations"] = 1
        set_args(
            BLOCK_H=16,
            BLOCK_N=16,
            EVEN_H=True,
            PAGE_SIZE=16,
            HEAD_DIM_V=16,
            HEAD_DIM=32,
            sm_scale=0.125,
            head_num=16,
            stride_q_bs=512,
            stride_q_h=32,
            stride_kv_bs=32,
            stride_req_to_tokens_bs=2,
            stride_o_b=256,
            stride_o_h=16,
            stride_o_s=1,
        )
        pointers("fp16", "Q_ptr", "Kv_cache", "O")
        pointers("i32", "Req_to_tokens", "B_seq_len")
        sizes(Q_ptr=512, Kv_cache=1024, O=256, Req_to_tokens=2, B_seq_len=1)
    if name == "sparse_attn_triton_kernel":
        set_args(
            BLOCK=16,
            BLOCK_SUB=16,
            D=16,
            H=16,
            BATCH_STRIDE=1,
            H_ACTUAL=16,
            stride_qb=256,
            stride_qm=256,
            stride_qh=16,
            stride_qd=1,
            stride_kvb=256,
            stride_kvn=16,
            stride_kvd=1,
            stride_ob=256,
            stride_om=256,
            stride_oh=16,
            stride_od=1,
            stride_idxb=16,
            stride_idxm=16,
            stride_idxk=1,
            scale=0.25,
            topk=16,
            kv_len=16,
        )
        pointers("bf16", "Q", "KV", "O")
        f.pointer("topk_idxs", "i32")
        f.pointer("attn_sink", "fp32")
        sizes(Q=256, KV=256, O=256, topk_idxs=16, attn_sink=16)
    if name == "rotary_embedding_rw_kernel":
        f.bind("token_range", {"iota": 4})
        f.bind("head_range", {"iota": 2})
        f.scalar("dim_range_x", "i32", 0)
        f.scalar("dim_range_y", "i32", 1)
        set_args(
            rotary_interleaved=True,
            stride_state_n=4,
            stride_state_h=2,
            stride_state_d=1,
            stride_cos_n=1,
            stride_cos_d=1,
            num_tokens=4,
            num_heads=2,
        )
    if name == "_dense_decode_kernel" and "HEAD_DIM_V" in f.constants:
        set_args(
            SQ=1,
            HQ=16,
            DQK=32,
            HEAD_DIM_V=16,
            PAGE_SIZE=16,
            HAVE_CAUSAL=False,
            BLOCK_H=16,
            BLOCK_N=16,
            stride_q_b=512,
            stride_q_sq=512,
            stride_q_h=32,
            stride_kv_bs=32,
            stride_bt_b=2,
            stride_o_b=256,
            stride_o_sq=256,
            stride_o_h=16,
            stride_lse_b=16,
            stride_lse_h=1,
            sm_scale=0.125,
        )
        pointers("fp16", "Q_ptr", "KV_cache", "Out")
        pointers("i32", "Block_table", "Seq_lens")
        f.pointer("LSE", "fp32")
        sizes(Q_ptr=512, KV_cache=1024, Block_table=2, Seq_lens=1, Out=256, LSE=16)
        f.profile["dynamic_iterations"] = 1
    if name in ("non_tle_top_k_per_row_decode", "non_tle_top_k_per_row_prefill"):
        set_args(
            BLOCK_SIZE=16,
            TOPK=4,
            stride0=16,
            stride1=1,
            vocab_size=16,
            next_n=1,
            ROW_OFFSET=0,
        )
        pointers(
            "i32",
            "out_indices_ptr",
            "seq_lens_ptr",
            "row_starts",
            "row_ends",
            "s_histogram_ptr",
            "s_final_cnt_ptr",
            "s_threshold_bin_idx_ptr",
            "s_final_bin_size_ptr",
        )
        pointers("fp32", "logits_ptr", "s_final_logits_ptr", "s_found_topk_values_ptr")
        f.profile["dynamic_iterations"] = 1
