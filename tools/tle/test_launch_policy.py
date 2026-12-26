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

"""Check coverage of the Agent-only tile specializations without an NPU."""

import runpy
import unittest
from itertools import product
from pathlib import Path

policy = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "src/flag_gems/runtime/backend/_ascend/tle/launch_policy.py"
    )
)
specialize = policy["specialize_tiles"]
physical = policy["physical_parameters"]
SELECT = "flag_gems.ops.select_scatter"
SLICE = "flag_gems.ops.slice_scatter"
UNSAFE = "_gen_module_unsafe_index_put_ascend_inp_rank_2"
GENERATED = "_unsafe_index_put_jit_function"


class LaunchPolicy(unittest.TestCase):
    def test_addr_backward_has_a_common_accumulator_shape(self):
        for m, n in product((1, 2, 9, 64, 65, 130), repeat=2):
            rows, cols = (m + 63) // 64, (n + 63) // 64
            grid = (rows * cols + rows + cols, 1, 1)
            args = dict(M=m, N=n, BLOCK_M=64, BLOCK_N=64)
            self.assertEqual(
                specialize(
                    "flag_gems.ops.addr", "addr_backward_kernel", args, grid, False
                ),
                grid,
            )
            size = args["BLOCK_M"]
            self.assertEqual(size, args["BLOCK_N"])
            self.assertEqual(size, min(64, 1 << (max(m, n) - 1).bit_length()))
            self.assertEqual((m + size - 1) // size, rows)
            self.assertEqual((n + size - 1) // size, cols)

    def test_rrelu_elides_only_empty_iterations(self):
        for n, width, unroll in ((65, 128, 1), (255, 256, 1), (257, 256, 4)):
            args = dict(N=n, BLOCK=256, UNROLL=4)
            grid = (1, 1, 1)
            self.assertEqual(
                specialize(
                    "_ascend.ops.rrelu_with_noise",
                    "rrelu_with_noise_eval_kernel",
                    args,
                    grid,
                    False,
                ),
                grid,
            )
            self.assertEqual(args, dict(N=n, BLOCK=width, UNROLL=unroll))

    def test_capped_isin_still_visits_the_last_row(self):
        for block, rows in product((1, 2, 4), (31, 32, 33, 65, 257)):
            grid = ((rows + block - 1) // block, 1, 1)
            args = dict(M=rows, BLOCK_M=block, tiles_per_cta=1)
            size, _, _ = specialize(
                "_ascend.ops.isin", "isin_by_comparation_kernel", args, grid, False
            )
            live = [
                (i + j * size) * block + lane
                for j in range(args["tiles_per_cta"])
                for i in range(size)
                for lane in range(block)
                if (i + j * size) * block + lane < rows
            ]
            self.assertLessEqual(size, 32)
            self.assertEqual(live, list(range(rows)))

    def test_only_the_grid_stride_counter_may_cap_programs(self):
        for root, expected in (("_ascend.ops", 32), ("flag_gems.ops", 67)):
            args = dict(N=5, BLOCK_SIZE=1024)
            actual = specialize(
                root + ".count_nonzero", "count_nonzero_kernel", args, (67, 1, 1), False
            )
            self.assertEqual(actual, (expected, 1, 1))
            self.assertEqual(args["BLOCK_SIZE"], 8)

    def test_cross_preserves_the_three_lane_stride(self):
        for n, width in ((21, 32), (255, 256), (258, 256)):
            args = dict(n_elem=n, BLOCK=256, STEP=255)
            specialize(
                "_ascend.ops.cross_out", "_cross_flat_kernel", args, (1, 1, 1), False
            )
            self.assertEqual(args, dict(n_elem=n, BLOCK=width, STEP=255))

    def test_flat_adamw_preserves_prefix_grid(self):
        module, name = "_fused_adamw_flat_2_ascend", "_flat_adamw"
        baseline = dict(N0=11, N1=33, Start0=0, Start1=1, BLOCK_SIZE=128)
        for generated, blocks, edits, width in (
            (True, 2, {}, 64),
            (True, 2, {"N1": 8}, 16),
            (False, 2, {}, 128),
            (True, 2, {"N0": 0}, 128),
            (True, 2, {"Start1": 2}, 128),
            (True, 3, {"N0": 129, "Start1": 2}, 128),
            (True, 3, {}, 128),
        ):
            args = {**baseline, **edits}
            dims = (blocks, 1, 1)
            self.assertEqual(specialize(module, name, args, dims, generated), dims)
            self.assertEqual(args, {**baseline, **edits, "BLOCK_SIZE": width})

    def test_class_gradient_uses_all_three_extents(self):
        for n, c, d in product((0, 1, 3), (2, 5, 71), (1, 4)):
            count = n * c * d
            bound = {"N": n, "C": c, "D": d, "B": 64}
            original = dict(bound)
            grid = ((count + 63) // 64, 1, 1)
            self.assertEqual(
                specialize("flag_gems.ops.nllloss", "_gradient", bound, grid, False),
                grid,
            )
            if 0 < count <= 64:
                original["B"] = 1 << (count - 1).bit_length()
            self.assertEqual(bound, original)
            self.assertEqual((count + bound["B"] - 1) // bound["B"], grid[0])

    def test_unmasked_csr_output_keeps_the_padding(self):
        arguments = {"size": 5, "n": 1, "BLOCK_K": 128}
        specialize(
            "flag_gems.ops.convert_indices_from_coo_to_csr",
            "_coo_to_csr_lower_bound_kernel",
            arguments,
            (1, 1, 1),
            False,
        )
        self.assertEqual(arguments["BLOCK_K"], 128)

    def test_diagflat_zero_covers_full_chunks_and_tail(self):
        for module, name in policy["_DIAGFLAT_ZERO"]:
            for total in (1, 17, 64, 65, 67 * 67, 4 * 2048):
                args = dict(BLOCK=2048, total=total)
                grid = ((total + 2047) // 2048, 1, 1)
                self.assertEqual(specialize(module, name, args, grid, False), (1, 1, 1))
                width = args["BLOCK"]
                self.assertEqual(width, min(2048, 1 << (total - 1).bit_length()))
                written = [
                    base + i
                    for base in range(0, total, width)
                    for i in range(width)
                    if base + i < total
                ]
                self.assertEqual(written, list(range(total)))

    def test_single_tile_trimming_respects_grid(self):
        for (module, name), (axis, tile) in policy["_MASKED_AXES"].items():
            for n in (0, 1, 11, 64, 65, 511):
                bound = {axis: n, tile: 64}
                dims = (8, 1, 1)
                self.assertEqual(specialize(module, name, bound, dims, False), dims)
                self.assertEqual(
                    bound[tile], 1 << (n - 1).bit_length() if 0 < n <= 64 else 64
                )
                other = {axis: n, tile: 64}
                specialize("foreign", name, other, dims, False)
                self.assertEqual(other[tile], 64)

    def test_sparse_matrix_keeps_logical_reduction_width(self):
        class Arg:
            ndim = 1
            shape = (13, 11)

            def is_contiguous(self):
                return True

            def numel(self):
                return 13

        def apply(params):
            return specialize(
                "flag_gems.fused.rwkv_mm_sparsity",
                "rwkv_mm_sparsity_kernel",
                params,
                (1, 1, 1),
                False,
            )

        bound = dict(k_ptr=Arg(), v_ptr=Arg(), k_size=16, v_cols=11, blk_size=512)
        self.assertEqual(apply(bound), (1, 1, 1))
        self.assertEqual((bound["k_size"], bound["blk_size"]), (13, 8))
        with self.assertRaises(ValueError):
            apply(dict(bound, v_cols=12))

    def test_masked_norm_and_loss_grids(self):
        for key, names in (
            (
                ("flag_gems.ops._fused_rms_norm", "_fused_rms_norm_grad_dw_kernel"),
                ("M", "N", "ROW_BLOCK_SIZE", "COL_BLOCK_SIZE"),
            ),
            *(
                (key, ("M", "N", "BLOCK_ROW_SIZE", "BLOCK_COL_SIZE"))
                for key in policy["_WEIGHT_NORMS"]
            ),
            *(
                ((module, name), ("C", "D", "BLOCK_C", "BLOCK_D"))
                for module, name in product(
                    policy["_CROSS_ENTROPY"], policy["_CROSS_ENTROPY_TILES"]
                )
            ),
        ):
            for rows, cols in product((1, 17, 127), (7, 64, 200)):
                bound = dict(zip(names, (rows, cols, 32, 64)))
                grid = ((rows + 31) // 32, (cols + 63) // 64, 1)
                self.assertEqual(specialize(*key, bound, grid, False), grid)
                for axis, count, tile in zip(range(2), names[:2], names[2:]):
                    size = bound[tile]
                    self.assertEqual((bound[count] + size - 1) // size, grid[axis])
                    self.assertEqual(
                        size, min((32, 64)[axis], 1 << (bound[count] - 1).bit_length())
                    )
        for module in (*policy["_CROSS_ENTROPY"], "other"):
            for n in (1, 3, 127, 320):
                bound = dict(N=n, BLOCK_N=128)
                specialize(module, "sum_and_scale", bound, (1, 1, 1), False)
                self.assertEqual(
                    bound["BLOCK_N"],
                    128 if module == "other" else min(128, 1 << (n - 1).bit_length()),
                )

    def test_bounded_word_window(self):
        window = policy["word_window"]
        for shape in ((), (5,), (3, 4), (2, 1, 3)):
            for strides in product((-5, -1, 0, 1, 3), repeat=len(shape)):
                for origin in (0, 3, 10, 19):
                    addresses = [
                        origin
                        + sum(i * s for i, s in zip(position, strides, strict=True))
                        for position in product(*(range(n) for n in shape))
                    ]
                    lo, hi = min(addresses), max(addresses)
                    if lo < 0 or hi >= 20:
                        with self.assertRaises(ValueError):
                            window(shape, strides, origin, 20)
                    else:
                        self.assertEqual(
                            window(shape, strides, origin, 20),
                            (lo, hi + 1, origin - lo),
                        )
        self.assertEqual(window((3, 0), (-120, 1), 7, 7), (7, 7, 0))
        for bad in [((2,), (1, 1), 0, 8), ((-1,), (1,), 0, 8), ((0,), (1,), 9, 8)]:
            with self.assertRaises(ValueError):
                window(*bad)

    def test_single_and_multiple_programs(self):
        for module, name, key in [
            (SELECT, "assign_kernel", "B"),
            (SELECT, "copy_storage_kernel", "B"),
            (SELECT, "_dense_select_forward", "BLOCK"),
            (SLICE, "assign_kernel", "B"),
            (SLICE, "slice_scatter_kernel", "B"),
            (SLICE, "_copy_storage", "B"),
        ]:
            for n in range(1, 770):
                bound = {"N": n, key: 256}
                specialize(module, name, bound, (1, 1, 1), False)
                width = bound[key]
                self.assertEqual(width & (width - 1), 0)
                self.assertEqual((n + width - 1) // width, (n + 255) // 256)
                self.assertEqual(width, min(256, 1 << (n - 1).bit_length()))

    def test_generated_uses_original_ceildiv_grid(self):
        for m, n in product((1, 2, 3, 33, 99, 135), (1, 3, 31, 33, 128, 2050)):
            bound = {"M": m, "N": n, "BLOCK_SIZE0": 256, "BLOCK_SIZE1": 2048}
            original = dict(bound)
            dims = (1, 1, 1)
            self.assertEqual(specialize(UNSAFE, GENERATED, bound, dims, True), dims)
            generic = UNSAFE.replace("ascend_", "")
            # LibEntry supplies the initial, untrimmed grid on every cache hit.
            grid = ((m + 255) // 256, (n + 2047) // 2048, 1)
            for _ in range(2):
                replay = dict(original)
                adjusted = specialize(generic, GENERATED, replay, grid, True)
                self.assertEqual(adjusted, ((m + 31) // 32, (n + 31) // 32, 1))
                self.assertEqual(replay, bound)
            for dim, tile in ((m, bound["BLOCK_SIZE0"]), (n, bound["BLOCK_SIZE1"])):
                self.assertLessEqual(tile, 32)
                self.assertEqual(tile & (tile - 1), 0)
                tiles = (dim + tile - 1) // tile
                for limit in (1, 2, 40, tiles):
                    programs = min(limit, tiles)
                    chunk = (tiles + programs - 1) // programs
                    covered = [
                        i
                        for pid in range(programs)
                        for i in range(
                            pid * chunk * tile, min((pid + 1) * chunk * tile, dim)
                        )
                    ]
                    self.assertEqual(covered, list(range(dim)))

    def test_trimmed_rectangles(self):
        axes = dict(policy["_MASKED_RECTANGLES"])
        axes["_gen_module_rank_2", "_index_put_jit_function"] = (
            "M",
            "N",
            "BLOCK_SIZE0",
            "BLOCK_SIZE1",
        )
        for (module, name), (m, n, rows, cols) in axes.items():
            for a, b in product((1, 2, 3, 33, 64, 65, 129), (1, 7, 16, 35, 67, 260)):
                values = {m: a, n: b, rows: 64, cols: 64}
                generated = module.startswith("_")
                dims = ((a + 63) // 64, (b + 63) // 64, 1)
                launch = (dims[0] * dims[1], 1, 1) if generated else dims
                self.assertEqual(
                    specialize(module, name, values, launch, generated), launch
                )
                for width, tile, programs in (
                    (a, values[rows], dims[0]),
                    (b, values[cols], dims[1]),
                ):
                    self.assertEqual(tile, min(64, 1 << (width - 1).bit_length()))
                    self.assertEqual(programs, (width + tile - 1) // tile)
        # A generated filename prefix alone cannot identify the ABI.
        for module, name, flag in (
            ("_gen_module_rank_2", "_index_put_jit_function", False),
            ("_gen_module_rank_2", "_index_jit_function", True),
            ("other", "geglu_kernel", False),
        ):
            bound = dict(M=2, N=3, BLOCK_SIZE0=2, BLOCK_SIZE1=2048)
            original = bound.copy()
            specialize(module, name, bound, (1, 1, 1), flag)
            self.assertEqual(bound, original)

    def test_masked_dot_minimum_and_grid(self):
        attention = (
            "flag_gems.ops._scaled_dot_product_attention_math",
            "_sdpa_math_kernel",
        )
        for module, name in sorted(policy["_MASKED_MATMULS"] | {attention}):
            for m, n, k in product((1, 33, 129), (7, 16, 33, 65), (15, 16, 31, 65)):
                dims = ((m + 127) // 128, (n + 63) // 64, 1)
                bound = dict(
                    M=m,
                    N=n,
                    K=k,
                    Q_CTX=m,
                    KV_CTX=n,
                    BLOCK_M=128,
                    BLOCK_N=64,
                    BLOCK_K=64,
                    BLOCK_D=32,
                )
                self.assertEqual(specialize(module, name, bound, dims, False), dims)
                for axis, size, width in (("M", m, 128), ("N", n, 64), ("K", k, 64)):
                    tile = bound["BLOCK_" + axis]
                    expected = min(width, max(16, 1 << (size - 1).bit_length()))
                    if axis == "K" and (module, name) == attention:
                        expected = width
                    self.assertEqual(tile, expected)
                    self.assertEqual(
                        (size + width - 1) // width, (size + tile - 1) // tile
                    )
                self.assertEqual(bound["BLOCK_D"], 32)

    def test_normalized_cumsum_only_trims_one_pass(self):
        for normalize, sums, chunks, tiles in product(
            [True, False], [True, False], [1, 2], [1, 2]
        ):
            for k in (1, 7, 16, 2048, 2050):
                bound = dict(
                    K=k, TILE=2048, NORMALIZE=normalize, OUTPUT_SUMS=sums, t=tiles
                )
                specialize(
                    "_ascend.ops.cumsum",
                    "block_cumsum_kernel",
                    bound,
                    (chunks, 2, 1),
                    False,
                )
                trimmed = normalize and not sums and chunks == tiles == 1 and k <= 2048
                self.assertEqual(
                    bound["TILE"], 1 << (k - 1).bit_length() if trimmed else 2048
                )

    def test_backward_grid_invariants(self):
        for m, n in product((2, 33), (7, 19, 65)):
            for symbol in ("_dmat1_kernel", "_dmat2_kernel"):
                flags = dict(EVEN_N=n % 64 == 0, EVEN_K=True)
                group = dict(M=m, N=n, K=128, BM=128, BN=64, BK=128, **flags)
                specialize(
                    "flag_gems.ops.grouped_mm_backward", symbol, group, (3, 1, 1), False
                )
                self.assertEqual(group["BK"], 128)
                self.assertEqual(group["EVEN_N"], flags["EVEN_N"])
                self.assertEqual(
                    group["BN"], min(64, max(16, 1 << (n - 1).bit_length()))
                )
                for rows in range(m + 1):
                    self.assertEqual(
                        (rows + group["BM"] - 1) // group["BM"], (rows + 127) // 128
                    )
            grad = dict(M=m, N=n, D=7, BM=32, BN=32, BD=32)
            specialize(
                "flag_gems.ops.euclidean_dist_backward",
                "_euclidean_dist_backward_grad_kernel",
                grad,
                (1, 2, 1),
                False,
            )
            self.assertEqual(
                (grad["BM"], grad["BN"]), (16, 16) if max(m, n) <= 16 else (32, 32)
            )
            self.assertEqual(grad["BD"], 16)
            dist = dict(M=m, N=n, D=7, BM=32, BN=32, BK=32)
            specialize(
                "flag_gems.ops.euclidean_dist_backward",
                "_euclidean_dist_backward_dist_kernel",
                dist,
                (1, 1, 1),
                False,
            )
            self.assertEqual(dist["BM"], 16 if n <= 16 else 32)
            self.assertEqual(dist["BN"], 16 if m <= 16 else 32)
        for count in (1, 7, 1024, 2049):
            diagonal = dict(n_total=count, BLOCK=1024)
            specialize(
                "flag_gems.ops.diag_embed_backward",
                "_diag_embed_backward_kernel",
                diagonal,
                (1, 1, 1),
                False,
            )
            self.assertEqual(
                diagonal["BLOCK"], min(1024, 1 << (count - 1).bit_length())
            )

    def test_trace_backward_keeps_flat_grid(self):
        for m, n in [(7, 4), (5, 13), (0, 4), (2000, 3), (8, 8)]:
            count = len(range(0, m * n, n + 1))
            bound = dict(num_diag=count, BLOCK_SIZE=1024)
            dims = ((count + 1023) // 1024, 1, 1)
            self.assertEqual(
                specialize(
                    "flag_gems.ops.trace_backward",
                    "trace_backward_kernel",
                    bound,
                    dims,
                    False,
                ),
                dims,
            )
            block = bound["BLOCK_SIZE"]
            self.assertEqual((count + block - 1) // block, dims[0])
            self.assertEqual(bound["num_diag"], count)

    def test_index_gradients_trim_only_a_complete_axis(self):
        cases = (
            ("index_select", "index_select_kernel", "M", "index_len"),
            (
                "index_fill",
                "index_fill_contiguous_kernel",
                "outer_index_len",
                "inner_size",
            ),
        )
        for module, symbol, rows, cols in cases:
            bound = {rows: 16, cols: 1, "BLOCK_M": 64, "BLOCK_N": 128}
            self.assertEqual(
                specialize("flag_gems.ops." + module, symbol, bound, (1, 1, 1), False),
                (1, 1, 1),
            )
            self.assertEqual((bound["BLOCK_M"], bound["BLOCK_N"]), (16, 1))
            bound = {rows: 65, cols: 37, "BLOCK_M": 64, "BLOCK_N": 32}
            self.assertEqual(
                specialize("flag_gems.ops." + module, symbol, bound, (2, 2, 1), False),
                (2, 2, 1),
            )
            self.assertEqual((bound["BLOCK_M"], bound["BLOCK_N"]), (64, 32))
        for name in ("scatter", "scatter_add"):
            bound = dict(N=3, B=256)
            specialize(
                "flag_gems.ops." + name, "gather_kernel", bound, (1, 1, 1), False
            )
            self.assertEqual(bound["B"], 4)

    def test_matrix_gradients_and_independent_reduction_tiles(self):
        # addr has one shared vector accumulator. Its square tile and
        # unchanged grid are tested separately above.
        for name in ("addmv", "mv"):
            a = dict(M=2, N=16, BLOCK_M=64, BLOCK_N=64, REDUCE_M=32, REDUCE_N=8)
            initial = (3, 1, 1)
            self.assertEqual(
                specialize(
                    "flag_gems.ops." + name,
                    name + "_backward_kernel",
                    a,
                    initial,
                    False,
                ),
                initial,
            )
            self.assertEqual((a["BLOCK_M"], a["BLOCK_N"]), (2, 16))
            self.assertEqual(
                (a["REDUCE_M"], a["REDUCE_N"]), (2 if name == "addmv" else 32, 8)
            )

    def test_sparse_fixed_grid(self):
        for n in (1, 20, 1024, 1025):
            b = dict(nnz=n, BLOCK_SIZE=1024)
            specialize(
                "_gather_sparse_backward_gen_rank_2",
                "_gather_sparse_backward_kernel",
                b,
                (1, 1, 1),
                True,
            )
            self.assertEqual(b["BLOCK_SIZE"], min(1024, 1 << (n - 1).bit_length()))

    def test_unrelated_grid_is_unchanged(self):
        original = dict(M=3, N=3, B=256, BLOCK_SIZE0=256, BLOCK_SIZE1=2048)
        for module, name, dims, generated in [
            (UNSAFE.replace("ascend_", ""), GENERATED, (3, 1, 1), True),
            (UNSAFE, GENERATED, (1, 1, 1), False),
            ("user", GENERATED, (1, 1, 1), True),
            ("flag_gems.ops.other", "assign_kernel", (1, 1, 1), False),
            (UNSAFE, "other", (1, 1, 1), True),
        ]:
            bound = dict(original)
            self.assertEqual(specialize(module, name, bound, dims, generated), dims)
            self.assertEqual(original, bound)

    def test_copy_abi_only(self):
        b = dict(N=8, BASE=3)
        self.assertEqual(physical(SELECT, "copy_storage_kernel", b), ("INP", "OUT"))
        self.assertEqual(physical(SLICE, "slice_scatter_kernel", b), ("INP", "OUT"))
        self.assertEqual(
            physical(SLICE, "slice_scatter_kernel", dict(b, PRESERVE_STORAGE=False)), ()
        )
        self.assertEqual(physical("flag_gems.ops.other", "copy_storage_kernel", b), ())
        self.assertEqual(physical(SLICE, "assign_kernel", b), ())
