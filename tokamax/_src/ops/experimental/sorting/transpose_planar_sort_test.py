# Copyright 2026 Google LLC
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
# ==============================================================================
"""Unit tests and XProf benchmarks for `transpose_planar_sort`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.sorting import test_utils
from tokamax._src.ops.experimental.sorting import transpose_planar_sort


def _adversarial_cases():
  cases = []
  for pattern in test_utils.ADVERSARIAL_PATTERNS:
    for n in (100, 1500, 12000, 50000, 200000):
      for is_stable in (False, True):
        cases.append((
            f"{pattern}_n{n}_f32_{'stable' if is_stable else 'unstable'}",
            n,
            pattern,
            jnp.float32,
            is_stable,
        ))
    for n in (100, 12000, 200000):
      for is_stable in (False, True):
        cases.append((
            f"{pattern}_n{n}_i32_{'stable' if is_stable else 'unstable'}",
            n,
            pattern,
            jnp.int32,
            is_stable,
        ))
  for pattern in ("extremes", "periodic_8192", "block_duplicates"):
    for dtype, dname in ((jnp.float32, "f32"), (jnp.int32, "i32")):
      for is_stable in (False, True):
        mode = "stable" if is_stable else "unstable"
        cases.append((
            f"{pattern}_n700000_{dname}_{mode}",
            700000,
            pattern,
            dtype,
            is_stable,
        ))
  return cases


class TransposePlanarSortTest(parameterized.TestCase):

  def test_transpose_8x8_sublanes_primitive(self):
    blocks = [
        jnp.arange(q * 1024, (q + 1) * 1024, dtype=jnp.int32).reshape((8, 128))
        for q in range(8)
    ]
    transposed = transpose_planar_sort.transpose_8x8_sublanes(blocks)
    for u in range(8):
      for q in range(8):
        np.testing.assert_array_equal(
            np.asarray(transposed[u][q]), np.asarray(blocks[q][u])
        )

  def test_reverse_runs_in_16k_tile_primitive(self):
    tile = jnp.arange(16384, dtype=jnp.int32).reshape((128, 128))
    rev_all = transpose_planar_sort.reverse_runs_in_16k_tile(
        tile, 16, reverse_all=True
    )
    np.testing.assert_array_equal(
        np.asarray(rev_all).reshape(-1),
        np.arange(16383, -1, -1, dtype=np.int32),
    )

    rev_odd_2k = np.asarray(
        transpose_planar_sort.reverse_runs_in_16k_tile(tile, 2)
    ).reshape(-1)
    for run_idx in range(8):
      run_slice = rev_odd_2k[run_idx * 2048 : (run_idx + 1) * 2048]
      expected = np.arange(run_idx * 2048, (run_idx + 1) * 2048, dtype=np.int32)
      if run_idx % 2 == 1:
        expected = expected[::-1]
      np.testing.assert_array_equal(run_slice, expected)

  def test_tp_16k_tile_and_merge_primitives(self):
    tile_a = jax.random.randint(
        jax.random.PRNGKey(1),
        (128, 128),
        minval=-1000,
        maxval=1000,
        dtype=jnp.int32,
    )
    tile_b = jax.random.randint(
        jax.random.PRNGKey(2),
        (128, 128),
        minval=-1000,
        maxval=1000,
        dtype=jnp.int32,
    )
    sorted_a = transpose_planar_sort.tp_sort_16k_tile(tile_a)
    sorted_b = transpose_planar_sort.tp_sort_16k_tile(tile_b)
    np.testing.assert_array_equal(
        np.asarray(sorted_a).reshape(-1),
        np.sort(np.asarray(tile_a).reshape(-1)),
    )
    runs_2k = transpose_planar_sort.tp_sort_16k_tile(tile_a, num_merge_stages=1)

    # `num_merge_stages=0` sorts all 16 1K blocks ascending independently.
    runs_1k = np.asarray(
        transpose_planar_sort.tp_sort_16k_tile(tile_a, num_merge_stages=0)
    )
    tile_a_np = np.asarray(tile_a)
    for b in range(16):
      np.testing.assert_array_equal(
          runs_1k[b * 8 : (b + 1) * 8].reshape(-1),
          np.sort(tile_a_np[b * 8 : (b + 1) * 8].reshape(-1)),
      )

    # `start_stage_m >= end_stage_m` is a no-op (does not reverse odd runs).
    noop_merged = transpose_planar_sort.tp_merge_sorted_runs(runs_2k, 2, 2)
    np.testing.assert_array_equal(np.asarray(noop_merged), np.asarray(runs_2k))

    # Sort into 2K runs (num_merge_stages=1), then merge 2K -> 16K runs.
    merged_16k = transpose_planar_sort.tp_merge_sorted_runs(runs_2k, 1, 4)
    np.testing.assert_array_equal(
        np.asarray(merged_16k).reshape(-1), np.asarray(sorted_a).reshape(-1)
    )

    out_a, out_b = transpose_planar_sort.tp_merge_2x16k_sorted_pair(
        sorted_a, sorted_b
    )
    combined = np.concatenate(
        [np.asarray(out_a).reshape(-1), np.asarray(out_b).reshape(-1)]
    )
    expected_32k = np.sort(
        np.concatenate(
            [np.asarray(tile_a).reshape(-1), np.asarray(tile_b).reshape(-1)]
        )
    )
    np.testing.assert_array_equal(combined, expected_32k)

  @parameterized.parameters(2, 3, 4, 5, 7, 8, 11)
  def test_odd_even_merge_exchange_zero_one_principle(self, num_tiles: int):
    # Knuth's Zero-One Principle: if a comparator network sorts all 2^K binary
    # sequences of length K, it sorts every sequence of length K.
    pairs = transpose_planar_sort.odd_even_merge_exchange_pairs(num_tiles)
    for mask in range(1 << num_tiles):
      arr = [(mask >> bit) & 1 for bit in range(num_tiles)]
      for i0, i1 in pairs:
        if arr[i0] > arr[i1]:
          arr[i0], arr[i1] = arr[i1], arr[i0]
      self.assertEqual(arr, sorted(arr))

  def test_feistel_and_column_scramble_are_bijections(self):
    jit_feistel = jax.jit(transpose_planar_sort.feistel_permute_64)
    for m in range(16):
      perm = [int(jit_feistel(jnp.int32(i), jnp.int32(m))) for i in range(64)]
      self.assertCountEqual(perm, list(range(64)))

    tile = jnp.arange(16384, dtype=jnp.int32).reshape((128, 128))
    scrambled = np.asarray(
        transpose_planar_sort.scramble_16k_tile_columns(tile, 3, 2)
    )
    # `scramble_16k_tile_columns` transposes rows->cols and permutes each row's
    # 128 elements bijectively without losing or duplicating any value.
    self.assertCountEqual(scrambled.reshape(-1).tolist(), list(range(16384)))

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_1M)
  )
  def test_transpose_planar_sort_unstable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    test_utils.verify_and_benchmark_vmem_sort(
        transpose_planar_sort.pallas_transpose_planar_sort_vmem,
        base_size,
        dtype=jnp.float32,
        is_stable=False,
        iterations=3,
        benchmark_baseline=True,
    )

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_1M)
  )
  def test_transpose_planar_sort_stable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    test_utils.verify_and_benchmark_vmem_sort(
        transpose_planar_sort.pallas_transpose_planar_sort_vmem,
        base_size,
        dtype=jnp.float32,
        is_stable=True,
        iterations=3,
        benchmark_baseline=True,
    )

  @parameterized.named_parameters(
      ("n1500_f32_unstable", 1500, jnp.float32, False),
      ("n12800_f32_stable", 12800, jnp.float32, True),
      ("n50000_i32_unstable", 50000, jnp.int32, False),
      ("n900000_f32_stable", 900000, jnp.float32, True),
  )
  def test_non_power_of_two_random_sizes(
      self, n: int, dtype: jnp.dtype, is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = (
        test_utils.make_duplicate_input((n,), dtype=dtype, seed=77)
        if is_stable
        else test_utils.make_random_input((n,), dtype=dtype, seed=77)
    )
    actual = transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x, is_stable=is_stable
    )
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

  @parameterized.named_parameters(*_adversarial_cases())
  def test_adversarial_distributions(
      self,
      n: int,
      pattern: str,
      dtype: jnp.dtype,
      is_stable: bool,
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_adversarial_input(n, pattern, dtype=dtype, seed=101)
    actual = transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x, is_stable=is_stable
    )
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

  def test_input_and_helper_guards(self):
    for n in (0, 1):
      x = jnp.arange(n, dtype=jnp.float32)
      np.testing.assert_array_equal(
          np.asarray(
              transpose_planar_sort.pallas_transpose_planar_sort_vmem(x)
          ),
          np.asarray(x),
      )
    for bad_dtype in (jnp.bfloat16, jnp.float16, jnp.uint32):
      with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
        transpose_planar_sort.pallas_transpose_planar_sort_vmem(
            jnp.zeros((16,), dtype=bad_dtype)
        )
      with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
        transpose_planar_sort.pallas_batched_sort_rows_128_vmem(
            jnp.zeros((0, 64), dtype=bad_dtype)
        )
      with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
        transpose_planar_sort.pallas_batched_sort_rows_128_vmem(
            jnp.zeros((4, 1), dtype=bad_dtype)
        )
    with self.assertRaisesRegex(ValueError, "1,048,576"):
      transpose_planar_sort.pallas_transpose_planar_sort_vmem(
          jnp.zeros((1_048_577,), dtype=jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "2 <= num_tiles <= 16"):
      transpose_planar_sort.sort_tiles_merge_exchange_in_vmem(
          None, None, num_tiles=1, orig_dtype=jnp.float32, is_stable=False
      )
    with self.assertRaisesRegex(ValueError, "2 <= num_tiles <= 16"):
      transpose_planar_sort.sort_tiles_merge_exchange_in_vmem(
          None, None, num_tiles=17, orig_dtype=jnp.float32, is_stable=False
      )
    with self.assertRaisesRegex(ValueError, "1 <= num_active_strata <= 16"):
      transpose_planar_sort.sort_1m_in_vmem(
          None,
          None,
          None,
          num_active_strata=0,
          orig_dtype=jnp.float32,
          is_stable=False,
      )
    with self.assertRaisesRegex(ValueError, "1 <= num_active_strata <= 16"):
      transpose_planar_sort.sort_1m_in_vmem(
          None,
          None,
          None,
          num_active_strata=17,
          orig_dtype=jnp.float32,
          is_stable=False,
      )
    with self.assertRaisesRegex(ValueError, "8 \\* M, 128"):
      transpose_planar_sort.transpose_planar_sort_2d(
          jnp.zeros((4, 128), dtype=jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "active_rows <= 16"):
      transpose_planar_sort.transpose_planar_sort_2d(
          jnp.zeros((24, 128), dtype=jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "num_merge_stages"):
      transpose_planar_sort.tp_sort_16k_tile(
          jnp.zeros((128, 128), dtype=jnp.int32), num_merge_stages=5
      )
    with self.assertRaisesRegex(ValueError, "stages in 0..4"):
      transpose_planar_sort.tp_merge_sorted_runs(
          jnp.zeros((128, 128), dtype=jnp.int32), 0, 5
      )
    arr_8x128 = jnp.arange(1024, dtype=jnp.int32).reshape((8, 128))
    np.testing.assert_array_equal(
        np.asarray(
            transpose_planar_sort.transpose_planar_sort_2d(
                arr_8x128, active_rows=0
            )
        ),
        np.asarray(arr_8x128),
    )

    # Direct `transpose_planar_sort_2d` (valid_elems=None) keeps `0x7FFFFFFF`
    # quiet NaN in arrival order relative to `0x7FC00000`.
    nan_bits = np.zeros((8, 128), dtype=np.uint32)
    nan_bits[0, 0] = 0x7FFFFFFF
    nan_bits[0, 1] = 0x7FC00000
    nan_f32 = jax.lax.bitcast_convert_type(jnp.asarray(nan_bits), jnp.float32)
    sorted_2d = transpose_planar_sort.transpose_planar_sort_2d(
        nan_f32, is_stable=True
    )
    out_u32 = np.asarray(
        jax.lax.bitcast_convert_type(sorted_2d, jnp.uint32)
    ).reshape(-1)
    np.testing.assert_array_equal(
        out_u32[-2:], np.array([0x7FFFFFFF, 0x7FC00000], dtype=np.uint32)
    )

  @parameterized.named_parameters(
      ("tier0_n1_stable", 1, True),
      ("tier0_n100_unstable", 100, False),
      ("tier0_n100_stable", 100, True),
      ("tier0_n128_stable", 128, True),
      ("tier0_n129_stable", 129, True),
      ("tier0_n1024_stable", 1024, True),
      ("tier1_n1025_stable", 1025, True),
      ("tier1_n2048_stable", 2048, True),
      ("tier1_n2049_stable", 2049, True),
      ("tier1_n4097_stable", 4097, True),
      ("tier1_n8193_stable", 8193, True),
      ("tier2a_n16385_unstable", 16385, False),
      ("tier2a_n16385_stable", 16385, True),
      ("tier2b_n262145_unstable", 262145, False),
      ("tier2b_n262145_stable", 262145, True),
  )
  def test_special_floats_and_all_int32_max_all_tiers(
      self, n: int, is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(n, dtype=jnp.float32, seed=131)
    actual = transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x, is_stable=is_stable
    )
    expected = test_utils.numpy_exact_sort(x, dimension=-1)
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

    # Also verify clean random and duplicate normal floats stay on the Pallas
    # fast path (`flag == 0`) at every tier boundary size and match the host
    # integer oracle bit-for-bit.
    sort_with_flag = jax.jit(
        transpose_planar_sort.pallas_transpose_planar_sort_vmem_with_flag,
        static_argnames=("is_stable",),
    )
    for x_clean in (
        test_utils.make_random_input((n,), dtype=jnp.float32, seed=137),
        test_utils.make_duplicate_input((n,), dtype=jnp.float32, seed=139),
    ):
      act_clean, flag = sort_with_flag(x_clean, is_stable=is_stable)
      self.assertTrue(bool(jnp.all(flag == 0)))
      exp_clean = test_utils.numpy_exact_sort(x_clean, dimension=-1)
      test_utils.assert_sorted_matches_xla(
          act_clean, exp_clean, is_stable=is_stable
      )

    x_max = jnp.full((n,), jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    actual_max = transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x_max, is_stable=is_stable
    )
    np.testing.assert_array_equal(np.asarray(actual_max), np.asarray(x_max))

  @parameterized.named_parameters(
      ("inverted_feistel_unstable", False),
      ("inverted_feistel_stable", True),
  )
  def test_1m_inverted_feistel_adversarial_exact(self, is_stable: bool):
    """Crafts a 1M input that inverts Pass 0 striping + Feistel permutation."""
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")

    # Trace index positions `0..1M-1` through the exact striping + Feistel map
    # used in `sort_1m_in_vmem` so batches `0..31` receive 100% small values
    # and batches `32..63` receive 100% large values (maximum 64-tile skew).
    @jax.jit
    def _build_stratum_blocks(s_idx):
      rows_8 = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
      base = s_idx * jnp.int32(65536)
      tiles = [
          transpose_planar_sort.scramble_16k_tile_columns(
              (
                  base
                  + jnp.int32(t * 16384)
                  + jnp.arange(16384, dtype=jnp.int32).reshape((128, 128))
              ),
              s_idx,
              t,
          )
          for t in range(4)
      ]
      stratum_64k = jnp.concatenate(tiles, axis=0)
      out_blocks = []
      for group_quad in range(2):
        group_base = group_quad * 4
        shifted = []
        for octant in range(8):
          q_slice = stratum_64k[
              (octant * 8 + group_base) * 8 : (octant * 8 + group_base + 4) * 8,
              :,
          ]
          perm_r = (rows_8 + jnp.int32(octant) + s_idx) & jnp.int32(7)
          shifted.append([
              jnp.take_along_axis(
                  q_slice[j * 8 : (j + 1) * 8, :], perm_r, axis=0
              )
              for j in range(4)
          ])
        for j in range(4):
          tr = transpose_planar_sort.transpose_8x8_sublanes(
              [shifted[octant][j] for octant in range(8)]
          )
          out_blocks.extend(tr)
      return jnp.stack(out_blocks, axis=0)

    striped_np = np.asarray(
        jax.vmap(_build_stratum_blocks)(jnp.arange(16, dtype=jnp.int32))
    )
    feistel_table = np.asarray(
        jax.jit(
            lambda: jnp.stack(
                [
                    transpose_planar_sort.feistel_permute_64(
                        jnp.arange(64, dtype=jnp.int32), s
                    )
                    for s in range(16)
                ],
                axis=0,
            )
        )()
    )

    adv = np.empty((1_048_576,), dtype=np.float32)
    neg_zero = np.uint32(0x80000000).view(np.float32)
    for batch in range(64):
      is_low = batch < 32
      for s in range(16):
        blk = int(feistel_table[s, batch])
        orig_indices = striped_np[s, blk].reshape(-1)
        if is_stable:
          # Mix +0.0 (low batches) and -0.0 (high batches) with -1.0 / +1.0 to
          # stress both full-distance tile migration and arrival-order tags.
          vals = np.where(
              (orig_indices & 1) == 0,
              np.float32(0.0) if is_low else neg_zero,
              np.float32(-1.0) if is_low else np.float32(1.0),
          )
        else:
          vals = np.float32(-1.0 if is_low else 1.0)
        adv[orig_indices] = vals

    x = jnp.asarray(adv)
    actual = transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x, is_stable=is_stable
    )
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    self.assertEqual(
        int(
            test_utils.count_mismatches_on_device(
                actual, expected, check_bits=is_stable
            )
        ),
        0,
    )

  @parameterized.named_parameters(
      ("b48_n64_stable", 48, 64, True),
      ("b130_n64_stable", 130, 64, True),
      ("b32_n128_unstable", 32, 128, False),
      ("b32_n128_stable", 32, 128, True),
  )
  def test_batched_rows_128_special_floats_and_shapes(
      self, batch_size: int, n: int, is_stable: bool
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x = test_utils.make_special_float_input(
        batch_size * n, dtype=jnp.float32, seed=141
    ).reshape((batch_size, n))
    actual = transpose_planar_sort.pallas_batched_sort_rows_128_vmem(
        x, is_stable=is_stable
    )
    expected = test_utils.reference_exact_sort(
        x, dimension=-1, is_stable=is_stable
    )
    test_utils.assert_sorted_matches_xla(actual, expected, is_stable=is_stable)

  def test_8x128_rows_and_vmap_with_flag(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    x_8x128 = test_utils.make_special_float_input(
        1024, dtype=jnp.float32, seed=151
    ).reshape((8, 128))
    actual_8 = transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x_8x128, dimension=1, is_stable=True
    )
    expected_8 = test_utils.reference_exact_sort(
        x_8x128, dimension=1, is_stable=True
    )
    test_utils.assert_sorted_matches_xla(actual_8, expected_8, is_stable=True)

    # Verify vmap over `pallas_transpose_planar_sort_vmem_with_flag` works on
    # multi-tile VMEM shapes across batch sizes (used by
    # `PallasMosaicTpuVmemSort`).
    sort_with_flag = (
        transpose_planar_sort.pallas_transpose_planar_sort_vmem_with_flag
    )
    for batch_size, row_len in ((4, 20000), (6, 20000), (16, 12800)):
      x_batched = test_utils.make_duplicate_input(
          (batch_size, row_len), dtype=jnp.float32, seed=152 + batch_size
      )
      out_b, flags = jax.jit(
          jax.vmap(lambda r: sort_with_flag(r, is_stable=True))
      )(x_batched)
      self.assertEqual(flags.shape, (batch_size, 8, 128))
      self.assertFalse(bool(jnp.any(flags != jnp.int32(0))))
      expected_b = jax.lax.sort(x_batched, dimension=-1, is_stable=True)
      test_utils.assert_sorted_matches_xla(out_b, expected_b, is_stable=True)

    # Inject a single subnormal into row 2 of a 6-row batch and confirm only
    # row 2 raises the special-float mask.
    sub_f32 = jax.lax.bitcast_convert_type(jnp.uint32(0x00000001), jnp.float32)
    x_dirty = test_utils.make_duplicate_input(
        (6, 20000), dtype=jnp.float32, seed=159
    ).at[2, 123].set(sub_f32)
    _, dirty_flags = jax.jit(
        jax.vmap(lambda r: sort_with_flag(r, is_stable=True))
    )(x_dirty)
    row_has_special = np.asarray(jnp.any(dirty_flags != 0, axis=(1, 2)))
    np.testing.assert_array_equal(
        row_has_special, np.array([False, False, True, False, False, False])
    )


if __name__ == "__main__":
  absltest.main()
