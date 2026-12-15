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
"""Unit tests and XProf benchmarks for HBM Sample Sort (`128` to `64M`)."""

import gc
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.sorting import hbm_leaf_pass
from tokamax._src.ops.experimental.sorting import hbm_partition
from tokamax._src.ops.experimental.sorting import hbm_pivots
from tokamax._src.ops.experimental.sorting import hbm_sample_sort
from tokamax._src.ops.experimental.sorting import test_utils
from tokamax._src.ops.experimental.sorting import vmem_utils


def _count_f32_lex_buckets_np(
    arr_1d: np.ndarray,
    p_keys: np.ndarray,
    p_ranks: np.ndarray,
    *,
    scale_rank_by_16: bool,
) -> list[int]:
  """Counts elements per `(key, rank)` bucket independently on the host."""
  u32 = arr_1d.view(np.uint32)
  abs_u = u32 & np.uint32(0x7FFFFFFF)
  canon = np.where(abs_u > np.uint32(0x7F800000), np.uint32(0x7FC00000), u32)
  canon = np.where(canon == np.uint32(0x80000000), np.uint32(0), canon)
  is_neg = (canon & np.uint32(0x80000000)) != np.uint32(0)
  keys = np.where(is_neg, ~canon ^ np.uint32(0x80000000), canon).view(np.int32)
  idx = np.arange(arr_1d.size, dtype=np.int64)
  ranks = (idx >> 4) if scale_rank_by_16 else idx
  counts = []
  prev_cum = 0
  for pk, pr in zip(p_keys, p_ranks, strict=True):
    cum = int(
        np.sum((keys < int(pk)) | ((keys == int(pk)) & (ranks <= int(pr))))
    )
    counts.append(cum - prev_cum)
    prev_cum = cum
  counts.append(int(arr_1d.size) - prev_cum)
  return counts


def _hbm_adversarial_cases():
  cases = []
  n_unaligned_4m = 4_194_304 - 13579
  for pattern in test_utils.ADVERSARIAL_PATTERNS:
    for dtype, dname in ((jnp.float32, "f32"), (jnp.int32, "i32")):
      for is_stable in (False, True):
        mode = "stable" if is_stable else "unstable"
        cases.append((
            f"{pattern}_4m_unaligned_{dname}_{mode}",
            n_unaligned_4m,
            pattern,
            dtype,
            is_stable,
        ))
  for pattern in ("block_duplicates", "all_equal", "periodic_8192", "extremes"):
    for is_stable in (False, True):
      cases.append((
          f"{pattern}_16m_f32_{'stable' if is_stable else 'unstable'}",
          16_777_216,
          pattern,
          jnp.float32,
          is_stable,
      ))
  return cases


class HbmSampleSortTest(parameterized.TestCase):

  def tearDown(self):
    super().tearDown()
    gc.collect()

  def test_fold_and_for_each_set_bit_visit_ascending_indices(self):
    mask = jnp.uint32((1 << 0) | (1 << 5) | (1 << 19) | (1 << 31))
    init_out = jnp.full((4,), -1, dtype=jnp.int32)
    out, cnt = hbm_partition.fold_set_bits(
        mask,
        (init_out, jnp.int32(0)),
        lambda bit_idx, state: (
            state[0].at[state[1]].set(bit_idx),
            state[1] + 1,
        ),
    )
    hbm_partition.for_each_set_bit(mask, lambda idx: None)
    self.assertEqual(int(cnt), 4)
    np.testing.assert_array_equal(
        np.asarray(out), np.array([0, 5, 19, 31], dtype=np.int32)
    )

  def test_append_chunk_to_paged_ring_reconstructs_stream(self):
    source = np.arange(10_000, 14_096, dtype=np.int32).reshape((32, 128))
    chunk_specs = [(0, 1), (13, 17), (500, 600), (1020, 1024), (2050, 700)]
    expected = []
    emitted_pages = []
    partial = jnp.zeros((8, 128), dtype=jnp.int32)
    fill = jnp.int32(0)

    for start_idx, length in chunk_specs:
      expected.extend(source.reshape(-1)[start_idx : start_idx + length])
      p0 = start_idx // 1024
      pair = jnp.asarray(source[p0 * 8 : (p0 + 2) * 8, :])
      partial, completed, fill, emitted = (
          hbm_partition.append_chunk_to_paged_ring(
              pair, start_idx, length, partial, fill
          )
      )
      if bool(emitted):
        emitted_pages.append(np.asarray(completed).reshape(-1))

    rem = int(fill)
    reconstructed = np.concatenate(
        emitted_pages + [np.asarray(partial).reshape(-1)[:rem]]
    )
    np.testing.assert_array_equal(
        reconstructed, np.asarray(expected, dtype=np.int32)
    )

  def test_decompose_aligned_dma_tiers_conserves_pages(self):
    for can_256kb, can_64kb in ((True, True), (False, True), (False, False)):
      for full_blks in (0, 1, 15, 16, 17, 63, 64, 85, 1024):
        n256, n64_tot, n64_only, n4_only, rem_start = (
            hbm_leaf_pass.decompose_aligned_dma_tiers(
                full_blks, can_256kb=can_256kb, can_64kb=can_64kb
            )
        )
        self.assertEqual(
            int(n256) * 64 + int(n64_only) * 16 + int(n4_only), full_blks
        )
        self.assertEqual(int(rem_start) + int(n4_only), full_blks)
        self.assertEqual(int(n64_tot), int(n256) * 4 + int(n64_only))
        if not can_256kb:
          self.assertEqual(int(n256), 0)
        if not can_64kb:
          self.assertEqual(int(n64_only), 0)

  def test_shift_and_stitch_pages_matches_1d_concatenation(self):
    # Stitch a 317-element prefix with a 5,300-element sorted bucket (1 quad +
    # 2 single pages) and verify the flattened 1D stream matches concatenation.
    rem_shift = 317
    prefix = np.arange(1, rem_shift + 1, dtype=np.int32)
    carry = np.pad(prefix, (0, 1024 - rem_shift)).reshape((8, 128))
    bucket = np.arange(10_000, 15_300, dtype=np.int32)
    num_blks = (bucket.size + 1023) // 1024  # 6 pages (1 quad + 2 single)
    padded_bucket = np.pad(bucket, (0, num_blks * 1024 - bucket.size)).reshape(
        (num_blks * 8, 128)
    )

    quad_out, carry_q = hbm_leaf_pass.shift_and_stitch_quad_pages(
        jnp.asarray(padded_bucket[:32, :]), jnp.asarray(carry), rem_shift
    )
    out_pages = [np.asarray(quad_out).reshape(-1)]
    cur_carry = carry_q
    for b_i in range(4, num_blks):
      page_out, cur_carry = hbm_leaf_pass.shift_and_stitch_single_page(
          jnp.asarray(padded_bucket[b_i * 8 : (b_i + 1) * 8, :]),
          cur_carry,
          rem_shift,
      )
      out_pages.append(np.asarray(page_out).reshape(-1))
    out_pages.append(np.asarray(cur_carry).reshape(-1))

    stitched = np.concatenate(out_pages)[: rem_shift + bucket.size]
    expected = np.concatenate([prefix, bucket])
    np.testing.assert_array_equal(stitched, expected)

  def test_two_level_min_size_guard_and_overflow_check(self):
    with self.assertRaisesRegex(ValueError, "requires at least"):
      hbm_sample_sort.sort_two_level_super_cascade(
          jnp.arange(1024, dtype=jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "super_cap_elems"):
      jax.eval_shape(
          hbm_sample_sort.sort_two_level_super_cascade,
          jax.ShapeDtypeStruct((1_500_000,), jnp.float32),
      )
    # On 20 MiB VMEM, 25B elements exceed fine-bucket capacity per super-bucket.
    with mock.patch.object(
        hbm_pivots, "get_vmem_limit_bytes", return_value=20 * 1024 * 1024
    ):
      self.assertLess(
          hbm_sample_sort.max_hbm_sort_elems_for_vmem(), 25_000_000_000
      )
      with self.assertRaisesRegex(NotImplementedError, "supports at most"):
        jax.eval_shape(
            hbm_sample_sort.sort_two_level_super_cascade,
            jax.ShapeDtypeStruct((25_000_000_000,), jnp.float32),
        )
    # On 48 MiB VMEM, full 32B remains supported.
    with mock.patch.object(
        hbm_pivots, "get_vmem_limit_bytes", return_value=48 * 1024 * 1024
    ):
      self.assertEqual(
          hbm_sample_sort.max_hbm_sort_elems_for_vmem(),
          hbm_pivots.MAX_SUPER_CASCADE_ELEMS,
      )

    # Verify `_select_l2_sample_pages` keeps monotonic worst-case bucket size
    # below `BUCKET_CAP_ELEMS` across both small and large VMEM budgets.
    for vmem_mib in (20, 22, 24, 30, 48):
      with mock.patch.object(
          hbm_pivots,
          "get_vmem_limit_bytes",
          return_value=vmem_mib * 1024 * 1024,
      ):
        max_n = hbm_sample_sort.max_hbm_sort_elems_for_vmem()
        g_cap = min(
            hbm_pivots.SUB_MAX_COARSE_GROUPS,
            hbm_sample_sort._max_cascaded_coarse_groups_for_vmem(),
        )
        blocks = (max_n + hbm_pivots.PAGE_ELEMS - 1) // hbm_pivots.PAGE_ELEMS
        super_cap = (
            (blocks // hbm_pivots.SUPER_IN_OUT) // hbm_pivots.SUPER_MACRO_PAGES
        ) * (hbm_pivots.SUPER_MACRO_PAGES * hbm_pivots.PAGE_ELEMS)
        fine_buckets = g_cap * hbm_pivots.FINE_BUCKETS_PER_GROUP
        pages = hbm_sample_sort._select_l2_sample_pages(super_cap, fine_buckets)
        strata = pages * hbm_pivots.PAGE_ROWS
        m_sorted = max_n / 32 + 2 * max_n / 2048
        worst_desc = (
            m_sorted / fine_buckets
            + 2 * m_sorted / strata
            + 2 * hbm_pivots.TILE_ELEMS
        )
        self.assertLessEqual(worst_desc, hbm_pivots.BUCKET_CAP_ELEMS)

    arr = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    ok = hbm_sample_sort._check_overflow_or_raise(
        jnp.bool_(False), arr, n_elems=3
    )
    np.testing.assert_array_equal(np.asarray(ok), np.asarray(arr))

    with self.assertRaisesRegex(Exception, "bucket capacity overflowed"):
      try:
        jax.jit(
            lambda ovf, a: hbm_sample_sort._check_overflow_or_raise(ovf, a, 3)
        )(jnp.bool_(True), arr)
      finally:
        jax.effects_barrier()
    jax.effects_barrier()

  def test_cascaded_bucket_pass1_preserves_elements_and_bounds(self):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU kernel test requires TPU backend.")
    n_elems = 40_000
    num_coarse = 2
    num_fine = num_coarse * hbm_pivots.FINE_BUCKETS_PER_GROUP
    x = test_utils.make_duplicate_input((n_elems,), dtype=jnp.int32, seed=9)
    num_tiles = (n_elems + 16_383) // 16_384
    x_2d = jnp.pad(
        x,
        (0, num_tiles * 16_384 - n_elems),
        constant_values=vmem_utils.PAD_I32,
    ).reshape((num_tiles * 128, 128))
    slice_info = jnp.array([[0, 0, n_elems, 0]], dtype=jnp.int32)

    pivots_2d = hbm_pivots.extract_cascaded_pivots(
        x_2d,
        None,
        slice_info,
        num_coarse_groups=num_coarse,
        num_sample_pages=16,
    )
    buckets_hbm, fine_state = hbm_partition.run_cascaded_bucket_pass1(
        x_2d,
        None,
        pivots_2d,
        None,
        slice_info,
        num_coarse_groups=num_coarse,
        is_stable=True,
    )
    counts = np.asarray(fine_state[hbm_pivots.STATE_ELEM_COUNT, :num_fine])
    self.assertEqual(int(np.sum(counts)), n_elems)

    piv_np = np.asarray(pivots_2d)
    gathered = []
    for u in range(num_fine):
      cnt_u = int(counts[u])
      if cnt_u == 0:
        continue
      g, k = divmod(u, 32)
      b_row = u * hbm_pivots.BUCKET_CAP_ROWS
      rows_u = (cnt_u + 127) // 128
      vals_u = np.asarray(buckets_hbm[b_row : b_row + rows_u, :]).reshape(-1)[
          :cnt_u
      ]
      gathered.append(vals_u)
      if u < num_fine - 1:
        ub_key = int(piv_np[(2 + 2 * g) * 8, k])
        self.assertLessEqual(int(np.max(vals_u)), ub_key)
      if u > 0:
        pg, pk = divmod(u - 1, 32)
        lb_key = int(piv_np[(2 + 2 * pg) * 8, pk])
        self.assertGreaterEqual(int(np.min(vals_u)), lb_key)

    np.testing.assert_array_equal(
        np.sort(np.concatenate(gathered)), np.sort(np.asarray(x))
    )

  @parameterized.named_parameters(
      ("unaligned_non_page_tail", 140_005),
      ("page_aligned_sub_tile_tail", 131_072 + 3072),
  )
  def test_cascaded_bucket_pass1_zero_copy_tail_preserves_elements(
      self, n_elems: int
  ):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU kernel test requires TPU backend.")
    num_coarse = 2
    num_fine = num_coarse * hbm_pivots.FINE_BUCKETS_PER_GROUP
    x = test_utils.make_duplicate_input((n_elems,), dtype=jnp.int32, seed=29)
    x_2d, tail_tile_2d, dma_tail_from_hbm = (
        hbm_sample_sort._prepare_hbm_2d_view_and_tail(x)
    )
    slice_info = jnp.array([[0, 0, n_elems, 0]], dtype=jnp.int32)
    pivots_2d = hbm_pivots.extract_cascaded_pivots(
        x_2d,
        None,
        slice_info,
        num_coarse_groups=num_coarse,
        n_elems_static=n_elems,
    )
    buckets_hbm, fine_state = hbm_partition.run_cascaded_bucket_pass1(
        x_2d,
        None,
        pivots_2d,
        None,
        slice_info,
        num_coarse_groups=num_coarse,
        is_stable=True,
        n_elems_static=n_elems,
        tail_tile_2d=tail_tile_2d,
        dma_tail_from_hbm=dma_tail_from_hbm,
    )
    counts = np.asarray(fine_state[hbm_pivots.STATE_ELEM_COUNT, :num_fine])
    self.assertEqual(int(np.sum(counts)), n_elems)
    gathered = []
    for u in range(num_fine):
      cnt_u = int(counts[u])
      if cnt_u == 0:
        continue
      b_row = u * hbm_pivots.BUCKET_CAP_ROWS
      rows_u = (cnt_u + 127) // 128
      vals_u = np.asarray(buckets_hbm[b_row : b_row + rows_u, :]).reshape(-1)[
          :cnt_u
      ]
      gathered.append(vals_u)
    np.testing.assert_array_equal(
        np.sort(np.concatenate(gathered)), np.sort(np.asarray(x))
    )

  def test_direct_bucket_pass1_preserves_elements_and_bounds(self):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU kernel test requires TPU backend.")
    n_elems = 150_000
    num_fine = 12
    x = test_utils.make_duplicate_input((n_elems,), dtype=jnp.int32, seed=17)
    num_tiles = (n_elems + 16_383) // 16_384
    x_2d = jnp.pad(
        x,
        (0, num_tiles * 16_384 - n_elems),
        constant_values=vmem_utils.PAD_I32,
    ).reshape((num_tiles * 128, 128))

    pivots_2d = hbm_pivots.extract_flat_pivots(
        x_2d, n_elems, num_buckets=num_fine, max_sample_rows=256
    )
    buckets_hbm, fine_state = hbm_partition.run_direct_bucket_pass1(
        x_2d,
        pivots_2d,
        n_elems,
        num_fine_buckets=num_fine,
        is_stable=True,
    )
    counts = np.asarray(fine_state[hbm_pivots.STATE_ELEM_COUNT, :num_fine])
    self.assertEqual(int(np.sum(counts)), n_elems)

    piv_np = np.asarray(pivots_2d)
    gathered = []
    for u in range(num_fine):
      cnt_u = int(counts[u])
      if cnt_u == 0:
        continue
      b_row = u * hbm_pivots.BUCKET_CAP_ROWS
      rows_u = (cnt_u + 127) // 128
      vals_u = np.asarray(buckets_hbm[b_row : b_row + rows_u, :]).reshape(-1)[
          :cnt_u
      ]
      gathered.append(vals_u)
      if u < num_fine - 1:
        self.assertLessEqual(int(np.max(vals_u)), int(piv_np[0, u]))
      if u > 0:
        self.assertGreaterEqual(int(np.min(vals_u)), int(piv_np[0, u - 1]))

    np.testing.assert_array_equal(
        np.sort(np.concatenate(gathered)), np.sort(np.asarray(x))
    )

  @parameterized.named_parameters(
      ("mixed_unaligned_and_empty", [0, 37, 1025, 0, 20_000, 511]),
      ("multi_tiny_buckets_straddle_seam", [300, 100, 100, 2000]),
      ("core1_fits_inside_seam_page", [1300, 0, 200, 150]),
      ("exact_page_seam_boundary", [1024, 1024, 500, 700]),
      ("empty_first_half", [0, 0, 500, 1500]),
      ("empty_second_half", [1500, 500, 0, 0]),
  )
  def test_bucket_leaf_pass2_stitches_unaligned_and_empty_buckets(
      self, bucket_sizes: list[int]
  ):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU kernel test requires TPU backend.")
    num_fine = len(bucket_sizes)
    total_elems = sum(bucket_sizes)
    rng = np.random.default_rng(123)

    buckets_np = np.full(
        (num_fine * hbm_pivots.BUCKET_CAP_ROWS, 128),
        vmem_utils.PAD_I32,
        dtype=np.int32,
    )
    expected_parts = []
    for u, cnt_u in enumerate(bucket_sizes):
      if cnt_u == 0:
        continue
      lo, hi = u * 100_000, (u + 1) * 100_000 - 1
      vals = rng.integers(lo, hi, size=cnt_u, dtype=np.int32)
      expected_parts.append(np.sort(vals))
      rows_u = (cnt_u + 127) // 128
      padded_vals = np.pad(
          vals,
          (0, rows_u * 128 - cnt_u),
          constant_values=vmem_utils.PAD_I32,
      ).reshape((rows_u, 128))
      base_r = u * hbm_pivots.BUCKET_CAP_ROWS
      buckets_np[base_r : base_r + rows_u, :] = padded_vals

    fine_state_np = np.zeros((4, num_fine), dtype=np.int32)
    fine_state_np[hbm_pivots.STATE_ELEM_COUNT, :] = bucket_sizes
    out_pages = (total_elems + 1023) // 1024
    out_2d, _, _ = hbm_leaf_pass.run_bucket_leaf_pass2(
        jnp.asarray(buckets_np),
        jnp.asarray(fine_state_np),
        num_fine_buckets=num_fine,
        is_stable=False,
        out_rows=out_pages * 8,
    )
    actual = np.asarray(out_2d).reshape(-1)[:total_elems]
    np.testing.assert_array_equal(actual, np.concatenate(expected_parts))

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_64M)
  )
  def test_hbm_sample_sort_unstable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU benchmark requires TPU backend.")
    test_utils.verify_and_benchmark_sort(
        hbm_sample_sort.hbm_sample_sort,
        base_size,
        dtype=jnp.float32,
        is_stable=False,
        op_regex=None,
        iterations=3,
        benchmark_baseline=True,
    )

  @parameterized.named_parameters(
      test_utils.size_test_cases(test_utils.SIZES_UP_TO_64M)
  )
  def test_hbm_sample_sort_stable(self, base_size: int):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU benchmark requires TPU backend.")
    test_utils.verify_and_benchmark_sort(
        hbm_sample_sort.hbm_sample_sort,
        base_size,
        dtype=jnp.float32,
        is_stable=True,
        op_regex=None,
        iterations=3,
        benchmark_baseline=True,
    )

  @parameterized.named_parameters(
      ("n_4m_nonpow2_unstable", 4194304 - 13579, False, jnp.float32),
      ("n_4m_nonpow2_stable", 4194304 - 13579, True, jnp.float32),
      ("n_4m_int32_unstable", 4194304, False, jnp.int32),
      ("n_4m_int32_stable", 4194304, True, jnp.int32),
  )
  def test_hbm_sample_sort_special_cases(
      self,
      n_elems: int,
      is_stable: bool,
      dtype: jnp.dtype,
  ):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU test requires TPU backend.")
    x = (
        test_utils.make_duplicate_input((n_elems,), dtype=dtype, seed=42)
        if is_stable
        else test_utils.make_random_input((n_elems,), dtype=dtype, seed=42)
    )
    actual = hbm_sample_sort.hbm_sample_sort(
        x, dimension=-1, is_stable=is_stable
    )
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    mismatches = int(
        test_utils.count_mismatches_on_device(
            actual, expected, check_bits=is_stable
        )
    )
    self.assertEqual(mismatches, 0)

  @parameterized.named_parameters(*_hbm_adversarial_cases())
  def test_hbm_sample_sort_adversarial_distributions(
      self,
      n_elems: int,
      pattern: str,
      dtype: jnp.dtype,
      is_stable: bool,
  ):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU test requires TPU backend.")
    x = test_utils.make_adversarial_input(
        n_elems, pattern, dtype=dtype, seed=202
    )
    actual = hbm_sample_sort.hbm_sample_sort(
        x, dimension=-1, is_stable=is_stable
    )
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    mismatches = int(
        test_utils.count_mismatches_on_device(
            actual, expected, check_bits=is_stable
        )
    )
    self.assertEqual(mismatches, 0)

  @parameterized.named_parameters(
      (
          "cascade_64m_nonpow2_unstable",
          67108864 - 13579,
          False,
          jnp.float32,
          "random",
      ),
      (
          "cascade_64m_nonpow2_stable",
          67108864 - 13579,
          True,
          jnp.float32,
          "duplicate",
      ),
      (
          "cascade_16m_block_dup_unstable",
          16777216,
          False,
          jnp.float32,
          "block_duplicates",
      ),
      (
          "cascade_16m_block_dup_stable",
          16777216,
          True,
          jnp.float32,
          "block_duplicates",
      ),
      (
          "cascade_16m_extremes_f32_stable",
          16777216,
          True,
          jnp.float32,
          "extremes",
      ),
      (
          "cascade_16m_extremes_i32_stable",
          16777216,
          True,
          jnp.int32,
          "extremes",
      ),
  )
  def test_super_bucket_cascade_correctness(
      self, n_elems: int, is_stable: bool, dtype: jnp.dtype, pattern: str
  ):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU test requires TPU backend.")
    if pattern in ("extremes", "block_duplicates"):
      x = test_utils.make_adversarial_input(
          n_elems, pattern, dtype=dtype, seed=79
      )
    else:
      aligned_n = ((n_elems + 16383) // 16384) * 16384
      if pattern == "duplicate":
        x_full = test_utils.make_duplicate_input(
            (aligned_n,), dtype=dtype, seed=77
        )
      else:
        x_full = test_utils.make_random_input(
            (aligned_n,), dtype=dtype, seed=77
        )
      x = x_full[:n_elems]
    actual = hbm_sample_sort.sort_two_level_super_cascade(
        x, is_stable=is_stable
    )
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    mismatches = int(
        test_utils.count_mismatches_on_device(
            actual, expected, check_bits=is_stable
        )
    )
    self.assertEqual(mismatches, 0)

  def test_hbm_guards_alignment_and_macro_selection(self):
    # Test all three `_prepare_hbm_2d_view_and_tail` alignment regimes.
    x_page = jnp.arange(16384 + 2048, dtype=jnp.float32)
    x2d_p, tail_p, dma_p = hbm_sample_sort._prepare_hbm_2d_view_and_tail(x_page)
    self.assertTrue(dma_p)
    self.assertIsNone(tail_p)
    self.assertEqual(x2d_p.shape, ((16384 + 2048) // 128, 128))

    x_row = jnp.arange(16384 + 256, dtype=jnp.float32)
    x2d_r, tail_r, dma_r = hbm_sample_sort._prepare_hbm_2d_view_and_tail(x_row)
    self.assertFalse(dma_r)
    self.assertIsNotNone(tail_r)
    self.assertEqual(tail_r.shape, (128, 128))
    self.assertEqual(x2d_r.shape, ((16384 + 256) // 128, 128))

    x_unaligned = jnp.arange(16384 + 13, dtype=jnp.float32)
    x2d_u, tail_u, dma_u = hbm_sample_sort._prepare_hbm_2d_view_and_tail(
        x_unaligned
    )
    self.assertFalse(dma_u)
    self.assertIsNotNone(tail_u)
    self.assertEqual(tail_u.shape, (128, 128))
    self.assertEqual(x2d_u.shape, (128, 128))

    # `_select_cascaded_macro_pages` picks 8 on 48 MiB VMEM and 4 on 20 MiB.
    with mock.patch.object(
        hbm_pivots, "get_vmem_limit_bytes", return_value=48 * 1024 * 1024
    ):
      self.assertEqual(hbm_partition._select_cascaded_macro_pages(4, 128), 8)
    with mock.patch.object(
        hbm_pivots, "get_vmem_limit_bytes", return_value=20 * 1024 * 1024
    ):
      self.assertEqual(hbm_partition._select_cascaded_macro_pages(36, 1152), 4)

    # Dtype, ndim, VMEM, coarse-group, and Pass-2 shape guards.
    with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
      hbm_sample_sort.hbm_sample_sort(jnp.zeros((16,), dtype=jnp.bfloat16))
    with self.assertRaisesRegex(ValueError, "Unsupported shape"):
      hbm_sample_sort.hbm_sample_sort(
          jnp.zeros((2, 2_000_000), dtype=jnp.float32)
      )
    with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
      hbm_sample_sort.sort_two_level_super_cascade(
          jnp.zeros((16,), dtype=jnp.float16)
      )
    with self.assertRaisesRegex(ValueError, "1D input"):
      hbm_sample_sort.sort_two_level_super_cascade(
          jnp.zeros((2, 16), dtype=jnp.float32)
      )
    with mock.patch.object(
        hbm_pivots, "get_vmem_limit_bytes", return_value=14 * 1024 * 1024
    ):
      with self.assertRaisesRegex(NotImplementedError, "usable VMEM"):
        hbm_sample_sort.sort_two_level_super_cascade(
            jnp.zeros((16,), dtype=jnp.float32)
        )
    with self.assertRaisesRegex(ValueError, "1 <= num_coarse_groups <= 64"):
      hbm_partition.run_cascaded_bucket_pass1(
          jnp.zeros((128, 128), dtype=jnp.float32),
          None,
          jnp.zeros((16, 128), dtype=jnp.int32),
          None,
          jnp.zeros((1, 4), dtype=jnp.int32),
          num_coarse_groups=65,
          is_stable=False,
      )
    with self.assertRaisesRegex(ValueError, "dma_tail_from_hbm"):
      hbm_partition.run_cascaded_bucket_pass1(
          jnp.zeros((128, 128), dtype=jnp.float32),
          None,
          jnp.zeros((48, 128), dtype=jnp.int32),
          None,
          jnp.zeros((1, 4), dtype=jnp.int32),
          num_coarse_groups=2,
          is_stable=False,
          n_elems_static=1025,
          dma_tail_from_hbm=True,
      )
    with self.assertRaisesRegex(ValueError, "num_fine_buckets"):
      hbm_leaf_pass.run_bucket_leaf_pass2(
          jnp.zeros((8192, 128), dtype=jnp.float32),
          jnp.zeros((4, 1), dtype=jnp.int32),
          num_fine_buckets=0,
          is_stable=False,
          out_rows=8,
      )
    with self.assertRaisesRegex(ValueError, "target_out_rows"):
      hbm_leaf_pass.run_bucket_leaf_pass2(
          jnp.zeros((8192, 128), dtype=jnp.float32),
          jnp.zeros((4, 1), dtype=jnp.int32),
          num_fine_buckets=1,
          is_stable=False,
          out_rows=4,
      )

  @parameterized.named_parameters(
      ("single_level_pivot_killer_unstable", False, False, False),
      ("single_level_pivot_killer_stable", False, True, False),
      ("two_level_pivot_killer_unstable", True, False, False),
      ("two_level_pivot_killer_stable", True, True, False),
      ("two_level_pivot_killer_and_special_stable", True, True, True),
  )
  def test_pass0_pivot_killer_adversarial_recovery(
      self, use_two_level: bool, is_stable: bool, inject_special: bool
  ):
    """Forces Pass 0 bucket overflow and verifies exact zero-HBM recovery."""
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    neg_zero = np.uint32(0x80000000).view(np.float32)
    if not use_two_level:
      # Craft 4M input where every sampled row (`gather_stratified_rows_1level`)
      # is `0.0`, while unsampled rows alternate `-0.0` / `+1.0`, forcing
      # bucket overflow on Pass 1 -> exact fallback.
      n_elems = 4_194_304
      num_rows = n_elems // 128
      i = np.arange(2048, dtype=np.int64)
      r_lo = (i * num_rows) >> 11
      span_r = np.maximum(1, (((i + 1) * num_rows) >> 11) - r_lo)
      u_hash = (i.astype(np.uint32) * np.uint32(0x9E3779B9)) >> np.uint32(16)
      sampled_rows = np.minimum(r_lo + (u_hash % span_r), num_rows - 1)
      arr = np.ones((num_rows, 128), dtype=np.float32)
      arr[num_rows // 2 :, 0] = neg_zero
      arr[sampled_rows, :] = np.float32(0.0)
      flat_arr = arr.reshape(-1)
      x = jnp.asarray(flat_arr)
      raw_buckets = (
          n_elems + hbm_pivots.TARGET_BUCKET_ELEMS - 1
      ) // hbm_pivots.TARGET_BUCKET_ELEMS
      num_fine = max(4, ((raw_buckets + 3) // 4) * 4)
      init_piv = np.asarray(
          hbm_pivots.extract_flat_pivots(
              x.reshape((num_rows, 128)), n_elems, num_buckets=num_fine
          )
      )
      init_counts = _count_f32_lex_buckets_np(
          flat_arr,
          init_piv[0, : num_fine - 1],
          init_piv[8, : num_fine - 1],
          scale_rank_by_16=False,
      )
      self.assertEqual(sum(init_counts), n_elems)
      self.assertGreater(max(init_counts), hbm_pivots.BUCKET_CAP_ELEMS)
      actual = hbm_sample_sort.hbm_sample_sort(x, is_stable=is_stable)
    else:
      # Craft 16M input where every page sampled by `extract_super_pivots`
      # (`num_sample_pages=2048`) is `0.0`, while unsampled pages hold `+1.0`
      # (and `-0.0` in the second half), forcing `super_overflow=True` ->
      # zero-HBM `find_exact_flat_pivots` retry!
      n_elems = 16_777_216
      num_pages = n_elems // 1024
      p_i = np.arange(2048, dtype=np.int64)
      p_lo = (p_i * num_pages) >> 11
      span_p = np.maximum(1, (((p_i + 1) * num_pages) >> 11) - p_lo)
      u_hash = p_i.astype(np.uint32) * np.uint32(0x27D4EB2D)
      h_p = ((u_hash ^ (u_hash >> np.uint32(15))) & np.uint32(0xFFFF)).astype(
          np.int64
      )
      sampled_pages = np.minimum(p_lo + (h_p % span_p), num_pages - 1)
      arr = np.ones((num_pages, 1024), dtype=np.float32)
      arr[num_pages // 2 :, :8] = neg_zero
      arr[sampled_pages, :] = np.float32(0.0)
      if inject_special:
        # Also inject subnormals and non-canonical NaNs on unsampled pages to
        # trigger BOTH raw-key retry AND exact-pivot retry in `_l1_body`.
        arr[1, 0] = np.uint32(0x80000001).view(np.float32)
        arr[1, 1] = np.uint32(0x7FC01234).view(np.float32)
      flat_arr = arr.reshape(-1)
      x = jnp.asarray(flat_arr)
      x_2d = x.reshape((num_pages * 8, 128))
      num_super = hbm_pivots.SUPER_BUCKETS
      super_cap_blocks = (
          (num_pages // hbm_pivots.SUPER_IN_OUT) // hbm_pivots.SUPER_MACRO_PAGES
      ) * hbm_pivots.SUPER_MACRO_PAGES
      super_cap_elems = super_cap_blocks * hbm_pivots.PAGE_ELEMS
      init_piv = np.asarray(
          hbm_pivots.extract_super_pivots(
              x_2d, n_elems, num_super=num_super, num_sample_pages=2048
          )
      )
      init_counts = _count_f32_lex_buckets_np(
          flat_arr,
          init_piv[0, : num_super - 1],
          init_piv[8, : num_super - 1],
          scale_rank_by_16=True,
      )
      self.assertEqual(sum(init_counts), n_elems)
      self.assertGreater(max(init_counts), super_cap_elems)
      exact_piv = np.asarray(
          hbm_pivots.find_exact_flat_pivots(
              x_2d,
              None,
              jnp.array([[0, 0, n_elems, 0]], dtype=jnp.int32),
              num_buckets=num_super,
              use_scaled_rank=True,
              n_elems_static=n_elems,
              dma_tail_from_hbm=True,
          )
      )
      exact_counts = _count_f32_lex_buckets_np(
          flat_arr,
          exact_piv[0, : num_super - 1],
          exact_piv[8, : num_super - 1],
          scale_rank_by_16=True,
      )
      self.assertEqual(sum(exact_counts), n_elems)
      self.assertLessEqual(max(exact_counts), super_cap_elems)
      actual = hbm_sample_sort.sort_two_level_super_cascade(
          x, is_stable=is_stable
      )
    expected = (
        test_utils.reference_exact_sort(x, dimension=-1, is_stable=is_stable)
        if inject_special
        else jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    )
    mismatches = int(
        test_utils.count_mismatches_on_device(
            actual, expected, check_bits=is_stable
        )
    )
    self.assertEqual(mismatches, 0)

  @parameterized.named_parameters(
      ("single_4m_unaligned_unstable", 4_194_304 - 13579, False, False, "mix"),
      ("single_4m_unaligned_stable", 4_194_304 - 13579, False, True, "mix"),
      (
          "two_level_16m_unaligned_unstable",
          16_777_216 - 13579,
          True,
          False,
          "mix",
      ),
      ("two_level_16m_unaligned_stable", 16_777_216 - 13579, True, True, "mix"),
      (
          "two_level_16m_all_neg_subnormal_stable",
          16_777_216,
          True,
          True,
          "all_neg_subnormal",
      ),
  )
  def test_special_floats_single_and_two_level(
      self, n_elems: int, use_two_level: bool, is_stable: bool, pattern: str
  ):
    """Tests subnormals, `±0.0`, `0x7FFFFFFF`, and custom NaNs in HBM sort."""
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    if pattern == "all_neg_subnormal":
      neg_min_sub = jax.lax.bitcast_convert_type(
          jnp.uint32(0x80000001), jnp.float32
      )
      x = jnp.full((n_elems,), neg_min_sub, dtype=jnp.float32)
    else:
      x = test_utils.make_special_float_input(
          n_elems, dtype=jnp.float32, seed=317
      )
    if use_two_level:
      actual = hbm_sample_sort.sort_two_level_super_cascade(
          x, is_stable=is_stable
      )
    else:
      actual = hbm_sample_sort.hbm_sample_sort(x, is_stable=is_stable)
    expected = test_utils.reference_exact_sort(
        x, dimension=-1, is_stable=is_stable
    )
    mismatches = int(
        test_utils.count_mismatches_on_device(
            actual, expected, check_bits=is_stable
        )
    )
    self.assertEqual(mismatches, 0)

  @parameterized.named_parameters(
      ("n_1m_plus_1_f32_stable", 1_048_577, jnp.float32, True, "duplicate"),
      ("n_2m_4buckets_i32_stable", 2_097_152, jnp.int32, True, "duplicate"),
      ("all_int32_max_2m", 2_000_000, jnp.int32, True, "all_int32_max"),
      ("all_int32_min_2m", 2_000_000, jnp.int32, False, "all_int32_min"),
      ("all_nan_mixed_sign_2m", 2_000_000, jnp.float32, True, "all_nan"),
  )
  def test_boundary_sizes_and_uniform_extremes(
      self, n_elems: int, dtype: jnp.dtype, is_stable: bool, pattern: str
  ):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    if pattern == "all_int32_max":
      x = jnp.full((n_elems,), jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    elif pattern == "all_int32_min":
      x = jnp.full((n_elems,), jnp.iinfo(jnp.int32).min, dtype=jnp.int32)
    elif pattern == "all_nan":
      neg_nan = jax.lax.bitcast_convert_type(
          jnp.uint32(0xFFC00000), jnp.float32
      )
      pos_nan = jax.lax.bitcast_convert_type(
          jnp.uint32(0x7FC00000), jnp.float32
      )
      x = jnp.where(
          (jnp.arange(n_elems, dtype=jnp.int32) & 1) == 0, neg_nan, pos_nan
      )
    else:
      x = test_utils.make_duplicate_input((n_elems,), dtype=dtype, seed=401)
    actual = hbm_sample_sort.hbm_sample_sort(x, is_stable=is_stable)
    expected = jax.lax.sort(x, dimension=-1, is_stable=is_stable)
    mismatches = int(
        test_utils.count_mismatches_on_device(
            actual, expected, check_bits=is_stable
        )
    )
    self.assertEqual(mismatches, 0)

  def test_cascaded_bucket_pass1_with_flag_detects_special_floats(self):
    if not test_utils.is_tpu():
      self.skipTest("Pallas TPU kernel test requires TPU backend.")
    n_elems = 40_000
    num_coarse = 2
    for has_special in (False, True):
      if has_special:
        x = test_utils.make_special_float_input(
            n_elems, dtype=jnp.float32, seed=511
        )
      else:
        x = test_utils.make_duplicate_input(
            (n_elems,), dtype=jnp.float32, seed=511
        )
      x_2d, tail_tile_2d, dma_tail_from_hbm = (
          hbm_sample_sort._prepare_hbm_2d_view_and_tail(x)
      )
      slice_info = jnp.array([[0, 0, n_elems, 0]], dtype=jnp.int32)
      pivots_2d = hbm_pivots.extract_cascaded_pivots(
          x_2d,
          None,
          slice_info,
          num_coarse_groups=num_coarse,
          n_elems_static=n_elems,
      )
      _, _, flag_smem = hbm_partition.run_cascaded_bucket_pass1_with_flag(
          x_2d,
          None,
          pivots_2d,
          None,
          slice_info,
          num_coarse_groups=num_coarse,
          is_stable=True,
          n_elems_static=n_elems,
          tail_tile_2d=tail_tile_2d,
          dma_tail_from_hbm=dma_tail_from_hbm,
      )
      self.assertEqual(bool(flag_smem[0, 0] != 0), has_special)

  def test_cascaded_pass1_over_32_coarse_groups_and_static_ignores_smem(self):
    """Exercises `G=34 > 32` (`ovf_hi`/`fl_hi`) and static `slice_info`."""
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    n_elems = 131_072 + 500
    num_coarse = 34
    num_fine = num_coarse * hbm_pivots.FINE_BUCKETS_PER_GROUP
    x = test_utils.make_duplicate_input((n_elems,), dtype=jnp.int32, seed=509)
    x_2d, tail_tile_2d, dma_tail_from_hbm = (
        hbm_sample_sort._prepare_hbm_2d_view_and_tail(x)
    )
    # Intentionally pass a zeroed `slice_info_smem` to prove static mode never
    # relies on `slice_info_smem` for `num_tiles` or `base_row_s`.
    zero_slice_info = jnp.zeros((1, 4), dtype=jnp.int32)
    pivots_2d = hbm_pivots.extract_cascaded_pivots(
        x_2d,
        None,
        zero_slice_info,
        num_coarse_groups=num_coarse,
        n_elems_static=n_elems,
    )
    buckets_hbm, fine_state = hbm_partition.run_cascaded_bucket_pass1(
        x_2d,
        None,
        pivots_2d,
        None,
        zero_slice_info,
        num_coarse_groups=num_coarse,
        is_stable=True,
        n_elems_static=n_elems,
        tail_tile_2d=tail_tile_2d,
        dma_tail_from_hbm=dma_tail_from_hbm,
    )
    counts = np.asarray(fine_state[hbm_pivots.STATE_ELEM_COUNT, :num_fine])
    self.assertEqual(int(np.sum(counts)), n_elems)
    out_pages = (n_elems + 1023) // 1024
    out_2d, _, _ = hbm_leaf_pass.run_bucket_leaf_pass2(
        buckets_hbm,
        fine_state,
        num_fine_buckets=num_fine,
        is_stable=True,
        out_rows=out_pages * 8,
    )
    actual = out_2d.reshape(-1)[:n_elems]
    expected = jax.lax.sort(x, dimension=-1, is_stable=True)
    self.assertEqual(
        int(test_utils.count_mismatches_on_device(actual, expected, True)), 0
    )

  def test_patch_zero_and_nan_stability_same_page_and_empty_spans(self):
    """Tests `patch_zero_and_nan_stability_pallas` and `z_page == nan_page`."""
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    # Case 1: No positive finite floats (`> 32` pages of zeros + NaNs sharing a
    # boundary page) -> exercises `128 KB` staged flushes + shared-page order.
    raw_u32 = np.array(
        [
            0xBF800000,
            0x00000000,
            0x80000000,
            0xFFC01234,
            0x7FFFFFFF,
            0x7FC00001,
        ],
        dtype=np.uint32,
    )
    rng = np.random.default_rng(601)
    for n_elems, palette in (
        (16_384 + 333, raw_u32),
        (131_072 + 333, raw_u32),
        (4_096, np.array([0xBF800000, 0x3F800000], dtype=np.uint32)),
    ):
      x = jax.lax.bitcast_convert_type(
          jnp.asarray(palette[rng.integers(0, len(palette), size=n_elems)]),
          jnp.float32,
      )
      x_2d, tail_2d, dma_tail = hbm_sample_sort._prepare_hbm_2d_view_and_tail(x)
      unstable_sorted = test_utils.reference_exact_sort(x, is_stable=False)
      out_pages = (n_elems + 1023) // 1024
      out_2d = jnp.pad(
          unstable_sorted,
          (0, out_pages * 1024 - n_elems),
          constant_values=vmem_utils.pad_value_for_dtype(jnp.float32),
      ).reshape((out_pages * 8, 128))
      patched = hbm_partition.patch_zero_and_nan_stability_pallas(
          x_2d, tail_2d, out_2d, n_elems, dma_tail_from_hbm=dma_tail
      )
      actual = patched.reshape(-1)[:n_elems]
      expected = test_utils.reference_exact_sort(x, is_stable=True)
      test_utils.assert_sorted_matches_xla(actual, expected, is_stable=True)

  def test_bucket_leaf_pass2_alias_carryover_and_full_1m_seam(self):
    """Tests `alias_out=True`, empty trailing super-bucket, and `1M+rem`."""
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    rng = np.random.default_rng(707)
    cnt0, cnt1 = 1_048_576, 513
    total = cnt0 + cnt1
    v0 = rng.integers(0, 1000, size=cnt0, dtype=np.int32)
    v1 = rng.integers(2000, 3000, size=cnt1, dtype=np.int32)
    out_pages = (total + 1023) // 1024
    out_2d = jnp.zeros((out_pages * 8, 128), dtype=jnp.int32)
    rem_vmem = vmem_utils.pad_block_8x128(jnp.int32)
    p2_info = jnp.array([[0, 0, 0, 0]], dtype=jnp.int32)

    # First call: 513 elements (`rem_prev` becomes 513).
    b0 = np.full((8192, 128), vmem_utils.PAD_I32, dtype=np.int32)
    b0[:5, :] = np.pad(
        v1, (0, 640 - cnt1), constant_values=vmem_utils.PAD_I32
    ).reshape((5, 128))
    st0 = jnp.array([[0], [0], [0], [cnt1]], dtype=jnp.int32)
    out_2d, rem_vmem, p2_info = hbm_leaf_pass.run_bucket_leaf_pass2(
        jnp.asarray(b0),
        st0,
        num_fine_buckets=1,
        is_stable=False,
        out_2d=out_2d,
        rem_vmem=rem_vmem,
        pass2_info_smem=p2_info,
    )
    # Second call: exact `1M` bucket shifted across `rem_prev=513`.
    st1 = jnp.array([[0], [0], [0], [cnt0]], dtype=jnp.int32)
    out_2d, rem_vmem, p2_info = hbm_leaf_pass.run_bucket_leaf_pass2(
        jnp.asarray(v0.reshape((8192, 128))),
        st1,
        num_fine_buckets=1,
        is_stable=False,
        out_2d=out_2d,
        rem_vmem=rem_vmem,
        pass2_info_smem=p2_info,
    )
    # Third call: empty trailing super-bucket (`is_last=1`, `rem_prev=513`).
    st2 = jnp.zeros((4, 1), dtype=jnp.int32)
    out_2d, _, _ = hbm_leaf_pass.run_bucket_leaf_pass2(
        jnp.asarray(b0),
        st2,
        num_fine_buckets=1,
        is_stable=False,
        out_2d=out_2d,
        rem_vmem=rem_vmem,
        pass2_info_smem=p2_info.at[0, 1].set(1),
    )
    actual = np.asarray(out_2d).reshape(-1)[:total]
    expected = np.concatenate([np.sort(v1), np.sort(v0)])
    np.testing.assert_array_equal(actual, expected)

  def test_single_level_cascaded_path_unmocked(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    n_elems = 101_000_000
    raw_buckets = (
        n_elems + hbm_pivots.TARGET_BUCKET_ELEMS - 1
    ) // hbm_pivots.TARGET_BUCKET_ELEMS
    self.assertGreater(raw_buckets, hbm_pivots.PAGE_LANES)
    x = test_utils.make_random_input((n_elems,), dtype=jnp.float32, seed=911)
    actual = hbm_sample_sort.hbm_sample_sort(x, is_stable=False)
    expected = jax.lax.sort(x, dimension=-1, is_stable=False)
    mismatches = int(
        test_utils.count_mismatches_on_device(
            actual, expected, check_bits=False
        )
    )
    self.assertEqual(mismatches, 0)

  def test_hbm_sample_sort_dispatches_to_two_level_via_vmem_limit(self):
    if not test_utils.is_tpu():
      self.skipTest("Requires TPU backend")
    n_elems = 67_108_864
    x = test_utils.make_random_input((n_elems,), dtype=jnp.float32, seed=913)
    jax.clear_caches()
    two_level_fn = hbm_sample_sort.sort_two_level_super_cascade
    try:
      with (
          mock.patch.object(
              hbm_sample_sort,
              "_max_cascaded_coarse_groups_for_vmem",
              autospec=True,
              return_value=2,
          ),
          mock.patch.object(
              hbm_sample_sort,
              "sort_two_level_super_cascade",
              autospec=True,
              side_effect=two_level_fn,
          ) as mock_two_level,
      ):
        actual = hbm_sample_sort.hbm_sample_sort(x, is_stable=False)
      mock_two_level.assert_called_once()
    finally:
      jax.clear_caches()
    expected = jax.lax.sort(x, dimension=-1, is_stable=False)
    mismatches = int(
        test_utils.count_mismatches_on_device(
            actual, expected, check_bits=False
        )
    )
    self.assertEqual(mismatches, 0)


if __name__ == "__main__":
  absltest.main()
