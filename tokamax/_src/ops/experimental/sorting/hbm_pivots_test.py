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
"""Unit tests for `hbm_pivots` sampling, pivot packing, and exact search."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.sorting import hbm_pivots
from tokamax._src.ops.experimental.sorting import vmem_utils


def _is_tpu() -> bool:
  return jax.default_backend() == "tpu"


def _reference_bucket_splits(
    sorted_tile: np.ndarray,
    orig_dtype: np.dtype,
    piv_keys: np.ndarray,
    piv_ranks: np.ndarray,
    *,
    tile_base_rank: int,
    valid_in_tile: int,
    num_buckets: int,
    use_scaled_rank: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """NumPy reference oracle for `hbm_pivots.compute_tile_bucket_splits`."""
  flat_valid = sorted_tile.reshape(-1)[:valid_in_tile]
  keys_i32 = np.asarray(
      vmem_utils.to_signed_sortable_i32(
          jnp.asarray(flat_valid), orig_dtype, canonicalize_neg_zero=True
      )
  )
  lin = np.arange(valid_in_tile, dtype=np.int64)
  ranks = (
      tile_base_rank + (lin >> 4) if use_scaled_rank else tile_base_rank + lin
  )
  ends = np.zeros(num_buckets, dtype=np.int32)
  for b in range(num_buckets - 1):
    pk = int(piv_keys[b])
    pr = int(piv_ranks[b])
    le = (keys_i32 < pk) | ((keys_i32 == pk) & (ranks <= pr))
    ends[b] = int(np.sum(le))
  ends[num_buckets - 1] = valid_in_tile
  starts = np.concatenate([[0], ends[:-1]])
  counts = ends - starts
  return starts, ends, counts


class HbmPivotsTest(parameterized.TestCase):

  def test_stratified_interval_bounds_exact_and_overflow_safe(self):
    # `10B` elements = `9,765,625` pages across `4,096` sample strata: naive
    # `idx * total_units` overflows signed `int32` (`> 2^31 - 1`), while
    # quotient/remainder arithmetic matches `int64` exactly.
    total_pages = 9_765_625
    num_samples = 4096
    idx = jnp.arange(num_samples, dtype=jnp.int32)
    lo, span = hbm_pivots.stratified_interval_bounds(
        idx, total_pages, num_samples
    )
    idx64 = np.arange(num_samples, dtype=np.int64)
    exp_lo = (idx64 * total_pages) >> 12
    exp_hi = ((idx64 + 1) * total_pages) >> 12
    np.testing.assert_array_equal(np.asarray(lo), exp_lo.astype(np.int32))
    np.testing.assert_array_equal(
        np.asarray(span), np.maximum(1, exp_hi - exp_lo).astype(np.int32)
    )
    # `num_samples = 65536` exercises `uint32` `idx * rem` arithmetic without
    # signed `int32` overflow (`65536 * 65535 > 2^31 - 1`).
    lo_max, span_max = hbm_pivots.stratified_interval_bounds(
        jnp.array([0, 32768, 65535], dtype=jnp.int32), 131_071, 65536
    )
    np.testing.assert_array_equal(
        np.asarray(lo_max), np.array([0, 65535, 131069], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        np.asarray(span_max), np.array([1, 2, 2], dtype=np.int32)
    )

  @parameterized.named_parameters(
      ("single_level_64m", 65_536, 1024, 67_108_863, False),
      ("single_level_1b", 1_048_576, 1024, 1_073_741_823, False),
      ("scaled_4b", 3_906_250, 4096, (3_906_250 << 6) - 1, True),
      ("scaled_10b", 9_765_625, 4096, (9_765_625 << 6) - 1, True),
      ("scaled_10b_wide_span", 10_000_000, 128, (10_000_000 << 6) - 1, True),
  )
  def test_compute_stratified_sample_ranks_monotonic_no_overflow(
      self,
      num_valid_pages: int,
      num_sample_pages: int,
      max_rank: int,
      scale_by_16: bool,
  ):
    ranks = np.asarray(
        hbm_pivots.compute_stratified_sample_ranks(
            num_valid_pages,
            num_sample_pages,
            max_rank,
            scale_by_16=scale_by_16,
        )
    )
    self.assertEqual(ranks.shape, (num_sample_pages * 1024,))
    self.assertEqual(ranks.dtype, np.int32)
    self.assertGreaterEqual(int(ranks[0]), 0)
    self.assertLessEqual(int(ranks[-1]), max_rank)
    np.testing.assert_array_equal(ranks, np.sort(ranks))
    self.assertGreater(int(ranks[-1]), max_rank // 2)

  @parameterized.named_parameters(
      ("uniform", "uniform"),
      ("all_equal", "all_equal"),
      ("block_duplicates", "block_duplicates"),
  )
  def test_select_quantile_pivots_balances_buckets(self, pattern: str):
    num_samples = 32_768
    num_buckets = 16
    rng = np.random.default_rng(0)
    if pattern == "uniform":
      keys = jnp.asarray(
          rng.integers(-10_000, 10_000, size=num_samples, dtype=np.int32)
      )
    elif pattern == "all_equal":
      keys = jnp.full((num_samples,), 7, dtype=jnp.int32)
    else:
      keys = jnp.concatenate([
          jnp.zeros((num_samples // 2,), dtype=jnp.int32),
          jnp.ones((num_samples // 2,), dtype=jnp.int32),
      ])
    ranks = jnp.arange(num_samples, dtype=jnp.int32)
    p_keys, p_ranks = hbm_pivots.select_quantile_pivots(
        keys, ranks, num_buckets
    )
    self.assertEqual(p_keys.shape, (num_buckets - 1,))
    self.assertEqual(p_ranks.shape, (num_buckets - 1,))

    keys_np = np.asarray(keys)
    ranks_np = np.asarray(ranks)
    pk_np = np.asarray(p_keys)
    pr_np = np.asarray(p_ranks)
    prev_cum = 0
    target = num_samples // num_buckets
    for b in range(num_buckets - 1):
      cum = int(
          np.sum(
              (keys_np < pk_np[b])
              | ((keys_np == pk_np[b]) & (ranks_np <= pr_np[b]))
          )
      )
      self.assertAlmostEqual(cum - prev_cum, target, delta=1)
      prev_cum = cum
    self.assertAlmostEqual(num_samples - prev_cum, target, delta=1)

  def test_pack_cascaded_pivots_to_vmem_layout(self):
    num_coarse = 3
    num_fine = num_coarse * hbm_pivots.FINE_BUCKETS_PER_GROUP
    p_keys = jnp.arange(100, 100 + num_fine - 1, dtype=jnp.int32)
    p_ranks = jnp.arange(1000, 1000 + num_fine - 1, dtype=jnp.int32)
    packed = np.asarray(
        hbm_pivots.pack_cascaded_pivots_to_vmem(p_keys, p_ranks, num_coarse)
    )
    self.assertEqual(packed.shape, (2 * (num_coarse + 1) * 8, 128))
    np.testing.assert_array_equal(
        packed[0, :num_coarse], np.array([131, 163, vmem_utils.PAD_I32])
    )
    np.testing.assert_array_equal(
        packed[8, :num_coarse], np.array([1031, 1063, vmem_utils.PAD_I32])
    )
    np.testing.assert_array_equal(packed[16, :32], np.arange(100, 132))
    np.testing.assert_array_equal(packed[24, :32], np.arange(1000, 1032))

  @parameterized.named_parameters(
      ("full_tile_f32", 16_384, True, False, jnp.float32),
      ("partial_tile_f32", 9_137, False, False, jnp.float32),
      ("scaled_rank_i32", 16_384, True, True, jnp.int32),
      ("zero_duplicates_f32", 12_000, False, False, jnp.float32),
  )
  def test_compute_tile_bucket_splits_matches_oracle(
      self,
      valid_in_tile: int,
      is_full_tile: bool,
      use_scaled_rank: bool,
      dtype: jnp.dtype,
  ):
    num_buckets = 16
    tile_base_rank = 32_768
    key = jax.random.PRNGKey(19)
    if valid_in_tile == 12_000:
      neg_zero = jax.lax.bitcast_convert_type(
          jnp.uint32(0x80000000), jnp.float32
      )
      palette = jnp.array([-1.0, neg_zero, 0.0, 1.0], dtype=jnp.float32)
      vals = palette[
          jax.random.randint(key, (valid_in_tile,), minval=0, maxval=4)
      ]
    elif dtype == jnp.float32:
      vals = jax.random.normal(key, (valid_in_tile,), dtype=jnp.float32)
    else:
      vals = jax.random.randint(
          key, (valid_in_tile,), minval=-50, maxval=50, dtype=jnp.int32
      )

    sorted_valid = jax.lax.sort(vals)
    pad_len = 16_384 - valid_in_tile
    if pad_len > 0:
      padded = jnp.pad(
          sorted_valid,
          (0, pad_len),
          constant_values=vmem_utils.pad_value_for_dtype(dtype),
      )
    else:
      padded = sorted_valid
    sorted_tile = padded.reshape((128, 128))

    keys_valid = vmem_utils.to_signed_sortable_i32(
        sorted_valid, dtype, canonicalize_neg_zero=True
    )
    lin_ranks = jnp.arange(valid_in_tile, dtype=jnp.int32)
    sample_ranks = (
        jnp.int32(tile_base_rank) + (lin_ranks >> jnp.int32(4))
        if use_scaled_rank
        else jnp.int32(tile_base_rank) + lin_ranks
    )
    p_keys, p_ranks = hbm_pivots.select_quantile_pivots(
        keys_valid, sample_ranks, num_buckets
    )
    piv_2d = hbm_pivots.pack_flat_pivots_to_vmem(p_keys, p_ranks)

    splits = np.asarray(
        hbm_pivots.compute_tile_bucket_splits(
            sorted_tile,
            dtype,
            piv_2d[0:8, :],
            piv_2d[8:16, :],
            tile_base_rank=jnp.int32(tile_base_rank),
            valid_in_tile=jnp.int32(valid_in_tile),
            num_buckets=num_buckets,
            is_full_tile=is_full_tile,
            use_scaled_rank=use_scaled_rank,
        )
    )
    exp_starts, exp_ends, exp_counts = _reference_bucket_splits(
        np.asarray(sorted_tile),
        np.dtype(dtype),
        np.asarray(p_keys),
        np.asarray(p_ranks),
        tile_base_rank=tile_base_rank,
        valid_in_tile=valid_in_tile,
        num_buckets=num_buckets,
        use_scaled_rank=use_scaled_rank,
    )
    np.testing.assert_array_equal(splits[0, :num_buckets], exp_starts)
    np.testing.assert_array_equal(splits[1, :num_buckets], exp_ends)
    np.testing.assert_array_equal(splits[2, :num_buckets], exp_counts)
    self.assertEqual(int(np.sum(splits[2, :num_buckets])), valid_in_tile)

  def test_extract_flat_pivots_monotone_and_canonicalizes_neg_zero(self):
    n_elems = 32_768
    x_2d = jnp.tile(
        jnp.array([-0.0, 0.0], dtype=jnp.float32), n_elems // 2
    ).reshape((n_elems // 128, 128))
    piv_2d = np.asarray(
        hbm_pivots.extract_flat_pivots(
            x_2d, n_elems, num_buckets=8, max_sample_rows=64
        )
    )
    self.assertEqual(piv_2d.shape, (16, 128))
    p_keys = piv_2d[0, :7]
    p_ranks = piv_2d[8, :7]
    expected_zero_key = int(
        vmem_utils.to_signed_sortable_i32(
            jnp.array([0.0], dtype=jnp.float32),
            jnp.float32,
            canonicalize_neg_zero=True,
        )[0]
    )
    np.testing.assert_array_equal(p_keys, np.full((7,), expected_zero_key))
    np.testing.assert_array_less(0, np.diff(p_ranks))

  @parameterized.named_parameters(
      ("f32_unstable", jnp.float32, False),
      ("f32_stable", jnp.float32, True),
      ("i32_unstable", jnp.int32, False),
      ("i32_stable", jnp.int32, True),
  )
  def test_sort_16k_tile_with_split_keys_matches_reencode_and_transpose(
      self, dtype: jnp.dtype, is_stable: bool
  ):
    if dtype == jnp.float32:
      neg_zero = jax.lax.bitcast_convert_type(
          jnp.uint32(0x80000000), jnp.float32
      )
      neg_nan = jax.lax.bitcast_convert_type(
          jnp.uint32(0xFFC00000), jnp.float32
      )
      pad_val = vmem_utils.pad_value_for_dtype(jnp.float32)
      palette = jnp.stack([
          jnp.float32(-jnp.inf),
          jnp.float32(-2.5),
          neg_zero,
          jnp.float32(0.0),
          jnp.float32(1.25),
          jnp.float32(jnp.inf),
          jnp.float32(jnp.nan),
          neg_nan,
      ])
      valid_n = 15_000
      idx = jax.random.randint(
          jax.random.PRNGKey(7), (valid_n,), minval=0, maxval=palette.shape[0]
      )
      raw_valid = palette[idx]
      raw_tile = jnp.pad(
          raw_valid, (0, 16_384 - valid_n), constant_values=pad_val
      ).reshape((128, 128))
    else:
      valid_n = 16_384
      raw_tile = jax.random.randint(
          jax.random.PRNGKey(7),
          (128, 128),
          minval=-50,
          maxval=50,
          dtype=jnp.int32,
      )
      raw_valid = raw_tile.reshape(-1)

    sorted_tile, split_keys_t = (
        hbm_pivots.sort_16k_tile_for_hbm_with_split_keys(
            raw_tile, dtype, is_stable=is_stable
        )
    )
    expected_sorted = jax.lax.sort(raw_valid, dimension=-1, is_stable=is_stable)
    act_flat = np.asarray(sorted_tile).reshape(-1)
    exp_flat = np.asarray(expected_sorted)
    if dtype == jnp.float32 and is_stable:
      np.testing.assert_array_equal(
          act_flat[:valid_n].view(np.uint32), exp_flat.view(np.uint32)
      )
      np.testing.assert_array_equal(
          act_flat[valid_n:].view(np.uint32),
          np.full((16_384 - valid_n,), vmem_utils.PAD_I32, dtype=np.uint32),
      )
    else:
      np.testing.assert_array_equal(act_flat[:valid_n], exp_flat)

    expected_t = jnp.transpose(
        vmem_utils.to_signed_sortable_i32(
            sorted_tile, dtype, canonicalize_neg_zero=True
        ),
        (1, 0),
    )
    np.testing.assert_array_equal(
        np.asarray(split_keys_t), np.asarray(expected_t)
    )

  @parameterized.named_parameters(
      ("zero_gap_enabled", True),
      ("zero_gap_disabled_with_subnormal", False),
  )
  def test_sort_16k_tile_with_split_keys_runtime_use_zero_gap(
      self, use_zero_gap: bool
  ):
    neg_zero = jax.lax.bitcast_convert_type(jnp.uint32(0x80000000), jnp.float32)
    neg_nan = jax.lax.bitcast_convert_type(jnp.uint32(0xFFC00000), jnp.float32)
    palette = jnp.stack([
        jnp.float32(-jnp.inf),
        jnp.float32(-2.5),
        neg_zero,
        jnp.float32(0.0),
        jnp.float32(1.25),
        jnp.float32(jnp.inf),
        jnp.float32(jnp.nan),
        neg_nan,
    ])
    idx = jax.random.randint(
        jax.random.PRNGKey(11), (16_384,), minval=0, maxval=palette.shape[0]
    )
    raw_tile = palette[idx].reshape((128, 128))
    if not use_zero_gap:
      subnormal = jax.lax.bitcast_convert_type(
          jnp.uint32(0x00000001), jnp.float32
      )
      raw_tile = raw_tile.at[0, 0].set(subnormal)

    sorted_tile, split_keys_t = (
        hbm_pivots.sort_16k_tile_for_hbm_with_split_keys(
            raw_tile,
            jnp.float32,
            is_stable=True,
            use_zero_gap=jnp.bool_(use_zero_gap),
        )
    )
    expected_t = jnp.transpose(
        vmem_utils.to_signed_sortable_i32(
            sorted_tile, jnp.float32, canonicalize_neg_zero=True
        ),
        (1, 0),
    )
    np.testing.assert_array_equal(
        np.asarray(split_keys_t), np.asarray(expected_t)
    )

  def test_compute_tile_bucket_splits_with_pretransposed_and_edge_cases(self):
    # Test production `sorted_keys_t_i32` path, `valid_in_tile=0/1`, `B=128`,
    # and `NaN` / `INT32_MAX` keys.
    raw_i32 = jax.random.randint(
        jax.random.PRNGKey(29),
        (128, 128),
        minval=-10,
        maxval=10,
        dtype=jnp.int32,
    )
    raw_i32 = raw_i32.at[0, :64].set(vmem_utils.PAD_I32)
    sorted_tile, split_keys_t = (
        hbm_pivots.sort_16k_tile_for_hbm_with_split_keys(
            raw_i32, jnp.int32, is_stable=False
        )
    )
    p_keys, p_ranks = hbm_pivots.select_quantile_pivots(
        sorted_tile.reshape(-1), jnp.arange(16_384, dtype=jnp.int32), 128
    )
    piv_2d = hbm_pivots.pack_flat_pivots_to_vmem(p_keys, p_ranks)
    for valid_in_tile in (0, 1, 16_384):
      splits = np.asarray(
          hbm_pivots.compute_tile_bucket_splits(
              sorted_tile,
              jnp.int32,
              piv_2d[0:8, :],
              piv_2d[8:16, :],
              tile_base_rank=jnp.int32(0),
              valid_in_tile=jnp.int32(valid_in_tile),
              num_buckets=128,
              is_full_tile=(valid_in_tile == 16_384),
              sorted_keys_t_i32=split_keys_t,
          )
      )
      exp_starts, exp_ends, exp_counts = _reference_bucket_splits(
          np.asarray(sorted_tile),
          np.dtype(np.int32),
          np.asarray(p_keys),
          np.asarray(p_ranks),
          tile_base_rank=0,
          valid_in_tile=valid_in_tile,
          num_buckets=128,
          use_scaled_rank=False,
      )
      np.testing.assert_array_equal(splits[0, :128], exp_starts)
      np.testing.assert_array_equal(splits[1, :128], exp_ends)
      np.testing.assert_array_equal(splits[2, :128], exp_counts)

  def test_get_vmem_limit_bytes_and_input_guards(self):
    limit = hbm_pivots.get_vmem_limit_bytes()
    self.assertGreater(limit, 0)
    self.assertLessEqual(limit, hbm_pivots.VMEM_LIMIT_BYTES)

    with mock.patch.object(
        hbm_pivots, "get_vmem_limit_bytes", return_value=14 * 1024 * 1024
    ):
      with self.assertRaisesRegex(NotImplementedError, "usable VMEM"):
        hbm_pivots.validate_hbm_vmem_capacity()

    with self.assertRaisesRegex(ValueError, "power of two"):
      hbm_pivots.stratified_interval_bounds(0, 1000, 131_072)
    with self.assertRaisesRegex(ValueError, "num_buckets"):
      hbm_pivots.select_quantile_pivots(
          jnp.arange(16, dtype=jnp.int32), jnp.arange(16, dtype=jnp.int32), 1
      )
    with self.assertRaisesRegex(ValueError, "non-empty 1D"):
      hbm_pivots.select_quantile_pivots(
          jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32), 4
      )
    with self.assertRaisesRegex(ValueError, "length <= 128"):
      hbm_pivots.pack_flat_pivots_to_vmem(
          jnp.arange(129, dtype=jnp.int32), jnp.arange(129, dtype=jnp.int32)
      )
    with self.assertRaisesRegex(ValueError, "1 <= num_coarse_groups <= 128"):
      hbm_pivots.pack_cascaded_pivots_to_vmem(
          jnp.arange(31, dtype=jnp.int32), jnp.arange(31, dtype=jnp.int32), 0
      )
    with self.assertRaisesRegex(ValueError, "1 <= n_elems"):
      hbm_pivots.gather_stratified_rows_1level(
          jnp.zeros((8, 128), dtype=jnp.float32),
          hbm_pivots.SINGLE_LEVEL_MAX_ELEMS + 1,
      )
    with self.assertRaisesRegex(ValueError, "rows >= 8"):
      hbm_pivots.gather_stratified_samples_pallas(
          jnp.zeros((4, 128), dtype=jnp.float32),
          None,
          jnp.array([[0, 0, 4, 0]], dtype=jnp.int32),
          num_sample_pages=8,
      )
    with self.assertRaisesRegex(ValueError, "power of two"):
      hbm_pivots.gather_stratified_samples_pallas(
          jnp.zeros((16, 128), dtype=jnp.float32),
          None,
          jnp.array([[0, 0, 16, 0]], dtype=jnp.int32),
          num_sample_pages=6,
      )
    with self.assertRaisesRegex(ValueError, "1 <= num_buckets <= 128"):
      hbm_pivots.compute_tile_bucket_splits(
          jnp.zeros((128, 128), dtype=jnp.int32),
          jnp.int32,
          jnp.zeros((8, 128), dtype=jnp.int32),
          jnp.zeros((8, 128), dtype=jnp.int32),
          tile_base_rank=jnp.int32(0),
          valid_in_tile=jnp.int32(16384),
          num_buckets=129,
      )

  def test_gather_stratified_samples_pallas_primary_and_secondary(self):
    if not _is_tpu():
      self.skipTest("Requires TPU backend")
    primary = jnp.arange(64 * 1024, dtype=jnp.int32).reshape((512, 128))
    secondary = (jnp.arange(64 * 1024, dtype=jnp.int32) + 1_000_000).reshape(
        (512, 128)
    )

    for num_pages in (8, 64):
      info_p = jnp.array([[0, 0, 512, 0]], dtype=jnp.int32)
      samples_p = np.asarray(
          hbm_pivots.gather_stratified_samples_pallas(
              primary, secondary, info_p, num_sample_pages=num_pages
          )
      )
      self.assertEqual(samples_p.shape, (num_pages * 8, 128))
      self.assertLess(int(np.max(samples_p)), 64 * 1024)

      info_s = jnp.array([[1, 64, 128, 0]], dtype=jnp.int32)
      samples_s = np.asarray(
          hbm_pivots.gather_stratified_samples_pallas(
              primary, secondary, info_s, num_sample_pages=num_pages
          )
      )
      self.assertEqual(samples_s.shape, (num_pages * 8, 128))
      self.assertGreaterEqual(int(np.min(samples_s)), 1_000_000 + 64 * 128)
      self.assertLess(int(np.max(samples_s)), 1_000_000 + 192 * 128)

    # Fewer than 8 valid rows clamps safely to page 0.
    info_tiny = jnp.array([[0, 0, 4, 0]], dtype=jnp.int32)
    samples_tiny = np.asarray(
        hbm_pivots.gather_stratified_samples_pallas(
            primary, None, info_tiny, num_sample_pages=8
        )
    )
    self.assertEqual(samples_tiny.shape, (64, 128))
    self.assertLess(int(np.max(samples_tiny)), 1024)

  @parameterized.named_parameters(
      ("uniform_f32_scaled", "uniform", jnp.float32, True),
      ("all_equal_f32_scaled", "all_equal", jnp.float32, True),
      ("skewed_i32_unscaled", "skewed", jnp.int32, False),
  )
  def test_find_exact_flat_pivots_balances_adversarial_inputs(
      self, pattern: str, dtype: jnp.dtype, use_scaled_rank: bool
  ):
    if not _is_tpu():
      self.skipTest("Requires TPU backend")
    n_elems = 131_072 + 777
    rng = np.random.default_rng(43)
    if pattern == "uniform":
      arr = rng.standard_normal(n_elems).astype(np.float32)
    elif pattern == "all_equal":
      arr = np.zeros(n_elems, dtype=np.float32)
    else:
      arr = np.where(rng.random(n_elems) < 0.9, 1, 0).astype(np.int32)
    x = jnp.asarray(arr)
    num_full_tiles = n_elems // 16384
    rem = n_elems - num_full_tiles * 16384
    x_2d = x[: num_full_tiles * 16384].reshape((num_full_tiles * 128, 128))
    tail_2d = jnp.pad(
        x[num_full_tiles * 16384 :],
        (0, 16384 - rem),
        constant_values=vmem_utils.pad_value_for_dtype(dtype),
    ).reshape((128, 128))
    num_buckets = 16
    piv_2d = hbm_pivots.find_exact_flat_pivots(
        x_2d,
        None,
        jnp.zeros((1, 4), dtype=jnp.int32),
        num_buckets=num_buckets,
        use_scaled_rank=use_scaled_rank,
        n_elems_static=n_elems,
        tail_tile_2d=tail_2d,
        dma_tail_from_hbm=False,
    )
    piv_np = np.asarray(piv_2d)
    p_keys = piv_np[0, : num_buckets - 1]
    p_ranks = piv_np[8, : num_buckets - 1]
    keys_all = np.asarray(
        vmem_utils.to_signed_sortable_i32(x, dtype, canonicalize_neg_zero=True)
    )
    idx_all = np.arange(n_elems, dtype=np.int64)
    ranks_all = (idx_all >> 4) if use_scaled_rank else idx_all
    prev_cum = 0
    target = n_elems // num_buckets
    for b in range(num_buckets - 1):
      cum = int(
          np.sum(
              (keys_all < p_keys[b])
              | ((keys_all == p_keys[b]) & (ranks_all <= p_ranks[b]))
          )
      )
      self.assertLessEqual(abs((cum - prev_cum) - target), 1024)
      prev_cum = cum
    self.assertLessEqual(abs((n_elems - prev_cum) - target), 1024)

  def test_find_exact_cascaded_pivots_monotonic_with_duplicate_spans(self):
    if not _is_tpu():
      self.skipTest("Requires TPU backend")
    # Input with a moderate duplicate key span straddling a coarse boundary
    # exercises fine-pivot lexicographic clamping against coarse `(lo, hi)`.
    n_elems = 131_072
    arr = np.arange(n_elems, dtype=np.int32)
    arr[n_elems // 2 - 200 : n_elems // 2 + 200] = 50_000
    x_2d = jnp.asarray(arr).reshape((n_elems // 128, 128))
    slice_info = jnp.array([[0, 0, n_elems, 0]], dtype=jnp.int32)
    num_coarse = 2
    piv_2d = np.asarray(
        hbm_pivots.find_exact_cascaded_pivots(
            x_2d, None, slice_info, num_coarse_groups=num_coarse
        )
    )
    # Extract all `num_coarse * 32 - 1` unpacked `(key, rank)` fine pivots and
    # verify strict lexicographic non-decreasing order across coarse seams.
    fine_pairs = []
    for g in range(num_coarse):
      fk = piv_2d[(2 + 2 * g) * 8, :32]
      fr = piv_2d[(3 + 2 * g) * 8, :32]
      limit = 32 if g < num_coarse - 1 else 31
      for k in range(limit):
        fine_pairs.append((int(fk[k]), int(fr[k])))
    self.assertEqual(fine_pairs, sorted(fine_pairs))
    # Verify coarse split and all `num_coarse * 32` fine bucket counts against a
    # host-side lexicographic `(key, rank)` oracle.
    ranks_all = np.arange(n_elems, dtype=np.int64)
    ck = int(piv_2d[0, 0])
    cr = int(piv_2d[8, 0])
    coarse_0 = int(np.sum((arr < ck) | ((arr == ck) & (ranks_all <= cr))))
    self.assertLessEqual(abs(coarse_0 - n_elems // num_coarse), 1024)
    prev_cum = 0
    target = n_elems // (num_coarse * hbm_pivots.FINE_BUCKETS_PER_GROUP)
    counts = []
    for pk, pr in fine_pairs:
      cum = int(np.sum((arr < pk) | ((arr == pk) & (ranks_all <= pr))))
      counts.append(cum - prev_cum)
      prev_cum = cum
    counts.append(n_elems - prev_cum)
    self.assertEqual(sum(counts), n_elems)
    for cnt in counts:
      self.assertLessEqual(abs(cnt - target), 1024)
      self.assertLessEqual(cnt, hbm_pivots.BUCKET_CAP_ELEMS)

  def test_compute_stratified_sample_row_ranks_cpu(self):
    ranks = np.asarray(
        hbm_pivots.compute_stratified_sample_row_ranks(
            num_valid_rows=64, num_sample_rows=16, max_rank=64 * 128 - 1
        )
    )
    self.assertEqual(ranks.shape, (16 * 128,))
    self.assertEqual(int(ranks[0]), 0)
    self.assertLessEqual(int(ranks[-1]), 64 * 128 - 1)
    self.assertTrue(np.all(ranks[:-1] <= ranks[1:]))
    with self.assertRaisesRegex(ValueError, "power of two"):
      hbm_pivots.gather_stratified_samples_pallas(
          jnp.zeros((8, 128), dtype=jnp.int32),
          None,
          jnp.array([[0, 0, 8, 0]], dtype=jnp.int32),
          num_sample_pages=16384,
          sample_single_row=True,
      )

  @parameterized.named_parameters(("sorted", False), ("reverse_sorted", True))
  def test_extract_cascaded_pivots_single_row_monotonic(self, reverse: bool):
    if not _is_tpu():
      self.skipTest("Requires TPU backend")
    n_elems = 262_144
    arr = np.arange(n_elems, dtype=np.int32)
    if reverse:
      arr = arr[::-1].copy()
    x_2d = jnp.asarray(arr).reshape((n_elems // 128, 128))
    slice_info = jnp.array([[0, 0, n_elems, 0]], dtype=jnp.int32)
    num_coarse = 2
    num_sample_pages = 64
    num_strata = num_sample_pages * hbm_pivots.PAGE_ROWS
    piv_2d = np.asarray(
        hbm_pivots.extract_cascaded_pivots(
            x_2d,
            None,
            slice_info,
            num_coarse_groups=num_coarse,
            num_sample_pages=num_sample_pages,
            sample_single_row=True,
        )
    )
    ranks_all = np.arange(n_elems, dtype=np.int64)
    num_fine = num_coarse * hbm_pivots.FINE_BUCKETS_PER_GROUP
    target = n_elems // num_fine
    max_allowed = target + 2 * (n_elems // num_strata) + 256
    prev_cum = 0
    counts = []
    for g in range(num_coarse):
      fk = piv_2d[(2 + 2 * g) * 8, :32]
      fr = piv_2d[(3 + 2 * g) * 8, :32]
      limit = 32 if g < num_coarse - 1 else 31
      for k in range(limit):
        pk, pr = int(fk[k]), int(fr[k])
        cum = int(np.sum((arr < pk) | ((arr == pk) & (ranks_all <= pr))))
        counts.append(cum - prev_cum)
        prev_cum = cum
    counts.append(n_elems - prev_cum)
    self.assertEqual(sum(counts), n_elems)
    self.assertLessEqual(max(counts), max_allowed)


if __name__ == "__main__":
  absltest.main()
