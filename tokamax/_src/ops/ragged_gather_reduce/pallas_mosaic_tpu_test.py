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
"""Tests for the Pallas/Mosaic Ragged Gather Reduce operator and kernel."""

from absl.testing import absltest
from absl.testing import parameterized
import hypothesis as hp
import hypothesis.strategies as hps
import jax
from jax.experimental.pallas import tpu as pltpu
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.ragged_gather_reduce import pallas_mosaic_tpu
from tokamax._src.ops.ragged_gather_reduce import pallas_mosaic_tpu_kernel
from tokamax._src.ops.ragged_gather_reduce import reference
from tokamax._src.ops.ragged_gather_reduce import test_base

jax.config.parse_flags_with_absl()


def _tpu_older_than_7x() -> bool:
  """Whether the default device is not a TPU7x or newer chip."""
  return (
      backend.get_default_device().platform != "tpu"
      or pltpu.get_tpu_info().generation < 7
  )


def _is_tpu8i() -> bool:
  """Whether the default device is a TPU8i, whose SparseCore has 4 subcores."""
  return (
      backend.get_default_device().platform == "tpu"
      and pltpu.get_tpu_info().chip_version == pltpu.ChipVersion.TPU_8I
  )


hp.settings.register_profile(
    name="deterministic",
    database=None,
    derandomize=True,
    deadline=None,
    max_examples=10,
    print_blob=True,
    verbosity=hp.Verbosity.verbose,
)
hp.settings.load_profile(name="deterministic")


def _assert_close(out: jax.Array, expected: jax.Array):
  np.testing.assert_allclose(
      np.asarray(out, np.float32),
      np.asarray(expected, np.float32),
      atol=test_base.ATOL,
      rtol=test_base.RTOL,
  )


class PallasTpuRaggedGatherReduceTest(test_base.RaggedGatherReduceTestBase):

  def __init__(self, *args):
    super().__init__(
        *args, gather_fn=pallas_mosaic_tpu.PallasTpuRaggedGatherReduce()
    )

  def setUp(self):
    super().setUp()
    if _tpu_older_than_7x():
      self.skipTest("Only tested on TPU7x and newer.")

  # 7168 is left out: only one column split fits the autotuning column cap.
  @parameterized.parameters(1024, 2048, 4096)
  def test_autotuning_configs(self, hidden_size):
    """Checks every autotuning config matches the reference."""
    if _is_tpu8i() and hidden_size == 4096:
      self.skipTest("TPU8i's 4 SparseCore subcores allow only one config.")
    reduce_group_size = 8
    # 64 MiB of `x`, so the op runs the kernel rather than its XLA fallback.
    x, indices, topk_weights, valid_rows_mask = test_base.make_inputs(
        (1 << 22) // hidden_size, reduce_group_size, hidden_size
    )
    op = pallas_mosaic_tpu.PallasTpuRaggedGatherReduce()
    ba = op.bind(
        x,
        indices,
        topk_weights,
        valid_rows_mask,
        reduce_group_size=reduce_group_size,
    )
    configs = ba.autotuning_configs
    self.assertIn(ba.heuristics_config, configs)
    self.assertGreater(len(configs), 1)

    expected = reference.ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )
    for config in configs:
      with self.subTest(str(config)):
        out = op.replace(config=config)(
            x,
            indices,
            topk_weights,
            valid_rows_mask,
            reduce_group_size=reduce_group_size,
        )
        _assert_close(out, expected)

  @hp.given(hps.data())
  def test_kernel_matches_reference(self, data):
    """Checks the raw kernel, which has no small-input fallback."""
    tpu_info = pltpu.get_tpu_info()
    num_tokens = data.draw(hps.integers(1, 300))
    reduce_group_size = data.draw(hps.sampled_from([1, 2, 4, 8]))
    hidden_size = data.draw(hps.sampled_from([128, 256, 1024, 2048, 7168]))
    valid_modes = ["all", "none", "random"]
    if reduce_group_size >= 2:
      valid_modes.append("two_per_token")
    if reduce_group_size >= 3:
      valid_modes.append("uneven_pairs")
    valid_mode = data.draw(hps.sampled_from(valid_modes))
    num_rows = data.draw(hps.integers(1, 2 * num_tokens * reduce_group_size))
    num_column_partitions = data.draw(
        hps.sampled_from([
            n
            for n in (None, 1, 2, 4, 8, 16, 32)
            if n is None
            or pallas_mosaic_tpu_kernel.is_valid_num_column_partitions(
                n, hidden_size, tpu_info
            )
        ])
    )
    seed = data.draw(hps.integers(0, 2**31 - 1))
    self._check_kernel_matches_reference(
        num_tokens,
        reduce_group_size,
        hidden_size,
        valid_mode,
        num_rows,
        num_column_partitions,
        seed,
    )

  # Examples from the hypothesis test above. Column slices wider than fit the
  # SparseCore subcore VMEM (e.g. all of a 2048 or 7168 wide `x`) used to fail
  # to compile with a SparseCore allocation failure.
  @parameterized.parameters(
      (1, 1, 2048, "all", 1, 1, 0),
      (298, 1, 2048, "none", 139, 1, 2842),
      (178, 8, 2048, "all", 1, 1, 172592),
      (280, 4, 2048, "none", 2, 1, 48),
      (57, 8, 2048, "random", 1, 1, 10738),
      (1, 1, 7168, "all", 1, 1, 0),
      (185, 2, 7168, "none", 234, 2, 226),
      (100, 8, 7168, "two_per_token", 700, 4, 7),
      (1, 1, 128, "all", 1, None, 0),
      (225, 1, 128, "all", 1, None, 0),
      (225, 1, 2048, "random", 142, 8, 10204415),
      (281, 2, 1024, "none", 52, 2, 275434),
      (61, 1, 2048, "random", 89, 16, 1565),
      (244, 8, 128, "all", 106, 1, 4739),
      # 57 * 128 wide: the default single column slice is reduced in 19
      # chunks.
      (70, 2, 7296, "random", 100, None, 3),
      # Fewer than 16 rows of `x` with 128-column slices failed to compile
      # until `x` was padded to a whole tile.
      (1, 1, 256, "all", 1, 2, 0),
      (1, 1, 256, "random", 8, 2, 5),
      (64, 1, 1024, "all", 1, 8, 0),
      # Dense power-of-two G (2, 4, 16) and sparse G=16.
      (128, 2, 1024, "all", 64, None, 1),
      (128, 4, 1024, "all", 128, None, 2),
      (128, 16, 1024, "all", 256, None, 3),
      (70, 16, 2048, "random", 100, 2, 4),
      # Non-divisor G (`can_be_dense == False`): must take the scatter path.
      (128, 3, 1024, "all", 64, None, 5),
      (128, 10, 1024, "all", 128, None, 6),
      (70, 10, 1024, "random", 100, None, 7),
  )
  def test_kernel_matches_reference_examples(self, *args):
    num_column_partitions = args[5]
    if _is_tpu8i() and num_column_partitions in (8, 16):
      self.skipTest(
          f"{num_column_partitions=} doesn't divide TPU8i's 4 SparseCore"
          " subcores."
      )
    self._check_kernel_matches_reference(*args)

  @parameterized.parameters(
      # Full dense block (direct stores) vs. 1 dropped route (scatter).
      (4, 256),
      (4, 255),
      # 128 valid routes in tokens [0, 32): adjacent pairs with empty tail.
      (4, 128),
      # Genuine 129-route blocks (contiguous and far last token).
      (4, 129),
      (4, 128, 63),
  )
  def test_block_route_dispatch(
      self, reduce_group_size, num_prefix_routes, extra_token=None
  ):
    """Checks custom single-block masks across dense/pair/scatter paths."""
    num_tokens, hidden_size = 64, 1024
    x, indices, topk_weights, _ = test_base.make_inputs(
        num_tokens, reduce_group_size, hidden_size, "all", num_rows=64
    )
    route_ids = jnp.arange(num_tokens * reduce_group_size)
    valid_rows_mask = route_ids < num_prefix_routes
    if extra_token is not None:
      valid_rows_mask = jnp.logical_or(
          valid_rows_mask, route_ids == extra_token * reduce_group_size
      )
    out = pallas_mosaic_tpu_kernel.ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )
    expected = reference.ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )
    _assert_close(out, expected)

  def test_multi_block_subcore_path_transitions(self):
    """Transitions across dense/empty/pair/sparse blocks on the same subcore."""
    tpu_info = pltpu.get_tpu_info()
    # Partition all subcores across columns so `num_row_partitions == 1` and
    # every block runs sequentially on the same subcore, reusing VMEM buffers.
    num_column_partitions = pallas_mosaic_tpu_kernel.num_sparse_cores(tpu_info)
    hidden_size = num_column_partitions * tpu_info.num_lanes
    reduce_group_size = 4
    block_routes = pallas_mosaic_tpu_kernel.TOKEN_BLOCK * reduce_group_size
    route_idx = jnp.arange(block_routes)
    block_masks = [
        jnp.ones((block_routes,), dtype=jnp.bool_),  # dense
        jnp.zeros((block_routes,), dtype=jnp.bool_),  # empty
        jnp.ones((block_routes,), dtype=jnp.bool_),  # dense after empty
        (route_idx % reduce_group_size) < 2,  # pair-add (2 routes/token)
        route_idx < block_routes - 1,  # sparse generic (255 routes)
        jnp.zeros((block_routes,), dtype=jnp.bool_),  # empty after sparse
    ]
    num_tokens = len(block_masks) * pallas_mosaic_tpu_kernel.TOKEN_BLOCK
    x, indices, topk_weights, _ = test_base.make_inputs(
        num_tokens, reduce_group_size, hidden_size, "all", num_rows=64
    )
    valid_rows_mask = jnp.concatenate(block_masks)
    out = pallas_mosaic_tpu_kernel.ragged_gather_reduce(
        x,
        indices,
        topk_weights,
        valid_rows_mask,
        reduce_group_size,
        num_column_partitions=num_column_partitions,
    )
    expected = reference.ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )
    _assert_close(out, expected)

  @parameterized.parameters("random", "none", "uneven_pairs")
  def test_masked_tail_and_empty_block_ignore_non_finite_x0(self, valid_mode):
    """Padded invalid slots must not read NaN/Inf from row 0 or row 1."""
    num_tokens, reduce_group_size, hidden_size = 130, 8, 1024
    x, indices, topk_weights, valid_rows_mask = test_base.make_inputs(
        num_tokens, reduce_group_size, hidden_size, valid_mode, num_rows=64
    )
    # Point valid routes away from rows 0 and 1, then poison both with NaN/Inf
    # (a zeroed inverted-parity slot decodes to row 1).
    indices = jnp.maximum(indices, 2)
    x = x.at[:2, : hidden_size // 2].set(jnp.nan)
    x = x.at[:2, hidden_size // 2 :].set(jnp.inf)
    out = pallas_mosaic_tpu_kernel.ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )
    expected = reference.ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )
    _assert_close(out, expected)

  @parameterized.product(
      col_size=(128, 896, 1024, 2048, 7168, 7296), reduce_group_size=(1, 8, 64)
  )
  def test_col_chunk_fits_vmem(self, col_size, reduce_group_size):
    tpu_info = pltpu.get_tpu_info()
    chunk_size = pallas_mosaic_tpu_kernel.select_col_chunk_size(
        col_size, reduce_group_size, tpu_info
    )
    self.assertIsNotNone(chunk_size)
    self.assertEqual(col_size % chunk_size, 0)
    self.assertEqual(chunk_size % tpu_info.num_lanes, 0)
    self.assertLessEqual(
        pallas_mosaic_tpu_kernel.subcore_vmem_bytes(
            chunk_size, reduce_group_size, tpu_info
        ),
        tpu_info.sparse_core.vmem_capacity_bytes,
    )

  def test_kernel_rejects_too_large_reduce_group_size(self):
    reduce_group_size = 1024
    x = jnp.zeros((64, 128), jnp.bfloat16)
    routes = jnp.zeros((reduce_group_size,), jnp.int32)
    with self.assertRaisesRegex(ValueError, "reduce_group_size"):
      pallas_mosaic_tpu_kernel.ragged_gather_reduce(
          x, routes, routes.astype(x.dtype), routes > 0, reduce_group_size
      )
    with self.assertRaises(NotImplementedError):
      pallas_mosaic_tpu.PallasTpuRaggedGatherReduce()(
          x,
          routes,
          routes.astype(x.dtype),
          routes > 0,
          reduce_group_size=reduce_group_size,
      )

  def _check_kernel_matches_reference(
      self,
      num_tokens,
      reduce_group_size,
      hidden_size,
      valid_mode,
      num_rows,
      num_column_partitions,
      seed,
  ):
    x, indices, topk_weights, valid_rows_mask = test_base.make_inputs(
        num_tokens, reduce_group_size, hidden_size, valid_mode, num_rows, seed
    )

    out = pallas_mosaic_tpu_kernel.ragged_gather_reduce(
        x,
        indices,
        topk_weights,
        valid_rows_mask,
        reduce_group_size,
        num_column_partitions=num_column_partitions,
    )
    expected = reference.ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )

    self.assertEqual(out.shape, (num_tokens, hidden_size))
    _assert_close(out, expected)

  def test_kernel_rejects_float32(self):
    x = jnp.zeros((64, 128), jnp.float32)
    routes = jnp.zeros((64,), jnp.int32)
    with self.assertRaisesRegex(ValueError, "bfloat16"):
      pallas_mosaic_tpu_kernel.ragged_gather_reduce(
          x, routes, routes.astype(x.dtype), routes > 0, 8
      )

  def test_kernel_rejects_invalid_num_column_partitions(self):
    x = jnp.zeros((64, 128), jnp.bfloat16)
    routes = jnp.zeros((64,), jnp.int32)
    with self.assertRaisesRegex(ValueError, "num_column_partitions"):
      pallas_mosaic_tpu_kernel.ragged_gather_reduce(
          x,
          routes,
          routes.astype(x.dtype),
          routes > 0,
          8,
          num_column_partitions=2,
      )

  def test_op_rejects_float32(self):
    x = jnp.zeros((64, 128), jnp.float32)
    routes = jnp.zeros((64,), jnp.int32)
    with self.assertRaises(NotImplementedError):
      pallas_mosaic_tpu.PallasTpuRaggedGatherReduce()(
          x, routes, routes.astype(x.dtype), routes > 0, reduce_group_size=8
      )

  @parameterized.parameters(
      (70, 2, 1024, "random"),
      # A full G=2 block (128 routes) skips the `> 128` adjacent-pair check.
      (64, 2, 64, "all"),
      (128, 4, 512, "two_per_token"),
      (128, 4, 512, "uneven_pairs"),
  )
  def test_route_metadata_compacts_and_sanitizes(
      self, num_tokens, reduce_group_size, padded_num_tokens, valid_mode
  ):
    """Checks `_route_metadata` compaction, sanitization, tail padding, and counts.

    Poisons invalid slots with `-1` indices and `NaN` weights, then verifies
    that valid routes stay in token order at the front of each block, invalid
    slots and trailing padding blocks are zeroed, and route counts detect
    adjacent-pair vs. uneven-pair blocks.
    """
    _, indices, weights, mask = test_base.make_inputs(
        num_tokens, reduce_group_size, 128, valid_mode=valid_mode, num_rows=64
    )
    # Exercise upper bits of `source_row >> 1` adjacent to ROUTE_PARITY_BIT
    # without allocating a full-size `x`.
    max_rows = pallas_mosaic_tpu_kernel.MAX_SOURCE_ROWS
    valid_pos = np.flatnonzero(np.asarray(mask))[:2]
    indices = indices.at[valid_pos].set(
        jnp.array([max_rows - 2, max_rows - 1], dtype=jnp.int32)
    )
    bad_indices = jnp.where(mask, indices, -1)
    bad_weights = jnp.where(mask, weights, jnp.bfloat16(float("nan")))
    meta, out_weights, counts = pallas_mosaic_tpu_kernel._route_metadata(
        bad_indices,
        bad_weights,
        mask,
        num_tokens=num_tokens,
        padded_num_tokens=padded_num_tokens,
        reduce_group_size=reduce_group_size,
    )
    block_size = pallas_mosaic_tpu_kernel.TOKEN_BLOCK * reduce_group_size
    num_blocks = padded_num_tokens // pallas_mosaic_tpu_kernel.TOKEN_BLOCK
    meta_2d = np.asarray(meta).reshape(num_blocks, block_size)
    weights_2d = np.asarray(out_weights).reshape(num_blocks, block_size)
    counts_2d = np.asarray(counts).reshape(
        num_blocks, pallas_mosaic_tpu_kernel.TOKEN_SUBCHUNK
    )
    # Check active blocks match compacted valid entries and padded slots are 0.
    valid_2d = np.asarray(mask).reshape(num_tokens, reduce_group_size)
    idx_2d = np.asarray(indices).reshape(num_tokens, reduce_group_size)
    w_2d = np.asarray(weights, np.float32).reshape(
        num_tokens, reduce_group_size
    )
    rib = pallas_mosaic_tpu_kernel.ROUTE_INDEX_BITS
    rpb = pallas_mosaic_tpu_kernel.ROUTE_PARITY_BIT
    for b in range(num_blocks):
      t0 = b * pallas_mosaic_tpu_kernel.TOKEN_BLOCK
      t1 = min(t0 + pallas_mosaic_tpu_kernel.TOKEN_BLOCK, num_tokens)
      expected_meta = []
      expected_w = []
      for t in range(t0, t1):
        for g in range(reduce_group_size):
          if valid_2d[t, g]:
            idx = int(idx_2d[t, g])
            expected_meta.append(
                (idx >> 1) | ((~idx & 1) << rpb) | ((t - t0) << rib)
            )
            expected_w.append(float(w_2d[t, g]))
      n = len(expected_meta)
      np.testing.assert_array_equal(meta_2d[b, :n], expected_meta)
      np.testing.assert_array_equal(meta_2d[b, n:], 0)
      np.testing.assert_array_equal(weights_2d[b, :n], expected_w)
      np.testing.assert_array_equal(weights_2d[b, n:], 0.0)
      # Two-route blocks without adjacent equal pairs report a negated count.
      two_route_count = 2 * pallas_mosaic_tpu_kernel.TOKEN_BLOCK
      expected_count = (
          -n if (valid_mode == "uneven_pairs" and n == two_route_count) else n
      )
      np.testing.assert_array_equal(counts_2d[b], expected_count)


if __name__ == "__main__":
  absltest.main()
