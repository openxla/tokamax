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
"""Tests for batch metadata and the dense + sparse virtual page table."""

import math
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.batched_rpa.kernel import configs as rpa_configs
from tokamax._src.ops.experimental.qsa.common import batch as batch_lib
from tokamax._src.ops.experimental.qsa.common import config as config_lib
from tokamax._src.ops.experimental.qsa.page_table import virtual_pages

_PAGE_SIZE = 16
_FP8 = jnp.float8_e4m3fn


def _config(**kwargs) -> config_lib.QsaConfig:
  defaults = dict(
      num_q_heads=4,
      num_kv_heads=1,
      head_dim=256,
      index_num_heads=4,
      index_head_dim=128,
      compress_ratio=4,
      topk_blocks=512,
  )
  defaults.update(kwargs)
  return config_lib.QsaConfig(**defaults)


def _blocks(
    bkv_sz: int = 512, batch_size: int = 2, bq_sz: int = 1, bq_c_sz: int = 1
) -> rpa_configs.BlockSizes:
  return rpa_configs.BlockSizes(
      bq_sz=bq_sz, bq_c_sz=bq_c_sz, bkv_sz=bkv_sz, batch_size=batch_size
  )


def _inputs(**overrides) -> dict[str, Any]:
  """Valid `validate_inputs` kwargs for `_config()` with overrides."""
  num_tokens = 8
  inputs = dict(
      q=np.zeros((num_tokens, 4, 256), jnp.bfloat16),
      k=np.zeros((num_tokens, 1, 256), jnp.bfloat16),
      v=np.zeros((num_tokens, 1, 256), jnp.bfloat16),
      index_q=np.zeros((num_tokens, 4, 128), jnp.bfloat16),
      index_k=np.zeros((num_tokens, 128), jnp.bfloat16),
      main_pool=np.zeros((4, _PAGE_SIZE, 1, 2, 256), jnp.bfloat16),
      index_pool=np.zeros((4, 2, 2, 128), jnp.bfloat16),
      raw_ring=np.zeros((2, 8, 128), jnp.bfloat16),
      seq_lens=np.zeros((2,), jnp.int32),
      query_start_loc=np.zeros((3,), jnp.int32),
      block_tables=np.zeros((2, 4), jnp.int32),
  )
  inputs.update(overrides)
  return inputs


_FP8_POOL = np.zeros((4, _PAGE_SIZE, 1, 4, 128), _FP8)


def _virtual_page(table_row: np.ndarray, block: int, cr: int) -> int:
  pos = block * cr
  return (table_row[pos // _PAGE_SIZE] * _PAGE_SIZE + pos % _PAGE_SIZE) // cr


def _random_tables(num_rows: int, pages_per_seq: int, seed: int = 0):
  rng = np.random.default_rng(seed)
  perm = rng.permutation(num_rows * pages_per_seq).astype(np.int32)
  return perm.reshape(num_rows, pages_per_seq)


class ConfigTest(parameterized.TestCase):

  def test_default_index_scale(self):
    self.assertEqual(_config().default_index_scale, 128**-0.5)
    self.assertEqual(_config(index_scale=0.25).default_index_scale, 0.25)

  @parameterized.parameters(3, 6, 12)
  def test_rejects_non_power_of_two_compress_ratio(self, compress_ratio):
    with self.assertRaisesRegex(ValueError, "power-of-two compress_ratio"):
      _config(compress_ratio=compress_ratio)

  def test_rope_dim_error_names_the_field(self):
    with self.assertRaisesRegex(ValueError, "self.rope_dim=3"):
      _config(rope_dim=3)

  @parameterized.parameters(
      "num_q_heads",
      "num_kv_heads",
      "head_dim",
      "index_num_heads",
      "index_head_dim",
      "compress_ratio",
      "topk_blocks",
      "chunk_size",
      "page_alignment",
  )
  def test_rejects_non_positive_fields(self, name):
    for value in (0, -1):
      with self.assertRaisesRegex(ValueError, f"Expected {name} > 0"):
        _config(**{name: value})

  def test_rope_dim_bounds(self):
    with self.assertRaisesRegex(ValueError, "non-negative even rope_dim"):
      _config(rope_dim=-2)
    self.assertEqual(_config(rope_dim=128).rope_dim, 128)

  def test_sm_scale(self):
    self.assertEqual(_config().sm_scale, 256**-0.5)
    self.assertEqual(_config(scale=0.1).sm_scale, 0.1)

  def test_schedule_one_step_below_capacity_is_accepted(self):
    # 2047 rows * 5 tiles / 5 rows per step = MAX_SCHEDULE_STEPS - 1 steps.
    config = _config(decode_block_sizes=_blocks(batch_size=5), chunk_size=2047)
    self.assertEqual(
        config.chunk_size, config_lib.QsaConfig.MAX_SCHEDULE_STEPS - 1
    )

  @parameterized.named_parameters(
      ("heads_not_divisible", dict(num_q_heads=3, num_kv_heads=2), "divisible"),
      ("rope_dim_too_large", dict(rope_dim=130), "rope_dim=130"),
      ("bkv_sz_zero", dict(decode_block_sizes=_blocks(bkv_sz=0)), "positive"),
      (
          "bkv_sz_negative",
          dict(decode_block_sizes=_blocks(bkv_sz=-4)),
          "positive",
      ),
      (
          "batch_size_zero",
          dict(prefill_block_sizes=_blocks(batch_size=0)),
          "positive",
      ),
      (
          "batch_size_negative",
          dict(decode_block_sizes=_blocks(batch_size=-1)),
          "positive",
      ),
      (
          "bkv_sz_not_page_multiple",
          dict(decode_block_sizes=_blocks(bkv_sz=510)),
          "virtual page size",
      ),
      ("chunk_size_overflow", dict(chunk_size=1024), "reduce chunk_size"),
      (
          "bq_sz_zero",
          dict(decode_block_sizes=_blocks(bq_sz=0)),
          "positive bq_sz, bq_c_sz",
      ),
      (
          "bq_c_sz_negative",
          dict(prefill_block_sizes=_blocks(bq_c_sz=-1)),
          "positive bq_sz, bq_c_sz",
      ),
      # 5 tiles per row and 5 rows per step: 2048 rows need exactly
      # MAX_SCHEDULE_STEPS steps, which leaves no room for the trailing flush.
      (
          "schedule_exactly_full",
          dict(decode_block_sizes=_blocks(batch_size=5), chunk_size=2048),
          r"2048 decode schedule steps per call \(>= 2048\)",
      ),
  )
  def test_rejects_invalid_config(self, kwargs, regex):
    with self.assertRaisesRegex(ValueError, regex):
      _config(**kwargs)

  def test_rejects_unsupported_kv_layout(self):
    with self.assertRaisesRegex(NotImplementedError, "HEAD_ALONG_SUBLANE"):
      _config(kv_layout=rpa_configs.KVLayout.SEQ_ALONG_LANE)

  def test_grouped_prefill_defaults_and_properties(self):
    cfg = _config()
    self.assertEqual(cfg.prefill_group_size, 16)
    self.assertEqual(
        cfg.effective_prefill_block_sizes,
        rpa_configs.BlockSizes(bq_sz=16, bq_c_sz=8, bkv_sz=512, batch_size=2),
    )
    self.assertEqual(cfg.effective_max_union_blocks, 8320)
    self.assertEqual(cfg.effective_prefill_chunk_groups, 62)

    cr1 = _config(compress_ratio=1)
    self.assertEqual(cr1.effective_prefill_block_sizes.bkv_sz, 128)
    self.assertEqual(cr1.effective_prefill_chunk_groups, 62)

    verify = _config(prefill_group_size=4)
    self.assertEqual(verify.effective_prefill_block_sizes.bq_sz, 4)
    self.assertEqual(verify.effective_prefill_block_sizes.bq_c_sz, 4)
    self.assertEqual(verify.effective_max_union_blocks, 2176)

    ungrouped = _config(prefill_group_size=1)
    self.assertEqual(
        ungrouped.effective_prefill_block_sizes,
        rpa_configs.BlockSizes(bq_sz=16, bq_c_sz=16, bkv_sz=128, batch_size=1),
    )

  @parameterized.named_parameters(
      ("group_size_zero", dict(prefill_group_size=0), "prefill_group_size > 0"),
      ("group_size_gt_32", dict(prefill_group_size=33), "group_size <= 32"),
      (
          "max_union_below_span",
          dict(prefill_group_size=16, compress_ratio=4, max_union_blocks=4),
          "max_union_blocks",
      ),
      (
          "prefill_chunk_groups_zero",
          dict(prefill_chunk_groups=0),
          "prefill_chunk_groups > 0",
      ),
      (
          "ungrouped_max_union_blocks_zero",
          dict(prefill_group_size=1, max_union_blocks=0),
          "max_union_blocks > 0",
      ),
      (
          "ungrouped_prefill_chunk_groups_zero",
          dict(prefill_group_size=1, prefill_chunk_groups=0),
          "prefill_chunk_groups > 0",
      ),
      (
          "prefill_chunk_groups_overflow",
          dict(prefill_chunk_groups=63),
          "prefill schedule steps",
      ),
      (
          "prefill_bkv_exceeds_bitmask_lanes",
          dict(
              compress_ratio=1,
              prefill_block_sizes=_blocks(bkv_sz=256, bq_sz=16, bq_c_sz=8),
          ),
          "page_bitmask",
      ),
      (
          "single_group_exceeds_schedule",
          dict(
              prefill_group_size=16,
              topk_blocks=512,
              compress_ratio=4,
              prefill_chunk_groups=1,
              prefill_block_sizes=_blocks(
                  bkv_sz=8, batch_size=2, bq_sz=16, bq_c_sz=8
              ),
          ),
          r"single grouped prefill row needs 2080 schedule steps",
      ),
  )
  def test_rejects_invalid_grouped_config(self, kwargs, regex):
    with self.assertRaisesRegex(ValueError, regex):
      _config(**kwargs)

  def test_rejects_group_union_vreg_overflow(self):
    with self.assertRaisesRegex(NotImplementedError, "group_union_pallas_tc"):
      _config(prefill_group_size=16, topk_blocks=2048, chunk_size=128)
    self.assertEqual(
        _config(
            prefill_group_size=1, topk_blocks=2048, chunk_size=128
        ).prefill_group_size,
        1,
    )

  @parameterized.named_parameters(
      ("bf16", (1, 2, 256), jnp.bfloat16, 1),
      ("fp8", (1, 4, 128), _FP8, 2),
      ("bf16_two_heads", (2, 2, 256), jnp.bfloat16, 1),
  )
  def test_kv_row_layout_accepts_valid_pools(self, trailing, dtype, folds):
    num_kv_heads = trailing[0]
    layout = config_lib.KvRowLayout.from_pool(
        (4, _PAGE_SIZE, *trailing), dtype, num_kv_heads, 256
    )
    self.assertEqual(layout.num_folds, folds)
    self.assertEqual(layout.kv_packing, trailing[1])
    self.assertEqual(layout.num_rows, 2 * num_kv_heads * folds)
    self.assertEqual(layout.folded_head_dim, 256 // folds)

  @parameterized.named_parameters(
      ("bf16_zero_packing", (1, 0, 256), jnp.bfloat16, r"\(1, 2, 256\)"),
      ("bf16_unpacked", (2, 1, 256), jnp.bfloat16, r"\(1, 2, 256\)"),
      ("fp8_bf16_packing", (2, 2, 128), _FP8, r"\(1, 4, 128\)"),
      ("fp8_zero_packing", (1, 0, 128), _FP8, r"\(1, 4, 128\)"),
      ("bf16_wrong_dim", (1, 2, 128), jnp.bfloat16, r"\(1, 2, 256\)"),
      ("float64", (1, 1, 256), jnp.float64, "Unsupported"),
      ("int8", (1, 4, 128), jnp.int8, "floating-point main pool"),
      ("uint8", (1, 4, 128), jnp.uint8, "floating-point main pool"),
      ("int16", (1, 2, 256), jnp.int16, "floating-point main pool"),
      ("uint16", (1, 2, 256), jnp.uint16, "floating-point main pool"),
      ("int32", (2, 1, 256), jnp.int32, "floating-point main pool"),
      ("int4", (1, 8, 128), jnp.int4, "Unsupported"),
      ("uint4", (1, 8, 128), jnp.uint4, "Unsupported"),
  )
  def test_kv_row_layout_rejects_invalid_pools(self, trailing, dtype, regex):
    with self.assertRaisesRegex(ValueError, regex):
      config_lib.KvRowLayout.from_pool(
          (4, _PAGE_SIZE, *trailing), dtype, 1, 256
      )

  def test_kv_row_layout_rejects_non_5d_shape(self):
    with self.assertRaisesRegex(ValueError, "5D main pool shape"):
      config_lib.KvRowLayout.from_pool(
          (4, _PAGE_SIZE, 2, 256), jnp.bfloat16, 1, 256
      )

  def test_validate_inputs_accepts_valid_inputs(self):
    config = _config()
    config.validate_inputs(**_inputs())
    config.validate_inputs(
        **_inputs(
            main_pool=_FP8_POOL,
            k_scale=0.5,
            v_scale=2.0,
            q_scale=0.25,
            distribution=np.zeros((3,), jnp.int32),
            index_norm_weight=np.ones((128,), jnp.float32),
            index_weights=np.ones((8, 4), jnp.float32),
            block_tables=np.zeros((8,), jnp.int32),
        )
    )

  @parameterized.named_parameters(
      ("2d_tables", (2, 3)),
      ("flat_tables", (6,)),
  )
  def test_validate_inputs_accepts_decoupled_index_tables(self, table_shape):
    # Index pages hold 8 blocks (vs. 4 per main page) under separate tables.
    _config().validate_inputs(
        **_inputs(
            index_pool=np.zeros((3, 4, 2, 128), jnp.bfloat16),
            index_block_tables=np.zeros(table_shape, jnp.int32),
            raw_ring=np.zeros((5, 4, 128), jnp.bfloat16),
            raw_ring_indices=np.array([3, -1], jnp.int32),
        )
    )

  @parameterized.named_parameters(
      (
          "page_size_zero",
          dict(main_pool=np.zeros((4, 0, 1, 2, 256), jnp.bfloat16)),
          "page_size > 0",
      ),
      ("token_shape", dict(k=np.zeros((7, 1, 256))), r"k\.shape"),
      ("bf16_k_scale", dict(k_scale=1.0), "q_scale=None"),
      ("bf16_q_scale", dict(q_scale=0.5), "q_scale=None"),
      (
          "fp8_missing_k_scale",
          dict(main_pool=_FP8_POOL, v_scale=1.0),
          "k_scale",
      ),
      (
          "fp8_zero_k_scale",
          dict(main_pool=_FP8_POOL, k_scale=0.0, v_scale=1.0),
          "k_scale",
      ),
      (
          "fp8_negative_v_scale",
          dict(main_pool=_FP8_POOL, k_scale=1.0, v_scale=-1.0),
          "v_scale",
      ),
      (
          "fp8_inf_v_scale",
          dict(main_pool=_FP8_POOL, k_scale=1.0, v_scale=math.inf),
          "v_scale",
      ),
      (
          "fp8_nan_k_scale",
          dict(main_pool=_FP8_POOL, k_scale=math.nan, v_scale=1.0),
          "k_scale",
      ),
      (
          "fp8_int_k_scale",
          dict(main_pool=_FP8_POOL, k_scale=1, v_scale=1.0),
          "k_scale",
      ),
      (
          "fp8_array_v_scale",
          dict(main_pool=_FP8_POOL, k_scale=1.0, v_scale=np.float32(1.0)),
          "v_scale",
      ),
      (
          "fp8_zero_q_scale",
          dict(main_pool=_FP8_POOL, k_scale=1.0, v_scale=1.0, q_scale=0.0),
          "q_scale",
      ),
      (
          "distribution_shape",
          dict(distribution=np.zeros((2,), jnp.int32)),
          r"distribution\.shape",
      ),
      (
          "distribution_dtype",
          dict(distribution=np.zeros((3,), jnp.float32)),
          "int32 distribution",
      ),
      (
          "index_norm_weight_shape",
          dict(index_norm_weight=np.ones((128, 1))),
          r"index_norm_weight\.shape",
      ),
      (
          "seq_lens_dtype",
          dict(seq_lens=np.zeros((2,), jnp.float32)),
          "int32 seq_lens",
      ),
      (
          "query_start_loc_shape",
          dict(query_start_loc=np.zeros((2,), jnp.int32)),
          r"query_start_loc\.shape",
      ),
      (
          "block_tables_shape",
          dict(block_tables=np.zeros((3, 4), jnp.int32)),
          "block_tables",
      ),
      (
          "block_tables_1d_not_divisible",
          dict(block_tables=np.zeros((5,), jnp.int32)),
          "block_tables",
      ),
      (
          "block_tables_2d_zero_pages",
          dict(block_tables=np.zeros((2, 0), jnp.int32)),
          "pages_per_seq > 0",
      ),
      (
          "block_tables_1d_zero_pages",
          dict(block_tables=np.zeros((0,), jnp.int32)),
          "pages_per_seq > 0",
      ),
      (
          "index_weights_shape",
          dict(index_weights=np.ones((8, 3), jnp.float32)),
          r"index_weights\.shape",
      ),
      (
          "zero_tokens",
          dict(q=np.zeros((0, 4, 256), jnp.bfloat16)),
          "num_tokens > 0",
      ),
      (
          "zero_pages",
          dict(main_pool=np.zeros((0, _PAGE_SIZE, 1, 2, 256), jnp.bfloat16)),
          "num_pages > 0",
      ),
      (
          "zero_sequences",
          dict(
              seq_lens=np.zeros((0,), jnp.int32),
              query_start_loc=np.zeros((1,), jnp.int32),
              block_tables=np.zeros((0, 4), jnp.int32),
          ),
          "max_num_seqs > 0",
      ),
      (
          "main_pool_not_5d",
          dict(main_pool=np.zeros((4, _PAGE_SIZE, 2, 256), jnp.bfloat16)),
          "5D main_pool",
      ),
      (
          "page_size_not_block_multiple",
          dict(main_pool=np.zeros((4, 6, 1, 2, 256), jnp.bfloat16)),
          "multiple of",
      ),
      (
          "seq_lens_not_1d",
          dict(seq_lens=np.zeros((2, 1), jnp.int32)),
          "1D seq_lens",
      ),
      (
          "main_pool_int8",
          dict(main_pool=np.zeros((4, _PAGE_SIZE, 1, 4, 128), jnp.int8)),
          "floating-point main pool",
      ),
      (
          "main_pool_uint8",
          dict(main_pool=np.zeros((4, _PAGE_SIZE, 1, 4, 128), jnp.uint8)),
          "floating-point main pool",
      ),
      (
          "main_pool_int16",
          dict(main_pool=np.zeros((4, _PAGE_SIZE, 1, 2, 256), jnp.int16)),
          "floating-point main pool",
      ),
      (
          "main_pool_int4",
          dict(main_pool=np.zeros((4, _PAGE_SIZE, 1, 8, 128), jnp.int4)),
          "Unsupported main pool",
      ),
      (
          "main_pool_uint4",
          dict(main_pool=np.zeros((4, _PAGE_SIZE, 1, 8, 128), jnp.uint4)),
          "Unsupported main pool",
      ),
      (
          "index_pool_not_4d",
          dict(index_pool=np.zeros((4, _PAGE_SIZE, 1, 2, 256), jnp.bfloat16)),
          "blocks_per_index_page // 2, 2",
      ),
      (
          "index_pool_wrong_dim",
          dict(index_pool=np.zeros((4, 2, 2, 64), jnp.bfloat16)),
          "blocks_per_index_page // 2, 2",
      ),
      (
          "index_pool_float32",
          dict(index_pool=np.zeros((4, 2, 2, 128), jnp.float32)),
          "bfloat16 index_pool",
      ),
      (
          "index_pool_uint16",
          dict(index_pool=np.zeros((4, 2, 2, 128), jnp.uint16)),
          "bfloat16 index_pool",
      ),
      (
          "index_pool_zero_pages",
          dict(index_pool=np.zeros((0, 2, 2, 128), jnp.bfloat16)),
          "num_index_pages > 0",
      ),
      (
          "index_pool_zero_slots",
          dict(index_pool=np.zeros((4, 0, 2, 128), jnp.bfloat16)),
          "num_index_pages > 0",
      ),
      (
          "index_pool_page_mismatch",
          dict(index_pool=np.zeros((4, 4, 2, 128), jnp.bfloat16)),
          "blocks_per_index_page must be 4",
      ),
      (
          "index_pool_fewer_pages_than_shared_tables",
          dict(index_pool=np.zeros((3, 2, 2, 128), jnp.bfloat16)),
          "at least num_pages=4 pages",
      ),
      (
          "raw_ring_fewer_slots_than_requests",
          dict(raw_ring=np.zeros((1, 8, 128), jnp.bfloat16)),
          "at least max_num_seqs=2 slots",
      ),
      (
          "raw_ring_not_3d",
          dict(raw_ring=np.zeros((2, 8, 128, 1), jnp.bfloat16)),
          "raw_ring of shape",
      ),
      (
          "raw_ring_wrong_dim",
          dict(raw_ring=np.zeros((2, 8, 64), jnp.bfloat16)),
          "raw_ring of shape",
      ),
      (
          "raw_ring_float32",
          dict(raw_ring=np.zeros((2, 8, 128), jnp.float32)),
          "bfloat16 raw_ring",
      ),
      (
          "raw_ring_zero_slots",
          dict(raw_ring=np.zeros((0, 8, 128), jnp.bfloat16)),
          "num_ring_slots > 0",
      ),
      (
          "raw_ring_zero_size",
          dict(raw_ring=np.zeros((2, 0, 128), jnp.bfloat16)),
          "num_ring_slots > 0",
      ),
      (
          "raw_ring_not_block_multiple",
          dict(raw_ring=np.zeros((2, 6, 128), jnp.bfloat16)),
          "num_ring_slots > 0",
      ),
      (
          "index_block_tables_shape",
          dict(index_block_tables=np.zeros((3, 4), jnp.int32)),
          "index_block_tables of shape",
      ),
      (
          "index_block_tables_zero_pages",
          dict(index_block_tables=np.zeros((2, 0), jnp.int32)),
          r"index_block_tables\.shape",
      ),
      (
          "index_block_tables_dtype",
          dict(index_block_tables=np.zeros((2, 4), jnp.float32)),
          "int32 index_block_tables",
      ),
      (
          "raw_ring_indices_shape",
          dict(raw_ring_indices=np.zeros((3,), jnp.int32)),
          r"raw_ring_indices\.shape",
      ),
      (
          "raw_ring_indices_dtype",
          dict(raw_ring_indices=np.zeros((2,), jnp.float32)),
          "int32 raw_ring_indices",
      ),
  )
  def test_validate_inputs_rejects(self, overrides, regex):
    with self.assertRaisesRegex(ValueError, regex):
      _config().validate_inputs(**_inputs(**overrides))


class TokenMetadataTest(absltest.TestCase):

  def test_ragged_batch_with_empty_request_and_padding(self):
    query_start_loc = jnp.array([0, 1, 4, 4, 6], jnp.int32)
    seq_lens = jnp.array([10, 3, 0, 7], jnp.int32)
    tokens = batch_lib.token_metadata(query_start_loc, seq_lens, 8)
    np.testing.assert_array_equal(tokens.req_ids, [0, 1, 1, 1, 3, 3, 0, 0])
    np.testing.assert_array_equal(
        tokens.positions, [9, 0, 1, 2, 5, 6, -1, -1]
    )
    np.testing.assert_array_equal(tokens.valid, [1] * 6 + [0] * 2)
    np.testing.assert_array_equal(
        tokens.query_lengths, [10, 1, 2, 3, 6, 7, 0, 0]
    )
    self.assertEqual(int(tokens.num_active), 6)

  def test_num_seqs_limits_active_rows(self):
    query_start_loc = jnp.array([0, 1, 4, 4, 6], jnp.int32)
    seq_lens = jnp.array([10, 3, 0, 7], jnp.int32)
    tokens = batch_lib.token_metadata(
        query_start_loc, seq_lens, 8, num_seqs=jnp.int32(2)
    )
    self.assertEqual(int(tokens.num_active), 4)
    np.testing.assert_array_equal(tokens.valid, [1] * 4 + [0] * 4)
    np.testing.assert_array_equal(tokens.req_ids, [0, 1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(
        tokens.positions, [9, 0, 1, 2, -1, -1, -1, -1]
    )
    np.testing.assert_array_equal(
        tokens.query_lengths, [10, 1, 2, 3, 0, 0, 0, 0]
    )

  def test_zero_padded_query_start_loc_tail(self):
    # max_num_seqs=6 with only 2 active requests; inactive slots are zeroed.
    query_start_loc = jnp.array([0, 3, 5, 0, 0, 0, 0], jnp.int32)
    seq_lens = jnp.array([10, 4, 0, 0, 0, 0], jnp.int32)
    for num_seqs in (2, jnp.int32(2)):
      tokens = batch_lib.token_metadata(
          query_start_loc, seq_lens, 8, num_seqs=num_seqs
      )
      np.testing.assert_array_equal(tokens.req_ids, [0, 0, 0, 1, 1, 0, 0, 0])
      np.testing.assert_array_equal(
          tokens.positions, [7, 8, 9, 2, 3, -1, -1, -1]
      )
      np.testing.assert_array_equal(tokens.valid, [1] * 5 + [0] * 3)
      np.testing.assert_array_equal(
          tokens.query_lengths, [8, 9, 10, 3, 4, 0, 0, 0]
      )
      self.assertEqual(int(tokens.num_active), 5)

  def test_no_active_requests(self):
    tokens = batch_lib.token_metadata(
        jnp.array([0, 2, 5], jnp.int32),
        jnp.array([4, 5], jnp.int32),
        4,
        num_seqs=jnp.int32(0),
    )
    self.assertEqual(int(tokens.num_active), 0)
    np.testing.assert_array_equal(tokens.valid, [0] * 4)
    np.testing.assert_array_equal(tokens.req_ids, [0] * 4)
    np.testing.assert_array_equal(tokens.positions, [-1] * 4)

  def test_out_of_range_counts_are_clamped(self):
    query_start_loc = jnp.array([0, 10], jnp.int32)
    seq_lens = jnp.array([10], jnp.int32)
    # A negative dynamic `num_seqs` means no active request.
    tokens = batch_lib.token_metadata(
        query_start_loc, seq_lens, 4, num_seqs=jnp.int32(-1)
    )
    self.assertEqual(int(tokens.num_active), 0)
    np.testing.assert_array_equal(tokens.valid, [0] * 4)
    # `query_start_loc[num_seqs] > num_tokens`: only `num_tokens` rows exist.
    tokens = batch_lib.token_metadata(query_start_loc, seq_lens, 4)
    self.assertEqual(int(tokens.num_active), 4)
    np.testing.assert_array_equal(tokens.positions, [0, 1, 2, 3])

  def test_empty_first_request(self):
    tokens = batch_lib.token_metadata(
        jnp.array([0, 0, 3], jnp.int32), jnp.array([5, 7], jnp.int32), 4
    )
    np.testing.assert_array_equal(tokens.req_ids, [1, 1, 1, 0])
    np.testing.assert_array_equal(tokens.positions, [4, 5, 6, -1])
    np.testing.assert_array_equal(tokens.valid, [1, 1, 1, 0])
    self.assertEqual(int(tokens.num_active), 3)

  def test_reshape_block_tables(self):
    flat = jnp.arange(12, dtype=jnp.int32)
    self.assertEqual(batch_lib.reshape_block_tables(flat, 3).shape, (3, 4))
    self.assertEqual(
        batch_lib.reshape_block_tables(flat.reshape(3, 4), 3).shape, (3, 4)
    )


class VirtualPageTableTest(parameterized.TestCase):

  @parameterized.parameters(
      (512, 640), (1, 128), (100, 128), (127, 128), (128, 256), (300, 384)
  )
  def test_num_virtual_cols_is_lane_aligned(self, topk_blocks, expected):
    config = _config(topk_blocks=topk_blocks)
    self.assertEqual(config.num_virtual_cols, expected)
    self.assertEqual(config.num_virtual_cols % 128, 0)

  def test_dense_rows_use_sequential_pages(self):
    config = _config()
    self.assertEqual(config.dense_kv_limit, 2051)
    lengths = np.array([1, 3, 4, 5, 517, 2048, 2051], np.int32)
    tables = _random_tables(len(lengths), pages_per_seq=130)
    blocks = -jnp.ones((len(lengths), 512), jnp.int32)
    pages, kv_lens = virtual_pages.build_virtual_page_table(
        blocks,
        jnp.asarray(lengths),
        jnp.asarray(tables),
        config=config,
        page_size=_PAGE_SIZE,
    )
    self.assertEqual(pages.shape, (len(lengths), 640))
    np.testing.assert_array_equal(kv_lens, lengths)
    pages = np.asarray(pages)
    for row, length in enumerate(lengths):
      num_used = -(-length // 4)
      expected = [_virtual_page(tables[row], b, 4) for b in range(num_used)]
      np.testing.assert_array_equal(pages[row, :num_used], expected)
      np.testing.assert_array_equal(pages[row, num_used:], 0)

  def test_sparse_rows_use_selected_blocks_then_tail(self):
    config = _config()
    lengths = np.array([2052, 3001, 4096, 4099], np.int32)
    tables = _random_tables(len(lengths), pages_per_seq=260, seed=1)
    rng = np.random.default_rng(2)
    blocks = np.stack(
        [rng.permutation(length // 4)[:512] for length in lengths]
    ).astype(np.int32)
    pages, kv_lens = virtual_pages.build_virtual_page_table(
        jnp.asarray(blocks),
        jnp.asarray(lengths),
        jnp.asarray(tables),
        config=config,
        page_size=_PAGE_SIZE,
    )
    np.testing.assert_array_equal(kv_lens, 512 * 4 + lengths % 4)
    pages = np.asarray(pages)
    for row, length in enumerate(lengths):
      expected = [_virtual_page(tables[row], b, 4) for b in blocks[row]]
      np.testing.assert_array_equal(pages[row, :512], expected)
      tail = length % 4
      if tail:
        self.assertEqual(
            pages[row, 512], _virtual_page(tables[row], length // 4, 4)  # pyrefly: ignore[bad-argument-type]  # NumPy 2.6.0
        )
        np.testing.assert_array_equal(pages[row, 513:], 0)
      else:
        np.testing.assert_array_equal(pages[row, 512:], 0)

  def test_padding_rows_are_empty(self):
    config = _config(topk_blocks=8)
    tables = _random_tables(2, pages_per_seq=4)
    pages, kv_lens = virtual_pages.build_virtual_page_table(
        jnp.zeros((2, 8), jnp.int32),
        jnp.array([0, 9], jnp.int32),
        jnp.asarray(tables),
        config=config,
        page_size=_PAGE_SIZE,
    )
    np.testing.assert_array_equal(kv_lens, [0, 9])
    np.testing.assert_array_equal(pages[0], 0)

  def test_unused_table_entries_may_be_negative(self):
    # Pages past each request's length are `-1` sentinels and never read.
    config = _config(topk_blocks=8)
    tables = np.array([[3, 7, -1, -1], [5, -1, -1, -1]], np.int32)
    lengths = np.array([20, 9], np.int32)
    pages, kv_lens = virtual_pages.build_virtual_page_table(
        jnp.zeros((2, 8), jnp.int32),
        jnp.asarray(lengths),
        jnp.asarray(tables),
        config=config,
        page_size=_PAGE_SIZE,
    )
    np.testing.assert_array_equal(kv_lens, lengths)
    pages = np.asarray(pages)
    self.assertGreaterEqual(int(pages.min()), 0)
    for row, length in enumerate(lengths):
      num_used = -(-length // 4)
      expected = [_virtual_page(tables[row], b, 4) for b in range(num_used)]
      np.testing.assert_array_equal(pages[row, :num_used], expected)
      np.testing.assert_array_equal(pages[row, num_used:], 0)

  def test_all_dense_batch_with_short_table(self):
    # 513 columns need 129 pages of 4 blocks, but the tables only have 4
    # pages: the dense fast path repeats the last page like the lookup's clamp.
    config = _config()
    lengths = np.array([5, 19, 64], np.int32)
    tables = _random_tables(len(lengths), pages_per_seq=4, seed=9)
    pages, kv_lens = virtual_pages.build_virtual_page_table(
        -jnp.ones((len(lengths), 512), jnp.int32),
        jnp.asarray(lengths),
        jnp.asarray(tables),
        config=config,
        page_size=_PAGE_SIZE,
    )
    np.testing.assert_array_equal(kv_lens, lengths)
    pages = np.asarray(pages)
    for row, length in enumerate(lengths):
      num_used = -(-length // 4)
      expected = [_virtual_page(tables[row], b, 4) for b in range(num_used)]
      np.testing.assert_array_equal(pages[row, :num_used], expected)
      np.testing.assert_array_equal(pages[row, num_used:], 0)

  def test_all_dense_batches_skip_page_lookup(self):
    config = _config(topk_blocks=8)
    tables = _random_tables(2, pages_per_seq=4, seed=10)
    lookups = []
    # pylint: disable-next=protected-access  # Wrapped below to count calls.
    lookup_pages = virtual_pages._lookup_pages

    def counting_lookup(tables, logical_page):
      jax.debug.callback(lambda x: lookups.append(int(x)), jnp.int32(1))
      return lookup_pages(tables, logical_page)

    @jax.jit
    def build(blocks, lengths):
      return virtual_pages.build_virtual_page_table(
          blocks, lengths, jnp.asarray(tables), config=config,
          page_size=_PAGE_SIZE,
      )

    blocks = np.zeros((2, 8), np.int32)
    blocks[1] = [5, 0, 9, 2, 7, 1, 3, 8]
    with mock.patch.object(virtual_pages, "_lookup_pages", counting_lookup):
      # Both rows are dense (2 and 7 complete blocks <= 8).
      dense_pages, _ = build(jnp.asarray(blocks), jnp.array([9, 30]))
      jax.effects_barrier()
      self.assertEmpty(lookups)
      # Row 1 is sparse (10 complete blocks > 8), so the lookup runs.
      mixed_pages, _ = build(jnp.asarray(blocks), jnp.array([9, 42]))
      jax.effects_barrier()
      self.assertNotEmpty(lookups)
    used = {
        (0, 9): list(range(3)),
        (1, 30): list(range(8)),
        (1, 42): [int(b) for b in blocks[1]] + [10],
    }
    for pages, lengths in ((dense_pages, (9, 30)), (mixed_pages, (9, 42))):
      pages = np.asarray(pages)
      for row, length in enumerate(lengths):
        cols = used[(row, length)]
        expected = [_virtual_page(tables[row], b, 4) for b in cols]
        np.testing.assert_array_equal(pages[row, : len(cols)], expected)
        np.testing.assert_array_equal(pages[row, len(cols) :], 0)

  def test_compress_ratio_eight(self):
    cr = 8
    config = _config(topk_blocks=8, compress_ratio=cr)
    # Dense with tail, dense at the limit, and sparse with and without a tail.
    lengths = np.array([5, 70, 100, 96], np.int32)
    tables = _random_tables(len(lengths), pages_per_seq=7, seed=5)
    rng = np.random.default_rng(6)
    blocks = np.stack(
        [rng.permutation(max(length // cr, 8))[:8] for length in lengths]
    ).astype(np.int32)
    pages, kv_lens = virtual_pages.build_virtual_page_table(
        jnp.asarray(blocks),
        jnp.asarray(lengths),
        jnp.asarray(tables),
        config=config,
        page_size=_PAGE_SIZE,
    )
    np.testing.assert_array_equal(kv_lens, [5, 70, 8 * cr + 4, 8 * cr])
    pages = np.asarray(pages)
    for row, length in enumerate(lengths):
      complete, tail = divmod(int(length), cr)
      if complete <= 8:
        used = list(range(complete))
      else:
        used = [int(b) for b in blocks[row]]
      used += [complete] if tail else []
      expected = [_virtual_page(tables[row], b, cr) for b in used]
      np.testing.assert_array_equal(pages[row, : len(used)], expected)
      np.testing.assert_array_equal(pages[row, len(used) :], 0)

  def test_rejects_wrong_blocks_shape(self):
    config = _config(topk_blocks=8)
    with self.assertRaisesRegex(ValueError, "Expected blocks of shape"):
      virtual_pages.build_virtual_page_table(
          jnp.zeros((2, 7), jnp.int32),
          jnp.array([5, 9], jnp.int32),
          jnp.zeros((2, 4), jnp.int32),
          config=config,
          page_size=_PAGE_SIZE,
      )

  def test_logical_blocks_to_virtual_pages(self):
    tables = _random_tables(3, pages_per_seq=5, seed=3)
    blocks = np.array([[0, 3, 4, 19], [7, 8, 1, 2], [12, 0, 5, 16]], np.int32)
    got = virtual_pages.logical_blocks_to_virtual_pages(
        jnp.asarray(blocks),
        jnp.asarray(tables),
        page_size=_PAGE_SIZE,
        compress_ratio=4,
    )
    expected = [
        [_virtual_page(tables[r], b, 4) for b in blocks[r]] for r in range(3)  # pyrefly: ignore[bad-argument-type]  # NumPy 2.6.0
    ]
    np.testing.assert_array_equal(got, expected)

  @parameterized.named_parameters(
      ("one_hot", 1 << 24, 37),  # Single one-hot matmul.
      # Chunks of 16 rows via `lax.map`, plus a 5-row remainder lookup.
      ("chunked_with_remainder", 16 * 8 * 64, 37),
      ("chunked_exact_multiple", 16 * 8 * 64, 32),  # Two full chunks only.
      ("flat_gather", 8 * 64, 37),  # Chunks below 8 rows: a flat gather.
  )
  def test_page_lookup_paths_match_take_along_axis(
      self, max_elements, num_rows
  ):
    rng = np.random.default_rng(4)
    # Page IDs above 2**24 exercise all four 8-bit digits.
    tables = rng.integers(0, 2**31 - 1, size=(num_rows, 64)).astype(np.int32)
    logical = rng.integers(0, 64, size=(num_rows, 8)).astype(np.int32)
    # pylint: disable-next=protected-access  # Unit under test.
    got = virtual_pages._xla_lookup_pages(
        jnp.asarray(tables), jnp.asarray(logical), max_elements=max_elements
    )
    np.testing.assert_array_equal(
        got, np.take_along_axis(tables, logical, axis=1)
    )

  def test_page_size_must_be_multiple_of_compress_ratio(self):
    with self.assertRaisesRegex(ValueError, "multiple of"):
      virtual_pages.logical_blocks_to_virtual_pages(
          jnp.zeros((1, 1), jnp.int32),
          jnp.zeros((1, 1), jnp.int32),
          page_size=6,
          compress_ratio=4,
      )

  def test_page_size_must_be_positive(self):
    with self.assertRaisesRegex(ValueError, "page_size=0"):
      virtual_pages.logical_blocks_to_virtual_pages(
          jnp.zeros((1, 1), jnp.int32),
          jnp.zeros((1, 1), jnp.int32),
          page_size=0,
          compress_ratio=4,
      )

  def test_physical_slots_drop_invalid_tokens(self):
    tables = jnp.array([[4, 2], [1, 3]], jnp.int32)
    pages, slots = virtual_pages.physical_slots(
        tables,
        jnp.array([0, 0, 1, 1], jnp.int32),
        jnp.array([3, 17, 16, -1], jnp.int32),
        jnp.array([True, True, True, False]),
        page_size=_PAGE_SIZE,
        num_pages=5,
    )
    np.testing.assert_array_equal(pages, [4, 2, 3, 5])
    np.testing.assert_array_equal(slots[:3], [3, 1, 0])

  def test_physical_slots_drop_out_of_range_writes(self):
    # A negative position, an entry that is `-1`, an entry `>= num_pages`, a
    # position past the end of the table, and `req_ids` of `-1` and
    # `>= num_seqs` (with an otherwise valid position) all map to `num_pages`.
    num_pages = 5
    tables = jnp.array([[4, -1, 7]], jnp.int32)
    positions = jnp.array([-5, 20, 40, 3 * _PAGE_SIZE, 3, 3], jnp.int32)
    req_ids = jnp.array([0, 0, 0, 0, -1, 1], jnp.int32)
    pages, slots = virtual_pages.physical_slots(
        tables,
        req_ids,
        positions,
        jnp.ones((6,), jnp.bool_),
        page_size=_PAGE_SIZE,
        num_pages=num_pages,
    )
    np.testing.assert_array_equal(pages, [num_pages] * 6)
    pool = jnp.zeros((num_pages, _PAGE_SIZE)).at[pages, slots].set(
        1.0, mode="drop"
    )
    np.testing.assert_array_equal(pool, 0)

  def test_negative_lengths_and_block_ids(self):
    config = _config(topk_blocks=8)
    tables = _random_tables(2, pages_per_seq=4, seed=7)
    # Row 0 has a negative causal length (treated as padding). Row 1 is
    # sparse (10 complete blocks > 8), so all `topk_blocks` entries are
    # attended (clamping the `-1` entry to block 0) with the tail block at
    # column 8 (`kv_len = 8 * 4 + 2`).
    blocks = np.array([[0] * 8, [5, -1, 2, 9, 0, 7, 1, 3]], np.int32)
    pages, kv_lens = virtual_pages.build_virtual_page_table(
        jnp.asarray(blocks),
        jnp.array([-3, 42], jnp.int32),
        jnp.asarray(tables),
        config=config,
        page_size=_PAGE_SIZE,
    )
    np.testing.assert_array_equal(kv_lens, [0, 8 * 4 + 2])
    pages = np.asarray(pages)
    np.testing.assert_array_equal(pages[0], 0)
    expected = [_virtual_page(tables[1], max(b, 0), 4) for b in blocks[1]]  # pyrefly: ignore[bad-argument-type]  # NumPy 2.6.0
    expected.append(_virtual_page(tables[1], 10, 4))
    np.testing.assert_array_equal(pages[1, :9], expected)
    np.testing.assert_array_equal(pages[1, 9:], 0)

  def test_kv_lens_depends_only_on_query_lengths(self):
    config = _config(topk_blocks=4)
    lengths = jnp.array([-3, 0, 5, 16, 17, 42], jnp.int32)
    tables = jnp.asarray(_random_tables(len(lengths), pages_per_seq=4, seed=8))
    sample_blocks = jnp.zeros((len(lengths), 4), jnp.int32)

    closed = jax.make_jaxpr(
        lambda blocks, query_lengths, req_tables: (
            virtual_pages.build_virtual_page_table(
                blocks,
                query_lengths,
                req_tables,
                config=config,
                page_size=_PAGE_SIZE,
            )[1]
        )
    )(sample_blocks, lengths, tables)
    blocks_var, lengths_var, tables_var = closed.jaxpr.invars
    needed = {id(v) for v in closed.jaxpr.outvars}
    for eqn in reversed(closed.jaxpr.eqns):
      if any(id(v) in needed for v in eqn.outvars):
        needed.update(id(v) for v in eqn.invars)
    self.assertIn(id(lengths_var), needed)
    self.assertNotIn(id(blocks_var), needed)
    self.assertNotIn(id(tables_var), needed)

    expected_kv_lens = [0, 0, 5, 16, 4 * 4 + 1, 4 * 4 + 2]
    for blocks in (
        -jnp.ones_like(sample_blocks),
        jnp.broadcast_to(jnp.array([9, 8, -1, -1], jnp.int32), (6, 4)),
        jnp.broadcast_to(jnp.array([3, 1, 7, 5], jnp.int32), (6, 4)),
    ):
      _, kv_lens = virtual_pages.build_virtual_page_table(
          blocks, lengths, tables, config=config, page_size=_PAGE_SIZE
      )
      np.testing.assert_array_equal(kv_lens, expected_kv_lens)

  @parameterized.named_parameters(
      # max_elements=65536, pages_per_seq=64 -> col_chunk=512 (2 full + 128).
      (
          "small_rows_multi_col_remainder",
          2,
          1152,
          [((2, 64), (2, 512)), ((2, 64), (2, 128))],
      ),
      # num_rows=13 > min_rows (8) -> col_chunk=128 (2 full + 64) &
      # nested row chunking (8 + 5 rows).
      (
          "col_and_row_chunked_remainder",
          13,
          320,
          [((8, 64), (8, 128)), ((5, 64), (5, 128)), ((13, 64), (13, 64))],
      ),
      # Exact multiple of col_chunk=128 and row chunk=8 (no remainder).
      ("col_and_row_chunked_exact", 16, 256, [((8, 64), (8, 128))]),
  )
  def test_lookup_pages_chunks_wide_columns(
      self, num_rows, cols, expected_shapes
  ):
    rng = np.random.default_rng(11)
    tables = rng.integers(0, 2**31 - 1, size=(num_rows, 64), dtype=np.int32)
    logical = rng.integers(0, 64, size=(num_rows, cols), dtype=np.int32)
    with mock.patch.object(
        virtual_pages,
        "_one_hot_lookup",
        autospec=True,
        # pylint: disable-next=protected-access  # Spy on MXU path.
        wraps=virtual_pages._one_hot_lookup,
    ) as one_hot:
      # pylint: disable-next=protected-access  # Unit under test.
      got = virtual_pages._xla_lookup_pages(
          jnp.asarray(tables),
          jnp.asarray(logical),
          max_elements=8 * 128 * 64,
      )
    call_shapes = [
        (call.args[0].shape, call.args[1].shape)
        for call in one_hot.call_args_list
    ]
    self.assertEqual(call_shapes, expected_shapes)
    want = np.take_along_axis(tables, logical, axis=1)
    np.testing.assert_array_equal(np.asarray(got), want)

  @parameterized.named_parameters(
      ("empty_rows", 0, 16, 8),
      ("empty_cols", 4, 16, 0),
      ("tiny_unaligned", 1, 16, 5),
      ("single_chunk_exact", 8, 128, 128),
      ("chunk_boundary_unaligned", 7, 129, 130),
      ("single_col_tile_exact", 8, 256, 512),
      ("single_col_tile_with_rem", 16, 256, 640),
      ("multi_col_tile_with_rem", 13, 300, 1152),
      ("wide_grouped_256k", 16, 2048, 8320),
      ("row_tile_16_small", 5, 256, 130, 16),
      ("row_tile_16_unaligned", 17, 300, 640, 16),
  )
  def test_pallas_lookup_pages_matches_numpy(
      self, num_rows, pages_per_seq, cols, row_tile=8
  ):
    rng = np.random.default_rng(100 + num_rows * 13 + pages_per_seq + cols)
    # Full int32 range (including > 2**24) verifies exact 32-bit VMEM gather.
    tables = rng.integers(
        0, 2**31 - 1, size=(num_rows, pages_per_seq), dtype=np.int32
    )
    logical = rng.integers(
        0, pages_per_seq, size=(num_rows, cols), dtype=np.int32
    )
    if num_rows > 0 and cols > 0:
      # Explicitly exercise chunk boundaries 0, 127, 128, 255, and tail.
      boundary = [
          idx
          for idx in (0, 127, 128, 255, 256, pages_per_seq - 1)
          if idx < pages_per_seq
      ]
      for i, idx in enumerate(boundary[:cols]):
        logical[0, i] = idx
    # pylint: disable-next=protected-access  # Unit under test.
    lookup_fn = jax.jit(
        virtual_pages._pallas_lookup_pages,
        static_argnames=("row_tile", "interpret"),
    )
    got = lookup_fn(
        jnp.asarray(tables),
        jnp.asarray(logical),
        row_tile=row_tile,
        interpret=(jax.default_backend() != "tpu"),
    )
    want = np.take_along_axis(tables, logical, axis=1)
    np.testing.assert_array_equal(np.asarray(got), want)

  def test_lookup_pages_matches_numpy(self):
    rng = np.random.default_rng(202)
    tables = rng.integers(0, 2**31 - 1, size=(13, 300), dtype=np.int32)
    logical = rng.integers(0, 300, size=(13, 640), dtype=np.int32)
    # pylint: disable-next=protected-access  # Unit under test.
    got = jax.jit(virtual_pages._lookup_pages)(
        jnp.asarray(tables), jnp.asarray(logical)
    )
    want = np.take_along_axis(tables, logical, axis=1)
    np.testing.assert_array_equal(np.asarray(got), want)

  @parameterized.named_parameters(
      ("tpu7x", "TPU7x", 8),
      ("tpu8t", "TPU8t", 16),
  )
  def test_lookup_pages_dispatches_to_pallas_on_tpu(
      self, device_kind, expected_row_tile
  ):
    tables_sds = jax.ShapeDtypeStruct((5, 256), jnp.int32)
    logical_sds = jax.ShapeDtypeStruct((5, 640), jnp.int32)
    tpu_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice(device_kind, 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(tpu_mesh):
      # pylint: disable-next=protected-access  # Unit under test.
      hlo_text = (
          jax.jit(virtual_pages._lookup_pages)
          .trace(tables_sds, logical_sds)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
    self.assertIn("tpu_custom_call", hlo_text)
    self.assertIn("qsa_lookup_pages", hlo_text)
    self.assertIn(f"tensor<{expected_row_tile}x256xi32>", hlo_text)

  def test_lookup_pages_falls_back_to_xla_on_cpu(self):
    tables_sds = jax.ShapeDtypeStruct((16, 256), jnp.int32)
    logical_sds = jax.ShapeDtypeStruct((16, 640), jnp.int32)
    cpu_mesh = jax.sharding.AbstractMesh(
        (), (), abstract_device=jax.sharding.AbstractDevice("cpu", 1, "cpu")
    )
    with jax.sharding.use_abstract_mesh(cpu_mesh):
      # pylint: disable-next=protected-access  # Unit under test.
      cpu_jaxpr = jax.make_jaxpr(virtual_pages._lookup_pages)(
          tables_sds, logical_sds
      )
    prims = [eqn.primitive.name for eqn in cpu_jaxpr.jaxpr.eqns]
    self.assertNotIn("pallas_call", prims)

  @parameterized.named_parameters(
      ("non_empty_int16", 9, 130, 200),
      ("empty_rows_int16", 0, 16, 8),
  )
  def test_pallas_lookup_pages_casts_tables_to_int32(
      self, num_rows, pages_per_seq, cols
  ):
    rng = np.random.default_rng(303 + num_rows)
    tables = rng.integers(
        0, 1000, size=(num_rows, pages_per_seq), dtype=np.int16
    )
    logical = rng.integers(
        0, pages_per_seq, size=(num_rows, cols), dtype=np.int32
    )
    # pylint: disable-next=protected-access  # Unit under test.
    got = virtual_pages._pallas_lookup_pages(
        jnp.asarray(tables),
        jnp.asarray(logical),
        interpret=(jax.default_backend() != "tpu"),
    )
    self.assertEqual(got.dtype, jnp.int32)
    want = np.take_along_axis(tables, logical, axis=1).astype(np.int32)
    np.testing.assert_array_equal(np.asarray(got), want)

  @parameterized.named_parameters(
      ("tables_1d", (16,), (16, 8), "2D"),
      ("logical_1d", (16, 128), (16,), "2D"),
      ("row_mismatch", (16, 128), (8, 128), "matching row counts"),
      ("zero_pages_per_seq", (4, 0), (4, 8), "pages_per_seq > 0"),
  )
  def test_pallas_lookup_pages_rejects_invalid_shapes(
      self, tables_shape, logical_shape, regex
  ):
    with self.assertRaisesRegex(ValueError, regex):
      # pylint: disable-next=protected-access  # Unit under test.
      virtual_pages._pallas_lookup_pages(
          jnp.zeros(tables_shape, jnp.int32),
          jnp.zeros(logical_shape, jnp.int32),
          interpret=True,
      )


class GroupMetadataTest(parameterized.TestCase):

  @parameterized.parameters(
      (4096, 2, 16, 257),
      (64, 1, 16, 4),
      (32, 2, 16, 3),
      (34, 2, 16, 4),
      (16, 16, 16, 16),
      (8, 32, 16, 8),
      (1024, 2, 16, 65),
  )
  def test_max_num_groups(self, num_tokens, max_num_seqs, group_size, want):
    self.assertEqual(
        batch_lib.max_num_groups(num_tokens, max_num_seqs, group_size), want
    )

  @parameterized.parameters((0, 2, 16), (8, 0, 16), (8, 2, 0))
  def test_max_num_groups_rejects_non_positive(
      self, num_tokens, max_num_seqs, group_size
  ):
    with self.assertRaisesRegex(ValueError, "positive"):
      batch_lib.max_num_groups(num_tokens, max_num_seqs, group_size)

  def test_mixed_decode_and_prefill_with_inactive_and_padding(self):
    # Two decode requests, one empty request, two prefill requests (40 and an
    # exact-multiple 32), plus one inactive slot and trailing token padding.
    qsl = jnp.array([0, 1, 2, 2, 42, 74, 0], jnp.int32)
    seq_lens = jnp.array([101, 3000, 50, 40, 2064, 0], jnp.int32)
    groups = batch_lib.group_metadata(
        qsl, seq_lens, num_tokens=80, num_seqs=5, group_size=16
    )
    self.assertFalse(bool(groups.all_decode))
    self.assertEqual(int(groups.num_active), 7)
    np.testing.assert_array_equal(groups.req_ids[:7], [0, 1, 3, 3, 3, 4, 4])
    np.testing.assert_array_equal(groups.req_ids[7:], 0)
    np.testing.assert_array_equal(groups.q_lens[:7], [1, 1, 16, 16, 8, 16, 16])
    np.testing.assert_array_equal(
        groups.first_positions[:7], [100, 2999, 0, 16, 32, 2032, 2048]
    )
    np.testing.assert_array_equal(
        groups.cu_q_lens[:8], [0, 1, 2, 18, 34, 42, 58, 74]
    )
    np.testing.assert_array_equal(groups.q_lens[7:], 0)
    np.testing.assert_array_equal(groups.first_positions[7:], -1)
    np.testing.assert_array_equal(groups.cu_q_lens[8:], 74)

  def test_pure_decode_empty_and_clamped_batches(self):
    # Inactive slot 3 looks like a 7-token prefill; `active_req` must ignore it.
    qsl = jnp.array([0, 1, 2, 3, 10], jnp.int32)
    seq_lens = jnp.array([10, 20, 30, 0], jnp.int32)
    dec = batch_lib.group_metadata(
        qsl, seq_lens, num_tokens=8, num_seqs=3, group_size=16
    )
    self.assertTrue(bool(dec.all_decode))
    self.assertEqual(int(dec.num_active), 3)

    empty = batch_lib.group_metadata(
        qsl, seq_lens, num_tokens=8, num_seqs=0, group_size=16
    )
    self.assertTrue(bool(empty.all_decode))
    self.assertEqual(int(empty.num_active), 0)
    np.testing.assert_array_equal(empty.cu_q_lens, 0)

    # Overflowing `query_start_loc` keeps `first_positions` aligned with
    # `token_metadata` instead of shifting by the clipped-off token count.
    clamped = batch_lib.group_metadata(
        jnp.array([0, 10], jnp.int32),
        jnp.array([10], jnp.int32),
        num_tokens=4,
        group_size=16,
    )
    self.assertEqual(int(clamped.q_lens[0]), 4)
    self.assertEqual(int(clamped.first_positions[0]), 0)


if __name__ == "__main__":
  absltest.main()
