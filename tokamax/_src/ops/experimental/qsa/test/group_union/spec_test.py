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
"""Unit tests for QSA group union spec, metadata helpers, and reference."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.qsa.group_union import spec
from tokamax._src.ops.experimental.qsa.test.group_union import reference
from tokamax._src.ops.experimental.qsa.test.group_union import test_utils


class GroupUnionSpecAndReferenceTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          "prefill_bq16_k64_sparse",
          16,
          64,
          4,
          (1000, 1016, 1033, 2002),
          (16, 16, 9, 0),
      ),
      (
          "verify_bq4_k64_unaligned",
          4,
          64,
          4,
          (600, 601, 602, 603),
          (4, 4, 4, 3),
      ),
      ("bq32_sign_bit_31", 32, 32, 4, (400, 405), (32, 32)),
      (
          "pure_dense_and_zero_start",
          16,
          64,
          4,
          (0, 16, 102, 240),
          (16, 16, 11, 16),
      ),
      (
          "straddling_dense_to_sparse",
          16,
          64,
          4,
          (248, 252, 255, 256),
          (16, 16, 16, 16),
      ),
      ("single_query_decode_bq1", 1, 64, 4, (0, 10, 256, 801), (1, 1, 1, 1)),
      ("non_pow2_topk_and_cr", 6, 20, 3, (200, 201, 202), (6, 5, 0)),
      ("cr1_every_token_closes_block", 5, 4, 1, (2, 6), (5, 4)),
  )
  def test_reference_matches_per_token_oracle(
      self,
      group_size: int,
      topk: int,
      compress_ratio: int,
      first_positions: tuple[int, ...],
      q_lens: tuple[int, ...],
  ):
    rng = np.random.default_rng(42)
    fp = np.array(first_positions, dtype=np.int32)
    ql = np.array(q_lens, dtype=np.int32)
    blocks = test_utils.make_sparse_blocks(
        rng,
        fp,
        ql,
        group_size=group_size,
        topk=topk,
        compress_ratio=compress_ratio,
        overlap_pool=topk,
    )
    ref = reference.group_union_reference(
        blocks, fp, ql, compress_ratio=compress_ratio
    )
    test_utils.assert_matches_per_token_oracle(
        ref, blocks, fp, ql, compress_ratio=compress_ratio, label="reference"
    )

  def test_dense_group_literal(self):
    blocks = np.full((1, 4, 4), 99, dtype=np.int32)
    fp = np.array([6], dtype=np.int32)
    ql = np.array([4], dtype=np.int32)
    ref = reference.group_union_reference(
        blocks, fp, ql, compress_ratio=4, max_union_blocks=8
    )
    test_utils.assert_matches_per_token_oracle(
        ref, blocks, fp, ql, compress_ratio=4, label="dense"
    )
    np.testing.assert_array_equal(ref.union_blocks[0], [0, 1, 2, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(
        ref.page_bitmask[0], [0b1111, 0b1111, 0b1100, 0, 0, 0, 0, 0]
    )
    self.assertEqual(int(ref.kv_lens[0]), 1 * 4 + 2 + 4)
    self.assertEqual(int(ref.union_counts[0]), 3)

  def test_straddling_dense_to_sparse_literal(self):
    blocks = np.array([[[99, 99], [1, -1], [0, 2], [1, 2]]], dtype=np.int32)
    fp = np.array([10], dtype=np.int32)
    ql = np.array([4], dtype=np.int32)
    ref = reference.group_union_reference(
        blocks, fp, ql, compress_ratio=4, max_union_blocks=6
    )
    test_utils.assert_matches_per_token_oracle(
        ref, blocks, fp, ql, compress_ratio=4, label="straddling"
    )
    np.testing.assert_array_equal(ref.union_blocks[0], [0, 1, 2, 3, 0, 0])
    np.testing.assert_array_equal(
        ref.page_bitmask[0], [0b0101, 0b1011, 0b1101, 0b1100, 0, 0]
    )
    self.assertEqual(int(ref.kv_lens[0]), 2 * 4 + 2 + 4)
    self.assertEqual(int(ref.union_counts[0]), 4)

  def test_span_block_not_duplicated_in_prefix(self):
    topk = 16
    fp = np.array([100], dtype=np.int32)
    ql = np.array([8], dtype=np.int32)
    blocks = np.broadcast_to(
        np.arange(topk, dtype=np.int32), (1, 8, topk)
    ).copy()
    blocks[0, 4, 0] = 25
    blocks[0, 7, 1] = 25
    blocks[0, 7, 2] = 26
    ref = reference.group_union_reference(blocks, fp, ql, compress_ratio=4)
    test_utils.assert_matches_per_token_oracle(
        ref, blocks, fp, ql, compress_ratio=4, label="span_dedup"
    )
    self.assertEqual(int(ref.kv_lens[0]), 16 * 4 + 0 + 8)
    self.assertEqual(int(ref.union_counts[0]), 18)
    np.testing.assert_array_equal(
        ref.union_blocks[0, :18], list(range(16)) + [25, 26]
    )
    self.assertEqual(int(ref.page_bitmask[0, 16]), 0b10010111)
    self.assertEqual(int(ref.page_bitmask[0, 17]), 0b11110000)

  def test_ignores_out_of_range_and_padding_ids(self):
    blocks = np.array(
        [[[2, 10, 11, -1], [3, 10, 12, -1], [0, 1, 4, 5], [6, 7, 8, 9]]],
        dtype=np.int32,
    )
    fp = np.array([40], dtype=np.int32)
    ql = np.array([2], dtype=np.int32)
    ref = reference.group_union_reference(
        blocks, fp, ql, compress_ratio=4, max_union_blocks=6
    )
    test_utils.assert_matches_per_token_oracle(
        ref, blocks, fp, ql, compress_ratio=4, label="out_of_range"
    )
    np.testing.assert_array_equal(ref.union_blocks[0], [2, 3, 10, 0, 0, 0])
    np.testing.assert_array_equal(
        ref.page_bitmask[0], [0b01, 0b10, 0b11, 0, 0, 0]
    )
    self.assertEqual(int(ref.kv_lens[0]), 2 * 4 + 0 + 2)
    self.assertEqual(int(ref.union_counts[0]), 3)

  @parameterized.named_parameters(
      ("span_only_cap", 2, 0),
      ("truncated_non_128", 4, 2),
      ("exact_fit", 6, 4),
  )
  def test_max_union_blocks_cap_preserves_span(
      self, max_union_blocks: int, kept_prefix: int
  ):
    blocks = np.array([[[1, 3], [3, 5], [5, 7], [1, 7]]], dtype=np.int32)
    fp = np.array([42], dtype=np.int32)
    ql = np.array([4], dtype=np.int32)
    ref = reference.group_union_reference(
        blocks, fp, ql, compress_ratio=4, max_union_blocks=max_union_blocks
    )
    expected_prefix = [1, 3, 5, 7][:kept_prefix]
    expected_prefix_masks = [0b1001, 0b0011, 0b0110, 0b1100][:kept_prefix]
    np.testing.assert_array_equal(
        ref.union_blocks[0, : kept_prefix + 2], expected_prefix + [10, 11]
    )
    np.testing.assert_array_equal(
        ref.page_bitmask[0, : kept_prefix + 2],
        expected_prefix_masks + [0b0001, 0b1100],
    )
    np.testing.assert_array_equal(ref.union_blocks[0, kept_prefix + 2 :], 0)
    np.testing.assert_array_equal(ref.page_bitmask[0, kept_prefix + 2 :], 0)
    self.assertEqual(int(ref.kv_lens[0]), kept_prefix * 4 + 2 + 4)
    self.assertEqual(int(ref.union_counts[0]), 6)

  def test_drops_unpackable_block_ids(self):
    limit = spec.GroupUnionSpec.PACKABLE_BLOCK_ID_LIMIT
    first_block = limit + 1
    fp = np.array([first_block * 4], dtype=np.int32)
    ql = np.array([8], dtype=np.int32)
    blocks = np.full((1, 8, 8), -1, dtype=np.int32)
    blocks[0, 0, :2] = [limit - 1, limit]
    blocks[0, 4, :2] = [limit - 1, first_block]
    ref = reference.group_union_reference(blocks, fp, ql, compress_ratio=4)
    test_utils.assert_matches_per_token_oracle(
        ref, blocks, fp, ql, compress_ratio=4, label="unpackable"
    )
    self.assertEqual(int(ref.union_counts[0]), 3)
    np.testing.assert_array_equal(
        ref.union_blocks[0, :3], [limit - 1, first_block, first_block + 1]
    )
    self.assertEqual(int(ref.page_bitmask[0, 1]), 0b00000111)

  def test_clamps_out_of_range_metadata(self):
    rng = np.random.default_rng(11)
    max_valid_fp = spec.GroupUnionSpec.SENTINEL_KEY - 4
    fp = np.array(
        [-4, 1000, 1016, max_valid_fp + 1, 1000], dtype=np.int32
    )
    ql = np.array([4, 99, -2, 4, 4], dtype=np.int32)
    blocks = test_utils.make_sparse_blocks(
        rng, fp, ql, group_size=4, topk=16, compress_ratio=4, overlap_pool=8
    )
    fp[4] = max_valid_fp
    blocks[4] = np.arange(16, dtype=np.int32)
    ref = reference.group_union_reference(blocks, fp, ql, compress_ratio=4)
    for empty_group in (0, 2, 3):
      self.assertEqual(int(ref.kv_lens[empty_group]), 0)
      self.assertEqual(int(ref.union_counts[empty_group]), 0)
      np.testing.assert_array_equal(ref.union_blocks[empty_group], 0)
      np.testing.assert_array_equal(ref.page_bitmask[empty_group], 0)
    clamped = reference.group_union_reference(
        blocks[1:2],
        np.array([1000], dtype=np.int32),
        np.array([4], dtype=np.int32),
        compress_ratio=4,
    )
    np.testing.assert_array_equal(ref.union_blocks[1], clamped.union_blocks[0])
    np.testing.assert_array_equal(ref.page_bitmask[1], clamped.page_bitmask[0])
    self.assertEqual(int(ref.kv_lens[1]), int(clamped.kv_lens[0]))
    self.assertEqual(int(ref.kv_lens[4]), 16 * 4 + (max_valid_fp % 4) + 4)
    self.assertEqual(int(ref.union_counts[4]), 16 + 2)

  def test_empty_batch_zero_groups(self):
    ref = reference.group_union_reference(
        np.zeros((0, 4, 16), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
        compress_ratio=4,
    )
    self.assertEqual(ref.union_blocks.shape, (0, 128))
    self.assertEqual(ref.kv_lens.shape, (0,))

  def test_reference_raises_on_duplicate_block_ids(self):
    blocks = np.array([[[5, 5, 1, 2]]], dtype=np.int32)
    fp = np.array([100], dtype=np.int32)
    ql = np.array([1], dtype=np.int32)
    with self.assertRaisesRegex(ValueError, "more than once"):
      reference.group_union_reference(blocks, fp, ql, compress_ratio=4)

  def test_sizing_helpers(self):
    self.assertEqual(spec.GroupUnionSpec.max_span_for(1, 4), 1)
    self.assertEqual(spec.GroupUnionSpec.max_span_for(4, 4), 2)
    self.assertEqual(spec.GroupUnionSpec.max_span_for(16, 4), 5)
    self.assertEqual(spec.GroupUnionSpec.max_span_for(16, 1), 16)
    # Exact multiple of 128 stays at 128 (1 * 127 + 1 == 128).
    self.assertEqual(
        spec.GroupUnionSpec.default_max_union_blocks(1, 127, 4), 128
    )
    self.assertEqual(
        spec.GroupUnionSpec.default_max_union_blocks(16, 512, 4), 8320
    )
    self.assertEqual(
        spec.GroupUnionSpec.default_max_union_blocks(4, 512, 4), 2176
    )
    with self.assertRaisesRegex(ValueError, "group_size > 0"):
      spec.GroupUnionSpec.max_span_for(0, 4)
    with self.assertRaisesRegex(ValueError, "compress_ratio > 0"):
      spec.GroupUnionSpec.max_span_for(4, 0)
    with self.assertRaisesRegex(ValueError, "topk > 0"):
      spec.GroupUnionSpec.default_max_union_blocks(16, 0, 4)

  def test_group_union_output_pytree(self):
    out = spec.GroupUnionOutput(
        union_blocks=jnp.array([[1, 2]], dtype=jnp.int32),
        page_bitmask=jnp.array([[3, 4]], dtype=jnp.int32),
        kv_lens=jnp.array([8], dtype=jnp.int32),
        union_counts=jnp.array([2], dtype=jnp.int32),
    )
    leaves, treedef = jax.tree_util.tree_flatten(out)
    self.assertLen(leaves, 4)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    test_utils.assert_group_union_equal(rebuilt, out, label="pytree")
    jitted = jax.jit(lambda x: x)(out)
    test_utils.assert_group_union_equal(jitted, out, label="jit_pytree")

  def test_sanitize_metadata_and_span_bounds(self):
    group_size = 16
    max_valid = spec.GroupUnionSpec.SENTINEL_KEY - group_size
    fp = jnp.array(
        [-1, 0, 100, 100, 42, max_valid, max_valid + 1], dtype=jnp.int32
    )
    ql = jnp.array([8, -3, -3, 0, 99, 16, 8], dtype=jnp.int32)
    got_fp, got_ql = spec.sanitize_metadata(fp, ql, group_size)
    np.testing.assert_array_equal(
        np.asarray(got_fp),
        np.array([0, 0, 100, 100, 42, max_valid, 0], dtype=np.int32),
        strict=True,
    )
    np.testing.assert_array_equal(
        np.asarray(got_ql),
        np.array([0, 0, 0, 0, 16, 16, 0], dtype=np.int32),
        strict=True,
    )
    s_fp, s_ql = spec.sanitize_metadata(
        jnp.int32(max_valid), jnp.int32(99), group_size
    )
    self.assertEqual(int(s_fp), max_valid)
    self.assertEqual(int(s_ql), group_size)

    fb, sl = spec.group_span_bounds(
        jnp.array([0, 100, 6, 40, 42], dtype=jnp.int32),
        jnp.array([0, 0, 4, 4, 4], dtype=jnp.int32),
        4,
    )
    np.testing.assert_array_equal(
        np.asarray(fb),
        np.array([0, 25, 1, 10, 10], dtype=np.int32),
        strict=True,
    )
    np.testing.assert_array_equal(
        np.asarray(sl), np.array([0, 0, 2, 1, 2], dtype=np.int32), strict=True
    )
    x = jnp.array([0, 1, 3, 4, 7, 15, 100], dtype=jnp.int32)
    for divisor in (1, 2, 3, 4, 7, 8):
      np.testing.assert_array_equal(
          np.asarray(spec.floor_div(x, divisor)),
          np.asarray(x) // divisor,
          strict=True,
      )

  def test_spec_validation_errors(self):
    def z(shape: tuple[int, ...], dtype: np.typing.DTypeLike = np.int32):
      return np.zeros(shape, dtype=dtype)

    base = spec.GroupUnionSpec.create(
        z((2, 4, 16)), z((2,)), z((2,)), compress_ratio=4
    )
    self.assertEqual(base.max_union_blocks, 128)
    self.assertEqual(base.lossless_width, 128)
    self.assertEqual(base.max_span_blocks, 2)

    with self.assertRaisesRegex(ValueError, "Expected int32 dtype"):
      spec.GroupUnionSpec.create(
          z((2, 4, 16), np.int16), z((2,)), z((2,)), compress_ratio=4
      )
    with self.assertRaisesRegex(ValueError, "Expected int32 dtype"):
      spec.GroupUnionSpec.create(
          z((2, 4, 16)), z((2,), np.int16), z((2,)), compress_ratio=4
      )
    with self.assertRaisesRegex(ValueError, "Expected int32 dtype"):
      spec.GroupUnionSpec.create(
          z((2, 4, 16)), z((2,)), z((2,), np.int16), compress_ratio=4
      )
    with self.assertRaisesRegex(ValueError, "Expected 3D blocks"):
      spec.GroupUnionSpec.create(
          z((2, 16)), z((2,)), z((2,)), compress_ratio=4
      )
    with self.assertRaisesRegex(ValueError, "first_positions shape"):
      spec.GroupUnionSpec.create(
          z((2, 4, 16)), z((3,)), z((2,)), compress_ratio=4
      )
    with self.assertRaisesRegex(ValueError, "q_lens shape"):
      spec.GroupUnionSpec.create(
          z((2, 4, 16)), z((2,)), z((3,)), compress_ratio=4
      )
    with self.assertRaisesRegex(ValueError, "num_groups >= 0"):
      dataclasses.replace(base, num_groups=-1)
    with self.assertRaisesRegex(ValueError, "1 <= group_size <= 32"):
      spec.GroupUnionSpec.create(
          z((2, 0, 16)), z((2,)), z((2,)), compress_ratio=4
      )
    with self.assertRaisesRegex(ValueError, "1 <= group_size <= 32"):
      dataclasses.replace(base, group_size=33)
    with self.assertRaisesRegex(ValueError, "topk > 0"):
      dataclasses.replace(base, topk=0)
    with self.assertRaisesRegex(ValueError, "compress_ratio > 0"):
      dataclasses.replace(base, compress_ratio=0)
    with self.assertRaisesRegex(ValueError, "max_union_blocks >= 5"):
      spec.GroupUnionSpec.create(
          z((2, 16, 16)),
          z((2,)),
          z((2,)),
          compress_ratio=4,
          max_union_blocks=4,
      )
    sentinel = spec.GroupUnionSpec.SENTINEL_KEY
    self.assertEqual(
        dataclasses.replace(
            base, compress_ratio=1, max_union_blocks=sentinel
        ).max_union_blocks,
        sentinel,
    )
    with self.assertRaisesRegex(
        ValueError, "max_union_blocks \\* compress_ratio"
    ):
      dataclasses.replace(base, compress_ratio=1, max_union_blocks=sentinel + 1)


if __name__ == "__main__":
  absltest.main()
