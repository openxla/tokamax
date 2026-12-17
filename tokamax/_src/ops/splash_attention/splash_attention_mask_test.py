# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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

import sys

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib
from tokamax._src.ops.splash_attention import splash_attention_mask_info as mask_info_lib
from tokamax._src.ops.splash_attention import splash_attention_test_utils as test_utils


jax.config.parse_flags_with_absl()

# pylint: disable=line-too-long


def _num_active(info: mask_info_lib.MaskInfo) -> int:
  assert info.num_active_blocks is not None
  return int(info.num_active_blocks[0])


def _make_lazy_causal_mask(*args, **kwargs):
  mask = mask_lib.CausalMask(*args, **kwargs)
  return mask[:, :]


def _make_causal_mask(*args, **kwargs):
  return mask_lib.make_causal_mask(*args, **kwargs)


def _make_lazy_local_attention_mask(*args, **kwargs):
  mask = mask_lib.LocalMask(*args, **kwargs)
  return mask[:, :]


def _make_local_attention_mask(*args, **kwargs):
  return mask_lib.make_local_attention_mask(*args, **kwargs)


def _make_lazy_chunked_causal_mask(shape, chunk_size):
  mask = mask_lib.ChunkedCausalMask(shape=shape, chunk_size=chunk_size)
  return mask[:, :]


def _make_chunked_causal_mask(shape, chunk_size):
  return mask_lib.make_chunk_attention_mask(shape=shape, chunk_size=chunk_size)


class SplashAttentionMaskTest(test_utils.SplashAttentionTestCase):

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  @parameterized.parameters([_make_lazy_causal_mask, _make_causal_mask])
  def test_causal_mask(self, make_causal_mask):
    expected = np.array([[1]], dtype=np.bool_)
    actual = make_causal_mask((1, 1))

    with self.subTest("unit"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_causal_mask((4, 4))

    with self.subTest("square"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
        ],
        dtype=np.bool_,
    )
    actual = make_causal_mask((4, 6))

    with self.subTest("wide_rectangle"):
      self._assert_array_equal(actual, expected)

    actual = make_causal_mask((6, 4))
    expected = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.bool_,
    )

    with self.subTest("tall_rectangle"):
      self._assert_array_equal(actual, expected)

    actual = make_causal_mask((4, 4), -1)
    expected = np.array(
        [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
        ],
        dtype=np.bool_,
    )

    with self.subTest("negative_offset"):
      self._assert_array_equal(actual, expected)

    actual = make_causal_mask((4, 4), 1)
    expected = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.bool_,
    )

    with self.subTest("positive_offset"):
      self._assert_array_equal(actual, expected)

  @parameterized.parameters(
      [_make_lazy_local_attention_mask, _make_local_attention_mask]
  )
  def test_local_attention_mask(self, make_local_attention_mask):
    expected = np.array([[1]], dtype=np.bool_)
    actual = make_local_attention_mask((1, 1), (0, None), offset=0)
    self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 4), (1, None), offset=0)
    with self.subTest("left_1"):
      self._assert_array_equal(actual, expected)
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 1, 0],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 4), (None, 2), offset=0)
    with self.subTest("right_2"):
      self._assert_array_equal(actual, expected)
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 4), (1, 1), offset=0)
    with self.subTest("left_1_right_1"):
      self._assert_array_equal(actual, expected)
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 4), (1, 0), offset=0)
    with self.subTest("left_1_right_0"):
      self._assert_array_equal(actual, expected)
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 1, 0],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 4), (0, 2), offset=0)
    with self.subTest("left_0_right_2"):
      self._assert_array_equal(actual, expected)

  @parameterized.parameters(
      [_make_lazy_local_attention_mask, _make_local_attention_mask]
  )
  def test_local_attention_mask_wide_rectangle(self, make_local_attention_mask):
    expected = np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 6), (1, None), offset=0)
    with self.subTest("left_1"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 6), (None, 2), offset=0)
    with self.subTest("right_2"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 0],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 6), (1, 1), offset=0)
    with self.subTest("left_1_right_1"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [0, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 0, 0],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 6), (1, 0), offset=0)
    with self.subTest("left_1_right_0"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 0],
            [0, 0, 0, 1, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((4, 6), (0, 2), offset=0)
    with self.subTest("left_0_right_2"):
      self._assert_array_equal(actual, expected)

  @parameterized.parameters(
      [_make_lazy_local_attention_mask, _make_local_attention_mask]
  )
  def test_local_attention_mask_tall_rectangle(self, make_local_attention_mask):
    expected = np.array(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((6, 4), (1, None), offset=0)
    with self.subTest("left_1"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 1, 0],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((6, 4), (None, 2), offset=0)
    with self.subTest("right_2"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((6, 4), (1, 1), offset=0)
    with self.subTest("left_1_right_1"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((6, 4), (1, 0), offset=0)
    with self.subTest("left_1_right_0"):
      self._assert_array_equal(actual, expected)

    expected = np.array(
        [
            [1, 1, 1, 0],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.bool_,
    )
    actual = make_local_attention_mask((6, 4), (0, 2), offset=0)
    with self.subTest("left_0_right_2"):
      self._assert_array_equal(actual, expected)

  @parameterized.product(
      block_size=[(256, 256), (256, 128), (128, 256)],
      shape=[(1024, 1024), (1024, 2048), (2048, 1024)],
  )
  def test_lazy_causal_mask_chunking(
      self, block_size: tuple[int, int], shape: tuple[int, int]
  ):
    dense_mask = mask_lib.make_causal_mask(shape=shape)
    self._compare_masks(
        dense_mask,
        mask_lib.CausalMask(shape),
        block_size,
    )

  @parameterized.parameters([
      ((256, 256), (1024, 1024), (128, None), 0),
      ((256, 128), (1024, 1024), (128, None), 16),
      ((128, 256), (1024, 1024), (128, None), 16),
      ((256, 256), (1024, 1024), (128, 256), 0),
      ((256, 128), (1024, 1024), (128, 256), 0),
      ((128, 256), (1024, 1024), (128, 256), 16),
      ((256, 256), (1024, 1024), (None, 256), 0),
      ((256, 128), (1024, 1024), (None, 256), 32),
      ((128, 256), (1024, 1024), (None, 256), 32),
      #
      ((256, 256), (1024, 2048), (128, None), 0),
      ((256, 128), (1024, 2048), (128, None), 16),
      ((128, 256), (1024, 2048), (128, None), 16),
      ((256, 256), (1024, 2048), (128, 256), 0),
      ((256, 128), (1024, 2048), (128, 256), 0),
      ((128, 256), (1024, 2048), (128, 256), 16),
      ((256, 256), (1024, 2048), (None, 256), 0),
      ((256, 128), (1024, 2048), (None, 256), 32),
      ((128, 256), (1024, 2048), (None, 256), 32),
      #
      ((256, 256), (2048, 1024), (128, None), 0),
      ((256, 128), (2048, 1024), (128, None), 16),
      ((128, 256), (2048, 1024), (128, None), 16),
      ((256, 256), (2048, 1024), (128, 256), 0),
      ((256, 128), (2048, 1024), (128, 256), 0),
      ((128, 256), (2048, 1024), (128, 256), 16),
      ((256, 256), (2048, 1024), (None, 256), 0),
      ((256, 128), (2048, 1024), (None, 256), 32),
      ((128, 256), (2048, 1024), (None, 256), 32),
  ])
  def test_lazy_local_mask_chunking(
      self,
      block_size: tuple[int, int],
      shape: tuple[int, int],
      window_size: tuple[int | None, int | None],
      offset: int,
  ):
    dense_mask = mask_lib.make_local_attention_mask(
        shape, window_size, offset=offset
    )
    self._compare_masks(
        dense_mask,
        mask_lib.LocalMask(shape, window_size, offset),
        block_size,
    )

  @parameterized.parameters(
      [_make_lazy_chunked_causal_mask, _make_chunked_causal_mask]
  )
  def test_chunked_causal_mask(self, make_chunked_mask):
    """Tests the chunked causal mask logic for various shapes and chunk sizes."""
    with self.subTest("unit"):
      expected = np.array([[1]], dtype=np.bool_)
      actual = make_chunked_mask(shape=(1, 1), chunk_size=1)
      self._assert_array_equal(actual, expected)
      actual = make_chunked_mask(shape=(1, 1), chunk_size=2)
      self._assert_array_equal(actual, expected)

    with self.subTest("square_exact_chunks"):
      # Chunk 0: [0, 1], Chunk 1: [2, 3]
      expected = np.array(
          [
              [1, 0, 0, 0],
              [1, 1, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 1, 1],
          ],
          dtype=np.bool_,
      )
      actual = make_chunked_mask(shape=(4, 4), chunk_size=2)
      self._assert_array_equal(actual, expected)

    with self.subTest("square_uneven_chunks"):
      expected = np.array(
          [
              [1, 0, 0, 0, 0],
              [1, 1, 0, 0, 0],
              [1, 1, 1, 0, 0],
              [0, 0, 0, 1, 0],
              [0, 0, 0, 1, 1],
          ],
          dtype=np.bool_,
      )
      actual = make_chunked_mask(shape=(5, 5), chunk_size=3)
      self._assert_array_equal(actual, expected)

    with self.subTest("wide_rectangle"):
      expected = np.array(
          [
              [1, 0, 0, 0, 0, 0],
              [1, 1, 0, 0, 0, 0],
              [1, 1, 1, 0, 0, 0],
              [0, 0, 0, 1, 0, 0],
          ],
          dtype=np.bool_,
      )
      actual = make_chunked_mask(shape=(4, 6), chunk_size=3)
      self._assert_array_equal(actual, expected)

    with self.subTest("tall_rectangle"):
      expected = np.array(
          [
              [1, 0, 0, 0],
              [1, 1, 0, 0],
              [1, 1, 1, 0],
              [0, 0, 0, 1],
              [0, 0, 0, 1],
              [0, 0, 0, 1],
          ],
          dtype=np.bool_,
      )
      actual = make_chunked_mask(shape=(6, 4), chunk_size=3)
      self._assert_array_equal(actual, expected)

    with self.subTest("chunk_size_1"):
      # Should only allow self-attention q==k and chunk_size == 1
      expected = np.array(
          [
              [1, 0, 0, 0],
              [0, 1, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 0, 1],
          ],
          dtype=np.bool_,
      )
      actual = make_chunked_mask(shape=(4, 4), chunk_size=1)
      self._assert_array_equal(actual, expected)

    with self.subTest("chunk_size_greater_equal_seqlen"):
      # Should behave like a normal causal mask
      expected = np.array(
          [
              [1, 0, 0, 0],
              [1, 1, 0, 0],
              [1, 1, 1, 0],
              [1, 1, 1, 1],
          ],
          dtype=np.bool_,
      )
      # Test chunk_size == seqlen
      actual_eq = make_chunked_mask(shape=(4, 4), chunk_size=4)
      self._assert_array_equal(actual_eq, expected)
      # Test chunk_size > seqlen
      actual_gt = make_chunked_mask(shape=(4, 4), chunk_size=5)
      self._assert_array_equal(actual_gt, expected)

  @parameterized.product(
      block_size=[(128, 128), (256, 128), (128, 256)],
      shape=[(512, 512), (512, 1024), (1024, 512)],
      chunk_size=[64, 128, 256, 512, 1024],
  )
  def test_lazy_chunked_causal_mask_chunking(
      self,
      block_size: tuple[int, int],
      shape: tuple[int, int],
      chunk_size: int,
  ):
    """Compares lazy chunked mask evaluation against the dense version block-by-block."""
    q_len, kv_len = shape
    # Adjust block size if it exceeds shape dimensions
    adjusted_block_size = (
        min(block_size[0], q_len),
        min(block_size[1], kv_len),
    )

    if (
        q_len % adjusted_block_size[0] != 0
        or kv_len % adjusted_block_size[1] != 0
    ):
      self.skipTest(
          f"Shape {shape} not divisible by block_size {adjusted_block_size}"
      )

    dense_mask = _make_chunked_causal_mask(shape=shape, chunk_size=chunk_size)
    lazy_mask = mask_lib.ChunkedCausalMask(shape=shape, chunk_size=chunk_size)
    self._compare_masks(
        dense_mask,
        lazy_mask,
        adjusted_block_size,
    )

  def test_chunked_causal_mask_invalid_chunk_size(self):
    """Tests that invalid chunk_size raises ValueError."""
    with self.assertRaises(ValueError):
      mask_lib.ChunkedCausalMask(shape=(10, 10), chunk_size=0)
    with self.assertRaises(ValueError):
      mask_lib.ChunkedCausalMask(shape=(10, 10), chunk_size=-1)
    with self.assertRaises(ValueError):
      mask_lib.make_chunk_attention_mask(shape=(10, 10), chunk_size=0)

  def test_chunked_causal_mask_minimal_equality_hash(self):
    """Tests for __eq__ and __hash__ of ChunkedCausalMask."""
    shape1, chunk_size1 = (128, 256), 16
    shape2, chunk_size2 = (128, 128), 32  # Different shape/chunk_size

    # Create three masks: two identical, one with different shape/chunk_size.
    mask1 = mask_lib.ChunkedCausalMask(shape=shape1, chunk_size=chunk_size1)
    mask2 = mask_lib.ChunkedCausalMask(shape=shape1, chunk_size=chunk_size1)
    mask_diff_shape = mask_lib.ChunkedCausalMask(
        shape=shape2, chunk_size=chunk_size1
    )
    mask_diff_chunk = mask_lib.ChunkedCausalMask(
        shape=shape1, chunk_size=chunk_size2
    )
    other_obj = object()

    # Test __eq__
    self.assertEqual(mask1, mask2)
    self.assertNotEqual(mask1, mask_diff_shape)
    self.assertNotEqual(mask1, mask_diff_chunk)
    self.assertNotEqual(mask1, other_obj)

    # Test __hash__ of identical masks
    self.assertEqual(hash(mask1), hash(mask2))

    mask_set = {mask1, mask2, mask_diff_chunk}
    self.assertLen(mask_set, 2)  # mask1 and mask2 are duplicates
    self.assertIn(mask1, mask_set)
    self.assertIn(mask_diff_chunk, mask_set)
    self.assertNotIn(mask_diff_shape, mask_set)

  def test_using_logical_operators_raises_exception(self):
    if sys.version_info == (3, 14, 0, "candidate", 1):
      # Fails due to Python bug on 3.14.0rc1
      # https://github.com/python/cpython/issues/137288
      self.skipTest("Expected failure.")
    mask_1 = mask_lib.NumpyMask(
        mask_lib.make_random_mask((256, 256), 0.5, seed=1)
    )
    mask_2 = mask_lib.NumpyMask(
        mask_lib.make_random_mask((256, 256), 0.5, seed=2)
    )

    with self.subTest("logical_or"):
      with self.assertRaises(NotImplementedError):
        res = mask_1 or mask_2
        del res

    with self.subTest("logical_and"):
      with self.assertRaises(NotImplementedError):
        res = mask_1 and mask_2
        del res

  @parameterized.parameters([((256, 256),), ((512, 256),), ((512, 256),)])
  def test_lazy_mask_or(self, shape: tuple[int, int]):
    mask_1 = mask_lib.make_random_mask(shape, 0.5, seed=1)
    mask_2 = mask_lib.make_random_mask(shape, 0.5, seed=2)

    lazy_or = mask_lib.NumpyMask(mask_1) | mask_lib.NumpyMask(mask_2)
    dense = np.logical_or(mask_1, mask_2)

    self._compare_masks(dense, lazy_or, (256, 256))

  @parameterized.parameters([((256, 256),), ((512, 256),), ((512, 256),)])
  def test_lazy_mask_and(self, shape: tuple[int, int]):
    mask_1 = mask_lib.make_random_mask(shape, 0.5, seed=1)
    mask_2 = mask_lib.make_random_mask(shape, 0.5, seed=2)

    lazy_and = mask_lib.NumpyMask(mask_1) & mask_lib.NumpyMask(mask_2)
    dense = np.logical_and(mask_1, mask_2)

    self._compare_masks(dense, lazy_and, (256, 256))

  @parameterized.parameters([((256, 256),), ((512, 256),), ((512, 256),)])
  def test_lazy_full_mask(self, shape: tuple[int, int]):
    lazy_full = mask_lib.FullMask(shape)
    dense = np.ones(shape, dtype=np.bool_)

    self._compare_masks(dense, lazy_full, (256, 256))

  def _compare_masks(
      self,
      dense_mask: np.ndarray,
      lazy_mask: mask_lib.Mask,
      block_size: tuple[int, int],
  ):
    self.assertEqual(dense_mask.shape, lazy_mask.shape)

    *prefix, width, height = dense_mask.shape

    assert width % block_size[0] == 0
    assert height % block_size[1] == 0

    full_lazy_mask = lazy_mask[
        (*[slice(p) for p in prefix], slice(None), slice(None))
    ]
    self._assert_array_equal(dense_mask, full_lazy_mask)
    for i, j in np.ndindex(width // block_size[0], height // block_size[1]):
      indexer = (
          *[slice(p) for p in prefix],
          slice(i * block_size[0], (i + 1) * block_size[0]),
          slice(j * block_size[1], (j + 1) * block_size[1]),
      )
      dense_chunk = dense_mask[indexer]
      lazy_chunk = lazy_mask[indexer]
      self._assert_array_equal(dense_chunk, lazy_chunk)


class SplashAttentionMaskInfoTest(test_utils.SplashAttentionTestCase):
  """Check the construction of MaskInfo from Mask."""

  def _assert_mask_info_match(
      self, actual: mask_info_lib.MaskInfo, expected: mask_info_lib.MaskInfo
  ):
    def _check_presence(actual, expected):
      return self.assertEqual(actual is not None, expected is not None)

    # TODO: refactor so that all of MaskInfo is possibly None
    _check_presence(actual.mask_next, expected.mask_next)
    _check_presence(actual.partial_mask_blocks, expected.partial_mask_blocks)
    _check_presence(actual.q_sequence, expected.q_sequence)
    _check_presence(actual.block_mask, expected.block_mask)
    _check_presence(actual.active_rows, expected.active_rows)
    _check_presence(actual.active_cols, expected.active_cols)

    self._assert_array_equal(
        actual.num_active_blocks,
        expected.num_active_blocks,
        err_msg="num_active_blocks",
        verbose=True,
    )
    self._assert_array_equal(
        actual.block_mask,
        expected.block_mask,
        err_msg="block_mask",
        verbose=True,
    )
    self._assert_array_equal(
        actual.active_rows,
        expected.active_rows,
        err_msg="active_rows",
        verbose=True,
    )
    self._assert_array_equal(
        actual.active_cols,
        expected.active_cols,
        err_msg="active_cols",
        verbose=True,
    )
    self._assert_array_equal(
        actual.mask_next,
        expected.mask_next,
        err_msg="mask_next",
        verbose=True,
    )
    self._assert_array_equal(
        actual.partial_mask_blocks,
        expected.partial_mask_blocks,
        err_msg="partial_mask_blocks",
        verbose=True,
    )
    self._assert_array_equal(
        actual.q_sequence,
        expected.q_sequence,
        err_msg="q_sequence",
        verbose=True,
    )

  def _process_mask(self, *args, **kwargs):
    mask_info, mask_function = mask_info_lib.process_mask(*args, **kwargs)
    mask_info_dkv, dkv_mask_function = mask_info_lib.process_mask_dkv(
        *args, **kwargs
    )
    self.assertEqual(mask_function, dkv_mask_function)
    return mask_info, mask_info_dkv, mask_function

  @parameterized.parameters((True,), (False,))
  def test_full_mask(self, is_lazy_mask: bool):
    sequence_lengths = (64, 64)
    block_shape = (16, 16)

    if is_lazy_mask:
      full_mask = mask_lib.FullMask(sequence_lengths)
    else:
      full_mask = mask_lib.NumpyMask(np.ones(sequence_lengths, dtype=np.bool_))

    mask_info, mask_info_dkv, mask_function = self._process_mask(
        full_mask, block_shape
    )
    self.assertIsNone(mask_function)

    expected_mask_info = mask_info_lib.MaskInfo(
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )

    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info)

  def test_no_partial_mask_blocks(self):
    sequence_lengths = (64, 64)
    block_shape = (16, 16)

    mask = np.ones(sequence_lengths).astype(np.bool_)
    mask[:32, 32:] = False
    mask = mask_lib.NumpyMask(mask)

    mask_info, mask_info_dkv, mask_function = self._process_mask(
        mask, block_shape
    )
    self.assertIsNone(mask_function)

    expected_mask_info = mask_info_lib.MaskInfo(
        mask_next=None,
        active_rows=np.array(
            [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int8
        ),
        active_cols=np.array(
            [0, 1, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int8
        ),
        block_mask=np.array(
            [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], dtype=np.int8
        ),
        num_active_blocks=np.array([12], dtype=np.int32),
        partial_mask_blocks=None,
        q_sequence=None,
    )

    expected_mask_info_dkv = mask_info_lib.MaskInfo(
        mask_next=None,
        active_rows=np.array(
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3], dtype=np.int8
        ),
        active_cols=np.array(
            [0, 1, 2, 3, 0, 1, 2, 3, 2, 3, 2, 3], dtype=np.int8
        ),
        block_mask=np.array(
            [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], dtype=np.int8
        ),
        num_active_blocks=np.array([12], dtype=np.int32),
        partial_mask_blocks=None,
        q_sequence=None,
    )

    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  @parameterized.product(
      is_lazy_mask=[True, False], return_dynamic_grid=[True, False]
  )
  def test_rectangular_wide_causal_mask(
      self, is_lazy_mask: bool, return_dynamic_grid: bool
  ):
    sequence_lengths = (64, 128)
    block_shape = (16, 16)

    if is_lazy_mask:
      causal_mask = mask_lib.CausalMask(sequence_lengths)
    else:
      causal_mask = mask_lib.NumpyMask(
          mask_lib.make_causal_mask(sequence_lengths)
      )

    args = (causal_mask, block_shape)
    mask_info, mask_function = mask_info_lib.process_mask(*args)
    mask_info_dkv, _ = mask_info_lib.process_mask_dkv(
        *args, return_dynamic_grid=return_dynamic_grid
    )
    if is_lazy_mask:
      self.assertIsNotNone(mask_function)
    else:
      self.assertIsNone(mask_function)

    expected_causal_mask_next = np.array(
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8
    )
    expected_active_rows = np.array(
        [0, 1, 1, 2, 2, 2, 3, 3, 3, 3], dtype=np.int8
    )
    expected_active_cols = np.array(
        [0, 0, 1, 0, 1, 2, 0, 1, 2, 3], dtype=np.int8
    )
    expected_causal_block_mask = np.array(
        [1, 2, 1, 2, 2, 1, 2, 2, 2, 1], dtype=np.int8
    )
    expected_num_active_blocks = np.array([10], dtype=np.int32)

    if not is_lazy_mask:
      expected_mask_info = mask_info_lib.MaskInfo(
          expected_causal_mask_next,
          expected_active_rows,
          expected_active_cols,
          expected_causal_block_mask,
          expected_num_active_blocks,
          np.tri(*block_shape, dtype=np.int8)[None, ...],
          None,
      )
    else:
      expected_mask_info = mask_info_lib.MaskInfo(
          None,
          expected_active_rows,
          expected_active_cols,
          expected_causal_block_mask,
          expected_num_active_blocks,
          None,
          np.arange(sequence_lengths[0], dtype=np.int32),
      )

    if return_dynamic_grid:
      expected_causal_mask_next_dkv = np.array(
          [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8
      )
      # The grid is extended to visit empty rows to initialize dk/dv.
      expected_active_rows_dkv = np.array(
          [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int8
      )
      expected_active_cols_dkv = np.array(
          [0, 1, 2, 3, 1, 2, 3, 2, 3, 3, 0, 0, 0, 0], dtype=np.int8
      )
      expected_causal_block_mask_dkv = np.array(
          [1, 2, 2, 2, 1, 2, 2, 1, 2, 1, 0, 0, 0, 0], dtype=np.int8
      )
      expected_num_active_blocks_dkv = np.array([14], dtype=np.int32)
    else:
      expected_causal_mask_next_dkv = np.zeros((32,), dtype=np.int8)
      expected_active_rows_dkv = None
      expected_active_cols_dkv = None
      expected_causal_block_mask_dkv = np.array(
          [
              [1, 2, 2, 2],
              [0, 1, 2, 2],
              [0, 0, 1, 2],
              [0, 0, 0, 1],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
          ],
          dtype=np.int8,
      ).flatten()
      expected_num_active_blocks_dkv = None

    expected_mask_info_dkv = mask_info_lib.MaskInfo(
        expected_causal_mask_next_dkv if not is_lazy_mask else None,
        expected_active_rows_dkv,
        expected_active_cols_dkv,
        expected_causal_block_mask_dkv,
        expected_num_active_blocks_dkv,
        np.tri(*block_shape, dtype=np.int8).T[None, ...]
        if not is_lazy_mask
        else None,
        np.arange(sequence_lengths[0], dtype=np.int32)
        if is_lazy_mask
        else None,
    )
    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  @parameterized.parameters((True,), (False,))
  def test_rectangular_tall_causal_mask(self, is_lazy_mask: bool):
    sequence_lengths = (128, 64)
    block_shape = (16, 16)

    if is_lazy_mask:
      causal_mask = mask_lib.CausalMask(sequence_lengths)
    else:
      causal_mask = mask_lib.NumpyMask(
          mask_lib.make_causal_mask(sequence_lengths)
      )

    mask_info, mask_info_dkv, mask_function = self._process_mask(
        causal_mask, block_shape
    )
    if is_lazy_mask:
      self.assertIsNotNone(mask_function)
    else:
      self.assertIsNone(mask_function)

    expected_causal_mask_next = np.array([0] * 26, dtype=np.int8)
    expected_active_rows = np.array(
        [
            0,
            1,
            1,
            2,
            2,
            2,
            3,
            3,
            3,
            3,
            4,
            4,
            4,
            4,
            5,
            5,
            5,
            5,
            6,
            6,
            6,
            6,
            7,
            7,
            7,
            7,
        ],
        dtype=np.int8,
    )
    expected_active_cols = np.array(
        [
            0,
            0,
            1,
            0,
            1,
            2,
            0,
            1,
            2,
            3,
            0,
            1,
            2,
            3,
            0,
            1,
            2,
            3,
            0,
            1,
            2,
            3,
            0,
            1,
            2,
            3,
        ],
        dtype=np.int8,
    )
    expected_causal_block_mask = np.array(
        [1, 2, 1, 2, 2, 1, 2, 2, 2, 1] + [2] * 16, dtype=np.int8
    )
    expected_num_active_blocks = np.array([26], dtype=np.int32)

    expected_mask_info = mask_info_lib.MaskInfo(
        expected_causal_mask_next if not is_lazy_mask else None,
        expected_active_rows,
        expected_active_cols,
        expected_causal_block_mask,
        expected_num_active_blocks,
        np.tri(*block_shape, dtype=np.int8)[None, ...]
        if not is_lazy_mask
        else None,
        np.arange(sequence_lengths[0], dtype=np.int32)
        if is_lazy_mask
        else None,
    )

    expected_causal_mask_next_dkv = np.array([0] * 26, dtype=np.int8)
    expected_active_rows_dkv = np.array(
        [0] * 8 + [1] * 7 + [2] * 6 + [3] * 5, dtype=np.int8
    )
    expected_active_cols_dkv = np.concatenate(
        [np.arange(8), np.arange(1, 8), np.arange(2, 8), np.arange(3, 8)],
        dtype=np.int8,
    )
    expected_causal_block_mask_dkv = np.array(
        [1, 2, 2, 2, 2, 2, 2, 2]
        + [1, 2, 2, 2, 2, 2, 2]
        + [1, 2, 2, 2, 2, 2]
        + [1, 2, 2, 2, 2],
        dtype=np.int8,
    )

    expected_mask_info_dkv = mask_info_lib.MaskInfo(
        expected_causal_mask_next_dkv if not is_lazy_mask else None,
        expected_active_rows_dkv,
        expected_active_cols_dkv,
        expected_causal_block_mask_dkv,
        expected_num_active_blocks,
        np.tri(*block_shape, dtype=np.int8).T[None, ...]
        if not is_lazy_mask
        else None,
        np.arange(sequence_lengths[0], dtype=np.int32)
        if is_lazy_mask
        else None,
    )

    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  @parameterized.parameters((True,), (False,))
  def test_local_mask(self, is_lazy_mask: bool):
    sequence_lengths = (64, 64)
    block_shape = (16, 16)
    window_size = 8
    if is_lazy_mask:
      local_mask = mask_lib.LocalMask(
          sequence_lengths,
          window_size=(window_size, window_size),
          offset=0,
      )
    else:
      local_mask = mask_lib.NumpyMask(
          mask_lib.make_local_attention_mask(
              sequence_lengths, window_size=(window_size, window_size), offset=0
          )
      )

    mask_info, mask_info_dkv, mask_function = self._process_mask(
        local_mask, block_shape
    )
    if is_lazy_mask:
      self.assertIsNotNone(mask_function)

    expected_partial_mask_blocks = np.stack(
        [
            np.triu(
                np.tri(*block_shape, window_size, dtype=np.int8), -window_size
            ),
            np.tri(*block_shape, -window_size, dtype=np.int8),
            np.triu(np.ones(block_shape, dtype=np.int8), window_size),
        ],
    )
    expected_local_mask_next = np.array(
        [0, 1, 2, 0, 1, 2, 0, 1, 2, 0], dtype=np.int8
    )
    expected_active_rows = np.array(
        [0, 0, 1, 1, 1, 2, 2, 2, 3, 3], dtype=np.int8
    )
    expected_active_cols = np.array(
        [0, 1, 0, 1, 2, 1, 2, 3, 2, 3], dtype=np.int8
    )
    expected_local_block_mask = np.array(
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int8
    )
    expected_num_active_blocks = np.array([10], dtype=np.int32)

    expected_mask_info = mask_info_lib.MaskInfo(
        expected_local_mask_next if not is_lazy_mask else None,
        expected_active_rows,
        expected_active_cols,
        expected_local_block_mask,
        expected_num_active_blocks,
        expected_partial_mask_blocks if not is_lazy_mask else None,
        np.arange(sequence_lengths[0], dtype=np.int32)
        if is_lazy_mask
        else None,
    )

    expected_local_mask_next_dkv = np.array(
        [0, 2, 1, 0, 2, 1, 0, 2, 1, 0], dtype=np.int8
    )
    expected_active_rows_dkv = np.array(
        [
            0,
            0,
            1,
            1,
            1,
            2,
            2,
            2,
            3,
            3,
        ],
        dtype=np.int8,
    )
    expected_active_cols_dkv = np.array(
        [0, 1, 0, 1, 2, 1, 2, 3, 2, 3], dtype=np.int8
    )
    expected_local_block_mask_dkv = np.array(
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int8
    )

    expected_mask_info_dkv = mask_info_lib.MaskInfo(
        expected_local_mask_next_dkv if not is_lazy_mask else None,
        expected_active_rows_dkv,
        expected_active_cols_dkv,
        expected_local_block_mask_dkv,
        expected_num_active_blocks,
        expected_partial_mask_blocks.mT if not is_lazy_mask else None,
        np.arange(sequence_lengths[0], dtype=np.int32)
        if is_lazy_mask
        else None,
    )

    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  @parameterized.parameters((True,), (False,))
  def test_local_mask_narrow(self, is_lazy_mask: bool):
    sequence_lengths = (64, 64)
    block_shape = (16, 16)
    window_size = 8
    if is_lazy_mask:
      local_mask = mask_lib.LocalMask(
          sequence_lengths,
          window_size=(window_size, 0),
          offset=0,
      )
    else:
      local_mask = mask_lib.NumpyMask(
          mask_lib.make_local_attention_mask(
              sequence_lengths, window_size=(window_size, 0), offset=0
          )
      )

    mask_info, mask_info_dkv, mask_function = self._process_mask(
        local_mask, block_shape
    )

    if is_lazy_mask:
      self.assertIsNotNone(mask_function)

    expected_partial_mask_blocks = np.stack(
        [
            np.triu(np.tri(*block_shape, 0, dtype=np.int8), -window_size),
            np.triu(np.ones(block_shape, dtype=np.int8), window_size),
        ],
    )

    expected_local_mask_next = np.array([0, 1, 0, 1, 0, 1, 0], dtype=np.int8)
    expected_active_rows = np.array([0, 1, 1, 2, 2, 3, 3], dtype=np.int8)
    expected_active_cols = np.array([0, 0, 1, 1, 2, 2, 3], dtype=np.int8)
    expected_local_block_mask = np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.int8)
    expected_num_active_blocks = np.array([7], dtype=np.int32)

    expected_mask_info = mask_info_lib.MaskInfo(
        expected_local_mask_next if not is_lazy_mask else None,
        expected_active_rows,
        expected_active_cols,
        expected_local_block_mask,
        expected_num_active_blocks,
        expected_partial_mask_blocks if not is_lazy_mask else None,
        np.arange(sequence_lengths[0], dtype=np.int32)
        if is_lazy_mask
        else None,
    )
    expected_active_rows_dkv = np.array([0, 0, 1, 1, 2, 2, 3], dtype=np.int8)
    expected_active_cols_dkv = np.array([0, 1, 1, 2, 2, 3, 3], dtype=np.int8)

    expected_mask_info_dkv = mask_info_lib.MaskInfo(
        expected_local_mask_next if not is_lazy_mask else None,
        expected_active_rows_dkv,
        expected_active_cols_dkv,
        expected_local_block_mask,
        expected_num_active_blocks,
        expected_partial_mask_blocks.mT if not is_lazy_mask else None,
        np.arange(sequence_lengths[0], dtype=np.int32)
        if is_lazy_mask
        else None,
    )

    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  def test_two_qseq_shards_causal_local_stacked(self):
    sequence_lengths = (64, 64)
    block_shape = (16, 16)
    window_size = 8

    causal_mask = mask_lib.make_causal_mask(sequence_lengths)
    local_mask = mask_lib.make_local_attention_mask(
        sequence_lengths, window_size=(window_size, window_size), offset=0
    )
    mask = np.concatenate((causal_mask, local_mask), axis=0)
    mask = mask_lib.NumpyMask(mask)

    mask_info, mask_info_dkv, mask_function = self._process_mask(
        mask, block_shape, q_seq_shards=2
    )
    self.assertIsNone(mask_function)

    expected_mask_next = np.concatenate(
        [
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),  # causal mask
            np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1]),  # local mask
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_active_rows = np.concatenate(
        [
            np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3]),
            np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_active_cols = np.concatenate(
        [
            np.array([0, 0, 1, 0, 1, 2, 0, 1, 2, 3]),
            np.array([0, 1, 0, 1, 2, 1, 2, 3, 2, 3]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_block_mask = np.concatenate(
        [
            np.array([1, 2, 1, 2, 2, 1, 2, 2, 2, 1]),
            np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_num_active_blocks = np.array([10, 10], dtype=np.int32)

    expected_partial_mask_blocks = np.stack([
        np.tri(*block_shape, dtype=np.int8),
        np.triu(
            np.tri(*block_shape, window_size, dtype=np.int8),
            -window_size,
        ),
        np.tri(*block_shape, -window_size, dtype=np.int8),
        np.triu(np.ones(block_shape, dtype=np.int8), window_size),
    ])

    expected_mask_info = mask_info_lib.MaskInfo(
        expected_mask_next,
        expected_active_rows,
        expected_active_cols,
        expected_block_mask,
        expected_num_active_blocks,
        expected_partial_mask_blocks,
        None,
    )

    expected_mask_next_dkv = np.concatenate(
        [
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),  # causal mask
            np.array([1, 3, 2, 1, 3, 2, 1, 3, 2, 1]),  # local mask
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_active_rows_dkv = np.concatenate(
        [
            np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3]),
            np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_active_cols_dkv = np.concatenate(
        [
            np.array([0, 1, 2, 3, 1, 2, 3, 2, 3, 3]),  # causal mask
            np.array([0, 1, 0, 1, 2, 1, 2, 3, 2, 3]),
        ],  # local mask
        axis=0,
        dtype=np.int8,
    )

    expected_block_mask_dkv = np.concatenate(
        [
            np.array([1, 2, 2, 2, 1, 2, 2, 1, 2, 1]),  # causal mask
            np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        ],  # local mask
        axis=0,
        dtype=np.int8,
    )

    expected_mask_info_dkv = mask_info_lib.MaskInfo(
        expected_mask_next_dkv,
        expected_active_rows_dkv,
        expected_active_cols_dkv,
        expected_block_mask_dkv,
        expected_num_active_blocks,
        expected_partial_mask_blocks.mT,
        None,
    )

    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  @parameterized.named_parameters(
      dict(
          testcase_name="q_seq_shards_2",
          q_seq_shards=2,
          kv_seq_shards=1,
      ),
      dict(
          testcase_name="kv_seq_shards_2",
          q_seq_shards=1,
          kv_seq_shards=2,
      ),
  )
  def test_two_shards_local_wide_local_narrow_stacked(
      self, q_seq_shards, kv_seq_shards
  ):
    sequence_lengths = (64, 64)
    block_shape = (16, 16)
    window_size = 8

    local_mask_wide = mask_lib.make_local_attention_mask(
        sequence_lengths, window_size=(window_size, window_size), offset=0
    )
    local_mask_narrow = mask_lib.make_local_attention_mask(
        sequence_lengths, window_size=(window_size, 0), offset=0
    )

    concat_axis = 0 if q_seq_shards > 1 else 1
    mask = np.concatenate((local_mask_wide, local_mask_narrow), axis=concat_axis)

    mask = mask_lib.NumpyMask(mask)

    mask_info, mask_info_dkv, mask_function = self._process_mask(
        mask,
        block_shape,
        q_seq_shards=q_seq_shards,
        kv_seq_shards=kv_seq_shards,
    )
    self.assertIsNone(mask_function)

    expected_block_mask = np.concatenate(
        [
            np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),  # local wide block mask
            np.array([1, 1, 1, 1, 1, 1, 1, -1, -1, -1]),  # local narrow block mask
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_active_rows = np.concatenate(
        [
            np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3]),
            np.array([0, 1, 1, 2, 2, 3, 3, -1, -1, -1]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_active_cols = np.concatenate(
        [
            np.array([0, 1, 0, 1, 2, 1, 2, 3, 2, 3]),
            np.array([0, 0, 1, 1, 2, 2, 3, -1, -1, -1]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_num_active_blocks = np.array([10, 7], dtype=np.int32)

    block_wide_1 = np.triu(
        np.tri(*block_shape, window_size, dtype=np.int8), -window_size
    )
    block_wide_2 = np.tri(*block_shape, -window_size, dtype=np.int8)
    block_wide_3 = np.triu(np.ones(block_shape, dtype=np.int8), window_size)
    block_narrow = np.triu(np.tri(*block_shape, 0, dtype=np.int8), -window_size)

    if q_seq_shards == 2:
      expected_partial_mask_blocks = np.stack(
          [block_wide_1, block_wide_2, block_wide_3, block_narrow]
      ).astype(np.int8)

      expected_mask_next = np.array(
          [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]  # local wide mask
          + [3, 2, 3, 2, 3, 2, 3, -1, -1, -1],  # local narrow mask
          dtype=np.int8,
      )

      expected_local_mask_next_dkv = np.array(
          [0, 2, 1, 0, 2, 1, 0, 2, 1, 0] +
          [3, 2, 3, 2, 3, 2, 3, -1, -1, -1],
          dtype=np.int8,
      )

    else:
      assert kv_seq_shards == 2
      # The global mask is different so the partial mask blocks are processed
      # in a different order.
      expected_partial_mask_blocks = np.stack(
          [block_wide_1, block_wide_2, block_narrow, block_wide_3],
      ).astype(np.int8)

      expected_mask_next = np.array(
          [0, 1, 3, 0, 1, 3, 0, 1, 3, 0]  # local narrow mask
          + [2, 3, 2, 3, 2, 3, 2, -1, -1, -1],  # local wide mask
          dtype=np.int8,
      )

      expected_local_mask_next_dkv = np.array(
          [0, 3, 1, 0, 3, 1, 0, 3, 1, 0] + [2, 3, 2, 3, 2, 3, 2, -1, -1, -1],
          dtype=np.int8,
      )

    expected_mask_info = mask_info_lib.MaskInfo(
        expected_mask_next,
        expected_active_rows,
        expected_active_cols,
        expected_block_mask,
        expected_num_active_blocks,
        expected_partial_mask_blocks,
        None,
    )

    expected_active_rows_dkv = np.concatenate(
        [
            np.array([
                0,
                0,
                1,
                1,
                1,
                2,
                2,
                2,
                3,
                3,
            ]),
            np.array([0, 0, 1, 1, 2, 2, 3, -1, -1, -1]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_active_cols_dkv = np.concatenate(
        [
            np.array([0, 1, 0, 1, 2, 1, 2, 3, 2, 3]),
            np.array([0, 1, 1, 2, 2, 3, 3, -1, -1, -1]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_block_mask_dkv = np.concatenate(
        [
            np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            np.array([1, 1, 1, 1, 1, 1, 1, -1, -1, -1]),
        ],
        axis=0,
        dtype=np.int8,
    )

    expected_mask_info_dkv = mask_info_lib.MaskInfo(
        expected_local_mask_next_dkv,
        expected_active_rows_dkv,
        expected_active_cols_dkv,
        expected_block_mask_dkv,
        expected_num_active_blocks,
        expected_partial_mask_blocks.mT,
        None,
    )

    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  @parameterized.parameters(False, True)
  def test_causal_two_q_shards_two_kv_shards(self, return_dynamic_grid):
    q_seq_shards = kv_seq_shards = 2
    sequence_lengths = (64, 64)
    block_shape = (16, 16)

    mask = mask_lib.make_causal_mask(sequence_lengths, 0)
    mask = mask_lib.NumpyMask(mask)

    args = (mask, block_shape)
    kwargs = {
        "q_seq_shards": q_seq_shards,
        "kv_seq_shards": kv_seq_shards,
    }
    mask_info, _ = mask_info_lib.process_mask(*args, **kwargs)
    mask_info_dkv, _ = mask_info_lib.process_mask_dkv(
        *args,
        **kwargs,
        return_dynamic_grid=return_dynamic_grid,
    )

    partial_mask_blocks = np.tri(*(block_shape), dtype=np.int8)[None]
    expected_mask_info = mask_info_lib.MaskInfo(
        mask_next=np.array(
            [0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, -1],
            dtype=np.int8,
        ),
        active_rows=np.array(
            [0, 1, 1, -1, -1, -1, -1, -1, 0, 0, 1, 1, 0, 1, 1, -1],
            dtype=np.int8,
        ),
        active_cols=np.array(
            [0, 0, 1, -1, -1, -1, -1, -1, 0, 1, 0, 1, 0, 0, 1, -1],
            dtype=np.int8,
        ),
        block_mask=np.array(
            [1, 2, 1, -1, -1, -1, -1, -1, 2, 2, 2, 2, 1, 2, 1, -1],
            dtype=np.int8,
        ),
        num_active_blocks=np.array([3, 0, 4, 3], dtype=np.int32),
        partial_mask_blocks=partial_mask_blocks,
        q_sequence=None,
    )
    if return_dynamic_grid:
      expected_mask_info_dkv = mask_info_lib.MaskInfo(
          mask_next=np.array(
              [0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, -1],
              dtype=np.int8,
          ),
          active_rows=np.array(
              [0, 0, 1, -1, 0, 1, -1, -1, 0, 0, 1, 1, 0, 0, 1, -1], dtype=np.int8
          ),
          active_cols=np.array(
              [0, 1, 1, -1, 0, 0, -1, -1, 0, 1, 0, 1, 0, 1, 1, -1], dtype=np.int8
          ),
          block_mask=np.array(
              [1, 2, 1, -1, 0, 0, -1, -1, 2, 2, 2, 2, 1, 2, 1, -1], dtype=np.int8
          ),
          num_active_blocks=np.array([3, 2, 4, 3], dtype=np.int32),
          partial_mask_blocks=partial_mask_blocks.mT,
          q_sequence=None,
      )
    else:

      expected_mask_info_dkv = mask_info_lib.MaskInfo(
          mask_next=np.array(
              [0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0],
              dtype=np.int8,
          ),
          active_rows=None,
          active_cols=None,
          block_mask=np.array(
              [1, 2, 0, 1, 0, 0, 0, 0, 2, 2, 2, 2, 1, 2, 0, 1], dtype=np.int8
          ),
          num_active_blocks=None,
          partial_mask_blocks=partial_mask_blocks.mT,
          q_sequence=None,
      )

    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  def test_huge_mask(self):
    # Don't go too high with the mask size to avoid timeouts. Prefer covering
    # multiple cases rather one very large one. This configuration replicates
    # a realistic training shape. In particular, a large number of head shards
    # and interleaving contribute to increasing processing time.
    sequence_length = (32 * 1024, 32 * 1024)
    block_shape = (512, 1024)

    num_shards = 16
    causal_mask = mask_lib.CausalMask(
        sequence_length, 0, shard_count=num_shards
    )

    mask_info, mask_function = mask_info_lib.process_mask(
        causal_mask, block_shape, q_seq_shards=16
    )

    self.assertIsNotNone(mask_function)
    self.assertIsNotNone(mask_info.block_mask)
    self.assertIsNone(mask_info.mask_next)
    self.assertIsNone(mask_info.partial_mask_blocks)
    self.assertIsNotNone(mask_info.q_sequence)

  def test_huge_mask2(self):
    sequence_lengths = (32 * 1024, 32 * 1024)
    block_shape = (1024, 1024)
    window_size = 8

    local_mask = mask_lib.LocalMask(
        sequence_lengths,
        window_size=(window_size, window_size),
        offset=0,
    )

    mask_info, mask_function = mask_info_lib.process_mask(
        local_mask, block_shape
    )

    self.assertIsNotNone(mask_function)
    self.assertIsNotNone(mask_info.block_mask)
    self.assertIsNone(mask_info.mask_next)
    self.assertIsNone(mask_info.partial_mask_blocks)
    self.assertIsNotNone(mask_info.q_sequence)

  def test_process_invalid_mask(self):
    """Masks with of an all-0 row causes undefined softmax, reject them."""
    sequence_length = 32

    invalid_mask = np.ones((sequence_length, sequence_length), dtype=np.bool_)
    invalid_mask[14, :] = False
    invalid_mask = mask_lib.NumpyMask(invalid_mask)

    with self.assertRaises(ValueError) as ctx:
      mask_info_lib._check_mask(invalid_mask)

    self.assertIn("softmax", str(ctx.exception))

  def test_dynamic_mask(self):
    q_seq_len, kv_seq_len = 8, 8
    block_shape = (2, 4)

    mask = _make_causal_mask((q_seq_len, kv_seq_len))

    process_dynamic_mask_fn = jax.jit(
        mask_info_lib.process_dynamic_mask,
        static_argnames=["block_shape", "is_dkv"],
    )

    args = (mask, block_shape)
    mask_info = process_dynamic_mask_fn(*args)
    mask_info_dkv = process_dynamic_mask_fn(*args, is_dkv=True)

    expected_mask_next = np.array([0, 2, 0, 5, 0, 7, 0, 0], dtype=np.int8)
    expected_block_mask = np.array([1, 1, 2, 1, 2, 1, 0, 0], dtype=np.int8)
    expected_active_rows = np.array([0, 1, 2, 2, 3, 3, -1, -1], dtype=np.int32)
    expected_active_cols = np.array([0, 0, 0, 1, 0, 1, -1, -1], dtype=np.int32)
    expected_num_active_blocks = np.array([6], dtype=np.int32)
    expected_partial_mask_blocks = np.array(
        [
            [[1, 0, 0, 0], [1, 1, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 0, 0]],
            [[1, 1, 1, 0], [1, 1, 1, 1]],
            [[0, 0, 0, 0], [0, 0, 0, 0]],
            [[1, 1, 1, 1], [1, 1, 1, 1]],
            [[1, 0, 0, 0], [1, 1, 0, 0]],
            [[1, 1, 1, 1], [1, 1, 1, 1]],
            [[1, 1, 1, 0], [1, 1, 1, 1]],
        ],
        dtype=np.int8,
    )

    expected_mask_info = mask_info_lib.MaskInfo(
        expected_mask_next,
        expected_active_rows,
        expected_active_cols,
        expected_block_mask,
        expected_num_active_blocks,
        expected_partial_mask_blocks,
        None,
    )

    expected_mask_next_dkv = np.array([0, 2, 0, 0, 5, 7, 0, 0], dtype=np.int8)
    expected_active_rows_dkv = np.array([0, 0, 0, 0, 1, 1, -1, -1], dtype=np.int32)
    expected_active_cols_dkv = np.array([0, 1, 2, 3, 2, 3, -1, -1], dtype=np.int32)
    expected_block_mask_dkv = np.array([1, 1, 2, 2, 1, 1, 0, 0], dtype=np.int8)
    expected_num_active_blocks_dkv = np.array([6], dtype=np.int32)

    expected_mask_info_dkv = mask_info_lib.MaskInfo(
        expected_mask_next_dkv,
        expected_active_rows_dkv,
        expected_active_cols_dkv,
        expected_block_mask_dkv,
        expected_num_active_blocks_dkv,
        expected_partial_mask_blocks.swapaxes(-1, -2),
        None,
    )
    self._assert_mask_info_match(mask_info, expected_mask_info)
    self._assert_mask_info_match(mask_info_dkv, expected_mask_info_dkv)

  def test_find_bounds(self):
    test_cases = [
        ("standard", [0, 0, 1, 1, 2], [1, 0, 1, 0, 1], [0, 1, 0, 1, 1], 5),
        ("homogeneous", [5, 5, 5, 5], [1, 0, 0, 0], [0, 0, 0, 1], 5),
        ("alternating", [0, 1, 0, 1], [1, 1, 1, 1], [1, 1, 1, 1], 4),
        ("wrap_around", [1, 0, 0, 1], [1, 1, 0, 1], [1, 0, 1, 1], 4),
        ("padding", [0, 0, -1], [1, 0, 0], [0, 1, 0], 2),
    ]

    for name, arr, exp_start, exp_end, n in test_cases:
      with self.subTest(name):
        start, end = mask_info_lib.find_bounds(np.array(arr))
        self.assertIsNotNone(start)
        self.assertIsNotNone(end)
        np.testing.assert_array_equal(start[:n], np.array(exp_start)[:n])
        np.testing.assert_array_equal(end[:n], np.array(exp_end)[:n])

  def test_dkv_q_blocks_are_contiguous(self):
    # Causal dkv grids visit q blocks kv-major: 2x2 -> [0, 1, 1] (contiguous),
    # 3x3 -> [0, 1, 2, 1, 2, 2] (q blocks 1 and 2 are revisited).
    for blocks, expected in ((1, True), (2, True), (3, False)):
      with self.subTest(blocks=blocks):
        mask = mask_lib.CausalMask((blocks * 128, blocks * 128))
        info, _ = mask_info_lib.process_mask_dkv(mask, (128, 128))
        self.assertEqual(
            mask_info_lib.dkv_q_blocks_are_contiguous(info, blocks), expected
        )

  def test_static_mask_omits_empty_kv_rows_in_dkv(self):
    mask_np = np.zeros((512, 1024), dtype=bool)
    mask_np[:, :384] = True
    mask = mask_lib.NumpyMask(mask_np)
    # Default `omit_empty_dkv_rows=False` visits every KV row.
    legacy, _ = mask_info_lib.process_mask_dkv(
        mask, (128, 128), return_dynamic_grid=True
    )
    self.assertEqual(_num_active(legacy), 17)
    self.assertCountEqual(set(np.asarray(legacy.active_rows)[:17]), range(8))
    z, p = np.zeros((2, 4), np.int32), np.full((2, 4), -1, np.int32)
    # pylint: disable=protected-access
    rows0, *_, n0 = mask_info_lib._generate_shard_metadata(z, p, True, True)
    # pylint: enable=protected-access
    assert rows0 is not None
    self.assertEqual((n0, set(rows0.tolist())), (4, set(range(4))))
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (128, 128), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    n = _num_active(dkv_info)
    self.assertEqual(n, 12)
    self.assertCountEqual(set(np.asarray(dkv_info.active_rows)[:n]), {0, 1, 2})
    self.assertTrue(np.all(np.asarray(dkv_info.block_mask)[:n] > 0))
    # 2 of 4 KV rows active: 1 empty row is padded for 3-row DMA spacing.
    mask_m2 = mask_lib.NumpyMask(
        np.pad(np.ones((512, 256), bool), ((0, 0), (0, 256)))
    )
    dkv_m2, _ = mask_info_lib.process_mask_dkv(
        mask_m2, (128, 128), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertEqual(_num_active(dkv_m2), 2 * 4 + 1)

  def test_dynamic_mask_omits_empty_kv_rows_in_dkv(self):
    dyn_dkv = mask_info_lib.process_dynamic_mask_dkv
    mask_np = np.zeros((256, 1024), dtype=bool)
    for kv_blk in (1, 3, 5):
      mask_np[:, kv_blk * 128 : (kv_blk + 1) * 128] = True
    legacy = dyn_dkv(jnp.asarray(mask_np), (128, 128))
    self.assertEqual(_num_active(legacy), 11)
    self.assertCountEqual(set(np.asarray(legacy.active_rows)[:11]), range(8))
    z1 = jnp.zeros((256, 128), dtype=bool)
    self.assertEqual(_num_active(dyn_dkv(z1, (128, 128))), 1)
    dkv_info = dyn_dkv(
        jnp.asarray(mask_np), (128, 128), omit_empty_dkv_rows=True
    )
    n = _num_active(dkv_info)
    self.assertEqual(n, 6)
    rows = np.asarray(dkv_info.active_rows)[:n]
    cols = np.asarray(dkv_info.active_cols)[:n]
    np.testing.assert_array_equal(rows, [1, 1, 3, 3, 5, 5])
    np.testing.assert_array_equal(cols, [0, 1, 0, 1, 0, 1])
    m4 = jnp.zeros((256, 512), dtype=bool).at[:, :128].set(True)
    dkv_1of4 = dyn_dkv(m4, (128, 128), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_1of4), 4)
    self.assertCountEqual(set(np.asarray(dkv_1of4.active_rows)[:4]), {0, 1, 2})
    m2 = jnp.zeros((256, 256), dtype=bool).at[:, :128].set(True)
    dkv_2blk = dyn_dkv(m2, (128, 128), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_2blk), 2)
    np.testing.assert_array_equal(np.asarray(dkv_2blk.active_rows)[:2], [0, 0])
    dkv_1blk = dyn_dkv(z1, (128, 128), omit_empty_dkv_rows=True)
    self.assertEqual(_num_active(dkv_1blk), 0)

  def test_dkv_q_blocks_are_contiguous_with_empty_kv_rows(self):
    mask_np = np.zeros((256, 1024), dtype=bool)
    mask_np[:128, :256] = True
    mask_np[128:256, 256:384] = True
    mask = mask_lib.NumpyMask(mask_np)
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (128, 128), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertTrue(mask_info_lib.dkv_q_blocks_are_contiguous(dkv_info, 2))
    self.assertTrue(mask_info_lib.dkv_has_unvisited_kv_rows(dkv_info, 8))

  def test_zero_unvisited_kv_rows_with_int8_active_rows(self):
    mask_np = np.zeros((128, 258 * 128), dtype=bool)
    mask_np[:, :128] = True
    mask = mask_lib.NumpyMask(mask_np)
    dkv_info, _ = mask_info_lib.process_mask_dkv(
        mask, (128, 128), return_dynamic_grid=True, omit_empty_dkv_rows=True
    )
    self.assertEqual(np.asarray(dkv_info.active_rows).dtype, np.int8)
    dk = jnp.ones((2, 258 * 128, 4), jnp.float32)
    (out,) = mask_info_lib.zero_unvisited_dkv_rows(dkv_info, 258, 128, dk)
    np.testing.assert_array_equal(out[:, : 3 * 128], 1.0)
    np.testing.assert_array_equal(out[:, 3 * 128 :], 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name="causal_offset_neg",
          make_mask=lambda s: mask_lib.CausalMask(s, offset=-8),
      ),
      dict(
          testcase_name="causal_offset_pos",
          make_mask=lambda s: mask_lib.CausalMask(s, offset=12),
      ),
      dict(
          testcase_name="causal_interleaved_shards",
          make_mask=lambda s: mask_lib.CausalMask(s, offset=0, shard_count=4),
      ),
      dict(
          testcase_name="local_both_bounds",
          make_mask=lambda s: mask_lib.LocalMask(
              s, window_size=(12, 20), offset=4
          ),
      ),
      dict(
          testcase_name="local_left_only",
          make_mask=lambda s: mask_lib.LocalMask(
              s, window_size=(12, None), offset=-4
          ),
      ),
      dict(
          testcase_name="local_right_only",
          make_mask=lambda s: mask_lib.LocalMask(
              s, window_size=(None, 20), offset=0
          ),
      ),
      dict(
          testcase_name="local_unbounded",
          make_mask=lambda s: mask_lib.LocalMask(
              s, window_size=(None, None), offset=0
          ),
      ),
      dict(
          testcase_name="chunked_causal_subblock",
          make_mask=lambda s: mask_lib.ChunkedCausalMask(s, chunk_size=8),
      ),
      dict(
          testcase_name="chunked_causal_unaligned",
          make_mask=lambda s: mask_lib.ChunkedCausalMask(s, chunk_size=24),
      ),
      dict(
          testcase_name="chunked_causal_superblock",
          make_mask=lambda s: mask_lib.ChunkedCausalMask(s, chunk_size=32),
      ),
      dict(
          testcase_name="logical_or_causal_local",
          make_mask=lambda s: (
              mask_lib.CausalMask(s, offset=-16)
              | mask_lib.LocalMask(s, window_size=(8, 8), offset=0)
          ),
      ),
      dict(
          testcase_name="logical_and_causal_local",
          make_mask=lambda s: (
              mask_lib.CausalMask(s, offset=8)
              & mask_lib.LocalMask(s, window_size=(24, 16), offset=0)
          ),
      ),
      dict(
          testcase_name="logical_or_chunked_local",
          make_mask=lambda s: (
              mask_lib.ChunkedCausalMask(s, chunk_size=24)
              | mask_lib.LocalMask(s, window_size=(4, 4), offset=0)
          ),
      ),
  )
  def test_lazy_and_dense_mask_info_equivalence(self, make_mask):
    shapes_and_blocks = (
        ((64, 64), (16, 16)),
        ((64, 128), (16, 16)),
        ((128, 64), (16, 16)),
        ((64, 128), (16, 32)),
        ((128, 64), (32, 16)),
    )
    for shape, block_shape in shapes_and_blocks:
      lazy_mask = make_mask(shape)
      dense_mask = mask_lib.NumpyMask(lazy_mask[:, :])

      for shards in (1, 2):
        for return_dynamic_grid in (True, False):
          with self.subTest(
              shape=shape,
              block_shape=block_shape,
              shards=shards,
              return_dynamic_grid=return_dynamic_grid,
          ):
            kwargs = dict(
                q_seq_shards=shards,
                kv_seq_shards=shards,
                return_dynamic_grid=return_dynamic_grid,
            )
            lazy_info, mask_fn = mask_info_lib.process_mask(
                lazy_mask, block_shape, **kwargs
            )
            dense_info, _ = mask_info_lib.process_mask(
                dense_mask, block_shape, **kwargs
            )
            lazy_dkv, mask_fn_dkv = mask_info_lib.process_mask_dkv(
                lazy_mask, block_shape, **kwargs
            )
            dense_dkv, _ = mask_info_lib.process_mask_dkv(
                dense_mask, block_shape, **kwargs
            )

            if not hasattr(lazy_mask, "mask_function"):
              self._assert_mask_info_match(lazy_info, dense_info)
              self._assert_mask_info_match(lazy_dkv, dense_dkv)
            else:
              for actual, expected, fn in (
                  (lazy_info, dense_info, mask_fn),
                  (lazy_dkv, dense_dkv, mask_fn_dkv),
              ):
                self._assert_array_equal(
                    actual.q_sequence,
                    None if fn is None else lazy_mask.q_sequence,
                )
                self.assertIsNone(actual.mask_next)
                self.assertIsNone(actual.partial_mask_blocks)
                self._assert_array_equal(actual.block_mask, expected.block_mask)
                self._assert_array_equal(
                    actual.active_rows, expected.active_rows
                )
                self._assert_array_equal(
                    actual.active_cols, expected.active_cols
                )
                self._assert_array_equal(
                    actual.num_active_blocks, expected.num_active_blocks
                )

  def test_non_contiguous_q_sequence_mask_info_equivalence(self):
    block_shape = (16, 16)
    for shape in ((64, 64), (64, 96), (96, 64)):
      q_blocks = shape[0] // block_shape[0]
      non_contig_q = (
          np.arange(shape[0], dtype=np.int32)
          .reshape(q_blocks, block_shape[0])
          .T.ravel()
      )

      local_mask = mask_lib.LocalMask(shape, window_size=(10, 14), offset=2)
      local_mask.q_sequence = non_contig_q
      chunked_mask = mask_lib.ChunkedCausalMask(shape, chunk_size=24)
      chunked_mask.q_sequence = non_contig_q

      for name, lazy_mask in (
          ("local_non_contig", local_mask),
          ("chunked_non_contig", chunked_mask),
      ):
        with self.subTest(name=name, shape=shape):
          dense_mask = mask_lib.NumpyMask(lazy_mask[:, :])
          lazy_info, _ = mask_info_lib.process_mask(lazy_mask, block_shape)
          dense_info, _ = mask_info_lib.process_mask(dense_mask, block_shape)
          self._assert_array_equal(lazy_info.block_mask, dense_info.block_mask)
          self._assert_array_equal(
              lazy_info.active_rows, dense_info.active_rows
          )
          self._assert_array_equal(
              lazy_info.active_cols, dense_info.active_cols
          )
          self._assert_array_equal(
              lazy_info.num_active_blocks, dense_info.num_active_blocks
          )

  def test_stacked_gqa_mask_and_mask_info(self):
    full = mask_lib.make_stacked_gqa_mask(mask_lib.FullMask((64, 64)))
    self.assertIsInstance(full, mask_lib.FullMask)
    self.assertEqual(full.shape, (128, 64))

    with self.assertRaisesRegex(ValueError, "positive"):
      mask_lib.make_stacked_gqa_mask(
          mask_lib.CausalMask((64, 64)), group_size=0
      )
    with self.assertRaisesRegex(NotImplementedError, "fold_q_seq_heads"):
      mask_lib.make_stacked_gqa_mask(
          mask_lib.NumpyMask(np.ones((64, 64), dtype=np.bool_))
      )

    for shard_count in (1, 2):
      perm_local = mask_lib.LocalMask((64, 64), window_size=(15, 0), offset=2)
      perm_local.q_sequence = (
          np.arange(64, dtype=np.int32).reshape(4, 16).T.ravel()
      )
      bases = (
          ("causal", mask_lib.CausalMask((64, 64), offset=4), True),
          (
              "local",
              mask_lib.LocalMask((64, 64), window_size=(15, 0), offset=2),
              True,
          ),
          (
              "chunked",
              mask_lib.ChunkedCausalMask((64, 64), chunk_size=32),
              True,
          ),
          ("local_permuted_q", perm_local, True),
          (
              "logical_and",
              mask_lib.CausalMask((64, 64))
              & mask_lib.LocalMask((64, 64), window_size=(16, 16), offset=0),
              False,
          ),
          (
              "logical_or",
              mask_lib.CausalMask((64, 64), offset=-16)
              | mask_lib.LocalMask((64, 64), window_size=(8, 0), offset=0),
              False,
          ),
      )
      for name, base_mask, expect_computable in bases:
        with self.subTest(name=name, shard_count=shard_count):
          stacked = mask_lib.make_stacked_gqa_mask(
              base_mask, group_size=2, shard_count=shard_count
          )
          stacked_dup = mask_lib.make_stacked_gqa_mask(
              base_mask, group_size=2, shard_count=shard_count
          )
          self.assertEqual(stacked, stacked_dup)
          self.assertEqual(hash(stacked), hash(stacked_dup))
          self.assertEqual(stacked.shape, (128, 64))
          expected_dense = np.repeat(base_mask[:, :], 2, axis=0)
          self._assert_array_equal(stacked[:, :], expected_dense)

          dense_mask = mask_lib.NumpyMask(expected_dense)
          block_shape = (16, 16)
          lazy_info, mask_fn = mask_info_lib.process_mask(
              stacked, block_shape, q_seq_shards=shard_count
          )
          dense_info, _ = mask_info_lib.process_mask(
              dense_mask, block_shape, q_seq_shards=shard_count
          )
          lazy_dkv, mask_fn_dkv = mask_info_lib.process_mask_dkv(
              stacked, block_shape, q_seq_shards=shard_count
          )
          dense_dkv, _ = mask_info_lib.process_mask_dkv(
              dense_mask, block_shape, q_seq_shards=shard_count
          )
          if expect_computable:
            self.assertIsNotNone(mask_fn)
            self.assertIsNotNone(mask_fn_dkv)
          for actual, expected in (
              (lazy_info, dense_info),
              (lazy_dkv, dense_dkv),
          ):
            if expect_computable:
              self.assertIsNone(actual.mask_next)
              self.assertIsNone(actual.partial_mask_blocks)
            else:
              self._assert_array_equal(actual.mask_next, expected.mask_next)
              self._assert_array_equal(
                  actual.partial_mask_blocks, expected.partial_mask_blocks
              )
            self._assert_array_equal(actual.block_mask, expected.block_mask)
            self._assert_array_equal(actual.active_rows, expected.active_rows)
            self._assert_array_equal(actual.active_cols, expected.active_cols)
            self._assert_array_equal(
                actual.num_active_blocks, expected.num_active_blocks
            )

  def test_full_coverage_local_mask_clears_q_sequence(self):
    local_full = mask_lib.LocalMask(
        (128, 128), window_size=(128, 128), offset=0
    )
    stacked_full = mask_lib.make_stacked_gqa_mask(
        local_full, group_size=2, shard_count=1
    )
    for mask_obj, block_shape in (
        (local_full, (128, 128)),
        (stacked_full, (256, 128)),
    ):
      for process_fn in (
          mask_info_lib.process_mask,
          mask_info_lib.process_mask_dkv,
      ):
        info, mask_fn = process_fn(mask_obj, block_shape, q_seq_shards=1)
        self.assertIsNone(info.block_mask)
        self.assertIsNone(info.q_sequence)
        self.assertIsNone(mask_fn)


if __name__ == "__main__":
  absltest.main()
