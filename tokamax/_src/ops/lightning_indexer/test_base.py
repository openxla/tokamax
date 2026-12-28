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
"""Shared correctness test base for Lightning Indexer operator."""

from collections.abc import Sequence
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.lightning_indexer import reference
from tokamax._src.ops.lightning_indexer.kernel import config as kernel_config
from tokamax._src.ops.lightning_indexer.kernel import streamindex_topk as kernel_lib

KVLayout = kernel_config.KVLayout
# Raw float32 bits of `-inf`, the score of empty top-k slots.
BITS_NEG_INF = -0x00800000


def skip_if_unsupported(test_case: absltest.TestCase) -> None:
  """Skips `test_case` unless running on a TPU v7+."""
  if jax.default_backend() != "tpu":
    test_case.skipTest("Only supported on TPUs.")
  try:
    info = pltpu.get_tpu_info()
    if info.generation < 7:
      test_case.skipTest("Requires TPU v7+.")
  except Exception:  # pylint: disable=broad-except
    test_case.skipTest("Failed to get TPU info.")


def _to_byte_lane(x: jax.Array) -> jax.Array:
  b = jax.lax.bitcast_convert_type(x, jnp.uint8)
  if b.ndim > x.ndim:
    b = b.reshape(*x.shape[:-1], -1)
  return b


def quantize_and_pack_cache(
    keys: jax.Array,
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
) -> jax.Array:
  """Quantizes `float32[num_pages, page_size, head_dim]` keys into packed uint8 cache."""
  num_pages, page_size, head_dim = keys.shape
  fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
  amax = jnp.clip(jnp.max(jnp.abs(keys), axis=-1, keepdims=True), 1e-4, None)
  scale = jnp.exp2(jnp.ceil(jnp.log2(amax / fp8_max)))
  q_fp8 = (keys / scale).astype(jnp.float8_e4m3fn)
  scale_e8m0 = scale.astype(jnp.float8_e8m0fnu)

  record = jnp.concatenate(
      [_to_byte_lane(q_fp8), _to_byte_lane(scale_e8m0)], axis=-1
  )
  width = ((record.shape[-1] + 127) // 128) * 128
  record = jnp.pad(record, ((0, 0), (0, 0), (0, width - record.shape[-1])))
  has_cache = record.reshape(num_pages, page_size // 4, 4, width)
  if kv_layout == KVLayout.SEQ_ALONG_LANE:
    return kernel_lib.convert_cache_to_seq_along_lane(has_cache, head_dim)
  return has_cache


def pack_bf16_cache(
    keys: jax.Array,
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
) -> jax.Array:
  """Packs `[num_pages, page_size, head_dim]` keys into a bf16 cache.

  Args:
    keys: Keys of each page.
    kv_layout: Memory layout of the cache.

  Returns:
    The bf16 cache.
  """
  num_pages, page_size, head_dim = keys.shape
  keys = keys.astype(jnp.bfloat16)
  if kv_layout == KVLayout.SEQ_ALONG_LANE:
    return keys.swapaxes(1, 2).reshape(num_pages, head_dim // 2, 2, page_size)
  return keys.reshape(num_pages, page_size // 2, 2, head_dim)


def make_test_inputs(
    q_lens: Sequence[int],
    seq_lens: Sequence[int],
    *,
    page_size: int = 128,
    pages_per_seq: int = 4,
    num_q_heads: int = 4,
    head_dim: int = 128,
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
    seed: int = 0,
    cache_dtype: jax.typing.DTypeLike = jnp.uint8,
    q_dtype: jax.typing.DTypeLike = jnp.float32,
    uniform_weights: bool = False,
    relu_ties: bool = False,
    uniform_q_len: int | None = None,
) -> dict[str, Any]:
  """Builds deterministic test inputs for `LightningIndexer`.

  Args:
    q_lens: Query tokens per sequence.
    seq_lens: Uncompressed KV length per sequence.
    page_size: Compressed KV positions per page.
    pages_per_seq: Pages per sequence.
    num_q_heads: Number of query heads.
    head_dim: Query/key head dimension.
    kv_layout: Memory layout of `cache_kv`.
    seed: Random seed.
    cache_dtype: `uint8` (FP8 keys + UE8M0 scales) or `bfloat16` (unscaled).
    q_dtype: Query dtype.
    uniform_weights: Whether to pass `indexer_weights=None`.
    relu_ties: Whether to make most keys score exactly zero for every query
      (all `q . k <= 0`), so that the top-k breaks ties by lowest index.
    uniform_q_len: Static query length of the sequences after the decode ones,
      which then form the uniform segment of `distribution`.

  Returns:
    The array arguments of `LightningIndexer`, by name.
  """
  rng = np.random.default_rng(seed)
  num_seqs = len(q_lens)
  num_tokens = int(sum(q_lens))
  num_pages = num_seqs * pages_per_seq

  block_table = (
      rng.permutation(num_pages)
      .astype(np.int32)
      .reshape(num_seqs, pages_per_seq)
  )
  keys = rng.standard_normal((num_pages, page_size, head_dim), dtype=np.float32)
  q = rng.standard_normal((num_tokens, num_q_heads, head_dim), dtype=np.float32)
  if relu_ties:
    # Every query coordinate shares the sign of `sign`, and ~90% of the keys
    # point against it, so those keys have `q . k < 0` for every head.
    sign = np.where(rng.random(head_dim) < 0.5, -1.0, 1.0).astype(np.float32)
    q = np.abs(q) * sign
    against = rng.random((num_pages, page_size, 1)) < 0.9
    keys = np.where(against, -np.abs(keys) * sign, keys)
  keys = jnp.asarray(keys)
  if jnp.dtype(cache_dtype) == jnp.bfloat16:
    cache_kv = pack_bf16_cache(keys, kv_layout=kv_layout)
  else:
    cache_kv = quantize_and_pack_cache(keys, kv_layout=kv_layout)

  num_decodes = 0
  while num_decodes < num_seqs and q_lens[num_decodes] == 1:
    num_decodes += 1
  uniform_end = num_decodes
  if uniform_q_len is not None:
    while uniform_end < num_seqs and q_lens[uniform_end] == uniform_q_len:
      uniform_end += 1

  indexer_weights = None
  if not uniform_weights:
    indexer_weights = jnp.asarray(
        rng.uniform(0.25, 1.75, size=(num_tokens, num_q_heads)).astype(
            np.float32
        )
    )
  return dict(
      q=jnp.asarray(q).astype(q_dtype),
      indexer_weights=indexer_weights,
      cache_kv=cache_kv,
      seq_lens=jnp.asarray(seq_lens, dtype=jnp.int32),
      page_indices=jnp.asarray(block_table.reshape(-1), dtype=jnp.int32),
      cu_q_lens=jnp.asarray(
          np.concatenate([[0], np.cumsum(q_lens)]), dtype=jnp.int32
      ),
      distribution=jnp.asarray(
          [num_decodes, uniform_end, num_seqs], dtype=jnp.int32
      ),
  )


# pylint: disable=missing-function-docstring
class LightningIndexerTestBase(parameterized.TestCase):
  """Shared correctness suite for `LightningIndexer` implementations."""

  def __init__(self, *args, topk_fn):
    super().__init__(*args)
    self._topk_fn = topk_fn
    self._ref_fn = reference.lightning_indexer

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_only",
          q_lens=[1, 1, 1, 1],
          seq_lens=[256, 384, 128, 512],
          k=16,
          compression_ratio=1,
          kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
      ),
      dict(
          testcase_name="prefill_only",
          q_lens=[16, 8],
          seq_lens=[256, 384],
          k=16,
          compression_ratio=1,
          kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
      ),
      dict(
          testcase_name="mixed_decode_and_prefill",
          q_lens=[1, 1, 12],
          seq_lens=[256, 128, 384],
          k=16,
          compression_ratio=1,
          kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
      ),
      dict(
          testcase_name="compressed_kv_ratio_4",
          q_lens=[1, 8],
          seq_lens=[512, 1024],
          k=16,
          compression_ratio=4,
          kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
      ),
      dict(
          testcase_name="seq_along_lane_layout",
          q_lens=[1, 1, 8],
          seq_lens=[256, 384, 256],
          k=16,
          compression_ratio=1,
          kv_layout=KVLayout.SEQ_ALONG_LANE,
      ),
  )
  def test_matches_reference(
      self,
      q_lens,
      seq_lens,
      k,
      compression_ratio,
      kv_layout,
  ):
    inputs = make_test_inputs(
        q_lens,
        seq_lens,
        kv_layout=kv_layout,
        seed=42,
    )
    kwargs = dict(
        **inputs,
        k=k,
        compression_ratio=compression_ratio,
        kv_layout=kv_layout,
    )
    actual = np.asarray(self._topk_fn(**kwargs))
    expected = np.asarray(self._ref_fn(**kwargs))
    self.assertEqual(actual.shape, expected.shape)
    np.testing.assert_array_equal(
        np.sort(actual, axis=-1),
        np.sort(expected, axis=-1),
    )

  def test_return_scores(self):
    inputs = make_test_inputs([1, 4], [256, 256], seed=7)
    kwargs = dict(**inputs, k=16, compression_ratio=1, return_scores=True)
    actual_idxs, actual_scores_bits = self._topk_fn(**kwargs)
    expected_idxs, expected_scores_bits = self._ref_fn(**kwargs)

    actual_idxs_np = np.asarray(actual_idxs)
    expected_idxs_np = np.asarray(expected_idxs)
    np.testing.assert_array_equal(
        np.sort(actual_idxs_np, axis=-1),
        np.sort(expected_idxs_np, axis=-1),
    )

    actual_scores = np.sort(
        np.asarray(
            jax.lax.bitcast_convert_type(actual_scores_bits, jnp.float32)
        ),
        axis=-1,
    )
    expected_scores = np.sort(
        np.asarray(
            jax.lax.bitcast_convert_type(expected_scores_bits, jnp.float32)
        ),
        axis=-1,
    )
    np.testing.assert_allclose(
        actual_scores, expected_scores, rtol=1e-2, atol=1e-2
    )

  # Four heads, unscaled bf16 keys, no indexer weights (every head weighs 1),
  # `k = 512` over 4-token compressed groups. Sequences shorter than
  # `4 * 512` tokens leave `-1` padding.
  @parameterized.named_parameters(
      dict(
          testcase_name="decode_b16",
          q_lens=[1] * 16,
          seq_lens=[8192, 100, 2047, 2048, 4000, 6000, 8191, 300] * 2,
          kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
      ),
      dict(
          testcase_name="decode_b16_seq_along_lane",
          q_lens=[1] * 16,
          seq_lens=[8192, 100, 2047, 2048, 4000, 6000, 8191, 300] * 2,
          kv_layout=KVLayout.SEQ_ALONG_LANE,
      ),
      dict(
          testcase_name="decode_b16_relu_ties",
          q_lens=[1] * 16,
          seq_lens=[8192, 3000] * 8,
          kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
          relu_ties=True,
      ),
      dict(
          testcase_name="spec_verify_b8_q4",
          q_lens=[4] * 8,
          seq_lens=[8192, 1000, 4096, 3000, 8192, 600, 2048, 7000],
          kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
          uniform_q_len=4,
      ),
      dict(
          testcase_name="prefill",
          q_lens=[64, 64],
          seq_lens=[8192, 1800],
          kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
      ),
      dict(
          testcase_name="prefill_seq_along_lane_relu_ties",
          q_lens=[64, 64],
          seq_lens=[8192, 1800],
          kv_layout=KVLayout.SEQ_ALONG_LANE,
          relu_ties=True,
      ),
  )
  def test_bf16_kv_uniform_weights_matches_reference(
      self, q_lens, seq_lens, kv_layout, relu_ties=False, uniform_q_len=None
  ):
    inputs = make_test_inputs(
        q_lens,
        seq_lens,
        page_size=256,
        pages_per_seq=8,
        kv_layout=kv_layout,
        seed=11,
        cache_dtype=jnp.bfloat16,
        q_dtype=jnp.bfloat16,
        uniform_weights=True,
        relu_ties=relu_ties,
        uniform_q_len=uniform_q_len,
    )
    kwargs = dict(
        **inputs,
        k=512,
        compression_ratio=4,
        kv_layout=kv_layout,
        uniform_q_len=uniform_q_len,
    )
    actual = np.asarray(self._topk_fn(**kwargs))
    expected = np.asarray(self._ref_fn(**kwargs))
    self.assertEqual(actual.shape, expected.shape)
    np.testing.assert_array_equal(
        np.sum(actual == -1, axis=-1), np.sum(expected == -1, axis=-1)
    )
    np.testing.assert_array_equal(
        np.sort(actual, axis=-1), np.sort(expected, axis=-1)
    )
    if relu_ties:
      # Zero-score ties fill the tail of every full row.
      self.assertTrue(np.any(np.sum(expected >= 0, axis=-1) == 512))

  @parameterized.parameters(
      KVLayout.HEAD_ALONG_SUBLANE, KVLayout.SEQ_ALONG_LANE
  )
  def test_complete_blocks_only_matches_reference(self, kv_layout):
    # Positions 0..63 of the first sequence: tokens at `pos < 3` see nothing.
    q_lens, seq_lens = [64, 48], [64, 3000]
    inputs = make_test_inputs(
        q_lens,
        seq_lens,
        page_size=256,
        pages_per_seq=4,
        kv_layout=kv_layout,
        seed=21,
        cache_dtype=jnp.bfloat16,
        q_dtype=jnp.bfloat16,
        uniform_weights=True,
    )
    kwargs = dict(
        **inputs,
        k=64,
        compression_ratio=4,
        kv_layout=kv_layout,
        complete_blocks_only=True,
        return_scores=True,
    )
    actual_idx, actual_bits = map(np.asarray, self._topk_fn(**kwargs))
    expected_idx, _ = map(np.asarray, self._ref_fn(**kwargs))
    np.testing.assert_array_equal(
        np.sort(actual_idx, axis=-1), np.sort(expected_idx, axis=-1)
    )
    # `pos < 3`: no completed block yet.
    np.testing.assert_array_equal(actual_idx[:3], -1)
    np.testing.assert_array_equal(actual_bits[:3], BITS_NEG_INF)
    # Every token sees exactly its completed blocks.
    for t in range(q_lens[0]):
      self.assertEqual(np.sum(actual_idx[t] >= 0), min(64, (t + 1) // 4))
      self.assertTrue(np.all(actual_idx[t][actual_idx[t] >= 0] < (t + 1) // 4))

  @parameterized.named_parameters(
      dict(
          testcase_name="decode",
          q_lens=[1] * 16,
          seq_lens=[4096, 100, 2047, 2048, 3000, 4093, 7, 900] * 2,
      ),
      dict(
          testcase_name="verify",
          q_lens=[4] * 8,
          seq_lens=[4096, 1000, 2048, 3000, 4096, 6, 2047, 3500],
          uniform_q_len=4,
      ),
      dict(
          testcase_name="prefill",
          q_lens=[64, 32],
          seq_lens=[64, 4096],
      ),
  )
  def test_complete_blocks_only_bf16_matches_reference(
      self, q_lens, seq_lens, uniform_q_len=None
  ):
    inputs = make_test_inputs(
        q_lens,
        seq_lens,
        page_size=256,
        pages_per_seq=4,
        seed=13,
        cache_dtype=jnp.bfloat16,
        q_dtype=jnp.bfloat16,
        uniform_weights=True,
        uniform_q_len=uniform_q_len,
    )
    kwargs = dict(
        **inputs,
        k=512,
        compression_ratio=4,
        uniform_q_len=uniform_q_len,
        complete_blocks_only=True,
        return_scores=True,
    )
    actual_idx, actual_bits = map(np.asarray, self._topk_fn(**kwargs))
    expected_idx, expected_bits = map(np.asarray, self._ref_fn(**kwargs))
    np.testing.assert_array_equal(
        np.sort(actual_idx, axis=-1), np.sort(expected_idx, axis=-1)
    )
    actual = np.sort(actual_bits.view(np.float32), axis=-1)
    expected = np.sort(expected_bits.view(np.float32), axis=-1)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

  # Two context-parallel ranks, each holding every other group of two
  # compressed positions, with FP8 + scale keys.
  @parameterized.parameters(0, 1)
  def test_complete_blocks_only_uint8_cp_matches_reference(self, cp_rank):
    # The fourth sequence starts at position 0, so its first three tokens
    # have no completed block.
    q_lens, seq_lens = [1, 1, 1, 8, 16], [2048, 37, 515, 8, 900]
    inputs = make_test_inputs(
        q_lens, seq_lens, page_size=128, pages_per_seq=2, seed=17
    )
    kwargs = dict(
        **inputs,
        k=32,
        compression_ratio=4,
        cp_size=2,
        cp_rank=cp_rank,
        interleave_size=8,
        complete_blocks_only=True,
        return_scores=True,
    )
    actual_idx, actual_bits = map(np.asarray, self._topk_fn(**kwargs))
    expected_idx, expected_bits = map(np.asarray, self._ref_fn(**kwargs))
    self.assertEqual(actual_idx.shape, expected_idx.shape)
    np.testing.assert_array_equal(
        np.sort(actual_idx, axis=-1), np.sort(expected_idx, axis=-1)
    )
    np.testing.assert_allclose(
        np.sort(actual_bits.view(np.float32), axis=-1),
        np.sort(expected_bits.view(np.float32), axis=-1),
        rtol=1e-2,
        atol=1e-2,
    )
    first = sum(q_lens[:3])
    np.testing.assert_array_equal(actual_idx[first : first + 3], -1)
    np.testing.assert_array_equal(
        actual_bits[first : first + 3], BITS_NEG_INF
    )

  @parameterized.product(
      relu_ties=(False, True),
      mode=("decode", "prefill"),
      return_scores=(False, True),
  )
  def test_unsorted_matches_sorted(self, relu_ties, mode, return_scores):
    if mode == "decode":
      q_lens = [1] * 16
      seq_lens = [8192, 100, 2047, 2048, 4000, 6000, 8191, 300] * 2
    else:
      q_lens, seq_lens = [64, 64], [8192, 1800]
    inputs = make_test_inputs(
        q_lens,
        seq_lens,
        page_size=256,
        pages_per_seq=8,
        seed=17,
        cache_dtype=jnp.bfloat16,
        q_dtype=jnp.bfloat16,
        uniform_weights=True,
        relu_ties=relu_ties,
    )
    kwargs: dict[str, Any] = dict(
        **inputs,
        k=512,
        compression_ratio=4,
        return_scores=return_scores,
    )
    unsorted = self._topk_fn(**kwargs, sorted=False)
    expected = self._ref_fn(**kwargs)
    if return_scores:
      (u_idx, u_bits), (e_idx, e_bits) = unsorted, expected
    else:
      (u_idx, u_bits), (e_idx, e_bits) = (unsorted, None), (expected, None)
    u_idx, e_idx = np.asarray(u_idx), np.asarray(e_idx)
    np.testing.assert_array_equal(
        np.sort(u_idx, axis=-1), np.sort(e_idx, axis=-1)
    )
    n = np.sum(u_idx >= 0, axis=-1)
    for row in range(u_idx.shape[0]):
      self.assertTrue(np.all(u_idx[row, : n[row]] >= 0))
      self.assertTrue(np.all(u_idx[row, n[row] :] == -1))
    if return_scores:
      u_scores = np.asarray(u_bits).view(np.float32)
      e_scores = np.asarray(e_bits).view(np.float32)
      for row in range(u_idx.shape[0]):
        want = dict(zip(e_idx[row].tolist(), e_scores[row].tolist()))
        for i, sc in zip(u_idx[row].tolist(), u_scores[row].tolist()):
          if i >= 0:
            np.testing.assert_allclose(sc, want[i], rtol=1e-5, atol=1e-6)
          else:
            self.assertEqual(sc, -np.inf)
