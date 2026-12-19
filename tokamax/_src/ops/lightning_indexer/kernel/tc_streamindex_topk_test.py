# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Exactness tests for the fused TensorCore streaming Top-K.

Compares the multi-KV-block streaming path (per-lane candidate lists and
staged evictions) against the single-KV-block direct path (full sort) bit for
bit: ordered indices and returned score bits, on random, heavily tied and
all-tied inputs.
"""

import itertools

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.lightning_indexer.kernel import tc_streamindex_topk as tck

_PAGE = 256
_D = 128
_H = 64


def _make(mode, num_seqs, q_len, n, seed):
  rng = np.random.default_rng(seed)
  num_tokens = num_seqs * q_len
  pages_per_seq = n // _PAGE
  num_pages = num_seqs * pages_per_seq
  if mode == "random":
    q = rng.standard_normal((num_tokens, _H, _D))
    keys = rng.standard_normal((num_pages, _PAGE, _D))
    w = rng.uniform(-1.5, 1.5, (num_tokens, _H))
  elif mode == "ties":
    q = np.tile(rng.standard_normal((1, _H, _D)), (num_tokens, 1, 1))
    pool = rng.standard_normal((3, _D))
    keys = pool[rng.integers(0, 3, (num_pages, _PAGE))]
    w = np.ones((num_tokens, _H))
  else:  # "zero": every score is exactly zero.
    q = rng.standard_normal((num_tokens, _H, _D))
    keys = rng.standard_normal((num_pages, _PAGE, _D))
    w = np.zeros((num_tokens, _H))
  q = jnp.asarray(q, jnp.bfloat16).astype(jnp.float8_e4m3fn)
  keys_u8 = jax.lax.bitcast_convert_type(
      jnp.asarray(keys, jnp.bfloat16).astype(jnp.float8_e4m3fn), jnp.uint8
  )
  scales = jnp.full((num_pages, _PAGE, 1), 127, jnp.uint8)
  record = jnp.concatenate([keys_u8, scales], axis=-1)
  record = jnp.pad(record, ((0, 0), (0, 0), (0, 256 - record.shape[-1])))
  cache_kv = record.reshape(num_pages, _PAGE // 4, 4, 256)
  perm = rng.permutation(num_pages).astype(np.int32)
  page_indices = jnp.asarray(perm)
  seq_lens = jnp.full((num_seqs,), n, jnp.int32)
  cu_q_lens = jnp.arange(num_seqs + 1, dtype=jnp.int32) * q_len
  if q_len == 1:
    dist = jnp.array([num_seqs, num_seqs, num_seqs], jnp.int32)
  else:
    dist = jnp.array([0, 0, num_seqs], jnp.int32)
  w = jnp.asarray(w, jnp.float32)
  return q, w, cache_kv, seq_lens, page_indices, cu_q_lens, dist


def _cases():
  cases = []
  for mode, k in itertools.product(
      ("random", "ties", "zero"), (64, 256, 300, 512, 1024, 2048)
  ):
    # (name, mode, num_seqs, q_len, n, bkv_p, bq, dec_bs, k)
    cases.append((f"decode_b1_{mode}_k{k}", mode, 1, 1, 8192, 2, 8, 1, k))
    cases.append((f"decode_b8_{mode}_k{k}", mode, 8, 1, 4096, 1, 8, 8, k))
    cases.append((f"prefill_{mode}_k{k}", mode, 1, 64, 4096, 2, 32, 1, k))
  return cases


class StreamTopkExactTest(parameterized.TestCase):
  """Streaming vs. direct-path bit-exactness."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("Requires TPU v7 or newer.")

  @parameterized.named_parameters(*_cases())
  def test_stream_matches_direct(
      self, mode, num_seqs, q_len, n, bkv_p, bq, dec_bs, k
  ):
    args = _make(mode, num_seqs, q_len, n, seed=k + n)
    kw = dict(
        k=k,
        compression_ratio=1,
        num_queries_per_block=bq,
        decode_req_batch_size=dec_bs,
        return_scores=True,
    )
    s_idx, s_sc = tck.tc_streamindex_topk(
        *args, num_kv_pages_per_block=bkv_p, **kw
    )
    d_idx, d_sc = tck.tc_streamindex_topk(
        *args, num_kv_pages_per_block=n // _PAGE, **kw
    )
    s_idx, s_sc, d_idx, d_sc = map(np.asarray, (s_idx, s_sc, d_idx, d_sc))
    np.testing.assert_array_equal(s_idx, d_idx)
    np.testing.assert_array_equal(s_sc, d_sc)
    # Sanity: descending scores, ties by ascending index, valid count.
    sc = s_sc.view(np.float32)
    for row in range(min(4, s_idx.shape[0])):
      valid = s_idx[row] >= 0
      v_sc, v_idx = sc[row][valid], s_idx[row][valid]
      order = np.lexsort((v_idx, -v_sc))
      np.testing.assert_array_equal(order, np.arange(len(order)))


# Four query heads, unscaled bf16 keys, no indexer weights (every head weighs
# 1), 4-token compressed groups, k = 512.
_BF16_H = 4
_BF16_PAGE = 256
_BF16_CR = 4


def _make_bf16(
    mode,
    kv_layout,
    seq_lens,
    q_len,
    pages_per_seq,
    seed,
):
  """Returns `tc_streamindex_topk` args and the bf16 keys for the reference."""
  rng = np.random.default_rng(seed)
  num_seqs = len(seq_lens)
  num_tokens = num_seqs * q_len
  num_pages = num_seqs * pages_per_seq
  q = rng.standard_normal((num_tokens, _BF16_H, _D))
  keys = rng.standard_normal((num_pages, _BF16_PAGE, _D))
  if mode == "ties":
    # ~90% of the keys have `q . k < 0` for every head and score exactly 0.
    sign = np.where(rng.random(_D) < 0.5, -1.0, 1.0)
    q = np.abs(q) * sign
    against = rng.random((num_pages, _BF16_PAGE, 1)) < 0.9
    keys = np.where(against, -np.abs(keys) * sign, keys)
  q = jnp.asarray(q, jnp.bfloat16)
  keys = jnp.asarray(keys, jnp.bfloat16)
  if kv_layout == tck.KVLayout.SEQ_ALONG_LANE:
    cache_kv = keys.swapaxes(1, 2).reshape(num_pages, _D // 2, 2, _BF16_PAGE)
  else:
    cache_kv = keys.reshape(num_pages, _BF16_PAGE // 2, 2, _D)
  page_indices = jnp.asarray(rng.permutation(num_pages).astype(np.int32))
  cu_q_lens = jnp.arange(num_seqs + 1, dtype=jnp.int32) * q_len
  if q_len == 1:
    dist = jnp.array([num_seqs] * 3, jnp.int32)
  else:
    dist = jnp.array([0, num_seqs, num_seqs], jnp.int32)
  args = (
      q,
      None,
      cache_kv,
      jnp.asarray(seq_lens, jnp.int32),
      page_indices,
      cu_q_lens,
      dist,
  )
  return args, keys


def _bf16_reference(args, keys, k, complete_blocks_only=False):
  """Naive NumPy top-k: score desc, then index asc; `-1` past the visible."""
  q, _, _, seq_lens, page_indices, cu_q_lens, _ = args
  q = np.asarray(q, np.float32)
  seq_lens = np.asarray(seq_lens)
  cu_q_lens = np.asarray(cu_q_lens)
  keys = np.asarray(keys, np.float32)
  num_seqs = len(seq_lens)
  pages = np.asarray(page_indices).reshape(num_seqs, -1)
  out = np.full((q.shape[0], k), -1, np.int32)
  for s in range(num_seqs):
    seq_keys = keys[pages[s]].reshape(-1, _D)
    lo, hi = int(cu_q_lens[s]), int(cu_q_lens[s + 1])
    seq_len = int(seq_lens[s])
    for t in range(lo, hi):
      pos = seq_len - (hi - lo) + (t - lo)
      vis = min(
          seq_len // _BF16_CR,
          (pos + 1) // _BF16_CR
          if complete_blocks_only
          else pos // _BF16_CR + 1,
      )
      sc = np.maximum(q[t] @ seq_keys[:vis].T, 0).sum(0)
      order = np.lexsort((np.arange(vis), -sc))[:k]
      out[t, : len(order)] = order
  return out


def _bf16_cases():
  cases = []
  for layout, mode in itertools.product(
      (tck.KVLayout.HEAD_ALONG_SUBLANE, tck.KVLayout.SEQ_ALONG_LANE),
      ("random", "ties"),
  ):
    tag = f"{layout.name.lower()}_{mode}"
    # (name, mode, layout, seq_lens, q_len, pages_per_seq, bkv_p, bq, dec_bs)
    cases.append((
        f"decode_b16_{tag}",
        mode,
        layout,
        [8192, 100, 2047, 2048, 4000, 6000, 8191, 300] * 2,
        1,
        8,
        2,
        1,
        16,
    ))
    cases.append((
        f"decode_b4_{tag}",
        mode,
        layout,
        [8192, 3000, 1500, 64],
        1,
        8,
        2,
        1,
        4,
    ))
    cases.append((
        f"verify_b8_q4_{tag}",
        mode,
        layout,
        [8192, 1000, 4096, 3000, 8192, 600, 2048, 7000],
        4,
        8,
        2,
        4,
        8,
    ))
    cases.append(
        (f"prefill_b2_q64_{tag}", mode, layout, [8192, 1800], 64, 8, 2, 64, 1)
    )
  return cases


class Bf16KvUniformWeightsTest(parameterized.TestCase):
  """Unscaled bf16 caches, uniform head weights and four heads."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("Requires TPU v7 or newer.")

  @parameterized.named_parameters(*_bf16_cases())
  def test_stream_matches_direct_and_reference(
      self, mode, kv_layout, seq_lens, q_len, pages_per_seq, bkv_p, bq, dec_bs
  ):
    k = 512
    args, keys = _make_bf16(
        mode, kv_layout, seq_lens, q_len, pages_per_seq, seed=len(seq_lens)
    )
    kw = dict(
        k=k,
        compression_ratio=_BF16_CR,
        kv_layout=kv_layout,
        num_queries_per_block=bq,
        decode_req_batch_size=dec_bs,
        uniform_q_len=None if q_len == 1 else q_len,
        return_scores=True,
    )
    s_idx, s_sc = tck.tc_streamindex_topk(
        *args, num_kv_pages_per_block=bkv_p, **kw
    )
    d_idx, d_sc = tck.tc_streamindex_topk(
        *args, num_kv_pages_per_block=pages_per_seq, **kw
    )
    s_idx, s_sc, d_idx, d_sc = map(np.asarray, (s_idx, s_sc, d_idx, d_sc))
    np.testing.assert_array_equal(s_idx, d_idx)
    np.testing.assert_array_equal(s_sc, d_sc)

    want = _bf16_reference(args, keys, k)
    np.testing.assert_array_equal(
        np.sum(s_idx == -1, axis=-1), np.sum(want == -1, axis=-1)
    )
    np.testing.assert_array_equal(np.sort(s_idx, -1), np.sort(want, -1))
    # Descending scores, ties by ascending index.
    sc = s_sc.view(np.float32)
    for row in range(s_idx.shape[0]):
      valid = s_idx[row] >= 0
      order = np.lexsort((s_idx[row][valid], -sc[row][valid]))
      np.testing.assert_array_equal(order, np.arange(len(order)))

  def test_rejects_mismatched_bf16_cache_shape(self):
    args, _ = _make_bf16(
        "random", tck.KVLayout.HEAD_ALONG_SUBLANE, [1024], 1, 1, seed=0
    )
    bad_cache = args[2].reshape(args[2].shape[0], -1, 4, _D)
    with self.assertRaisesRegex(ValueError, "expects"):
      tck.tc_streamindex_topk(
          *args[:2],
          bad_cache,
          *args[3:],
          k=64,
          compression_ratio=_BF16_CR,
          num_kv_pages_per_block=1,
          num_queries_per_block=1,
      )


class CompleteBlocksOnlyTest(parameterized.TestCase):
  """`complete_blocks_only` visibility."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("Requires TPU v7 or newer.")

  @parameterized.product(
      kv_layout=tuple(tck.KVLayout),
      case=("decode", "verify", "prefill"),
  )
  def test_matches_reference(self, kv_layout, case):
    q_len, seq_lens, bq, dec_bs = {
        "decode": (1, [8192, 100, 2047, 2048, 4000, 6000, 8191, 7] * 2, 1, 16),
        "verify": (4, [8192, 1000, 4096, 3000, 8192, 6, 2048, 7000], 4, 8),
        "prefill": (64, [8192, 64], 64, 1),
    }[case]
    args, keys = _make_bf16(
        "random",
        kv_layout,
        seq_lens,
        q_len,
        pages_per_seq=8,
        seed=3,
    )
    k = 512
    idx, sc = tck.tc_streamindex_topk(
        *args,
        k=k,
        compression_ratio=_BF16_CR,
        kv_layout=kv_layout,
        num_kv_pages_per_block=2048 // _BF16_PAGE,
        num_queries_per_block=bq,
        decode_req_batch_size=dec_bs,
        uniform_q_len=None if q_len == 1 else q_len,
        return_scores=True,
        complete_blocks_only=True,
    )
    idx, sc = np.asarray(idx), np.asarray(sc).view(np.float32)
    want = _bf16_reference(args, keys, k, complete_blocks_only=True)
    np.testing.assert_array_equal(np.sort(idx, -1), np.sort(want, -1))
    self.assertTrue(np.all(np.isneginf(sc[idx < 0])))

  @parameterized.product(
      kv_layout=tuple(tck.KVLayout),
      case=("decode", "verify"),
  )
  def test_early_exit_fast_path(self, kv_layout, case):
    # `max(seq_lens) // cr <= k`, so the early exit returns every visible
    # position in index order without running the kernel. Tokens at
    # `pos < cr - 1` have no completed block and get all `-1`.
    q_len, seq_lens, bq, dec_bs = {
        "decode": (1, [256, 1, 2, 3, 4, 7, 100, 255], 1, 8),
        "verify": (4, [4, 6, 256, 100, 7, 255, 8, 5], 4, 8),
    }[case]
    k = 64
    self.assertLessEqual(max(seq_lens) // _BF16_CR, k)
    args, keys = _make_bf16(
        "random",
        kv_layout,
        seq_lens,
        q_len,
        pages_per_seq=1,
        seed=5,
    )
    idx = tck.tc_streamindex_topk(
        *args,
        k=k,
        compression_ratio=_BF16_CR,
        kv_layout=kv_layout,
        num_kv_pages_per_block=1,
        num_queries_per_block=bq,
        decode_req_batch_size=dec_bs,
        uniform_q_len=None if q_len == 1 else q_len,
        enable_early_exit=True,
        complete_blocks_only=True,
    )
    idx = np.asarray(idx)
    want = _bf16_reference(args, keys, k, complete_blocks_only=True)
    np.testing.assert_array_equal(np.sort(idx, -1), np.sort(want, -1))
    # The fast path lists the visible positions in ascending order.
    for row in idx:
      valid = row >= 0
      np.testing.assert_array_equal(row[valid], np.arange(valid.sum()))
    pos = np.repeat(seq_lens, q_len) - q_len + np.tile(
        np.arange(q_len), len(seq_lens)
    )
    early = pos < _BF16_CR - 1
    self.assertTrue(early.any())
    np.testing.assert_array_equal(idx[early], -1)

  def test_complete_blocks_only_hides_best_open_block(self):
    # Block `g` scores `g + 1`, so a token's open block is always its best.
    num_tokens, k = 64, 8
    q = jnp.ones((num_tokens, _BF16_H, _D), jnp.bfloat16)
    groups = jnp.arange(1, _BF16_PAGE + 1, dtype=jnp.float32)
    keys = jnp.broadcast_to(groups[:, None] / 4096, (_BF16_PAGE, _D))
    cache_kv = keys.astype(jnp.bfloat16).reshape(1, _BF16_PAGE // 2, 2, _D)
    args = (
        q,
        None,
        cache_kv,
        jnp.asarray([num_tokens], jnp.int32),
        jnp.asarray([0], jnp.int32),
        jnp.asarray([0, num_tokens], jnp.int32),
        jnp.asarray([0, 0, 1], jnp.int32),
    )
    idx, sc = tck.tc_streamindex_topk(
        *args,
        k=k,
        compression_ratio=_BF16_CR,
        num_kv_pages_per_block=1,
        num_queries_per_block=64,
        return_scores=True,
        complete_blocks_only=True,
    )
    idx, sc = np.asarray(idx), np.asarray(sc)
    for pos in range(num_tokens):
      last = (pos + 1) // _BF16_CR - 1
      want = list(range(last, max(-1, last - k), -1))
      np.testing.assert_array_equal(idx[pos], want + [-1] * (k - len(want)))
      np.testing.assert_array_equal(sc[pos][len(want) :], tck.BITS_NEG_INF)


if __name__ == "__main__":
  absltest.main()
