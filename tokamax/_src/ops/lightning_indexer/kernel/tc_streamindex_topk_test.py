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
import math
import re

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
    page=_BF16_PAGE,
):
  """Returns `tc_streamindex_topk` args and the bf16 keys for the reference.

  Args:
    mode: Key distribution: "random", "ties", "sparse" or "zero".
    kv_layout: Cache layout.
    seq_lens: Raw (uncompressed) sequence lengths.
    q_len: Queries per sequence.
    pages_per_seq: Cache pages per sequence.
    seed: Random seed.
    page: Compressed positions per page of the compact cache.

  Returns:
    `(args, keys)`: the kernel arguments and the `[num_pages, page, D]` bf16
    keys for the reference.
  """
  rng = np.random.default_rng(seed)
  num_seqs = len(seq_lens)
  num_tokens = num_seqs * q_len
  num_pages = num_seqs * pages_per_seq
  q = rng.standard_normal((num_tokens, _BF16_H, _D))
  keys = rng.standard_normal((num_pages, page, _D))
  if mode in ("ties", "sparse"):
    # Most keys have `q . k < 0` for every head and score exactly 0 (~90%,
    # or ~99.5% for "sparse", where fewer than k keys score above 0).
    sign = np.where(rng.random(_D) < 0.5, -1.0, 1.0)
    q = np.abs(q) * sign
    frac = 0.9 if mode == "ties" else 0.995
    against = rng.random((num_pages, page, 1)) < frac
    keys = np.where(against, -np.abs(keys) * sign, keys)
  elif mode == "zero":
    keys = np.zeros_like(keys)
  q = jnp.asarray(q, jnp.bfloat16)
  keys = jnp.asarray(keys, jnp.bfloat16)
  if kv_layout == tck.KVLayout.SEQ_ALONG_LANE:
    cache_kv = keys.swapaxes(1, 2).reshape(num_pages, _D // 2, 2, page)
  else:
    cache_kv = keys.reshape(num_pages, page // 2, 2, _D)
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


def _assert_same_sets(test, unsorted_idx, sorted_idx):
  """Same index set per row, valid entries first, then `-1` padding."""
  unsorted_idx, sorted_idx = np.asarray(unsorted_idx), np.asarray(sorted_idx)
  test.assertEqual(unsorted_idx.shape, sorted_idx.shape)
  np.testing.assert_array_equal(
      np.sort(unsorted_idx, axis=-1), np.sort(sorted_idx, axis=-1)
  )
  n = np.sum(unsorted_idx >= 0, axis=-1)
  for row in range(unsorted_idx.shape[0]):
    test.assertTrue(np.all(unsorted_idx[row, : n[row]] >= 0))
    test.assertTrue(np.all(unsorted_idx[row, n[row] :] == -1))


class UnsortedTopkTest(parameterized.TestCase):
  """`sorted=False`: the same Top-K sets as `sorted=True`, unordered."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("Requires TPU v7 or newer.")

  @parameterized.product(
      kv_layout=(tck.KVLayout.HEAD_ALONG_SUBLANE, tck.KVLayout.SEQ_ALONG_LANE),
      mode=("random", "ties", "sparse", "zero"),
      case=("decode_b16", "decode_b4", "verify", "prefill"),
      k=(64, 512),
  )
  def test_bf16_matches_sorted(self, kv_layout, mode, case, k):
    q_len, seq_lens, bq, dec_bs = {
        "decode_b16": (
            1, [8192, 100, 2047, 2048, 4000, 6000, 8191, 7] * 2, 1, 16
        ),
        "decode_b4": (1, [8192, 3000, 1500, 64], 1, 4),
        "verify": (4, [8192, 1000, 4096, 3000, 8192, 6, 2048, 7000], 4, 8),
        "prefill": (64, [8192, 64], 64, 1),
    }[case]
    args, _ = _make_bf16(mode, kv_layout, seq_lens, q_len, 8, seed=k)
    kw = dict(
        k=k,
        compression_ratio=_BF16_CR,
        kv_layout=kv_layout,
        num_kv_pages_per_block=2,
        num_queries_per_block=bq,
        decode_req_batch_size=dec_bs,
        uniform_q_len=None if q_len == 1 else q_len,
        topk_impl="select",
    )
    got = tck.tc_streamindex_topk(*args, sorted=False, **kw)
    want = tck.tc_streamindex_topk(*args, sorted=True, **kw)
    _assert_same_sets(self, got, want)

  @parameterized.product(
      # (kv_layout, compressed positions per page, pages per sequence).
      pages=(
          (tck.KVLayout.HEAD_ALONG_SUBLANE, 32, 64),
          (tck.KVLayout.HEAD_ALONG_SUBLANE, 128, 16),
          (tck.KVLayout.SEQ_ALONG_LANE, 128, 16),
          (tck.KVLayout.SEQ_ALONG_LANE, 256, 8),
      ),
      mode=("random", "sparse"),
      case=("decode", "verify", "prefill"),
  )
  def test_complete_blocks_only_matches_sorted(self, pages, mode, case):
    kv_layout, page, pages_per_seq = pages
    # Tokens at `pos < compression_ratio - 1` have no completed block.
    q_len, seq_lens, bq, dec_bs = {
        "decode": (
            1,
            [8192, 100, 2047, 2048, 4000, 6000, 8191, 7]
            + [3, 300, 1, 2048, 2, 5000, 4, 8000],
            1,
            16,
        ),
        "verify": (4, [8192, 1000, 4096, 3000, 8192, 6, 2048, 7000], 4, 8),
        "prefill": (64, [8192, 64], 64, 1),
    }[case]
    args, keys = _make_bf16(
        mode, kv_layout, seq_lens, q_len, pages_per_seq, seed=5, page=page
    )
    kw = dict(
        k=512,
        compression_ratio=_BF16_CR,
        kv_layout=kv_layout,
        num_kv_pages_per_block=512 // page,
        num_queries_per_block=bq,
        decode_req_batch_size=dec_bs,
        uniform_q_len=None if q_len == 1 else q_len,
        complete_blocks_only=True,
    )
    got = np.asarray(tck.tc_streamindex_topk(*args, sorted=False, **kw))
    want = tck.tc_streamindex_topk(*args, sorted=True, **kw)
    _assert_same_sets(self, got, want)
    ref = _bf16_reference(args, keys, 512, complete_blocks_only=True)
    _assert_same_sets(self, got, ref)
    num_empty = 0
    for s, seq_len in enumerate(seq_lens):
      for j in range(q_len):
        if seq_len - q_len + j < _BF16_CR - 1:
          np.testing.assert_array_equal(got[s * q_len + j], -1)
          num_empty += 1
    self.assertGreater(num_empty, 0)

  @parameterized.parameters("random", "ties", "zero")
  def test_return_scores_match_indices(self, mode):
    args, _ = _make_bf16(
        mode, tck.KVLayout.HEAD_ALONG_SUBLANE, [8192, 3000], 64, 8, seed=9
    )
    kw = dict(
        k=512,
        compression_ratio=_BF16_CR,
        num_kv_pages_per_block=2,
        num_queries_per_block=64,
        return_scores=True,
        topk_impl="select",
    )
    u_idx, u_sc = map(
        np.asarray, tck.tc_streamindex_topk(*args, sorted=False, **kw)
    )
    s_idx, s_sc = map(
        np.asarray, tck.tc_streamindex_topk(*args, sorted=True, **kw)
    )
    _assert_same_sets(self, u_idx, s_idx)
    for row in range(u_idx.shape[0]):
      self.assertEqual(
          dict(zip(u_idx[row].tolist(), u_sc[row].tolist())),
          dict(zip(s_idx[row].tolist(), s_sc[row].tolist())),
      )

  @parameterized.named_parameters(
      # (q_len, seq_lens, pages_per_seq, bkv_p, return_scores, suffix)
      ("unsorted", 64, [8192, 3000], 8, 2, False, "-unsorted"),
      # Returning scores keeps the sorted `select` path.
      ("return_scores", 64, [8192, 3000], 8, 2, True, "-sel"),
      # 4 query rows over 4096-key blocks partition each row across two
      # sublanes, which also keeps the sorted `select` path.
      ("partitioned_verify", 4, [8192, 1000, 4096], 16, 16, False, "-sel"),
  )
  def test_kernel_name_marks_unsorted_selection(
      self, q_len, seq_lens, pages_per_seq, bkv_p, return_scores, suffix
  ):
    args, _ = _make_bf16(
        "random",
        tck.KVLayout.HEAD_ALONG_SUBLANE,
        seq_lens,
        q_len,
        pages_per_seq,
        seed=11,
    )
    hlo = tck.tc_streamindex_topk.lower(
        *args,
        k=512,
        compression_ratio=_BF16_CR,
        num_kv_pages_per_block=bkv_p,
        num_queries_per_block=q_len,
        uniform_q_len=q_len,
        return_scores=return_scores,
        topk_impl="select",
        sorted=False,
    )
    names = re.findall(r"StreamIdxFusedTC-[^\"]*", hlo.as_text())
    self.assertNotEmpty(names)
    for name in names:
      self.assertEndsWith(name, suffix)

  @parameterized.parameters("random", "ties")
  def test_uint8_matches_sorted(self, mode):
    args = _make(mode, 1, 64, 8192, seed=3)
    kw = dict(
        k=512,
        compression_ratio=1,
        num_kv_pages_per_block=4,
        num_queries_per_block=32,
        topk_impl="select",
    )
    got = tck.tc_streamindex_topk(*args, sorted=False, **kw)
    want = tck.tc_streamindex_topk(*args, sorted=True, **kw)
    _assert_same_sets(self, got, want)


class UnsortedVmemBudgetTest(parameterized.TestCase):
  """`sorted=False` plans count the selection's bitmaps against VMEM."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("Requires TPU v7 or newer.")

  @parameterized.named_parameters(
      # `bq = 32` keys fit but not with the bitmaps; `bq = 16` fits both.
      ("shrinks_query_block", 65536, 20, 32, 16, True),
      # `bq = 8` keys fit but never with the bitmaps: streaming Top-K.
      ("falls_back_to_stream", 131072, 10, 8, 8, False),
  )
  def test_bitmaps_fit_vmem_budget(
      self, n, vmem_mib, keys_fit_bq, plan_bq, unsorted
  ):
    k, bkv_p = 512, 4
    budget = (vmem_mib << 20) // 2

    def _bytes(bq):
      # `(key bytes, unsorted scratch bytes)` of one `bq`-query block: three
      # bitmaps of one word (8 key tiles) per KV block and 32 emit rounds.
      groups = bq // 8
      num_kv_blocks = n // (bkv_p * _PAGE)
      rows = 8 * math.gcd(groups, 8)
      scratch_rows = 3 * num_kv_blocks + 32
      return groups * n * 8 * 4, scratch_rows * rows * 128 * 4

    key_bytes, scratch_bytes = _bytes(keys_fit_bq)
    self.assertLessEqual(key_bytes, budget)
    self.assertLess(budget, key_bytes + scratch_bytes)
    if unsorted:
      self.assertLessEqual(sum(_bytes(plan_bq)), budget)

    args = _make("random", 1, 64, n, seed=7)
    kw = dict(k=k, compression_ratio=1, num_kv_pages_per_block=bkv_p)
    got_kw = dict(
        kw, num_queries_per_block=32, vmem_limit_bytes=vmem_mib << 20
    )
    hlo = tck.tc_streamindex_topk.lower(*args, sorted=False, **got_kw)
    names = re.findall(r"StreamIdxFusedTC-[^\"]*", hlo.as_text())
    self.assertNotEmpty(names)
    suffix = f"-bq_{plan_bq}-bkvp_{bkv_p}" + ("-unsorted" if unsorted else "")
    for name in names:
      self.assertEndsWith(name, suffix)
    got = tck.tc_streamindex_topk(*args, sorted=False, **got_kw)
    # Same query block (so the same scores) with the default VMEM limit.
    want = tck.tc_streamindex_topk(
        *args, sorted=True, num_queries_per_block=plan_bq, **kw
    )
    _assert_same_sets(self, got, want)


if __name__ == "__main__":
  absltest.main()
