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
"""Tests for the main-pool KV writer, RPA token chunking, and RPA plumbing."""

import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.batched_rpa.kernel import wrapper
from tokamax._src.ops.experimental.qsa.common import batch as batch_lib
from tokamax._src.ops.experimental.qsa.common import config as config_lib
from tokamax._src.ops.experimental.qsa.layer import qsa

_HEAD_DIM = 256
_PAGE_SIZE = 8
_NUM_PAGES = 6
_K_SCALE = 0.05
_V_SCALE = 0.1

# pylint: disable-next=protected-access  # Unit under test.
_write_main_kv = qsa._write_main_kv


def _config(num_kv_heads: int) -> config_lib.QsaConfig:
  return config_lib.QsaConfig(
      num_q_heads=4 * num_kv_heads,
      num_kv_heads=num_kv_heads,
      head_dim=_HEAD_DIM,
      index_num_heads=4,
      index_head_dim=128,
  )


def _batch(num_kv_heads: int):
  """Two requests of 5 and 9 tokens plus two padding rows."""
  query_start_loc = jnp.array([0, 5, 14], jnp.int32)
  seq_lens = jnp.array([5, 9], jnp.int32)
  tables = jnp.array([[3, 0], [5, 1]], jnp.int32)
  tokens = batch_lib.token_metadata(query_start_loc, seq_lens, 16)
  rng = np.random.default_rng(num_kv_heads)
  shape = (16, num_kv_heads, _HEAD_DIM)
  k = rng.normal(size=shape).astype(np.float32) * 2
  v = rng.normal(size=shape).astype(np.float32) * 2
  k[0, 0, 0] = 1000.0  # Saturates the 8-bit range after scaling.
  v[1, 0, 5] = -1000.0
  return (
      tables,
      tokens,
      jnp.asarray(k, jnp.bfloat16),
      jnp.asarray(v, jnp.bfloat16),
  )


def _unfolded_cache(tables, tokens, k, v, dtype) -> jax.Array:
  """Writes interleaved K/V rows into `[num_pages, page_size, 2K, D]`."""
  num_kv_heads = k.shape[1]
  cache = jnp.zeros(
      (_NUM_PAGES, _PAGE_SIZE, 2 * num_kv_heads, _HEAD_DIM), dtype
  )
  for t in range(k.shape[0]):
    if not bool(tokens.valid[t]):
      continue
    req, pos = int(tokens.req_ids[t]), int(tokens.positions[t])
    page = int(tables[req, pos // _PAGE_SIZE])
    cache = cache.at[page, pos % _PAGE_SIZE, 0::2].set(k[t])
    cache = cache.at[page, pos % _PAGE_SIZE, 1::2].set(v[t])
  return cache


def _quantize(x: jax.Array, scale: float, dtype) -> jax.Array:
  info = jnp.finfo(dtype)
  y = jnp.clip(x.astype(jnp.float32) / scale, float(info.min), float(info.max))
  return y.astype(dtype)


def _bits(x: jax.Array) -> np.ndarray:
  return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


class WriteMainKvTest(parameterized.TestCase):

  @parameterized.parameters(1, 2)
  def test_fp8_matches_fold_kv_cache_head_dim(self, num_kv_heads):
    dtype = jnp.float8_e4m3fn
    shape = wrapper.get_kv_cache_shape(
        _NUM_PAGES, _PAGE_SIZE, num_kv_heads, _HEAD_DIM, dtype
    )
    self.assertEqual(shape, (_NUM_PAGES, _PAGE_SIZE, num_kv_heads, 4, 128))
    tables, tokens, k, v = _batch(num_kv_heads)

    got = _write_main_kv(
        jnp.zeros(shape, dtype),
        k,
        v,
        tables,
        tokens,
        config=_config(num_kv_heads),
        k_scale=_K_SCALE,
        v_scale=_V_SCALE,
    )

    unfolded = _unfolded_cache(
        tables,
        tokens,
        _quantize(k, _K_SCALE, dtype),
        _quantize(v, _V_SCALE, dtype),
        dtype,
    )
    expected = wrapper.fold_kv_cache_head_dim(
        unfolded, num_kv_heads, _HEAD_DIM
    )
    self.assertEqual(got.shape, expected.shape)
    np.testing.assert_array_equal(_bits(got), _bits(expected))
    # Saturated entries are clamped to the largest finite value.
    max_val = float(jnp.finfo(dtype).max)
    self.assertEqual(float(got[3, 0, 0, 0, 0]), max_val)

  @parameterized.parameters(1, 2)
  def test_bf16_is_stored_unscaled(self, num_kv_heads):
    dtype = jnp.bfloat16
    shape = wrapper.get_kv_cache_shape(
        _NUM_PAGES, _PAGE_SIZE, num_kv_heads, _HEAD_DIM, dtype
    )
    self.assertEqual(shape, (_NUM_PAGES, _PAGE_SIZE, num_kv_heads, 2, 256))
    tables, tokens, k, v = _batch(num_kv_heads)

    got = _write_main_kv(
        jnp.zeros(shape, dtype),
        k,
        v,
        tables,
        tokens,
        config=_config(num_kv_heads),
    )

    expected = _unfolded_cache(tables, tokens, k, v, dtype).reshape(shape)
    np.testing.assert_array_equal(_bits(got), _bits(expected))
    np.testing.assert_array_equal(
        _bits(wrapper.fold_kv_cache_head_dim(got, num_kv_heads, _HEAD_DIM)),
        _bits(got),
    )

  def test_padding_rows_are_dropped(self):
    dtype = jnp.bfloat16
    shape = wrapper.get_kv_cache_shape(
        _NUM_PAGES, _PAGE_SIZE, 1, _HEAD_DIM, dtype
    )
    tables, tokens, k, v = _batch(1)
    got = _write_main_kv(
        jnp.zeros(shape, dtype), k, v, tables, tokens, config=_config(1)
    )
    written = np.asarray(jnp.any(got != 0, axis=(2, 3, 4)))
    self.assertEqual(int(written.sum()), int(tokens.num_active))
    # Pages 2 and 4 are not referenced by the block tables.
    self.assertFalse(written[2].any())
    self.assertFalse(written[4].any())

  def test_rejects_8bit_integer_kv_dtype(self):
    layout = config_lib.KvRowLayout(
        num_kv_heads=1,
        head_dim=_HEAD_DIM,
        num_folds=2,
        storage_head_dim=128,
        kv_hbm_stride=1,
        kv_packing=4,
    )
    k = jnp.zeros((2, 1, _HEAD_DIM), jnp.bfloat16)
    with self.assertRaisesRegex(NotImplementedError, "8-bit KV dtype"):
      qsa.pack_kv_rows(
          k, k, layout=layout, kv_dtype=jnp.int8, k_scale=1.0, v_scale=1.0
      )

  def test_rejects_sub_byte_kv_dtype(self):
    layout = config_lib.KvRowLayout(
        num_kv_heads=1,
        head_dim=_HEAD_DIM,
        num_folds=2,
        storage_head_dim=128,
        kv_hbm_stride=1,
        kv_packing=4,
    )
    k = jnp.zeros((2, 1, _HEAD_DIM), jnp.bfloat16)
    with self.assertRaisesRegex(NotImplementedError, "sub-byte KV dtype"):
      qsa.pack_kv_rows(
          k, k, layout=layout, kv_dtype=jnp.int4, k_scale=1.0, v_scale=1.0
      )

  def test_fp8_requires_scales(self):
    shape = wrapper.get_kv_cache_shape(
        _NUM_PAGES, _PAGE_SIZE, 1, _HEAD_DIM, jnp.float8_e4m3fn
    )
    tables, tokens, k, v = _batch(1)
    with self.assertRaisesRegex(ValueError, "k_scale and v_scale"):
      _write_main_kv(
          jnp.zeros(shape, jnp.float8_e4m3fn),
          k,
          v,
          tables,
          tokens,
          config=_config(1),
      )


class KvRowLayoutTest(parameterized.TestCase):

  @parameterized.parameters(
      (jnp.float8_e4m3fn, 1, 2, 4), (jnp.float8_e4m3fn, 2, 2, 8),
      (jnp.bfloat16, 1, 1, 2), (jnp.bfloat16, 2, 1, 4),
  )
  def test_from_batched_rpa_shape(self, dtype, num_kv_heads, folds, rows):
    shape = wrapper.get_kv_cache_shape(4, 16, num_kv_heads, _HEAD_DIM, dtype)
    layout = config_lib.KvRowLayout.from_pool(
        shape, dtype, num_kv_heads, _HEAD_DIM
    )
    self.assertEqual(layout.num_folds, folds)
    self.assertEqual(layout.num_rows, rows)

  def test_mismatched_pool_raises(self):
    with self.assertRaisesRegex(ValueError, "does not match"):
      config_lib.KvRowLayout.from_pool(
          (4, 16, 1, 2, 256), jnp.float8_e4m3fn, 1, _HEAD_DIM
      )


class ChunkingTest(parameterized.TestCase):

  @parameterized.parameters(
      (1, (1, 8)),
      (100, (1, 104)),
      (512, (1, 512)),
      (513, (2, 512)),
      (1000, (2, 512)),
      (1024, (2, 512)),
      (2049, (5, 512)),
  )
  def test_chunk_layout(self, num_tokens, expected):
    self.assertEqual(qsa.chunk_layout(num_tokens, 512), expected)

  @parameterized.parameters(
      (700, 2, [512, 188]),
      (1024, 2, [512, 512]),
      (1001, 2, [512, 489]),
      (0, 2, [0, 0]),
      (100, 1, [100]),
  )
  def test_chunk_num_active(self, num_active, num_chunks, expected):
    got = qsa.chunk_num_active(jnp.int32(num_active), num_chunks, 512)
    np.testing.assert_array_equal(got, expected)

  def test_default_chunk_size_bounds_schedule_steps(self):
    config = _config(1)
    max_tiles = -(-config.dense_kv_limit // config.decode_block_sizes.bkv_sz)
    steps = config.chunk_size * max_tiles / config.decode_block_sizes.batch_size
    self.assertLess(steps, config_lib.QsaConfig.MAX_SCHEDULE_STEPS)
    with self.assertRaisesRegex(ValueError, "reduce chunk_size"):
      config_lib.QsaConfig(
          num_q_heads=4,
          num_kv_heads=1,
          head_dim=_HEAD_DIM,
          index_num_heads=4,
          index_head_dim=128,
          chunk_size=1024,
      )


class _FakeRpa:
  """Stands in for `ragged_paged_attention` and records per-chunk inputs."""

  def __init__(self):
    self.chunks = []

  def __call__(
      self, q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution,
      **kwargs,
  ):
    del k, v, cu_q_lens, kwargs
    jax.debug.callback(self._record, kv_lens, page_indices, distribution)
    return jnp.ones_like(q), kv_cache

  def _record(self, kv_lens, page_indices, distribution):
    self.chunks.append(
        tuple(np.asarray(x) for x in (kv_lens, page_indices, distribution))
    )


class AttendTest(parameterized.TestCase):
  """CPU tests of the RPA call plumbing, with the kernel mocked out."""

  def setUp(self):
    super().setUp()
    # `qsa_attention` is jitted: drop cached traces so the mock is traced in.
    jax.clear_caches()

  def _patch_rpa(self) -> tuple[_FakeRpa, mock.MagicMock]:
    fake = _FakeRpa()
    patcher = mock.patch.object(
        wrapper, "ragged_paged_attention", autospec=True, side_effect=fake
    )
    rpa = patcher.start()
    # Cleanups run last-in first-out: unpatch, then drop the mocked traces.
    self.addCleanup(jax.clear_caches)
    self.addCleanup(patcher.stop)
    return fake, rpa

  @parameterized.named_parameters(
      ("single_chunk", 10, 7, (7,)),
      # Three 16-row chunks; the last one holds only padding rows.
      ("multi_chunk_empty_tail", 40, 20, (16, 4, 0)),
  )
  def test_attend_chunks(self, num_tokens, num_active, expected_active):
    config = dataclasses.replace(_config(1), topk_blocks=8, chunk_size=16)
    shape = wrapper.get_kv_cache_shape(
        _NUM_PAGES, _PAGE_SIZE, 1, _HEAD_DIM, jnp.bfloat16
    )
    main_pool = jnp.zeros(shape, jnp.bfloat16)
    q = jnp.ones((num_tokens, 4, _HEAD_DIM), jnp.bfloat16)
    rows = jnp.arange(num_tokens) < num_active
    page_indices = jnp.where(
        rows[:, None], 7, 3
    ) * jnp.ones((1, config.num_virtual_cols), jnp.int32)
    kv_lens = jnp.where(rows, 5, 0).astype(jnp.int32)
    fake, rpa = self._patch_rpa()

    # pylint: disable-next=protected-access  # Unit under test.
    out, pool = qsa._attend(
        q,
        page_indices,
        kv_lens,
        jnp.int32(num_active),
        main_pool,
        config=config,
        k_scale=None,
        v_scale=None,
    )
    jax.effects_barrier()

    kwargs = rpa.call_args.kwargs
    self.assertTrue(kwargs["decode_only"])
    self.assertTrue(kwargs["skip_kv_update"])
    self.assertEqual(kwargs["sm_scale"], config.sm_scale)
    self.assertEqual(pool.shape, main_pool.shape)
    self.assertLen(fake.chunks, len(expected_active))
    seen = []
    for lens, pages, dist in fake.chunks:
      n = int(dist[0])
      seen.append(n)
      np.testing.assert_array_equal(dist, [n, n, n])
      # Padding rows get `kv_len = 1` and page 0; real rows keep theirs.
      np.testing.assert_array_equal(lens[:n], 5)
      np.testing.assert_array_equal(lens[n:], 1)
      pages = pages.reshape(lens.shape[0], -1)
      np.testing.assert_array_equal(pages[:n], 7)
      np.testing.assert_array_equal(pages[n:], 0)
    self.assertCountEqual(seen, expected_active)
    np.testing.assert_array_equal(out[:num_active], 1)
    np.testing.assert_array_equal(out[num_active:], 0)

  def test_attend_clips_out_of_range_pages(self):
    config = dataclasses.replace(_config(1), topk_blocks=8, chunk_size=16)
    shape = wrapper.get_kv_cache_shape(
        _NUM_PAGES, _PAGE_SIZE, 1, _HEAD_DIM, jnp.bfloat16
    )
    num_virtual_pages = _NUM_PAGES * _PAGE_SIZE // config.compress_ratio
    page_row = np.tile(
        [-3, num_virtual_pages, num_virtual_pages + 7, 5],
        config.num_virtual_cols // 4,
    )
    page_indices = jnp.asarray(np.tile(page_row, (4, 1)), jnp.int32)
    fake, _ = self._patch_rpa()

    # pylint: disable-next=protected-access  # Unit under test.
    qsa._attend(
        jnp.ones((4, 4, _HEAD_DIM), jnp.bfloat16),
        page_indices,
        jnp.full((4,), 5, jnp.int32),
        jnp.int32(3),
        jnp.zeros(shape, jnp.bfloat16),
        config=config,
        k_scale=None,
        v_scale=None,
    )
    jax.effects_barrier()

    self.assertLen(fake.chunks, 1)
    pages = fake.chunks[0][1].reshape(-1, config.num_virtual_cols)
    clipped = np.clip(page_row, 0, num_virtual_pages - 1)
    np.testing.assert_array_equal(pages[:3], np.tile(clipped, (3, 1)))
    np.testing.assert_array_equal(pages[3:], 0)

  def test_attend_zero_kv_len_rows(self):
    # Active rows 1 and 3 have no KV: RPA sees `kv_len = 1` on page 0 for them
    # and their outputs are zeroed; rows 0 and 2 are unchanged.
    config = dataclasses.replace(_config(1), topk_blocks=8, chunk_size=16)
    shape = wrapper.get_kv_cache_shape(
        _NUM_PAGES, _PAGE_SIZE, 1, _HEAD_DIM, jnp.bfloat16
    )
    fake, _ = self._patch_rpa()

    # pylint: disable-next=protected-access  # Unit under test.
    out, _ = qsa._attend(
        jnp.ones((4, 4, _HEAD_DIM), jnp.bfloat16),
        jnp.full((4, config.num_virtual_cols), 7, jnp.int32),
        jnp.array([5, 0, 5, 0], jnp.int32),
        jnp.int32(4),
        jnp.zeros(shape, jnp.bfloat16),
        config=config,
        k_scale=None,
        v_scale=None,
    )
    jax.effects_barrier()

    self.assertLen(fake.chunks, 1)
    lens, pages, dist = fake.chunks[0]
    np.testing.assert_array_equal(dist, [4, 4, 4])
    np.testing.assert_array_equal(lens[:4], [5, 1, 5, 1])
    pages = pages.reshape(lens.shape[0], -1)
    np.testing.assert_array_equal(pages[[0, 2]], 7)
    np.testing.assert_array_equal(pages[[1, 3]], 0)
    out = np.asarray(out, np.float32)
    np.testing.assert_array_equal(out[[0, 2]], 1)
    np.testing.assert_array_equal(out[[1, 3]], 0)

  @parameterized.named_parameters(
      ("bf16_shared_tables", jnp.bfloat16, False, {}),
      (
          "fp8_index_tables",
          jnp.float8_e4m3fn,
          True,
          dict(k_scale=_K_SCALE, v_scale=_V_SCALE, q_scale=0.5),
      ),
  )
  def test_qsa_attention_passes_options_through(
      self, kv_dtype, decoupled, scales
  ):
    config = dataclasses.replace(_config(1), topk_blocks=8)
    shape = wrapper.get_kv_cache_shape(
        _NUM_PAGES, _PAGE_SIZE, 1, _HEAD_DIM, kv_dtype
    )
    rng = np.random.default_rng(0)
    num_tokens = 6
    # Two requests (3 and 2 new tokens) plus one padding row.
    fake, rpa = self._patch_rpa()
    if decoupled:
      # 8-block index pages under their own tables; request 0 uses ring slot 1.
      blocks_per_page, ring_slot, index_page = 8, 1, 1
      index_kwargs = dict(
          index_block_tables=jnp.array([[1], [0]], jnp.int32),
          raw_ring_indices=jnp.array([1, 0], jnp.int32),
      )
    else:
      blocks_per_page, ring_slot, index_page = _PAGE_SIZE // 4, 0, 0
      index_kwargs = {}
    out, main_pool, index_pool, raw_ring = qsa.qsa_attention(
        jnp.asarray(rng.normal(size=(num_tokens, 4, _HEAD_DIM)), jnp.bfloat16),
        jnp.asarray(rng.normal(size=(num_tokens, 1, _HEAD_DIM)), jnp.bfloat16),
        jnp.asarray(rng.normal(size=(num_tokens, 1, _HEAD_DIM)), jnp.bfloat16),
        jnp.asarray(rng.normal(size=(num_tokens, 4, 128)), jnp.bfloat16),
        jnp.asarray(rng.normal(size=(num_tokens, 128)), jnp.bfloat16),
        jnp.zeros(shape, kv_dtype),
        jnp.zeros((_NUM_PAGES, blocks_per_page // 2, 2, 128), jnp.bfloat16),
        jnp.zeros((2, 8, 128), jnp.bfloat16),
        jnp.array([5, 3], jnp.int32),
        jnp.array([0, 3, 5], jnp.int32),
        jnp.array([[0, 1], [2, 3]], jnp.int32),
        jnp.array([0, 0, 2], jnp.int32),
        jnp.full((num_tokens, 4), 0.1, jnp.float32),
        jnp.ones((128,), jnp.float32),
        config=config,
        quantize_p=True,
        **index_kwargs,
        **scales,
    )
    jax.effects_barrier()

    kwargs = rpa.call_args.kwargs
    self.assertTrue(kwargs["quantize_p"])
    self.assertTrue(kwargs["decode_only"])
    self.assertEqual(kwargs["q_scale"], scales.get("q_scale"))
    self.assertEqual(kwargs["k_scale"], scales.get("k_scale"))
    self.assertEqual(kwargs["v_scale"], scales.get("v_scale"))
    self.assertEqual(main_pool.dtype, kv_dtype)
    self.assertEqual(index_pool.dtype, jnp.bfloat16)
    # Request 0 (positions 2..4) closed block 0 and filled ring entries 2..4.
    self.assertTrue(np.any(np.asarray(index_pool[index_page, 0, 0]) != 0))
    ring = np.asarray(raw_ring[ring_slot], np.float32)
    self.assertTrue(np.all(np.any(ring[2:5] != 0, axis=-1)))
    self.assertFalse(np.any(ring[5:] != 0))
    self.assertLen(fake.chunks, 1)
    np.testing.assert_array_equal(fake.chunks[0][2], [5, 5, 5])
    np.testing.assert_array_equal(out[:5], 1)
    np.testing.assert_array_equal(out[5:], 0)
    # This step's keys landed in the main pool.
    self.assertTrue(np.any(np.asarray(main_pool, np.float32) != 0))


if __name__ == "__main__":
  absltest.main()
