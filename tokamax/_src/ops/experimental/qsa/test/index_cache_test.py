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
"""Tests for the paged index cache and the float32 reference."""

from collections.abc import Sequence
import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.qsa import reference
from tokamax._src.ops.experimental.qsa.common import batch as batch_lib
from tokamax._src.ops.experimental.qsa.common import config as config_lib
from tokamax._src.ops.experimental.qsa.index_cache import update
from tokamax._src.ops.experimental.qsa.layer import qsa


_D = 128
_CR = 4


def _config(**kwargs) -> config_lib.QsaConfig:
  defaults = dict(
      num_q_heads=4,
      num_kv_heads=1,
      head_dim=256,
      index_num_heads=4,
      index_head_dim=_D,
      rope_dim=64,
  )
  defaults.update(kwargs)
  return config_lib.QsaConfig(**defaults)


@functools.partial(jax.jit, static_argnames=("config",), donate_argnums=(0, 1))
def _update(
    index_pool,
    raw_ring,
    index_k,
    tables,
    qsl,
    seq_lens,
    raw_ring_indices=None,
    norm_weight=None,
    *,
    config,
):
  tokens = batch_lib.token_metadata(qsl, seq_lens, index_k.shape[0])
  return update.update_index_pool(
      index_pool,
      raw_ring,
      index_k,
      tables,
      tokens,
      config=config,
      raw_ring_indices=raw_ring_indices,
      norm_weight=norm_weight,
  )


def _step_inputs(
    seq_keys: np.ndarray, step: Sequence[tuple[int, int]], num_tokens: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds `(index_k, query_start_loc, seq_lens)` for one step.

  Args:
    seq_keys: `[num_seqs, max_len, dim]` raw keys of every request.
    step: Per request slot, `(start, q_len)` of this step's tokens.
    num_tokens: Padded number of token rows.

  Returns:
    Step inputs; rows past the last real token are zero.
  """
  rows = [
      seq_keys[r, start : start + q_len]
      for r, (start, q_len) in enumerate(step)
  ]
  index_k = np.zeros((num_tokens, seq_keys.shape[-1]), np.float32)
  flat = np.concatenate(rows, axis=0)
  index_k[: flat.shape[0]] = flat
  q_lens = [q_len for _, q_len in step]
  qsl = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
  seq_lens = np.array([start + q_len for start, q_len in step], np.int32)
  return jnp.asarray(index_k), jnp.asarray(qsl), jnp.asarray(seq_lens)


def _run_steps(
    seq_keys: np.ndarray,
    steps: Sequence[Sequence[tuple[int, int]]],
    tables: np.ndarray,
    *,
    config: config_lib.QsaConfig,
    num_index_pages: int,
    blocks_per_page: int,
    num_ring_slots: int,
    ring_size: int,
    raw_ring_indices: np.ndarray | None = None,
    norm_weight: jax.Array | None = None,
    num_tokens: int = 32,
) -> tuple[jax.Array, jax.Array]:
  """Runs `update_index_pool` over `steps` from zero-initialized caches."""
  index_pool = jnp.zeros(
      update.index_pool_shape(num_index_pages, blocks_per_page, _D),
      jnp.bfloat16,
  )
  raw_ring = jnp.zeros((num_ring_slots, ring_size, _D), jnp.bfloat16)
  indices = None if raw_ring_indices is None else jnp.asarray(raw_ring_indices)
  for step in steps:
    index_k, qsl, seq_lens = _step_inputs(seq_keys, step, num_tokens)
    index_pool, raw_ring = _update(
        index_pool,
        raw_ring,
        index_k,
        jnp.asarray(tables),
        qsl,
        seq_lens,
        indices,
        norm_weight,
        config=config,
    )
  return index_pool, raw_ring


def _keys(num_seqs: int, max_len: int, seed: int = 0) -> np.ndarray:
  return np.asarray(
      jax.random.normal(jax.random.key(seed), (num_seqs, max_len, _D))
  )


def _tables(num_seqs: int, pages_per_seq: int, num_pages: int) -> np.ndarray:
  pages = np.random.default_rng(0).permutation(num_pages)
  return pages[: num_seqs * pages_per_seq].reshape(num_seqs, pages_per_seq)


# Per step, `(start, q_len)` of each of two requests.
_SCHEDULES = dict((
    ("decode", tuple(((t, 1), (t, 1)) for t in range(37))),
    (
        "prefill_then_decode",
        (((0, 21), (0, 6)), ((21, 1), (6, 7)), ((22, 1), (13, 1))),
    ),
    (
        "mixed_straddling_open_blocks",
        (
            ((0, 3), (0, 13)),
            ((3, 1), (13, 2)),
            ((4, 9), (15, 1)),
            ((13, 2), (16, 5)),
        ),
    ),
))


class IndexCacheTest(parameterized.TestCase):

  @parameterized.product(
      schedule=tuple(_SCHEDULES),
      ring_size=(4, 8),
      blocks_per_page=(2, 8),
  )
  def test_multi_step_matches_reference(
      self, schedule, ring_size, blocks_per_page
  ):
    steps = _SCHEDULES[schedule]
    config = _config()
    lens = np.array(
        [sum(q for _, q in (s[r] for s in steps)) for r in range(2)], np.int32
    )
    max_len = int(lens.max())
    pages_per_seq = -(-max_len // (_CR * blocks_per_page))
    num_index_pages = 2 * pages_per_seq + 3
    tables = _tables(2, pages_per_seq, num_index_pages)
    seq_keys = _keys(2, max_len)
    norm_weight = jnp.linspace(0.5, 1.5, _D, dtype=jnp.float32)
    index_pool, raw_ring = _run_steps(
        seq_keys,
        steps,
        tables,
        config=config,
        num_index_pages=num_index_pages,
        blocks_per_page=blocks_per_page,
        num_ring_slots=2,
        ring_size=ring_size,
        norm_weight=norm_weight,
    )
    expected_pool = reference.expected_index_pool(
        seq_keys,
        lens,
        tables,
        num_index_pages=num_index_pages,
        blocks_per_page=blocks_per_page,
        config=config,
        norm_weight=norm_weight,
    )
    np.testing.assert_allclose(
        update.compressed_key_pages(index_pool, config=config).astype(
            jnp.float32
        ),
        expected_pool,
        rtol=1e-2,
        atol=1e-2,
    )
    expected_ring = reference.expected_raw_ring(
        seq_keys,
        lens,
        np.arange(2, dtype=np.int32),
        num_ring_slots=2,
        ring_size=ring_size,
    )
    np.testing.assert_array_equal(raw_ring.astype(jnp.float32), expected_ring)

  def test_compressed_keys_use_head_along_sublane_packing(self):
    config = _config(rope_dim=0)
    seq_keys = _keys(1, 12)
    tables = np.array([[1, 0]], np.int32)
    index_pool, _ = _run_steps(
        seq_keys,
        [[(0, 12)]],
        tables,
        config=config,
        num_index_pages=2,
        blocks_per_page=2,
        num_ring_slots=1,
        ring_size=4,
    )
    block_keys = reference.compressed_keys(
        jnp.asarray(seq_keys), config=config
    )[0]
    # Block `b` of a page is stored at `[page, b // 2, b % 2]`.
    for block, (page, slot) in enumerate([(1, 0), (1, 1), (0, 0)]):
      np.testing.assert_allclose(
          index_pool[page, slot // 2, slot % 2].astype(jnp.float32),
          block_keys[block],
          rtol=1e-2,
          atol=1e-2,
      )

  def test_long_prefill_has_no_ring_collisions(self):
    # 19 tokens with a 4-entry ring: every block is pooled from this step's
    # keys and only the last 4 positions are written to the ring.
    config = _config()
    seq_keys = _keys(1, 19, seed=3)
    tables = np.array([[2, 0, 1]], np.int32)
    index_pool, raw_ring = _run_steps(
        seq_keys,
        [[(0, 19)]],
        tables,
        config=config,
        num_index_pages=3,
        blocks_per_page=2,
        num_ring_slots=1,
        ring_size=4,
    )
    np.testing.assert_allclose(
        update.compressed_key_pages(index_pool, config=config).astype(
            jnp.float32
        ),
        reference.expected_index_pool(
            seq_keys,
            np.array([19]),
            tables,
            num_index_pages=3,
            blocks_per_page=2,
            config=config,
        ),
        rtol=1e-2,
        atol=1e-2,
    )
    raw = seq_keys[0].astype(jnp.bfloat16)
    np.testing.assert_array_equal(raw_ring[0, [3, 0, 1, 2]], raw[15:19])

  @parameterized.named_parameters(("ring_8", 8, True), ("ring_4", 4, False))
  def test_rejected_speculative_tokens_need_no_rollback(
      self, ring_size, intact
  ):
    config = _config()
    true_keys = _keys(1, 11, seed=1)
    draft_keys = true_keys.copy()
    draft_keys[0, 7:10] = _keys(1, 3, seed=2)[0]  # Rejected drafts 7..9.
    tables = np.array([[0, 1]], np.int32)
    caches = dict(
        tables=tables,
        config=config,
        num_index_pages=2,
        blocks_per_page=4,
        num_ring_slots=1,
        ring_size=ring_size,
    )
    index_pool, raw_ring = _run_steps(true_keys, [[(0, 6)]], **caches)
    # Verify 4 draft tokens (positions 6..9); only position 6 is accepted.
    index_k, qsl, seq_lens = _step_inputs(draft_keys, [(6, 4)], 32)
    index_pool, raw_ring = _update(
        index_pool,
        raw_ring,
        index_k,
        jnp.asarray(tables),
        qsl,
        seq_lens,
        config=config,
    )
    # Next verify step restarts at position 7 with the true keys.
    index_k, qsl, seq_lens = _step_inputs(true_keys, [(7, 4)], 32)
    index_pool, raw_ring = _update(
        index_pool,
        raw_ring,
        index_k,
        jnp.asarray(tables),
        qsl,
        seq_lens,
        config=config,
    )
    expected_pool = reference.expected_index_pool(
        true_keys,
        np.array([11]),
        tables,
        num_index_pages=2,
        blocks_per_page=4,
        config=config,
    )
    got = update.compressed_key_pages(index_pool, config=config)
    block1_ok = np.allclose(
        got[0, 1].astype(jnp.float32), expected_pool[0, 1], rtol=1e-2, atol=1e-2
    )
    # With an 8-entry ring, the committed open-block keys (positions 4, 5)
    # survive the rejected drafts; a 4-entry ring lets drafts 8, 9 overwrite
    # them before block 1 is closed again.
    self.assertEqual(block1_ok, intact)
    if intact:
      np.testing.assert_allclose(
          got.astype(jnp.float32), expected_pool, rtol=1e-2, atol=1e-2
      )
      np.testing.assert_array_equal(
          raw_ring.astype(jnp.float32),
          reference.expected_raw_ring(
              true_keys,
              np.array([11]),
              np.array([0]),
              num_ring_slots=1,
              ring_size=ring_size,
          ),
      )

  def test_single_token_blocks_with_ring_longer_than_step(self):
    # `compress_ratio=1` pools each token alone; a 4-entry ring covers the
    # whole 3-token step.
    config = _config(compress_ratio=1)
    seq_keys = _keys(1, 3, seed=8)
    tables = np.array([[1, 0]], np.int32)
    index_pool, raw_ring = _run_steps(
        seq_keys,
        [[(0, 3)]],
        tables,
        config=config,
        num_index_pages=2,
        blocks_per_page=2,
        num_ring_slots=1,
        ring_size=4,
        num_tokens=3,
    )
    np.testing.assert_allclose(
        update.compressed_key_pages(index_pool, config=config).astype(
            jnp.float32
        ),
        reference.expected_index_pool(
            seq_keys,
            np.array([3]),
            tables,
            num_index_pages=2,
            blocks_per_page=2,
            config=config,
        ),
        rtol=1e-2,
        atol=1e-2,
    )
    np.testing.assert_array_equal(
        raw_ring.astype(jnp.float32),
        reference.expected_raw_ring(
            seq_keys,
            np.array([3]),
            np.array([0]),
            num_ring_slots=1,
            ring_size=4,
        ),
    )

  def test_raw_ring_indices_reorder_and_drop(self):
    config = _config()
    seq_keys = _keys(3, 9, seed=4)
    tables = np.arange(9, dtype=np.int32).reshape(3, 3)
    raw_ring_indices = np.array([2, -1, 5], np.int32)  # Slot 2, drop, drop.
    caches = dict(
        tables=tables,
        config=config,
        num_index_pages=9,
        blocks_per_page=2,
        num_ring_slots=3,
        ring_size=4,
        raw_ring_indices=raw_ring_indices,
    )
    steps = [[(0, 6), (0, 9), (0, 2)], [(6, 3), (9, 0), (2, 0)]]
    index_pool, raw_ring = _run_steps(seq_keys, steps, **caches)
    lens = np.array([9, 9, 2])
    np.testing.assert_array_equal(
        raw_ring.astype(jnp.float32),
        reference.expected_raw_ring(
            seq_keys, lens, raw_ring_indices, num_ring_slots=3, ring_size=4
        ),
    )
    np.testing.assert_allclose(
        update.compressed_key_pages(index_pool, config=config).astype(
            jnp.float32
        ),
        reference.expected_index_pool(
            seq_keys,
            lens,
            tables,
            num_index_pages=9,
            blocks_per_page=2,
            config=config,
        ),
        rtol=1e-2,
        atol=1e-2,
    )

  def test_out_of_range_ring_slot_drops_straddling_block(self):
    # Request 1's ring slot (5) is out of range. Its block 0 closes within
    # step 1 and is written; block 1 straddles steps 1 and 2 and needs
    # positions 4 and 5 from the ring, so it is dropped instead of pooling
    # request 0's keys from a clipped slot.
    config = _config()
    seq_keys = _keys(2, 9, seed=9)
    tables = np.array([[0, 1], [2, 3]], np.int32)
    index_pool, _ = _run_steps(
        seq_keys,
        [[(0, 6), (0, 6)], [(6, 3), (6, 3)]],
        tables,
        config=config,
        num_index_pages=4,
        blocks_per_page=2,
        num_ring_slots=2,
        ring_size=4,
        raw_ring_indices=np.array([1, 5], np.int32),
    )
    got = update.compressed_key_pages(index_pool, config=config)
    np.testing.assert_allclose(
        got.astype(jnp.float32),
        reference.expected_index_pool(
            seq_keys,
            np.array([9, 4]),  # Request 1 keeps only block 0.
            tables,
            num_index_pages=4,
            blocks_per_page=2,
            config=config,
        ),
        rtol=1e-2,
        atol=1e-2,
    )
    np.testing.assert_array_equal(got[2, 1], 0)

  def test_negative_positions_on_valid_rows_skip_the_ring(self):
    config = _config()
    raw_ring = jax.random.normal(jax.random.key(10), (1, 4, _D), jnp.bfloat16)
    before = np.asarray(raw_ring)
    tokens = batch_lib.TokenMetadata(
        req_ids=jnp.array([0, 0], jnp.int32),
        positions=jnp.array([-1, 2], jnp.int32),
        valid=jnp.array([True, True]),
        num_active=jnp.int32(2),
    )
    index_k = jnp.asarray(_keys(1, 2, seed=11)[0])
    index_pool = jnp.zeros(update.index_pool_shape(1, 2, _D), jnp.bfloat16)
    index_pool, raw_ring = update.update_index_pool(
        index_pool,
        raw_ring,
        index_k,
        jnp.array([[0]], jnp.int32),
        tokens,
        config=config,
    )
    # Position -1 neither wraps into ring entry 3 nor closes a block.
    np.testing.assert_array_equal(raw_ring[0, [0, 1, 3]], before[0, [0, 1, 3]])
    np.testing.assert_array_equal(
        raw_ring[0, 2], index_k[1].astype(jnp.bfloat16)
    )
    np.testing.assert_array_equal(index_pool, 0)

  @parameterized.named_parameters(
      ("default_slots", None), ("explicit_slots", (1, 0))
  )
  def test_out_of_range_request_ids_are_dropped(self, raw_ring_indices):
    config = _config()
    index_pool = jax.random.normal(
        jax.random.key(12), update.index_pool_shape(2, 2, _D), jnp.bfloat16
    )
    raw_ring = jax.random.normal(jax.random.key(13), (2, 4, _D), jnp.bfloat16)
    before = (np.asarray(index_pool), np.asarray(raw_ring))
    tokens = batch_lib.TokenMetadata(
        req_ids=jnp.array([-1, 2], jnp.int32),  # 2 request slots.
        positions=jnp.array([3, 7], jnp.int32),  # Both close a block.
        valid=jnp.array([True, True]),
        num_active=jnp.int32(2),
    )
    if raw_ring_indices is not None:
      raw_ring_indices = jnp.array(raw_ring_indices, jnp.int32)
    index_pool, raw_ring = update.update_index_pool(
        index_pool,
        raw_ring,
        jnp.ones((2, _D), jnp.bfloat16),
        jnp.array([[0, 1], [1, 0]], jnp.int32),
        tokens,
        config=config,
        raw_ring_indices=raw_ring_indices,
    )
    np.testing.assert_array_equal(index_pool, before[0])
    np.testing.assert_array_equal(raw_ring, before[1])

  @parameterized.named_parameters(
      ("wrong_shape", np.zeros((3,), np.int32)),
      ("wrong_dtype", np.zeros((2,), np.float32)),
  )
  def test_rejects_invalid_raw_ring_indices(self, raw_ring_indices):
    tokens = batch_lib.token_metadata(
        jnp.array([0, 1, 2], jnp.int32), jnp.array([1, 1], jnp.int32), 2
    )
    with self.assertRaisesRegex(ValueError, "raw_ring_indices of shape"):
      update.update_index_pool(
          jnp.zeros(update.index_pool_shape(2, 2, _D), jnp.bfloat16),
          jnp.zeros((2, 4, _D), jnp.bfloat16),
          jnp.zeros((2, _D), jnp.bfloat16),
          jnp.zeros((2, 1), jnp.int32),
          tokens,
          config=_config(),
          raw_ring_indices=jnp.asarray(raw_ring_indices),
      )

  def test_out_of_range_pages_and_padding_are_dropped(self):
    config = _config()
    index_pool = jax.random.normal(
        jax.random.key(5), update.index_pool_shape(2, 2, _D), jnp.bfloat16
    )
    raw_ring = jax.random.normal(jax.random.key(6), (1, 4, _D), jnp.bfloat16)
    before = (np.asarray(index_pool), np.asarray(raw_ring))
    index_k, qsl, seq_lens = _step_inputs(_keys(1, 16), [(0, 16)], 20)
    index_pool, _ = _update(
        index_pool,
        raw_ring,
        index_k,
        jnp.array([[-1, 2]], jnp.int32),
        qsl,
        seq_lens,
        config=config,
    )
    np.testing.assert_array_equal(index_pool, before[0])
    _, raw_ring = _update(
        jnp.asarray(before[0]),
        jnp.asarray(before[1]),
        index_k,
        jnp.array([[0, 1]], jnp.int32),
        qsl,
        seq_lens,
        jnp.array([1], jnp.int32),
        config=config,
    )
    np.testing.assert_array_equal(raw_ring, before[1])

  def test_lowering_scatters_without_whole_pool_copies(self):
    config = _config()
    num_pages, num_tokens = 4096, 16
    pool_type = f"tensor<{num_pages}x2x2x{_D}xbf16>"
    lowered = jax.jit(
        lambda pool, ring, k, tables, tokens: update.update_index_pool(
            pool, ring, k, tables, tokens, config=config
        ),
        donate_argnums=(0, 1),
    ).lower(
        jax.ShapeDtypeStruct(
            update.index_pool_shape(num_pages, 4, _D), jnp.bfloat16
        ),
        jax.ShapeDtypeStruct((8, 8, _D), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, _D), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 64), jnp.int32),
        batch_lib.token_metadata(
            jnp.arange(9, dtype=jnp.int32) * 2,
            jnp.full((8,), 100, jnp.int32),
            num_tokens,
        ),
    )
    text = lowered.as_text()
    pool_ops = set()

    def collect(op):
      for region in op.regions:
        for block in region.blocks:
          for inner in block.operations:
            inner = inner.operation
            if any(str(r.type) == pool_type for r in inner.results):
              pool_ops.add(inner.name)
            collect(inner)

    module = lowered.compiler_ir("stablehlo")
    assert module is not None
    collect(module.operation)
    # Only the O(num_tokens) scatter of this step's keys produces a new pool.
    self.assertEqual(pool_ops, {"stablehlo.scatter"})
    for forbidden in ("bitcast_convert", "transpose", "dynamic_update_slice"):
      self.assertNotIn(forbidden, text)

  def test_gather_compressed_keys_reads_referenced_pages(self):
    config = _config()
    index_pool = jax.random.normal(
        jax.random.key(7), update.index_pool_shape(3, 4, _D), jnp.bfloat16
    )
    pages = update.compressed_key_pages(index_pool, config=config)
    tables = jnp.array([[2, -1], [0, 1]], jnp.int32)
    got = update.gather_compressed_keys(index_pool, tables, config=config)
    self.assertEqual(got.shape, (2, 8, _D))
    np.testing.assert_array_equal(got[0, :4], pages[2])
    np.testing.assert_array_equal(got[0, 4:], pages[0])  # -1 reads page 0.
    np.testing.assert_array_equal(got[1], pages[:2].reshape(8, _D))
    # Negative and past-the-end page IDs clamp to [0, num_index_pages - 1].
    clamped = update.gather_compressed_keys(
        index_pool, jnp.array([[-5, 3, 99]], jnp.int32), config=config
    )
    np.testing.assert_array_equal(
        clamped[0], jnp.concatenate([pages[0], pages[2], pages[2]])
    )

  @parameterized.named_parameters(
      ("zero_pages", (0, 4), "num_pages > 0"),
      ("zero_blocks", (2, 0), "positive even"),
      ("odd_blocks", (2, 3), "positive even"),
  )
  def test_index_pool_shape_rejects(self, args, regex):
    num_pages, blocks_per_page = args
    with self.assertRaisesRegex(ValueError, regex):
      update.index_pool_shape(num_pages, blocks_per_page, _D)

  @parameterized.named_parameters(
      ("not_4d", (2, 2, 2 * _D), jnp.bfloat16, "index_pool of shape"),
      ("wrong_dim", (2, 2, 2, 64), jnp.bfloat16, "index_pool of shape"),
      ("float32", (2, 2, 2, _D), jnp.float32, "bfloat16 index_pool"),
      ("zero_pages", (0, 2, 2, _D), jnp.bfloat16, "num_index_pages > 0"),
      ("zero_blocks", (2, 0, 2, _D), jnp.bfloat16, "num_index_pages > 0"),
  )
  def test_validate_index_pool_rejects(self, shape, dtype, regex):
    with self.assertRaisesRegex(ValueError, regex):
      update.compressed_key_pages(jnp.zeros(shape, dtype), config=_config())

  @parameterized.named_parameters(
      ("not_3d", (1, 4, _D, 1), jnp.bfloat16, "raw_ring of shape"),
      ("wrong_dim", (1, 4, 64), jnp.bfloat16, "raw_ring of shape"),
      ("float32", (1, 4, _D), jnp.float32, "bfloat16 raw_ring"),
      ("zero_slots", (0, 4, _D), jnp.bfloat16, "num_ring_slots > 0"),
      ("zero_size", (1, 0, _D), jnp.bfloat16, "num_ring_slots > 0"),
      ("not_block_multiple", (1, 6, _D), jnp.bfloat16, "num_ring_slots > 0"),
  )
  def test_validate_raw_ring_rejects(self, shape, dtype, regex):
    with self.assertRaisesRegex(ValueError, regex):
      update.validate_raw_ring(jnp.zeros(shape, dtype), config=_config())


class RopeNormTest(absltest.TestCase):

  def test_rope_is_identity_at_position_zero_and_for_zero_dim(self):
    x = jax.random.normal(jax.random.key(0), (3, 128))
    np.testing.assert_allclose(
        update.apply_rope(
            x, jnp.zeros((3,), jnp.int32), rope_dim=64, theta=1e4
        ),
        x,
        rtol=1e-6,
    )
    np.testing.assert_array_equal(
        update.apply_rope(x, jnp.arange(3), rope_dim=0, theta=1e4), x
    )

  def test_rope_preserves_norm_and_untouched_channels(self):
    x = jax.random.normal(jax.random.key(1), (5, 128))
    y = update.apply_rope(x, jnp.arange(5) * 37, rope_dim=64, theta=1e4)
    np.testing.assert_allclose(
        jnp.linalg.norm(y, axis=-1), jnp.linalg.norm(x, axis=-1), rtol=1e-5
    )
    np.testing.assert_array_equal(y[:, 64:], x[:, 64:])

  def test_rope_matches_analytic_rotate_half(self):
    x = np.random.default_rng(2).normal(size=(2, 8)).astype(np.float32)
    pos = np.array([1, 3], np.int32)
    # rope_dim=4, theta=1e4: frequencies 1 and 1e-2 over channel pairs
    # (0, 2) and (1, 3); channels 4.. are untouched.
    angles = pos[:, None] * np.array([1.0, 1e-2], np.float32)
    cos, sin = np.cos(angles), np.sin(angles)
    x1, x2 = x[:, :2], x[:, 2:4]
    expected = np.concatenate(
        [x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[:, 4:]], axis=-1
    )
    got = update.apply_rope(
        jnp.asarray(x), jnp.asarray(pos), rope_dim=4, theta=10000.0
    )
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

  def test_rms_norm(self):
    x = np.random.default_rng(0).normal(size=(4, 16)).astype(np.float32)
    w = np.linspace(0.5, 1.5, 16).astype(np.float32)
    expected = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w
    np.testing.assert_allclose(
        update.rms_norm(jnp.asarray(x), jnp.asarray(w), eps=1e-6),
        expected,
        rtol=1e-5,
    )

  def test_rms_norm_of_zeros_is_zero(self):
    y = update.rms_norm(jnp.zeros((2, 16)), eps=1e-6)
    np.testing.assert_array_equal(y, 0)
    self.assertTrue(np.all(np.isfinite(y)))  # pyrefly: ignore[no-matching-overload]  # NumPy 2.6.0


# Per-block compressed-key scores on channels 0 and 1 (10 blocks).
_HEAD0_SCORES = (9.0, 8.0, 7.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_HEAD1_SCORES = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 7.0, 8.0, 9.0)


class SelectBlocksTest(parameterized.TestCase):

  def _setup(
      self, block_scores, channel1_scores=None, tables=((2, 0, 3),), rope_dim=0
  ):
    """Sets compressed-key channels 0 (and 1) of each block to its scores."""
    config = _config(
        topk_blocks=4, index_num_heads=2, index_head_dim=8, rope_dim=rope_dim
    )
    # 4 blocks (16 tokens) per index page.
    pool = jnp.zeros(update.index_pool_shape(4, 4, 8), jnp.bfloat16)
    tables = jnp.array(tables, jnp.int32)
    channel1_scores = channel1_scores or [0.0] * len(block_scores)
    for block, (score0, score1) in enumerate(
        zip(block_scores, channel1_scores, strict=True)
    ):
      page, slot = int(tables[0, block // 4]), block % 4
      pool = pool.at[page, slot // 2, slot % 2, :2].set([score0, score1])
    return config, pool, tables

  def _select(
      self, config, pool, tables, index_q, lengths, index_weights=None
  ):
    """Calls `select_blocks` for rows of one request with given lengths."""
    num_tokens = lengths.shape[0]
    tokens = batch_lib.TokenMetadata(
        req_ids=jnp.zeros((num_tokens,), jnp.int32),
        positions=jnp.where(lengths > 0, lengths - 1, -1),
        valid=lengths > 0,
        num_active=jnp.sum(lengths > 0, dtype=jnp.int32),
    )
    return qsa.select_blocks(
        index_q,
        pool,
        jnp.max(lengths, keepdims=True),
        jnp.array([0, num_tokens], jnp.int32),
        tables.reshape(-1),
        tokens,
        config=config,
        index_weights=index_weights,
    )

  def test_dense_sparse_padding_and_tie_breaking(self):
    scores = [1.0, 5.0, 3.0, 5.0, 0.0, 2.0, 5.0, 4.0, 0.0, 0.0]
    config, pool, tables = self._setup(scores)
    lengths = jnp.array([41, 10, 0, 23], jnp.int32)
    index_q = jnp.zeros((4, 2, 8), jnp.bfloat16).at[:, :, 0].set(1.0)
    blocks = self._select(config, pool, tables, index_q, lengths)
    np.testing.assert_array_equal(
        blocks,
        [
            [1, 3, 6, 7],  # Sparse: ties at 5.0 resolved towards lower IDs.
            [0, 1, -1, -1],  # Dense: all completed blocks in order.
            [-1, -1, -1, -1],  # Padding.
            [1, 3, 2, 0],  # Sparse over the 5 visible blocks.
        ],
    )

  def test_relu_zero_scores_break_ties_by_id(self):
    config, pool, tables = self._setup([-1.0, 0.0, -2.0, 3.0, -1.0, 0.0])
    index_q = jnp.zeros((1, 2, 8), jnp.bfloat16).at[:, :, 0].set(1.0)
    blocks = self._select(
        config, pool, tables, index_q, jnp.array([24], jnp.int32)
    )
    np.testing.assert_array_equal(blocks, [[3, 0, 1, 2]])

  def test_early_dense_return_when_all_blocks_fit(self):
    # One 16-token page holds 4 blocks == topk_blocks: no scoring at all.
    config, pool, tables = self._setup([1.0] * 4, tables=((2,),))
    index_q = jnp.ones((3, 2, 8), jnp.bfloat16)
    blocks = self._select(
        config, pool, tables, index_q, jnp.array([16, 9, 0], jnp.int32)
    )
    np.testing.assert_array_equal(
        blocks, [[0, 1, 2, 3], [0, 1, -1, -1], [-1, -1, -1, -1]]
    )

  @parameterized.named_parameters(
      ("head0_only", (1.0, 0.0), [0, 1, 2, 3]),
      ("head1_only", (0.0, 1.0), [9, 8, 7, 6]),
      # Equal default weights; ties are broken towards lower IDs.
      ("default_weights", None, [0, 9, 1, 8]),
  )
  def test_index_weights_select_heads(self, weights, expected):
    config, pool, tables = self._setup(_HEAD0_SCORES, _HEAD1_SCORES)
    # Head h of index_q reads channel h of the compressed keys.
    index_q = jnp.zeros((1, 2, 8), jnp.bfloat16)
    index_q = index_q.at[0, 0, 0].set(1.0).at[0, 1, 1].set(1.0)
    index_weights = None
    if weights is not None:
      index_weights = jnp.array([weights], jnp.float32)
    blocks = self._select(
        config, pool, tables, index_q, jnp.array([41], jnp.int32), index_weights
    )
    np.testing.assert_array_equal(blocks, [expected])

  def test_cond_dense_return_when_num_blocks_exceeds_topk(self):
    # 12 addressable blocks > topk_blocks=4, but every row has at most 4
    # completed blocks, so the dense `lax.cond` branch returns without scoring.
    config, pool, tables = self._setup([1.0] * 12)
    index_q = jnp.ones((3, 2, 8), jnp.bfloat16)
    blocks = self._select(
        config, pool, tables, index_q, jnp.array([16, 9, 0], jnp.int32)
    )
    np.testing.assert_array_equal(
        blocks, [[0, 1, 2, 3], [0, 1, -1, -1], [-1, -1, -1, -1]]
    )

  def test_out_of_range_index_pages_are_never_selected(self):
    # Pages -1 and 9 (>= 4 index pages) hold blocks 0-3 and 4-7. Their keys
    # are masked out even though the clamped gather reads real pages, so only
    # blocks 8 and 9 (page 3, within `complete = 10`) can be selected and the
    # remaining top-k slots are `-1`.
    config, pool, tables = self._setup(
        [9.0] * 8 + [1.0, 2.0, 3.0, 4.0], tables=((-1, 9, 3),)
    )
    index_q = jnp.zeros((1, 2, 8), jnp.bfloat16).at[:, :, 0].set(1.0)
    blocks = self._select(
        config, pool, tables, index_q, jnp.array([41], jnp.int32)
    )
    np.testing.assert_array_equal(blocks, [[9, 8, -1, -1]])

  def test_rope_rotates_index_q_before_scoring(self):
    # With rope_dim=2 the query `e0` at position p becomes
    # `(cos p, sin p)`. At p=40, cos < 0 < sin: blocks keyed on channel 0 get
    # ReLU-zero scores and blocks keyed on channel 1 win, unlike without RoPE.
    config, pool, tables = self._setup(
        _HEAD0_SCORES, _HEAD1_SCORES, rope_dim=2
    )
    index_q = jnp.zeros((1, 2, 8), jnp.bfloat16).at[0, :, 0].set(1.0)
    blocks = self._select(
        config, pool, tables, index_q, jnp.array([41], jnp.int32)
    )
    np.testing.assert_array_equal(blocks, [[9, 8, 7, 6]])

  def test_fused_lightning_indexer_matches_reference_set_and_padding(self):
    config = _config(
        topk_blocks=4, index_num_heads=2, index_head_dim=128, rope_dim=64
    )
    rng = np.random.default_rng(7)
    num_index_pages = 4
    blocks_per_page = 4
    pool = jnp.asarray(
        rng.normal(
            size=update.index_pool_shape(
                num_index_pages, blocks_per_page, 128
            )
        ),
        jnp.bfloat16,
    )
    tables = jnp.array([[2, 0, 3], [1, 2, 0], [0, 0, 0]], jnp.int32)
    # Req 0: q_len=1 (len 41, sparse), Req 1: q_len=4 verify (lens 38..41,
    # sparse), Req 2: inactive padded slot; 2 trailing padding token rows.
    seq_lens = jnp.array([41, 41, 0], jnp.int32)
    query_start_loc = jnp.array([0, 1, 5, 0], jnp.int32)
    distribution = jnp.array([2, 2, 2], jnp.int32)
    tokens = batch_lib.token_metadata(query_start_loc, seq_lens, 7, num_seqs=2)
    index_q = jnp.asarray(rng.normal(size=(7, 2, 128)), jnp.bfloat16)
    got = qsa.select_blocks(
        index_q,
        pool,
        seq_lens,
        query_start_loc,
        tables.reshape(-1),
        tokens,
        distribution,
        config=config,
    )
    self.assertEqual(got.shape, (7, 4))
    np.testing.assert_array_equal(got[5:], -1)
    # Compare selected sets against pure-JAX scoring using the same bf16 q_rot.
    keys = update.gather_compressed_keys(pool, tables, config=config).astype(
        jnp.float32
    )
    q_rot = update.apply_rope(
        index_q,
        jnp.maximum(tokens.query_lengths - 1, 0)[:, None],
        rope_dim=config.rope_dim,
        theta=config.rope_theta,
    ).astype(jnp.bfloat16)
    for t in range(5):
      req = int(tokens.req_ids[t])
      complete = int(tokens.query_lengths[t]) // config.compress_ratio
      dots = np.asarray(q_rot[t], np.float32) @ np.asarray(
          keys[req], np.float32
      ).T
      scores = np.maximum(dots, 0.0).sum(axis=0)
      scores[complete:] = -np.inf
      _, want_ids = jax.lax.top_k(jnp.asarray(scores), 4)
      self.assertEqual(set(np.asarray(got[t])), set(np.asarray(want_ids)))

  @parameterized.named_parameters(
      ("verify_inside_dist0", (1, 1, 4, 1), (3, 3, 4), 2, 4),
      ("verify_first", (4, 1, 1), (3, 3, 3), 0, 3),
      ("distribution_none", (1, 1), None, 2, 2),
      ("inactive_slots", (1, 1, 0), (2, 2, 2), 2, 2),
  )
  def test_fused_li_dist_stops_before_multi_token_requests(
      self, q_lens, dist, expected_unit, expected_active
  ):
    config = _config(
        topk_blocks=4, index_num_heads=2, index_head_dim=128, rope_dim=64
    )
    max_num_seqs = len(q_lens)
    qsl = jnp.concatenate(
        [jnp.zeros((1,), jnp.int32), jnp.cumsum(jnp.array(q_lens, jnp.int32))]
    )
    seq_lens = jnp.full((max_num_seqs,), 41, jnp.int32)
    num_tokens = max(1, sum(q_lens))
    tokens = batch_lib.token_metadata(
        qsl, seq_lens, num_tokens, None if dist is None else dist[2]
    )
    pool = jnp.zeros(update.index_pool_shape(4, 4, 128), jnp.bfloat16)
    tables = jnp.zeros((max_num_seqs, 3), jnp.int32)
    index_q = jnp.zeros((num_tokens, 2, 128), jnp.bfloat16)
    distribution = None if dist is None else jnp.array(dist, jnp.int32)

    def capture_dist(**kwargs):
      # Return `distribution` through row 0 so the traced cond value is concrete
      # on return.
      return jnp.zeros((num_tokens, 4), jnp.int32).at[0, :3].set(
          kwargs["distribution"]
      )

    with mock.patch.object(
        qsa.lightning_indexer_api,
        "lightning_indexer",
        side_effect=capture_dist,
    ) as mock_li:
      got = qsa.select_blocks(
          index_q,
          pool,
          seq_lens,
          qsl,
          tables.reshape(-1),
          tokens,
          distribution,
          config=config,
      )
    mock_li.assert_called_once()
    kwargs = mock_li.call_args.kwargs
    np.testing.assert_array_equal(
        got[0, :3],
        [expected_unit, expected_unit, expected_active],
    )
    self.assertTrue(kwargs["complete_blocks_only"])
    self.assertFalse(kwargs["sorted"])
    self.assertIsNone(kwargs["uniform_q_len"])
    self.assertIsNone(kwargs["indexer_weights"])
    self.assertEqual(kwargs["kv_layout"], "head_along_sublane")

  def test_non_bfloat16_index_q_uses_fallback(self):
    config = _config(
        topk_blocks=4, index_num_heads=2, index_head_dim=128, rope_dim=64
    )
    qsl = jnp.array([0, 1], jnp.int32)
    seq_lens = jnp.array([41], jnp.int32)
    tokens = batch_lib.token_metadata(qsl, seq_lens, 1, 1)
    pool = jnp.zeros(update.index_pool_shape(4, 4, 128), jnp.bfloat16)
    tables = jnp.zeros((1, 3), jnp.int32)
    index_q = jnp.zeros((1, 2, 128), jnp.float32)
    with mock.patch.object(
        qsa.lightning_indexer_api, "lightning_indexer"
    ) as mock_li:
      qsa.select_blocks(
          index_q,
          pool,
          seq_lens,
          qsl,
          tables.reshape(-1),
          tokens,
          jnp.array([1, 1, 1], jnp.int32),
          config=config,
      )
    mock_li.assert_not_called()


class ReferenceTest(absltest.TestCase):

  def test_dense_matches_causal_attention(self):
    config = _config(topk_blocks=8, num_q_heads=4, num_kv_heads=2)
    rng = np.random.default_rng(0)
    seq_lens = jnp.array([20, 35], jnp.int32)
    query_start_loc = jnp.array([0, 3, 5], jnp.int32)
    q = rng.normal(size=(6, 4, 256)).astype(np.float32)
    seq_k = rng.normal(size=(2, 36, 2, 256)).astype(np.float32)
    seq_v = rng.normal(size=(2, 36, 2, 256)).astype(np.float32)
    seq_index_k = rng.normal(size=(2, 36, 128)).astype(np.float32)
    index_q = rng.normal(size=(6, 4, 128)).astype(np.float32)
    out = reference.qsa_reference(
        jnp.asarray(q),
        jnp.asarray(index_q),
        jnp.asarray(seq_k),
        jnp.asarray(seq_v),
        jnp.asarray(seq_index_k),
        seq_lens,
        query_start_loc,
        config=config,
    )
    rows = [(0, 17), (0, 18), (0, 19), (1, 33), (1, 34)]
    for t, (req, pos) in enumerate(rows):
      k = np.repeat(seq_k[req, : pos + 1], 2, axis=1)
      v = np.repeat(seq_v[req, : pos + 1], 2, axis=1)
      logits = np.einsum("hd,lhd->hl", q[t], k) * config.sm_scale
      probs = np.exp(logits - logits.max(-1, keepdims=True))
      probs /= probs.sum(-1, keepdims=True)
      np.testing.assert_allclose(
          out[t], np.einsum("hl,lhd->hd", probs, v), rtol=1e-4, atol=1e-5
      )
    np.testing.assert_array_equal(out[5], 0)

  def test_compressed_keys_without_rope(self):
    config = _config(rope_dim=0, index_head_dim=16)
    rng = np.random.default_rng(2)
    seq_index_k = rng.normal(size=(2, 12, 16)).astype(np.float32)
    norm_weight = rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)
    got = reference.compressed_keys(
        jnp.asarray(seq_index_k),
        config=config,
        norm_weight=jnp.asarray(norm_weight),
    )
    raw = jnp.asarray(seq_index_k).astype(jnp.bfloat16).astype(jnp.float32)
    pooled = np.asarray(raw).reshape(2, 3, 4, 16).mean(axis=2)
    normed = pooled / np.sqrt(np.mean(pooled**2, -1, keepdims=True) + 1e-6)
    expected = jnp.asarray(normed * norm_weight).astype(jnp.bfloat16)
    np.testing.assert_allclose(
        got, expected.astype(jnp.float32), rtol=1e-2, atol=1e-2
    )

  def test_sparse_without_rope_selects_by_plain_dot_product(self):
    # 3 completed blocks > topk_blocks=2: block 1 has the lowest scores.
    config = _config(
        topk_blocks=2, rope_dim=0, index_num_heads=1, index_head_dim=16,
        num_q_heads=1,
    )
    rng = np.random.default_rng(3)
    seq_index_k = np.zeros((1, 13, 16), np.float32)
    seq_index_k[0, :, 0] = [4, 4, 4, 4, -4, -4, -4, -4, 4, 4, 4, 4, 4]
    seq_index_k[0, :, 1] = 1.0
    q = rng.normal(size=(1, 1, 256)).astype(np.float32)
    seq_k = rng.normal(size=(1, 13, 1, 256)).astype(np.float32)
    seq_v = rng.normal(size=(1, 13, 1, 256)).astype(np.float32)
    index_q = np.zeros((1, 1, 16), np.float32)
    index_q[0, 0, 0] = 1.0
    out = reference.qsa_reference(
        jnp.asarray(q),
        jnp.asarray(index_q),
        jnp.asarray(seq_k),
        jnp.asarray(seq_v),
        jnp.asarray(seq_index_k),
        jnp.array([13], jnp.int32),
        jnp.array([0, 1], jnp.int32),
        config=config,
    )
    # Blocks 0 and 2 (tokens 0-3, 8-11) plus the tail token 12.
    keep = np.r_[0:4, 8:13]
    logits = seq_k[0, keep, 0] @ q[0, 0] * config.sm_scale
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    np.testing.assert_allclose(
        out[0, 0], probs @ seq_v[0, keep, 0], rtol=1e-4, atol=1e-5
    )

  def test_zero_padded_query_start_loc_tail(self):
    # max_num_seqs=6 with only 2 active requests; inactive slots are zeroed.
    config = _config(topk_blocks=8, num_q_heads=4, num_kv_heads=2)
    rng = np.random.default_rng(1)
    seq_lens = jnp.array([20, 12, 0, 0, 0, 0], jnp.int32)
    query_start_loc = jnp.array([0, 3, 5, 0, 0, 0, 0], jnp.int32)
    q = rng.normal(size=(7, 4, 256)).astype(np.float32)
    seq_k = rng.normal(size=(6, 24, 2, 256)).astype(np.float32)
    seq_v = rng.normal(size=(6, 24, 2, 256)).astype(np.float32)
    seq_index_k = rng.normal(size=(6, 24, 128)).astype(np.float32)
    index_q = rng.normal(size=(7, 4, 128)).astype(np.float32)
    out = reference.qsa_reference(
        jnp.asarray(q),
        jnp.asarray(index_q),
        jnp.asarray(seq_k),
        jnp.asarray(seq_v),
        jnp.asarray(seq_index_k),
        seq_lens,
        query_start_loc,
        num_seqs=2,
        config=config,
    )
    rows = [(0, 17), (0, 18), (0, 19), (1, 10), (1, 11)]
    for t, (req, pos) in enumerate(rows):
      k = np.repeat(seq_k[req, : pos + 1], 2, axis=1)
      v = np.repeat(seq_v[req, : pos + 1], 2, axis=1)
      logits = np.einsum("hd,lhd->hl", q[t], k) * config.sm_scale
      probs = np.exp(logits - logits.max(-1, keepdims=True))
      probs /= probs.sum(-1, keepdims=True)
      np.testing.assert_allclose(
          out[t], np.einsum("hl,lhd->hd", probs, v), rtol=1e-4, atol=1e-5
      )
    np.testing.assert_array_equal(out[5:], 0)

  def test_history_shorter_than_one_block(self):
    # max_len=3 < compress_ratio=4: no block is ever complete.
    config = _config(topk_blocks=8)
    rng = np.random.default_rng(4)
    q = rng.normal(size=(3, 4, 256)).astype(np.float32)
    seq_k = rng.normal(size=(1, 3, 1, 256)).astype(np.float32)
    seq_v = rng.normal(size=(1, 3, 1, 256)).astype(np.float32)
    out = reference.qsa_reference(
        jnp.asarray(q),
        jnp.asarray(rng.normal(size=(3, 4, 128)), jnp.float32),
        jnp.asarray(seq_k),
        jnp.asarray(seq_v),
        jnp.asarray(rng.normal(size=(1, 3, 128)), jnp.float32),
        jnp.array([3], jnp.int32),
        jnp.array([0, 3], jnp.int32),
        config=config,
    )
    for pos in range(3):
      k = np.repeat(seq_k[0, : pos + 1], 4, axis=1)
      v = np.repeat(seq_v[0, : pos + 1], 4, axis=1)
      logits = np.einsum("hd,lhd->hl", q[pos], k) * config.sm_scale
      probs = np.exp(logits - logits.max(-1, keepdims=True))
      probs /= probs.sum(-1, keepdims=True)
      np.testing.assert_allclose(
          out[pos], np.einsum("hl,lhd->hd", probs, v), rtol=1e-4, atol=1e-5
      )

  def test_sparse_ties_weights_and_empty_tail(self):
    # Two indexer heads with explicit weights (1.0, 0.5) and topk_blocks=2.
    # After RMSNorm each block key is 4 * v_b, so block scores are
    # b0 (+e2): 0, b1 (-e0): ReLU 0, b2 (+e1): 2, b3 (+e0): 4, b4 (+e1): 2.
    config = _config(
        topk_blocks=2, rope_dim=0, index_num_heads=2, index_head_dim=16,
        num_q_heads=1,
    )
    block_dirs = [(2, 1.0), (0, -1.0), (1, 1.0), (0, 1.0), (1, 1.0)]
    seq_index_k = np.zeros((2, 20, 16), np.float32)
    for b, (channel, sign) in enumerate(block_dirs):
      seq_index_k[:, 4 * b : 4 * b + 4, channel] = 3.0 * sign
    index_q = np.zeros((2, 2, 16), np.float32)
    index_q[:, 0, 0] = 1.0
    index_q[:, 1, 1] = 1.0
    rng = np.random.default_rng(5)
    q = rng.normal(size=(2, 1, 256)).astype(np.float32)
    seq_k = rng.normal(size=(2, 20, 1, 256)).astype(np.float32)
    seq_v = rng.normal(size=(2, 20, 1, 256)).astype(np.float32)
    # Token 0 (length 12) and token 1 (length 20) both have empty tails.
    out = reference.qsa_reference(
        jnp.asarray(q),
        jnp.asarray(index_q),
        jnp.asarray(seq_k),
        jnp.asarray(seq_v),
        jnp.asarray(seq_index_k),
        jnp.array([12, 20], jnp.int32),
        jnp.array([0, 1, 2], jnp.int32),
        index_weights=jnp.array([[1.0, 0.5], [1.0, 0.5]], jnp.float32),
        config=config,
    )
    # Token 0 sees blocks 0-2: b2, then the ReLU-zero tie b0 / b1 goes to b0.
    # Token 1 sees blocks 0-4: b3, then the tie b2 / b4 goes to b2.
    for t, keep in ((0, np.r_[0:4, 8:12]), (1, np.r_[8:16])):
      logits = seq_k[t, keep, 0] @ q[t, 0] * config.sm_scale
      probs = np.exp(logits - logits.max())
      probs /= probs.sum()
      np.testing.assert_allclose(
          out[t, 0], probs @ seq_v[t, keep, 0], rtol=1e-4, atol=1e-5
      )

  def test_sparse_with_rope_rotates_query_at_token_position(self):
    # 5 completed blocks > topk_blocks=2, with RoPE on the leading 4 channels:
    # the query is rotated at its own position (20) and each block key at its
    # start position, so the selection follows the rotated dot products.
    config = _config(
        topk_blocks=2, rope_dim=4, index_num_heads=1, index_head_dim=8,
        num_q_heads=1,
    )
    pos, cr = 20, config.compress_ratio

    def bf16(x):
      return np.asarray(jnp.asarray(x, jnp.bfloat16).astype(jnp.float32))

    def rope(x, p):
      angles = p * np.array([1.0, 1e-2], np.float32)
      cos, sin = np.cos(angles), np.sin(angles)
      x1, x2 = x[..., :2], x[..., 2:4]
      return np.concatenate(
          [x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., 4:]], axis=-1
      )

    def select(index_k, q, use_rope):
      pooled = bf16(index_k).reshape(5, cr, 8).mean(axis=1)
      keys = pooled / np.sqrt(np.mean(pooled**2, -1, keepdims=True) + 1e-6)
      if use_rope:
        keys = rope(keys, np.arange(5)[:, None] * cr)
        q = rope(q, pos)
      scores = np.maximum(bf16(keys) @ q, 0.0)
      return sorted(np.argsort(-scores, kind="stable")[:2])

    # Pick the first seed whose selection RoPE changes, so the test shows
    # that the query and keys are actually rotated.
    for seed in range(50):
      rng = np.random.default_rng(seed)
      index_k = rng.normal(size=(pos, 8)).astype(np.float32)
      q_index = rng.normal(size=(8,)).astype(np.float32)
      if select(index_k, q_index, True) != select(index_k, q_index, False):
        break
    else:
      self.fail("No seed where RoPE changes the selection.")
    selected = select(index_k, q_index, True)
    seq_index_k = np.zeros((1, pos + 1, 8), np.float32)
    seq_index_k[0, :pos] = index_k
    q = rng.normal(size=(1, 1, 256)).astype(np.float32)
    seq_k = rng.normal(size=(1, pos + 1, 1, 256)).astype(np.float32)
    seq_v = rng.normal(size=(1, pos + 1, 1, 256)).astype(np.float32)
    out = reference.qsa_reference(
        jnp.asarray(q),
        jnp.asarray(q_index[None, None]),
        jnp.asarray(seq_k),
        jnp.asarray(seq_v),
        jnp.asarray(seq_index_k),
        jnp.array([pos + 1], jnp.int32),
        jnp.array([0, 1], jnp.int32),
        config=config,
    )
    keep = np.concatenate(
        [np.arange(b * cr, (b + 1) * cr) for b in selected] + [[pos]]
    )
    logits = seq_k[0, keep, 0] @ q[0, 0] * config.sm_scale
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    np.testing.assert_allclose(
        out[0, 0], probs @ seq_v[0, keep, 0], rtol=1e-4, atol=1e-5
    )


if __name__ == "__main__":
  absltest.main()
