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
"""Tests for the SparseCore helpers of fused_ep_moe_v2 (sc_routing.py).

Every SparseCore op is checked for bit-exact equality against the TensorCore
computation it replaces in host.py / layer.py. The SparseCore cases skip on
chips without HBM4B SparseCore streams (sc_routing.supports_hbm4b_sc); the
chunking helpers and the mode selection run everywhere, including CPU.
"""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.fused_moe import host
from tokamax._src.ops.experimental.fused_moe import sc_routing


def _skip_unless_sc(test):
  if not sc_routing.supports_hbm4b_sc():
    test.skipTest("Requires a TPU with HBM4B SparseCore support.")


def _tc_slab_tables(slab_row, scale_bits, *, n_tok, topk, token_len, scale_len,
                    pad_tail):
  """The scatter-add tables layer.py builds on the TensorCore path."""
  token_of_pair = np.repeat(np.arange(n_tok, dtype=np.int32), topk)
  gather_lo, gather_hi = host.gather_clamp_bounds(n_tok)
  tok = (
      jnp.zeros((token_len,), jnp.int32)
      .at[slab_row]
      .add(token_of_pair, mode="drop")
  )
  tok = jnp.pad(jnp.clip(tok, gather_lo, gather_hi), (0, pad_tail))
  if scale_bits is None:
    return np.asarray(tok), None
  sc = (
      jnp.zeros((scale_len,), jnp.int32)
      .at[slab_row]
      .add(jnp.repeat(scale_bits, topk), mode="drop")
  )
  return np.asarray(tok), np.asarray(sc)


def _random_slab_rows(rng, n_tok, topk, token_len, n_on, *, overflow_rows=0):
  """[n_tok * topk] slab rows: n_on distinct rows on shard, the rest off.

  Off-shard pairs sit at token_len (the rebase of an earlier shard) or, with
  overflow_rows, past it inside the scale view, where the scatter-add path
  writes but nothing reads.
  """
  p = n_tok * topk
  slab_row = np.full((p,), token_len, np.int32)
  if overflow_rows:
    slab_row += rng.integers(0, overflow_rows, size=(p,), dtype=np.int32)
  on_pairs = rng.choice(p, size=n_on, replace=False)
  slab_row[on_pairs] = rng.choice(token_len, size=n_on, replace=False)
  return slab_row


def _routing_plan(eb, me, *, ep, t_local, topk, block, e_total, shard_stride,
                  rows_by_dest, slab_scatter):
  """build_routing_tables_sharded's (pos, mirror_pos, slab_row) for `me`."""
  blocks_per_dest = (t_local * topk) // block
  my_blocks = jax.lax.dynamic_slice(
      eb, (me * blocks_per_dest, 0), (blocks_per_dest, block)
  )
  my_hist = host._block_hist(my_blocks, jnp.arange(e_total, dtype=jnp.int32))
  gathered = host.GatheredPairs(
      expert_blocks=eb,
      local_blocks=my_blocks,
      block_hist=my_hist,
      rows_by_dest=rows_by_dest,
      n_tokens=t_local * ep,
      topk=topk,
  )
  r = host.build_routing_tables_sharded(
      None,
      me,
      e_total=e_total,
      ep=ep,
      t_local=t_local,
      block=block,
      tile_m=128,
      shard_stride=shard_stride,
      gathered=gathered,
      slab_scatter=slab_scatter,
  )
  return r.pos, r.mirror_pos, r.slab_row


class SlabScatterModeTest(parameterized.TestCase):

  def test_explicit_mode_wins_over_env(self):
    with mock.patch.dict(os.environ, {host.SLAB_SCATTER_ENV_VAR: "sc"}):
      self.assertEqual(host.slab_scatter_mode("scatter"), "scatter")

  @parameterized.parameters("scatter", "sc")
  def test_none_reads_env(self, mode):
    with mock.patch.dict(os.environ, {host.SLAB_SCATTER_ENV_VAR: mode}):
      self.assertEqual(host.slab_scatter_mode(None), mode)

  def test_default_is_scatter(self):
    with mock.patch.dict(os.environ, clear=True):
      self.assertEqual(host.slab_scatter_mode(), "scatter")

  def test_unknown_mode_raises(self):
    with self.assertRaisesRegex(ValueError, "slab_scatter='bogus'"):
      host.slab_scatter_mode("bogus")
    with mock.patch.dict(os.environ, {host.SLAB_SCATTER_ENV_VAR: "bogus"}):
      with self.assertRaisesRegex(ValueError, host.SLAB_SCATTER_ENV_VAR):
        host.slab_scatter_mode(None)

  def test_existing_mode_indices_are_stable(self):
    # The torch_tpu wrapper encodes a mode as its index in this tuple.
    self.assertEqual(host.SLAB_SCATTER_MODES[:2], ("scatter", "sc"))


class ScOpsHelpersTest(parameterized.TestCase):

  def test_supports_hbm4b_sc_is_false_on_cpu(self):
    if jax.default_backend() != "cpu":
      self.skipTest("Default backend is not CPU.")
    self.assertFalse(sc_routing.supports_hbm4b_sc())
    self.assertFalse(sc_routing.can_sc_route_slab_rows(128))

  @parameterized.parameters(1, 16, 640, 81920, 1310720)
  def test_sc_chunk_and_steps_covers_total(self, total):
    chunk, padded, steps = sc_routing._sc_chunk_and_steps(total, 32, 16)
    self.assertEqual(chunk % 16, 0)
    self.assertLessEqual(chunk, sc_routing._SC_MAX_CHUNK)
    self.assertGreaterEqual(padded, total)
    self.assertEqual(padded, 32 * chunk * steps)

  @parameterized.product(n_tok=(1, 16, 512, 8192, 131072), topk=(4, 8, 10))
  def test_sc_tok_chunk_and_steps_covers_tokens(self, n_tok, topk):
    tok_chunk, n_tok_pad, steps = sc_routing._sc_tok_chunk_and_steps(
        n_tok, topk, 32, 16
    )
    self.assertEqual(tok_chunk % 16, 0)
    self.assertEqual((tok_chunk * topk) % 16, 0)
    self.assertGreaterEqual(n_tok_pad, n_tok)
    self.assertEqual(n_tok_pad, 32 * tok_chunk * steps)

  def test_sc_chunk_and_steps_exact_boundary(self):
    # 513 / 32 = 16.03 -> per_subcore=17 -> rounds up to 32 (not 16).
    chunk, padded, steps = sc_routing._sc_chunk_and_steps(513, 32, 16)
    self.assertEqual((chunk, padded, steps), (32, 1024, 1))

  def test_sc_tok_chunk_and_steps_exact_boundary(self):
    # topk=8, num_lanes=16 -> max_groups=2 -> max_tok_chunk=32 (not 16).
    self.assertEqual(
        sc_routing._sc_tok_chunk_and_steps(1024, 8, 32, 16), (32, 1024, 1)
    )
    # 513 / 32 = 16.03 -> per_subcore=17 -> rounds up to 32 (not 16).
    self.assertEqual(
        sc_routing._sc_tok_chunk_and_steps(513, 8, 32, 16), (32, 1024, 1)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="sc_requested_but_unsupported",
          supports_sc=False,
          slab_scatter="sc",
          t_local=2048,
      ),
      dict(
          testcase_name="scatter_requested_with_sc_supported",
          supports_sc=True,
          slab_scatter="scatter",
          t_local=2048,
      ),
      dict(
          testcase_name="sc_below_thresholds",
          supports_sc=True,
          slab_scatter="sc",
          t_local=64,
      ),
  )
  def test_sharded_routing_sc_dispatch_guards(
      self, supports_sc, slab_scatter, t_local
  ):
    ep, g_local, topk = 2, 4, 8
    e_total = ep * g_local
    block = host.routing_block(t_local, topk)
    n_blocks = ep * t_local * topk // block
    eb = jnp.zeros((n_blocks, block), jnp.int32)
    rows = jnp.zeros((ep, e_total), jnp.int32)
    gathered = host.GatheredPairs(
        expert_blocks=eb,
        local_blocks=eb[: t_local * topk // block],
        block_hist=jnp.zeros((t_local * topk // block, e_total), jnp.int32),
        rows_by_dest=rows,
        n_tokens=ep * t_local,
        topk=topk,
    )
    stride = host.ragged_stride_bound(ep * t_local, topk, e_total, 128)
    with (
        mock.patch.object(
            sc_routing, "supports_hbm4b_sc", return_value=supports_sc
        ),
        mock.patch.object(
            sc_routing, "can_sc_route_slab_rows", return_value=supports_sc
        ),
        mock.patch.object(sc_routing, "sc_lookup_pair_tables") as m_lookup,
        mock.patch.object(sc_routing, "sc_local_block_hist") as m_hist,
        mock.patch.object(
            sc_routing, "sc_slab_rows_from_block_base"
        ) as m_slab,
    ):
      host.build_routing_tables_sharded(
          None,
          jnp.int32(0),
          e_total=e_total,
          ep=ep,
          t_local=t_local,
          block=block,
          tile_m=128,
          shard_stride=stride,
          gathered=gathered,
          slab_scatter=slab_scatter,
      )
      m_lookup.assert_not_called()
      m_hist.assert_not_called()
      m_slab.assert_not_called()

  def test_routing_falls_back_to_tensorcore_without_sc(self):
    # Where SparseCore is unavailable "sc" must build the scatter tables.
    if sc_routing.supports_hbm4b_sc():
      self.skipTest("Covered by the bit-exact SparseCore tests.")
    rng = np.random.default_rng(3)
    ep, t_local, g_local, topk = 4, 64, 8, 8
    e_total, block = ep * g_local, host.routing_block(t_local, topk)
    eb = jnp.asarray(
        rng.integers(0, e_total, size=(ep * t_local * topk // block, block)),
        jnp.int32,
    )
    rows = jnp.asarray(
        rng.integers(0, t_local * topk, size=(ep, e_total)), jnp.int32
    )
    kw = dict(
        ep=ep, t_local=t_local, topk=topk, block=block, e_total=e_total,
        shard_stride=host.ragged_stride_bound(ep * t_local, topk, e_total, 128),
        rows_by_dest=rows,
    )
    for got, want in zip(
        _routing_plan(eb, 1, slab_scatter="sc", **kw),
        _routing_plan(eb, 1, slab_scatter="scatter", **kw),
    ):
      np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


class ScOpsTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_sc(self)

  @parameterized.parameters(
      ((64, 128), (64, 10)),
      ((10245, 128), (8192, 10)),  # Qwen3.8-Max prefill, t_local = 8192.
      ((37, 128), (3, 7)),  # Not a multiple of the subcore chunk.
  )
  def test_gather_scales_matches_xla_gather(self, scales_shape, idx_shape):
    rng = np.random.default_rng(7)
    scales = jnp.asarray(rng.uniform(0.1, 2.0, size=scales_shape), jnp.float32)
    tile_m = scales_shape[1]
    scl = jnp.asarray(
        rng.integers(0, scales.size, size=idx_shape), jnp.int32
    )
    want = jax.jit(
        lambda s, p: s[jnp.right_shift(p, tile_m.bit_length() - 1),
                       p & (tile_m - 1)]
    )(scales, scl)
    got = jax.jit(sc_routing.sc_gather_scales)(scales, scl)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

  @parameterized.product(
      shape=(
          # (n_tok, topk, token_len, n_on, scale_len)
          (512, 10, 4096, 320, 4224),
          (64, 8, 1280, 64, 1408),  # Decode-sized.
          (131072, 10, 1311360, 81920, 1311360),  # P1 prefill, EP16.
      ),
      quantized=(True, False),
  )
  def test_build_slab_tables_matches_scatter(self, shape, quantized):
    n_tok, topk, token_len, n_on, scale_len = shape
    rng = np.random.default_rng(11)
    pad_tail = 128
    slab_row = _random_slab_rows(
        rng, n_tok, topk, token_len, n_on, overflow_rows=scale_len - token_len
    )
    scale_bits = (
        rng.uniform(0.1, 10.0, size=(n_tok,)).astype(np.float32).view(np.int32)
        if quantized
        else None
    )
    want_tok, want_sc = _tc_slab_tables(
        slab_row, scale_bits, n_tok=n_tok, topk=topk, token_len=token_len,
        scale_len=scale_len, pad_tail=pad_tail,
    )
    gather_lo, gather_hi = host.gather_clamp_bounds(n_tok)
    fn = lambda sr, sb: sc_routing.sc_build_slab_tables(
        sr,
        sb,
        n_tok=n_tok,
        topk=topk,
        token_len=token_len,
        scale_len=scale_len if quantized else None,
        tok_pad_tail=pad_tail,
        gather_lo=gather_lo,
        gather_hi=gather_hi,
    )
    sb_in = None if scale_bits is None else jnp.asarray(scale_bits)
    got_tok, got_sc = jax.jit(fn)(jnp.asarray(slab_row), sb_in)
    np.testing.assert_array_equal(np.asarray(got_tok), want_tok)
    if not quantized:
      self.assertIsNone(got_sc)
      return
    got_sc = np.asarray(got_sc)
    # Every row the kernel reads is identical. The scatter-add path also
    # accumulates off-shard scales into the rows past token_len, which the
    # kernel never reads; the SparseCore path leaves them zero.
    np.testing.assert_array_equal(got_sc[:token_len], want_sc[:token_len])
    np.testing.assert_array_equal(got_sc[token_len:], 0)

  @parameterized.named_parameters(
      # Above both host.py thresholds: the SparseCore plan runs.
      dict(testcase_name="p1_prefill_ep16", ep=16, t_local=8192, g_local=32),
      dict(testcase_name="prefill_ep8", ep=8, t_local=4096, g_local=8),
      # Below them: "sc" keeps the TensorCore plan.
      dict(testcase_name="d1_decode_ep32", ep=32, t_local=512, g_local=16),
      dict(testcase_name="decode_ep32_t64", ep=32, t_local=64, g_local=16),
  )
  def test_routing_plan_matches_scatter(self, ep, t_local, g_local):
    topk = 10 if ep >= 16 else 8
    e_total = ep * g_local
    block = host.routing_block(t_local, topk)
    n_blocks = ep * t_local * topk // block
    rng = np.random.default_rng(42)
    eb = jnp.asarray(
        rng.integers(0, e_total, size=(n_blocks, block)), jnp.int32
    )
    rows_by_dest = jnp.asarray(
        rng.integers(0, t_local * topk // ep + 10, size=(ep, e_total)),
        jnp.int32,
    )
    kw = dict(
        ep=ep, t_local=t_local, topk=topk, block=block, e_total=e_total,
        shard_stride=host.ragged_stride_bound(ep * t_local, topk, e_total, 128),
        rows_by_dest=rows_by_dest,
    )
    tc = jax.jit(lambda e, m: _routing_plan(e, m, slab_scatter="scatter", **kw))
    sc = jax.jit(lambda e, m: _routing_plan(e, m, slab_scatter="sc", **kw))
    for me in (0, ep // 2, ep - 1):
      me = jnp.int32(me)
      for got, want in zip(sc(eb, me), tc(eb, me)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

  @parameterized.named_parameters(
      dict(testcase_name="g_local_below_lanes", ep=4, t_local=16, g_local=8,
           topk=8),
      dict(testcase_name="g_local_not_lane_multiple", ep=3, t_local=16,
           g_local=20, topk=4),
      dict(testcase_name="n_blocks_not_subcore_multiple", ep=8, t_local=32,
           g_local=32, topk=10),
  )
  def test_slab_row_kernels_edge_cases(self, ep, t_local, g_local, topk):
    # The kernels directly, below host.py's thresholds, against the windowed
    # TensorCore passes: small and ragged blocks, local expert counts that are
    # not lane multiples, and runs that collide on the first local expert.
    rng = np.random.default_rng(7)
    e_total = ep * g_local
    block = host.routing_block(t_local, topk)
    blocks_per_dest = (t_local * topk) // block
    n_blocks = ep * blocks_per_dest
    shard_stride = host.ragged_stride_bound(ep * t_local, topk, e_total, 128)
    sentinel = host.off_shard_slab_row(shard_stride, ep)
    if not sc_routing.can_sc_route_slab_rows(block):
      self.skipTest(f"block={block} is not a SparseCore lane multiple.")
    for me in (0, 1, ep - 1):
      first = me * g_local
      eb_np = rng.integers(0, e_total, size=(n_blocks, block), dtype=np.int32)
      eb_np[0, :8] = first
      eb_np[0, 8:16] = (first + g_local + 3) % e_total
      eb_np[-1, ::3] = first
      eb = jnp.asarray(eb_np)
      first_dev = jnp.int32(first)
      my_exp = jnp.arange(first, first + g_local, dtype=jnp.int32)

      got_hist = jax.jit(
          lambda e, f: sc_routing.sc_local_block_hist(e, f, g_local=g_local)
      )(eb, first_dev)
      np.testing.assert_array_equal(
          np.asarray(got_hist), np.asarray(host._block_hist(eb, my_exp))
      )

      block_base = jnp.asarray(
          rng.integers(0, 1000, size=(n_blocks, g_local)), jnp.int32
      )
      got_rows = jax.jit(
          lambda e, b, f: sc_routing.sc_slab_rows_from_block_base(
              e, b, f, g_local=g_local, sentinel=sentinel
          )
      )(eb, block_base, first_dev)
      window = host.rank_window(block, blocks_per_dest * block)
      win_hist = host._window_hist(eb, my_exp, window)
      row_table = host._window_table(block_base, win_hist)
      on_me = (eb >= first) & (eb < first + g_local)
      my_row = host._lookup_per_sub_pair(
          row_table, eb, my_exp, window
      ) + host._rank_within_window(eb, window)
      want_rows = jnp.where(on_me, my_row, jnp.int32(sentinel)).reshape(-1)
      np.testing.assert_array_equal(np.asarray(got_rows), np.asarray(want_rows))

  def test_lookup_pair_tables_matches_one_hot_lookup(self):
    rng = np.random.default_rng(5)
    t_local, topk, e_total = 8192, 10, 512
    block = host.routing_block(t_local, topk)
    blocks_per_dest = t_local * topk // block
    my_blocks = jnp.asarray(
        rng.integers(0, e_total, size=(blocks_per_dest, block)), jnp.int32
    )
    pos_table, mirror_table = (
        jnp.asarray(
            rng.integers(0, 10000, size=(blocks_per_dest, e_total)), jnp.int32
        )
        for _ in range(2)
    )
    my_rank = host._rank_within_block(my_blocks, block)
    bins = jnp.arange(e_total, dtype=jnp.int32)
    want_a = host._lookup_per_pair(pos_table, my_blocks, bins) + my_rank
    want_b = host._lookup_per_pair(mirror_table, my_blocks, bins) + my_rank
    got_a, got_b = jax.jit(
        lambda b, ta, tb, r: sc_routing.sc_lookup_pair_tables(
            b, ta, tb, r, block=block, e_total=e_total
        )
    )(my_blocks, pos_table, mirror_table, my_rank)
    np.testing.assert_array_equal(
        np.asarray(got_a), np.asarray(want_a).reshape(-1)
    )
    np.testing.assert_array_equal(
        np.asarray(got_b), np.asarray(want_b).reshape(-1)
    )

  def test_lookup_pair_tables_rejects_non_power_of_two_block(self):
    with self.assertRaisesRegex(ValueError, "power of two"):
      sc_routing.sc_lookup_pair_tables(
          jnp.zeros((2, 96), jnp.int32),
          jnp.zeros((2, 8), jnp.int32),
          jnp.zeros((2, 8), jnp.int32),
          jnp.zeros((2, 96), jnp.int32),
          block=96,
          e_total=8,
      )


if __name__ == "__main__":
  absltest.main()
