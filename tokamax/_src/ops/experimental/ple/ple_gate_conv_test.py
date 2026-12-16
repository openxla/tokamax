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
"""Unit and TPU tests for the fused PLE post-projection Pallas kernel."""

# pylint: disable=invalid-name

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src import jaxtyping as tokamax_jaxtyping
from tokamax._src.ops.experimental import ple
from tokamax._src.ops.experimental.ple import ple_gate_conv
from tokamax._src.ops.experimental.ple import test_utils

_S = 4
_D = 2560
_K = 4
_W = 9
_EOS = 248044


def _ple_gate_conv_reference(
    key_raw,
    value,
    hidden_states,
    conv_windows,
    query_start_loc,
    w_norm_key,
    w_norm_query,
    w_norm_conv,
    w_conv,
    *,
    rms_norm_eps=1e-6,
) -> tuple[np.ndarray, np.ndarray]:
  """Independent sequential float64 NumPy oracle for ple_gate_conv."""
  f64 = lambda x: np.asarray(x.astype(jnp.float32), dtype=np.float64)
  k, v, h, win = map(f64, (key_raw, value, hidden_states, conv_windows))
  w_nk, w_nq, w_nc, w_conv = map(
      f64, (w_norm_key, w_norm_query, w_norm_conv, w_conv)
  )
  qsl = np.asarray(query_start_loc)
  T, SD = h.shape
  S, D = w_nk.shape
  R, W, _ = win.shape
  _, K = w_conv.shape
  dilation = W // (K - 1)
  sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))

  def gemma_rms_norm(x, w):
    x = x.reshape(T, S, D)
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + rms_norm_eps)
    return (x / rms * (1.0 + w)).reshape(T, SD)

  gate = np.sum(
      (gemma_rms_norm(k, w_nk) * gemma_rms_norm(h, w_nq)).reshape(T, S, D), -1
  ) / np.sqrt(D)
  gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
  gated = (sigmoid(gate)[..., None] * v[:, None, :]).reshape(T, SD)
  conv_in = gemma_rms_norm(gated, w_nc)

  out = h + gated
  new_win = win.copy()
  for r in range(R):
    start, end = int(qsl[r]), int(qsl[r + 1])
    seq = np.concatenate([win[r], conv_in[start:end]], axis=0)
    for p in range(end - start):
      conv = sum(seq[p + j * dilation] * w_conv[:, j] for j in range(K))
      out[start + p] += conv * sigmoid(conv)
    new_win[r] = seq[-W:]
  return out, new_win


def _random_inputs(
    lens, *, S=_S, D=_D, K=_K, dilation=3, dtype=jnp.bfloat16, seed=0
):
  T, R, SD, W = sum(lens), len(lens), S * D, (K - 1) * dilation
  qsl = jnp.asarray([0, *np.cumsum(lens)], dtype=jnp.int32)
  keys = jax.random.split(jax.random.key(seed), 8)
  normal = lambda i, shape, scale=1.0: (
      jax.random.normal(keys[i], shape, jnp.float32) * scale
  ).astype(dtype)
  return (
      normal(0, (T, SD)),
      normal(1, (T, D)),
      normal(2, (T, SD)),
      normal(3, (R, W, SD)),
      qsl,
      normal(4, (S, D), 0.1),
      normal(5, (S, D), 0.1),
      normal(6, (S, D), 0.1),
      normal(7, (SD, K), 0.25),
  )


def _pooled(
    args,
    *,
    has_history=None,
    pages_per_block=1,
    conv_dilation=3,
    rms_norm_offset=1.0,
    **kwargs,
):
  """Runs the kernel on scattered fp8 pool blocks with random untouched bits."""
  key, value, hidden, windows, qsl, *weights = args
  R, W, SD = windows.shape
  S = weights[0].shape[0]
  T = key.shape[0]
  block_ids = jnp.arange(R, dtype=jnp.int32) * 2 + 1
  if has_history is None:
    has_history = jnp.ones(R, bool)
  ids = jax.random.randint(jax.random.key(3), (T,), 0, 248320, jnp.int32)
  ctx = jax.random.randint(jax.random.key(4), (R, 2), 0, 248320, jnp.int32)
  min_rows = SD * 32 // 1024 + 16
  block_rows = max(
      400,
      ((min_rows + pages_per_block - 1) // pages_per_block) * pages_per_block,
  )
  bits = jax.random.bits(
      jax.random.key(1), (2 * R + 1, block_rows, 1, 4, 256), jnp.uint8
  )
  pool = jax.lax.bitcast_convert_type(bits, jnp.float8_e4m3fn)
  pool = test_utils.windows_to_pool(pool, block_ids, windows, ctx)
  weights = ple_gate_conv.GateConvWeights.prepare(
      *weights, rms_norm_offset=rms_norm_offset
  )
  pages = pool.reshape(-1, pool.shape[1] // pages_per_block, *pool.shape[2:])
  out, new_pages = ple.ple_gate_conv_pallas(
      key,
      value,
      hidden,
      ids,
      pages,
      block_ids,
      has_history,
      qsl,
      weights,
      eos_token_id=_EOS,
      num_streams=S,
      conv_dilation=conv_dilation,
      pages_per_block=pages_per_block,
      **kwargs,
  )
  new_pool = new_pages.reshape(pool.shape)
  new_windows = test_utils.pool_to_windows(new_pool, block_ids, SD, window=W)
  new_ctx = ple_gate_conv.pool_to_context(new_pool, block_ids, SD)
  # Last 2 tokens of (old context or EOS, chunk); unchanged for empty chunks.
  q, chunk_ids = np.asarray(qsl), np.asarray(ids)
  old = np.where(np.asarray(has_history)[:, None], np.asarray(ctx), _EOS)
  want_ctx = np.stack([
      np.concatenate([old[r], chunk_ids[q[r] : q[r + 1]]])[-2:]
      if q[r + 1] > q[r]
      else np.asarray(ctx)[r]
      for r in range(R)
  ])
  return out, new_windows, new_ctx, want_ctx, pool, new_pool


def _assert_multislot_checkpoints_match(
    args,
    windows,
    ids,
    ctx,
    has_history,
    out,
    new_pool,
    write_ids,
    ckpt_ids,
    ckpt_offs,
) -> set[int]:
  """Checks output, primary writes, and every active checkpoint slot."""
  key, value, hidden, _, qsl, *raw_weights = args
  R, _, SD = windows.shape
  C = ckpt_ids.shape[1]
  q = np.asarray(qsl)
  lens = np.diff(q)
  ref_args = list(args)
  ref_args[3] = windows
  want_out, want_final_win = ple.ple_gate_conv_jax(*ref_args)
  np.testing.assert_allclose(
      np.asarray(out.astype(jnp.float32)),
      np.asarray(want_out.astype(jnp.float32)),
      rtol=2e-2,
      atol=2e-2,
  )
  old = np.where(np.asarray(has_history)[:, None], np.asarray(ctx), _EOS)
  ids_np = np.asarray(ids)
  written_blocks: set[int] = set()

  def check_block(block, want_win, taken_len, r):
    written_blocks.add(block)
    b = jnp.array([block], jnp.int32)
    got_w = test_utils.pool_to_windows(new_pool, b, SD)[0]
    got_c = ple_gate_conv.pool_to_context(new_pool, b, SD)[0]
    want_c = np.concatenate([old[r], ids_np[q[r] : q[r] + taken_len]])[-2:]
    np.testing.assert_allclose(
        np.asarray(got_w, np.float32),
        np.asarray(want_win, np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    np.testing.assert_array_equal(np.asarray(got_c), want_c)

  for r in range(R):
    if write_ids[r] >= 0 and lens[r] > 0:
      check_block(int(write_ids[r]), want_final_win[r], int(lens[r]), r)

  for c in range(C):
    offs_c = [
        int(ckpt_offs[r, c]) if ckpt_ids[r, c] >= 0 and lens[r] > 0 else 0
        for r in range(R)
    ]
    active_reqs = [r for r in range(R) if ckpt_ids[r, c] >= 0 and lens[r] > 0]
    if not active_reqs:
      continue
    taken = np.concatenate(
        [np.arange(q[r], q[r] + offs_c[r]) for r in range(R)]
    ).astype(np.int32)
    _, want_ckpt_win = ple.ple_gate_conv_jax(
        key[taken],
        value[taken],
        hidden[taken],
        windows,
        jnp.asarray([0, *np.cumsum(offs_c)], jnp.int32),
        *raw_weights,
    )
    for r in active_reqs:
      check_block(int(ckpt_ids[r, c]), want_ckpt_win[r], offs_c[r], r)

  return written_blocks


def _bits(x):
  return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


def _poison_vmem():
  """Fills 16 MiB of VMEM with NaNs.

  mosaic_tpu.poison_tpu_memory also poisons SMEM one scalar store at a time,
  which takes minutes to trace for a 1 MiB SMEM. The kernel only stages DMA'd
  metadata in SMEM, so VMEM is what matters here.
  """

  def kernel(_, out_ref, scratch_ref):
    scratch_ref[...] = jnp.full_like(scratch_ref, jnp.nan)
    out_ref[...] = jnp.zeros_like(out_ref)

  pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
      scratch_shapes=[pltpu.VMEM((16 * 1024 * 1024 // 512, 128), jnp.float32)],
  )(jnp.zeros((8, 128), jnp.float32)).block_until_ready()


class PleGateConvTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Pallas Mosaic TPU kernels require a TPU backend.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("Only supported on TPU generation 7+.")

  @parameterized.parameters(
      # Empty request 0, request 2 spans both tiles.
      ([0, 0, 5, 70, 128], 64, [(1, 3, False), (2, 4, False)]),
      # Only a tile made entirely of qlen == 1 requests is decode.
      ([*range(33), 64], 32, [(0, 32, True), (32, 33, False)]),
  )
  def test_tile_requests(self, qsl, tile_tokens, want):
    tile_requests = jax.jit(ple_gate_conv._tile_requests, static_argnums=2)
    qsl = jnp.asarray(qsl, jnp.int32)
    for t_i, (first, end, is_decode) in enumerate(want):
      got = tile_requests(qsl, t_i * tile_tokens, tile_tokens)
      self.assertEqual(
          tuple(map(int, got[:2])) + (bool(got[2]),), (first, end, is_decode)
      )

  def test_ple_gate_conv_jax_against_float64_oracle(self):
    args = _random_inputs([0, 1, 5, 13], D=128, dtype=jnp.float32, seed=303)
    out_f32, win_f32 = ple.ple_gate_conv_jax(*args)
    with jax.enable_x64():
      out_f64, win_f64 = ple.ple_gate_conv_jax(*(
          x.astype(jnp.float64) if x.dtype == jnp.float32 else x for x in args
      ))
    out_seq, win_seq = _ple_gate_conv_reference(*args)
    np.testing.assert_allclose(out_f32, out_f64, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(win_f32, win_f64, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_f32, out_seq, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(win_f32, win_seq, rtol=1e-5, atol=1e-5)

  def test_input_validation_raises_value_and_not_implemented_errors(self):
    lens = [16, 16]
    key, value, hidden, _, qsl, *weights = _random_inputs(lens)
    T, SD = key.shape
    pool = jnp.zeros((3, 400, 1, 4, 256), jnp.float8_e4m3fn)
    ids, hist = jnp.array([1, 2], jnp.int32), jnp.ones(2, bool)
    tokens = jnp.zeros(T, jnp.int32)
    prepared = ple_gate_conv.GateConvWeights.prepare(*weights)
    good: list[Any] = [
        key,
        value,
        hidden,
        tokens,
        pool,
        ids,
        hist,
        qsl,
        prepared,
    ]

    def call(i=None, x=None, **kwargs):
      args = list(good)
      if i is not None:
        args[i] = x
      with tokamax_jaxtyping.disable_jaxtyping():
        return ple.ple_gate_conv_pallas(*args, eos_token_id=_EOS, **kwargs)

    with self.assertRaisesRegex(ValueError, "value must have shape"):
      call(1, jnp.zeros((T, 128), jnp.bfloat16))
    with self.assertRaisesRegex(ValueError, "input_ids must have shape"):
      call(3, jnp.zeros(T + 1, jnp.int32))
    with self.assertRaisesRegex(ValueError, "has_history must have shape"):
      call(6, jnp.ones(3, bool))
    with self.assertRaisesRegex(ValueError, "query_start_loc must have shape"):
      call(7, jnp.array([0, 32], jnp.int32))
    with self.assertRaisesRegex(ValueError, "w_conv must have shape"):
      w_nk, w_nq, w_nc, _ = weights
      ple_gate_conv.GateConvWeights.prepare(
          w_nk, w_nq, w_nc, jnp.zeros((SD - 1, _K), jnp.bfloat16)
      )
    with self.assertRaisesRegex(NotImplementedError, "multiple of 128 lanes"):
      norm = jnp.zeros((_S, 64), jnp.bfloat16)
      ple_gate_conv.GateConvWeights.prepare(
          norm, norm, norm, jnp.zeros((_S * 64, _K), jnp.bfloat16)
      )
    with self.assertRaisesRegex(ValueError, "tile_tokens=24"):
      call(tile_tokens=24)
    with self.assertRaisesRegex(ValueError, "pages_per_block=2 must divide"):
      call(pages_per_block=2)
    with self.assertRaisesRegex(NotImplementedError, "Only bf16"):
      call(0, key.astype(jnp.float32))
    with self.assertRaisesRegex(NotImplementedError, "pool blocks"):
      call(4, jnp.zeros((3, 320, 1, 4, 256), jnp.float8_e4m3fn))
    with self.assertRaisesRegex(ValueError, "write_block_ids must have shape"):
      call(write_block_ids=jnp.zeros(3, jnp.int32))
    with self.assertRaisesRegex(ValueError, "Pass both"):
      call(checkpoint_block_ids=jnp.zeros(2, jnp.int32))
    with self.assertRaisesRegex(ValueError, "same shape"):
      call(
          checkpoint_block_ids=jnp.zeros((2, 2), jnp.int32),
          checkpoint_offsets=jnp.zeros(2, jnp.int32),
      )
    with self.assertRaisesRegex(ValueError, "checkpoint_block_ids must have"):
      call(
          checkpoint_block_ids=jnp.zeros((2, 0), jnp.int32),
          checkpoint_offsets=jnp.zeros((2, 0), jnp.int32),
      )
    with self.assertRaisesRegex(ValueError, "conv_dilation=0"):
      call(conv_dilation=0)
    with self.assertRaisesRegex(ValueError, "taps=1"):
      w_nk, w_nq, w_nc, _ = weights
      bad_w = ple_gate_conv.GateConvWeights.prepare(
          w_nk, w_nq, w_nc, jnp.zeros((SD, 1), jnp.bfloat16)
      )
      call(8, bad_w)

  def test_pool_layout_round_trip_is_exact(self):
    # Window values round-trip exactly. (bf16 NaN payloads and subnormals pass
    # through vregs and canonicalize, as in any bf16 math the conv does.)
    windows = jax.random.normal(jax.random.key(2), (4, _W, 4 * 256)) * 1e3
    windows = windows.astype(jnp.bfloat16)
    pool = jnp.zeros((6, 40, 1, 4, 256), jnp.float8_e4m3fn)
    ids = jnp.array([5, 0, 3, 2])
    ctx = jnp.array([[_EOS, 5], [7, 0x01020304], [255, 1], [0, 248319]])
    pool = test_utils.windows_to_pool(pool, ids, windows, ctx)
    back = test_utils.pool_to_windows(pool, ids, 4 * 256)
    np.testing.assert_array_equal(np.asarray(back), np.asarray(windows))
    back_ctx = ple_gate_conv.pool_to_context(pool, ids, 4 * 256)
    np.testing.assert_array_equal(np.asarray(back_ctx), np.asarray(ctx))

  @parameterized.named_parameters(
      ("ragged_with_empty_requests", [0, 1, 2, 3, 7, 11, 17, 23], 32),
      ("decode", [1] * 64, 64),
      ("multi_tile_prefill", [0, 5, 59, 64], 64),
      ("short_requests_across_tiles", [40, 1, 2, 0, 21], 16),
      ("prefill_t512_r16", [32] * 16, 64),
      ("prefill_t512_r16_bt128", [32] * 16, 128),
      ("default_tile", [3, 13], None),
      # The default tile divides T: 16 here.
      ("default_tile_t80", [30, 50], None),
      # A tile that is not a multiple of the 2-frame norm chunk.
      ("tile_48", [5, 40, 51], 48),
      # An empty request keeps an all-single-token tile off the decode path.
      ("decode_with_empty_request", [1] * 15 + [0] + [1] * 17, 32),
      # Production extremes: max decode batch, chunked prefill mixed with
      # decode, and one long prefill.
      ("decode_r512", [1] * 512, 64),
      ("chunked_prefill_with_decode", [1] * 60 + [700, 1300, 52], 64),
      ("prefill_t8192_r1", [8192], 64),
      # The 321-row window and context span both 200-row pages of a block.
      ("two_pages_per_block", [0, 5, 59, 64], 64, 2),
  )
  def test_ple_gate_conv_tpu(self, lens, tile_tokens, pages_per_block=1):
    args = _random_inputs(lens, seed=606 + len(lens))
    # Requests 1, 4, 7, ... start fresh: they must read a zero window.
    has_history = jnp.arange(len(lens)) % 3 != 1
    windows = jnp.where(has_history[:, None, None], args[3], 0)

    ref_args = list(args)
    ref_args[3] = windows
    expected_out, expected_win = ple.ple_gate_conv_jax(*ref_args)
    actual_out, actual_win, actual_ctx, want_ctx, pool, new_pool = _pooled(
        args,
        has_history=has_history,
        tile_tokens=tile_tokens,
        pages_per_block=pages_per_block,
    )
    np.testing.assert_array_equal(np.asarray(actual_ctx), want_ctx)

    tol = 2e-2
    np.testing.assert_allclose(
        np.asarray(actual_out.astype(jnp.float32)),
        np.asarray(expected_out.astype(jnp.float32)),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(
        np.asarray(actual_win.astype(jnp.float32)),
        np.asarray(expected_win.astype(jnp.float32)),
        rtol=tol,
        atol=tol,
    )
    # Every byte outside the rewritten windows survives: other blocks, the
    # blocks' tails, and the windows of empty requests.
    written = 2 * np.flatnonzero(np.asarray(lens) > 0) + 1
    rows = _S * _D * 32 // 1024 + 1  # Window and context rows.
    keep = np.ones(new_pool.shape[:2], bool)
    keep[written, :rows] = False
    np.testing.assert_array_equal(_bits(new_pool)[keep], _bits(pool)[keep])

  @parameterized.named_parameters(
      ("ragged", [0, 1, 2, 3, 7, 11, 17, 23], 32),
      ("decode", [1] * 32, 32),
  )
  def test_checkpoints_match_truncated_chunks_tpu(self, lens, tile_tokens):
    # Request r's checkpoint holds the state after its first offsets[r]
    # tokens: the state a chunk of just those tokens would leave.
    args = _random_inputs(lens, seed=707)
    key, value, hidden, windows, qsl, *raw_weights = args
    R, SD = len(lens), _S * _D
    offsets = np.asarray([min(n, k) for n, k in zip(lens, [0, 1, 9] * R)])
    has_history = jnp.arange(R) % 3 != 1
    windows = jnp.where(has_history[:, None, None], windows, 0)
    block_ids = jnp.arange(R, dtype=jnp.int32) * 3 + 1
    checkpoint_ids = jnp.where(jnp.arange(R) % 4 == 3, -1, block_ids + 1)
    ids = jax.random.randint(jax.random.key(3), (sum(lens),), 0, 248320)
    ctx = jax.random.randint(jax.random.key(4), (R, 2), 0, 248320)
    pool = jnp.zeros((3 * R + 1, 400, 1, 4, 256), jnp.float8_e4m3fn)
    pool = test_utils.windows_to_pool(pool, block_ids, windows, ctx)
    _, new_pool = ple.ple_gate_conv_pallas(
        key,
        value,
        hidden,
        ids.astype(jnp.int32),
        pool,
        block_ids,
        has_history,
        qsl,
        ple_gate_conv.GateConvWeights.prepare(*raw_weights),
        eos_token_id=_EOS,
        tile_tokens=tile_tokens,
        checkpoint_block_ids=checkpoint_ids,
        checkpoint_offsets=jnp.asarray(offsets, jnp.int32),
    )

    q = np.asarray(qsl)
    taken = np.concatenate(
        [np.arange(q[r], q[r] + offsets[r]) for r in range(R)]
    )
    taken = taken.astype(np.int32)
    _, want_windows = ple.ple_gate_conv_jax(
        key[taken],
        value[taken],
        hidden[taken],
        windows,
        jnp.asarray([0, *np.cumsum(offsets)], jnp.int32),
        *raw_weights,
    )
    old = np.where(np.asarray(has_history)[:, None], np.asarray(ctx), _EOS)
    want_ctx = np.stack([
        np.concatenate([old[r], np.asarray(ids)[q[r] : q[r] + offsets[r]]])[-2:]
        for r in range(R)
    ])
    written = np.flatnonzero(
        (np.asarray(checkpoint_ids) >= 0) & (q[1:] > q[:-1])
    )
    got_windows = test_utils.pool_to_windows(
        new_pool, checkpoint_ids[written], SD
    )
    got_ctx = ple_gate_conv.pool_to_context(
        new_pool, checkpoint_ids[written], SD
    )
    np.testing.assert_allclose(
        np.asarray(got_windows, np.float32),
        np.asarray(want_windows[written], np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    np.testing.assert_array_equal(np.asarray(got_ctx), want_ctx[written])
    # Requests without a checkpoint block, or without tokens, write nothing.
    skipped = np.setdiff1d(np.arange(R), written)
    skipped_blocks = np.asarray(block_ids)[skipped] + 1
    np.testing.assert_array_equal(
        _bits(new_pool)[skipped_blocks], _bits(pool)[skipped_blocks]
    )

  @parameterized.named_parameters(
      # Req 3 (len=4) starts at token 14 -> straddles tile boundary 16.
      ("tile_16_boundary_alias", [5, 5, 4, 4, 4, 4, 1, 0, 5], 16),
      # Req 3 (len=4) starts at token 62 -> straddles tile boundary 64.
      ("tile_64_boundary_alias", [20, 20, 22, 4, 4, 4, 1, 0, 53], 64),
  )
  def test_write_block_ids_and_multislot_checkpoints_tpu(
      self, lens, tile_tokens
  ):
    # Mixes MTP verify requests (write_block_ids=-1, 4 checkpoint slots where
    # slot `accepted` aliases block_ids[r]), decode, prefill (separate write
    # block + mid-chunk prefix-cache checkpoint), and an empty request.
    args = _random_inputs(lens, seed=808 + tile_tokens)
    key, value, hidden, windows, qsl, *raw_weights = args
    R, C = len(lens), 4
    has_history = jnp.arange(R) % 4 != 1
    windows = jnp.where(has_history[:, None, None], windows, 0)

    # Reserve block 0 untouched (sentinel check); give each request 6 blocks.
    base = np.arange(R, dtype=np.int32) * 6 + 1
    read_ids = base.copy()
    write_ids = base + 1
    ckpt_ids = np.full((R, C), -1, dtype=np.int32)
    ckpt_offs = np.zeros((R, C), dtype=np.int32)

    # Requests 2..5 are 4-token verify windows (req 3 straddles tile boundary).
    # Alias read_ids[r] == ckpt_ids[r, accepted] for accepted = 0, 1, 2, 3.
    for idx, r in enumerate((2, 3, 4, 5)):
      slots = base[r] + 2 + np.arange(C, dtype=np.int32)
      read_ids[r] = slots[
          idx
      ]  # idx=0,1,2,3 -> req 3 has accepted=1; req 2 has 0
      if r == 3:
        read_ids[r] = slots[0]  # Force boundary-straddling req to alias slot 0!
      write_ids[r] = -1
      ckpt_ids[r] = slots
      ckpt_offs[r] = np.arange(1, C + 1, dtype=np.int32)

    # Request 0 (prefill): separate write block + mid-chunk checkpoint slot 0.
    ckpt_ids[0, 0] = base[0] + 2
    ckpt_offs[0, 0] = 3
    # Request 6 (decode, len=1): write_ids=-1, single end checkpoint in slot 0.
    write_ids[6] = -1
    ckpt_ids[6, 0] = base[6] + 2
    ckpt_offs[6, 0] = 1
    # Request 8 (prefill): mid-chunk checkpoint at off=2 AND end checkpoint.
    ckpt_ids[8, 0] = base[8] + 2
    ckpt_offs[8, 0] = 2
    ckpt_ids[8, 1] = base[8] + 3
    ckpt_offs[8, 1] = lens[8]

    ids = jax.random.randint(jax.random.key(3), (sum(lens),), 0, 248320)
    ctx = jax.random.randint(jax.random.key(4), (R, 2), 0, 248320)
    bits = jax.random.bits(
        jax.random.key(1), (6 * R + 1, 400, 1, 4, 256), jnp.uint8
    )
    pool = jax.lax.bitcast_convert_type(bits, jnp.float8_e4m3fn)
    pool = test_utils.windows_to_pool(pool, jnp.asarray(read_ids), windows, ctx)
    out, new_pool = ple.ple_gate_conv_pallas(
        key,
        value,
        hidden,
        ids.astype(jnp.int32),
        pool,
        jnp.asarray(read_ids),
        has_history,
        qsl,
        ple_gate_conv.GateConvWeights.prepare(*raw_weights),
        eos_token_id=_EOS,
        tile_tokens=tile_tokens,
        write_block_ids=jnp.asarray(write_ids),
        checkpoint_block_ids=jnp.asarray(ckpt_ids),
        checkpoint_offsets=jnp.asarray(ckpt_offs),
    )

    written_blocks = _assert_multislot_checkpoints_match(
        args,
        windows,
        ids,
        ctx,
        has_history,
        out,
        new_pool,
        write_ids,
        ckpt_ids,
        ckpt_offs,
    )

    # Untouched blocks (including block 0 and skipped read blocks) stay exact.
    keep = np.ones(new_pool.shape[:2], bool)
    rows = _S * _D * 32 // 1024 + 1
    for b in written_blocks:
      keep[b, :rows] = False
    np.testing.assert_array_equal(_bits(new_pool)[keep], _bits(pool)[keep])

  def test_mtp_two_step_rollback_matches_uninterrupted_tpu(self):
    # Step 1 verifies K+1=4 tokens per request (req 3 straddles tile boundary
    # 16 and aliases slot 0). Step 2 resumes each request from a different
    # accepted slot (0, 1, 2, 3) and must match a single uninterrupted pass.
    R, K1 = 8, 4
    accepted = [1, 2, 3, 4, 1, 3, 2, 4]  # Tokens kept from step 1 (1..K+1).
    step1_lens = [K1] * R
    full_lens = [a + K1 for a in accepted]

    # Build full sequences, then slice into step 1 (plus rejected) and step 2.
    # Use seed 919 for full_args, plus extra random rejected tokens for step 1.
    full_args = _random_inputs(full_lens, seed=919)
    f_key, f_val, f_hid, f_win, f_qsl, *raw_weights = full_args
    rej_args = _random_inputs([K1] * R, seed=920)
    r_key, r_val, r_hid, *_ = rej_args

    s1_key, s1_val, s1_hid = [], [], []
    s2_key, s2_val, s2_hid = [], [], []
    fq = np.asarray(f_qsl)
    for r in range(R):
      a = accepted[r]
      s = int(fq[r])
      s1_key.append(
          jnp.concatenate([f_key[s : s + a], r_key[r * K1 + a : (r + 1) * K1]])
      )
      s1_val.append(
          jnp.concatenate([f_val[s : s + a], r_val[r * K1 + a : (r + 1) * K1]])
      )
      s1_hid.append(
          jnp.concatenate([f_hid[s : s + a], r_hid[r * K1 + a : (r + 1) * K1]])
      )
      s2_key.append(f_key[s + a : s + a + K1])
      s2_val.append(f_val[s + a : s + a + K1])
      s2_hid.append(f_hid[s + a : s + a + K1])

    s1_key, s1_val, s1_hid = map(jnp.concatenate, (s1_key, s1_val, s1_hid))
    s2_key, s2_val, s2_hid = map(jnp.concatenate, (s2_key, s2_val, s2_hid))
    qsl = jnp.asarray([0, *np.cumsum(step1_lens)], jnp.int32)
    has_history = jnp.ones(R, bool)
    prepared = ple_gate_conv.GateConvWeights.prepare(*raw_weights)

    ckpt_ids = jnp.arange(1, 1 + R * K1, dtype=jnp.int32).reshape(R, K1)
    ckpt_offs = jnp.broadcast_to(
        jnp.arange(1, K1 + 1, dtype=jnp.int32), (R, K1)
    )
    no_primary = jnp.full((R,), -1, jnp.int32)
    # Initial read block aliases slot 0 for every request.
    read1 = ckpt_ids[:, 0]
    pool = jnp.zeros((1 + R * K1, 400, 1, 4, 256), jnp.float8_e4m3fn)
    ctx0 = jax.random.randint(jax.random.key(41), (R, 2), 0, 248320, jnp.int32)
    ids1 = jax.random.randint(
        jax.random.key(42), (R * K1,), 0, 248320, jnp.int32
    )
    ids2 = jax.random.randint(
        jax.random.key(43), (R * K1,), 0, 248320, jnp.int32
    )
    pool = test_utils.windows_to_pool(pool, read1, f_win, ctx0)

    out1, pool1 = ple.ple_gate_conv_pallas(
        s1_key,
        s1_val,
        s1_hid,
        ids1,
        pool,
        read1,
        has_history,
        qsl,
        prepared,
        eos_token_id=_EOS,
        tile_tokens=16,
        write_block_ids=no_primary,
        checkpoint_block_ids=ckpt_ids,
        checkpoint_offsets=ckpt_offs,
    )
    read2 = jnp.asarray(
        [int(ckpt_ids[r, accepted[r] - 1]) for r in range(R)], jnp.int32
    )
    out2, pool2 = ple.ple_gate_conv_pallas(
        s2_key,
        s2_val,
        s2_hid,
        ids2,
        pool1,
        read2,
        has_history,
        qsl,
        prepared,
        eos_token_id=_EOS,
        tile_tokens=16,
        write_block_ids=no_primary,
        checkpoint_block_ids=ckpt_ids,
        checkpoint_offsets=ckpt_offs,
    )

    want_full_out, want_full_win = ple.ple_gate_conv_jax(*full_args)
    for r in range(R):
      a = accepted[r]
      s = int(fq[r])
      got_r = jnp.concatenate(
          [out1[r * K1 : r * K1 + a], out2[r * K1 : (r + 1) * K1]], axis=0
      )
      np.testing.assert_allclose(
          np.asarray(got_r, np.float32),
          np.asarray(want_full_out[s : s + a + K1], np.float32),
          rtol=2e-2,
          atol=2e-2,
      )
      final_block = ckpt_ids[r, K1 - 1 : K1]
      got_w = test_utils.pool_to_windows(pool2, final_block, _S * _D)[0]
      np.testing.assert_allclose(
          np.asarray(got_w, np.float32),
          np.asarray(want_full_win[r], np.float32),
          rtol=2e-2,
          atol=2e-2,
      )
      got_c = ple_gate_conv.pool_to_context(pool2, final_block, _S * _D)[0]
      want_c = np.concatenate([
          np.asarray(ctx0)[r],
          np.asarray(ids1)[r * K1 : r * K1 + a],
          np.asarray(ids2)[r * K1 : (r + 1) * K1],
      ])[-2:]
      np.testing.assert_array_equal(np.asarray(got_c), want_c)

  def test_exact_on_dyadic_inputs_tpu(self):
    # Inputs where every intermediate is exactly representable in bf16:
    # key = +-1 and query = -1 give rms 1 and dot 0, so the gate is 0, sigmoid
    # is 0.5, gated = 1 and h + gated = 0. Conv sums are multiples of 1/64 below
    # 2. Only the final SiLU rounds, once, in both implementations.
    lens = [0, 1, 2, 3, 7, 11, 17, 23]
    T, R, SD = sum(lens), len(lens), _S * _D
    bf16 = jnp.bfloat16
    sign = jnp.where(jnp.arange(SD) % 2 == 0, 1.0, -1.0)
    slot_vals = (jnp.arange(R)[:, None] + 3 * jnp.arange(_W)[None, :]) % 8
    zeros = jnp.zeros((_S, _D), bf16)
    args = (
        jnp.broadcast_to(sign, (T, SD)).astype(bf16),
        jnp.full((T, _D), 2.0, bf16),
        jnp.full((T, SD), -1.0, bf16),
        jnp.broadcast_to(slot_vals[..., None] * 0.125, (R, _W, SD)).astype(
            bf16
        ),
        jnp.asarray([0, *np.cumsum(lens)], dtype=jnp.int32),
        zeros,
        zeros,
        zeros,
        jnp.broadcast_to(jnp.asarray([0.125, 0.25, 0.5, 1.0]), (SD, _K)).astype(
            bf16
        ),
    )
    for tile_tokens in (16, 32, 64):
      expected = ple.ple_gate_conv_jax(*args, rms_norm_eps=0.0)
      actual = _pooled(args, rms_norm_eps=0.0, tile_tokens=tile_tokens)[:2]
      for e, a in zip(expected, actual):
        max_abs = float(jnp.max(jnp.abs(e.astype(jnp.float32) - a)))
        self.assertLess(max_abs, 1e-5, f"{tile_tokens=}")

  def test_uninitialized_vmem_nan_robustness_tpu(self):
    # Poisoned scratch (prefix rows, window slots, stats) must never leak into
    # the outputs: qlen < W requests, an empty request, and a tile carry-over.
    for lens, tile_tokens in (([1, 0, 15], 16), ([3, 29], 16)):
      args = _random_inputs(lens, seed=909)
      _poison_vmem()
      actual_out, actual_win, *_ = _pooled(args, tile_tokens=tile_tokens)
      self.assertFalse(bool(jnp.any(jnp.isnan(actual_out))))
      self.assertFalse(bool(jnp.any(jnp.isnan(actual_win))))
      expected_out, expected_win = ple.ple_gate_conv_jax(*args)
      np.testing.assert_allclose(
          np.asarray(actual_out.astype(jnp.float32)),
          np.asarray(expected_out.astype(jnp.float32)),
          rtol=2e-2,
          atol=2e-2,
      )
      np.testing.assert_allclose(
          np.asarray(actual_win.astype(jnp.float32)),
          np.asarray(expected_win.astype(jnp.float32)),
          rtol=2e-2,
          atol=2e-2,
      )

  def test_config_vmem_tiling(self):
    # Flash (S=4, D=2560) stays single-slice (num_sg=1); larger non-Flash models
    # automatically split streams across grid slices to stay within VMEM budget.
    def make_cfg(
        S,
        D,
        num_checkpoints,
        *,
        T=64,
        pool_tail=(1, 4, 256),
        pool_dtype=jnp.float8_e4m3fn,
    ):
      R, SD = 8, S * D
      row_bytes = int(np.prod(pool_tail)) * jnp.dtype(pool_dtype).itemsize
      block_rows = SD * 32 // row_bytes + 16
      pool = jnp.zeros((R, block_rows, *pool_tail), pool_dtype)
      w = ple_gate_conv.GateConvWeights.prepare(
          jnp.zeros((S, D), jnp.bfloat16),
          jnp.zeros((S, D), jnp.bfloat16),
          jnp.zeros((S, D), jnp.bfloat16),
          jnp.zeros((SD, _K), jnp.bfloat16),
      )
      return ple_gate_conv._Config.from_inputs(
          jnp.zeros((T, SD), jnp.bfloat16),
          jnp.zeros((T, D), jnp.bfloat16),
          jnp.zeros((T, SD), jnp.bfloat16),
          jnp.zeros((T,), jnp.int32),
          pool,
          jnp.arange(R, dtype=jnp.int32),
          jnp.ones((R,), bool),
          jnp.linspace(0, T, R + 1, dtype=jnp.int32),
          w,
          eos_token_id=_EOS,
          num_streams=S,
          conv_dilation=3,
          rms_norm_eps=1e-6,
          tile_tokens=None,
          num_checkpoints=num_checkpoints,
      )

    flash = make_cfg(4, 2560, num_checkpoints=4)
    self.assertEqual(flash.num_sg, 1)
    self.assertEqual(flash.tt, 64)

    d4096 = make_cfg(4, 4096, num_checkpoints=4)
    self.assertEqual(d4096.num_sg, 2)
    self.assertEqual(d4096.s_tile, 2)

    d8192 = make_cfg(4, 8192, num_checkpoints=4)
    self.assertEqual(d8192.num_sg, 4)
    self.assertEqual(d8192.s_tile, 1)

    # Non-power-of-2 S and odd s_tile.
    s3 = make_cfg(3, 6144, num_checkpoints=0)
    self.assertEqual((s3.num_sg, s3.s_tile), (3, 1))
    s6 = make_cfg(6, 3072, num_checkpoints=0)
    self.assertEqual((s6.num_sg, s6.s_tile), (2, 3))

    # S=1 huge D: cannot split streams, so auto tt shrinks 64 -> 32 / 16.
    s1_no_ckpt = make_cfg(1, 16384, num_checkpoints=0)
    self.assertEqual((s1_no_ckpt.num_sg, s1_no_ckpt.tt), (1, 32))
    s1_ckpt = make_cfg(1, 17408, num_checkpoints=4)
    self.assertEqual((s1_ckpt.num_sg, s1_ckpt.tt), (1, 16))

    # Coarse row_bytes=16384 with S=4, D=1280 skips indivisible s_tile=1.
    coarse = make_cfg(4, 1280, num_checkpoints=0, pool_tail=(32, 4, 128))
    self.assertIn(coarse.s_tile, (2, 4))

  @parameterized.named_parameters(
      dict(
          testcase_name="s1_d2560_taps3_dil2_norm0",
          S=1,
          D=2560,
          K=3,
          dilation=2,
          lens=[1, 0, 5, 10, 16],
          tile_tokens=16,
          pages_per_block=1,
          rms_norm_offset=0.0,
      ),
      dict(
          testcase_name="s2_d1280_taps2_dil1_decode",
          S=2,
          D=1280,
          K=2,
          dilation=1,
          lens=[1] * 32,
          tile_tokens=16,
          pages_per_block=1,
          rms_norm_offset=1.0,
      ),
      dict(
          testcase_name="s4_d4096_stream_tiled",
          S=4,
          D=4096,
          K=4,
          dilation=3,
          lens=[1] * 64 + [3, 0, 13, 24, 24],
          tile_tokens=64,
          pages_per_block=1,
          rms_norm_offset=1.0,
      ),
      dict(
          testcase_name="s4_d5120_pages2_stream_tiled",
          S=4,
          D=5120,
          K=4,
          dilation=3,
          lens=[2, 11, 51, 64],
          tile_tokens=64,
          pages_per_block=2,
          rms_norm_offset=1.0,
      ),
      dict(
          testcase_name="s4_d8192_stream_tiled_4way",
          S=4,
          D=8192,
          K=4,
          dilation=3,
          lens=[1] * 64 + [4, 60],
          tile_tokens=64,
          pages_per_block=1,
          rms_norm_offset=1.0,
      ),
      dict(
          testcase_name="s1_d16384_auto_tt_shrink",
          S=1,
          D=16384,
          K=4,
          dilation=3,
          lens=[3, 29, 32],
          tile_tokens=None,
          pages_per_block=1,
          rms_norm_offset=1.0,
      ),
      dict(
          testcase_name="s3_d6144_non_pow2_sg3_carry",
          S=3,
          D=6144,
          K=4,
          dilation=3,
          lens=[5, 187],
          tile_tokens=None,
          pages_per_block=1,
          rms_norm_offset=1.0,
      ),
      dict(
          testcase_name="s6_d3072_odd_s_tile3_w8_empty_middle",
          S=6,
          D=3072,
          K=5,
          dilation=2,
          lens=[1] * 16 + [0] * 20 + [1] * 8 + [40],
          tile_tokens=None,
          pages_per_block=1,
          rms_norm_offset=1.0,
      ),
      dict(
          testcase_name="s4_d5120_long_carry_4tiles",
          S=4,
          D=5120,
          K=4,
          dilation=3,
          lens=[5, 251],
          tile_tokens=None,
          pages_per_block=1,
          rms_norm_offset=1.0,
      ),
      dict(
          testcase_name="s4_d5120_max_decode_r256",
          S=4,
          D=5120,
          K=4,
          dilation=3,
          lens=[1] * 256,
          tile_tokens=None,
          pages_per_block=1,
          rms_norm_offset=1.0,
      ),
  )
  def test_non_flash_shapes_tpu(
      self,
      S,
      D,
      K,
      dilation,
      lens,
      tile_tokens,
      pages_per_block,
      rms_norm_offset,
  ):
    args = _random_inputs(lens, S=S, D=D, K=K, dilation=dilation, seed=717)
    has_history = jnp.arange(len(lens)) % 3 != 1
    actual_out, actual_win, actual_ctx, want_ctx, pool, new_pool = _pooled(
        args,
        has_history=has_history,
        pages_per_block=pages_per_block,
        conv_dilation=dilation,
        rms_norm_offset=rms_norm_offset,
        tile_tokens=tile_tokens,
    )
    ref_args = list(args)
    ref_args[3] = jnp.where(has_history[:, None, None], args[3], 0)
    expected_out, expected_win = ple.ple_gate_conv_jax(
        *ref_args, rms_norm_offset=rms_norm_offset
    )
    np.testing.assert_allclose(
        np.asarray(actual_out.astype(jnp.float32)),
        np.asarray(expected_out.astype(jnp.float32)),
        rtol=2e-2,
        atol=2e-2,
    )
    non_empty = np.asarray(lens) > 0
    np.testing.assert_allclose(
        np.asarray(actual_win[non_empty].astype(jnp.float32)),
        np.asarray(expected_win[non_empty].astype(jnp.float32)),
        rtol=2e-2,
        atol=2e-2,
    )
    np.testing.assert_array_equal(np.asarray(actual_ctx), want_ctx)
    # Untouched pool blocks and trailing rows stay bit-exact.
    keep = np.ones(new_pool.shape[:2], bool)
    rows = S * D * 32 // 1024 + 1
    for r, length in enumerate(lens):
      if length > 0:
        keep[2 * r + 1, :rows] = False
    np.testing.assert_array_equal(_bits(new_pool)[keep], _bits(pool)[keep])

  def test_stream_tiled_checkpoints_and_high_c_tpu(self):
    # Exercises stream tiling (num_sg=2 at S=4, D=5120, tt=16) with 2D MTP
    # checkpoints aliasing block_ids, decoupled write_block_ids, and C=10 > 8.
    S, D, C = 4, 5120, 10
    SD = S * D
    lens = [10, 4, 10, 8]
    R = len(lens)
    args = _random_inputs(lens, S=S, D=D, seed=828)
    key, value, hidden, windows, qsl, *raw_weights = args
    has_history = jnp.asarray([True, True, False, True])
    windows = jnp.where(has_history[:, None, None], windows, 0)

    stride = C + 2
    base = np.arange(R, dtype=np.int32) * stride + 1
    read_ids = base.copy()
    write_ids = base + 1
    ckpt_ids = np.full((R, C), -1, dtype=np.int32)
    ckpt_offs = np.zeros((R, C), dtype=np.int32)
    # Request 0: all C=10 slots active (offsets 1..10), read_ids aliases slot 0.
    ckpt_ids[0] = base[0] + 2 + np.arange(C, dtype=np.int32)
    ckpt_offs[0] = np.arange(1, C + 1, dtype=np.int32)
    read_ids[0] = ckpt_ids[0, 0]
    write_ids[0] = -1
    # Request 1: 4 verify slots (tokens 10..14), read_ids aliases slot 0.
    ckpt_ids[1, :4] = base[1] + 2 + np.arange(4, dtype=np.int32)
    ckpt_offs[1, :4] = np.arange(1, 5, dtype=np.int32)
    read_ids[1] = ckpt_ids[1, 0]
    write_ids[1] = -1
    # Request 2: straddles tile boundary (14..24), checkpoints at 1 and 5.
    ckpt_ids[2, :2] = base[2] + 2 + np.arange(2, dtype=np.int32)
    ckpt_offs[2, :2] = [1, 5]

    ids = jax.random.randint(jax.random.key(31), (sum(lens),), 0, 248320)
    ctx = jax.random.randint(jax.random.key(32), (R, 2), 0, 248320)
    block_rows = SD * 32 // 1024 + 16
    bits = jax.random.bits(
        jax.random.key(33), (R * stride + 1, block_rows, 1, 4, 256), jnp.uint8
    )
    pool = jax.lax.bitcast_convert_type(bits, jnp.float8_e4m3fn)
    pool = test_utils.windows_to_pool(pool, jnp.asarray(read_ids), windows, ctx)
    out, new_pool = ple.ple_gate_conv_pallas(
        key,
        value,
        hidden,
        ids.astype(jnp.int32),
        pool,
        jnp.asarray(read_ids),
        has_history,
        qsl,
        ple_gate_conv.GateConvWeights.prepare(*raw_weights),
        eos_token_id=_EOS,
        num_streams=S,
        tile_tokens=16,
        write_block_ids=jnp.asarray(write_ids),
        checkpoint_block_ids=jnp.asarray(ckpt_ids),
        checkpoint_offsets=jnp.asarray(ckpt_offs),
    )

    _assert_multislot_checkpoints_match(
        args,
        windows,
        ids,
        ctx,
        has_history,
        out,
        new_pool,
        write_ids,
        ckpt_ids,
        ckpt_offs,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_pool_h8",
          S=4,
          D=2560,
          pool_tail=(8, 2, 128),
          pool_dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="f32_pool_h8",
          S=4,
          D=2560,
          pool_tail=(8, 1, 128),
          pool_dtype=jnp.float32,
      ),
      dict(
          testcase_name="fp8_pool_h32_coarse_rows",
          S=4,
          D=1280,
          pool_tail=(32, 4, 128),
          pool_dtype=jnp.float8_e4m3fn,
      ),
  )
  def test_ood_pool_dtypes_and_layouts_tpu(self, S, D, pool_tail, pool_dtype):
    # Exercises non-fp8 pool dtypes (bf16/f32), H>1 pool layouts, and coarse
    # row_bytes where s_tile=1 is not divisible.
    lens = [1, 0, 5, 10, 16]
    R, SD = len(lens), S * D
    args = _random_inputs(lens, S=S, D=D, seed=911)
    key, value, hidden, windows, qsl, *raw_weights = args
    has_history = jnp.asarray([True, False, True, False, True])
    ids = jax.random.randint(jax.random.key(61), (sum(lens),), 0, 248320)
    ctx = jax.random.randint(jax.random.key(62), (R, 2), 0, 248320)
    row_bytes = int(np.prod(pool_tail)) * jnp.dtype(pool_dtype).itemsize
    block_rows = SD * 32 // row_bytes + 8
    pool = jnp.zeros((2 * R + 1, block_rows, *pool_tail), pool_dtype)
    block_ids = jnp.arange(R, dtype=jnp.int32) * 2 + 1
    pool = test_utils.windows_to_pool(pool, block_ids, windows, ctx)
    out, new_pool = ple.ple_gate_conv_pallas(
        key,
        value,
        hidden,
        ids.astype(jnp.int32),
        pool,
        block_ids,
        has_history,
        qsl,
        ple_gate_conv.GateConvWeights.prepare(*raw_weights),
        eos_token_id=_EOS,
        num_streams=S,
        tile_tokens=16,
    )
    ref_args = list(args)
    ref_args[3] = jnp.where(has_history[:, None, None], windows, 0)
    want_out, want_win = ple.ple_gate_conv_jax(*ref_args)
    np.testing.assert_allclose(
        np.asarray(out.astype(jnp.float32)),
        np.asarray(want_out.astype(jnp.float32)),
        rtol=2e-2,
        atol=2e-2,
    )
    got_win = test_utils.pool_to_windows(new_pool, block_ids, SD)
    non_empty = np.asarray(lens) > 0
    np.testing.assert_allclose(
        np.asarray(got_win[non_empty].astype(jnp.float32)),
        np.asarray(want_win[non_empty].astype(jnp.float32)),
        rtol=2e-2,
        atol=2e-2,
    )
    got_ctx = ple_gate_conv.pool_to_context(new_pool, block_ids, SD)
    q, ids_np = np.asarray(qsl), np.asarray(ids)
    old = np.where(np.asarray(has_history)[:, None], np.asarray(ctx), _EOS)
    for r in range(R):
      if lens[r] > 0:
        want_c = np.concatenate([old[r], ids_np[q[r] : q[r + 1]]])[-2:]
        np.testing.assert_array_equal(np.asarray(got_ctx[r]), want_c)

  def test_zero_offset_checkpoint_tpu(self):
    # offset=0 checkpoints preserve the initial window and context (or zero
    # window + EOS when has_history=False) on both decode and prefill.
    lens = [1] * 16 + [4, 12]
    R, SD = len(lens), _S * _D
    args = _random_inputs(lens, seed=942)
    key, value, hidden, windows, qsl, *raw_weights = args
    has_history = jnp.arange(R) % 2 == 0
    ids = jax.random.randint(jax.random.key(71), (sum(lens),), 0, 248320)
    ctx = jax.random.randint(jax.random.key(72), (R, 2), 0, 248320)
    read_ids = jnp.arange(R, dtype=jnp.int32) * 3 + 1
    write_ids = read_ids + 1
    ckpt_ids = read_ids + 2
    ckpt_offs = jnp.zeros(R, dtype=jnp.int32)
    pool = jnp.zeros((3 * R + 1, 400, 1, 4, 256), jnp.float8_e4m3fn)
    pool = test_utils.windows_to_pool(pool, read_ids, windows, ctx)
    _, new_pool = ple.ple_gate_conv_pallas(
        key,
        value,
        hidden,
        ids.astype(jnp.int32),
        pool,
        read_ids,
        has_history,
        qsl,
        ple_gate_conv.GateConvWeights.prepare(*raw_weights),
        eos_token_id=_EOS,
        tile_tokens=16,
        write_block_ids=write_ids,
        checkpoint_block_ids=ckpt_ids,
        checkpoint_offsets=ckpt_offs,
    )
    got_w = test_utils.pool_to_windows(new_pool, ckpt_ids, SD)
    got_c = ple_gate_conv.pool_to_context(new_pool, ckpt_ids, SD)
    want_w = jnp.where(has_history[:, None, None], windows, 0)
    want_c = jnp.where(has_history[:, None], ctx, _EOS)
    np.testing.assert_array_equal(np.asarray(got_w), np.asarray(want_w))
    np.testing.assert_array_equal(np.asarray(got_c), np.asarray(want_c))


if __name__ == "__main__":
  absltest.main()
