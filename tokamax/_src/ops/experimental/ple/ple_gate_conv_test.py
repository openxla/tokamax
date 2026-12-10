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


def _random_inputs(lens, *, D=_D, dtype=jnp.bfloat16, seed=0):
  T, R, SD = sum(lens), len(lens), _S * D
  qsl = jnp.asarray([0, *np.cumsum(lens)], dtype=jnp.int32)
  keys = jax.random.split(jax.random.key(seed), 8)
  normal = lambda i, shape, scale=1.0: (
      jax.random.normal(keys[i], shape, jnp.float32) * scale
  ).astype(dtype)
  return (
      normal(0, (T, SD)),
      normal(1, (T, D)),
      normal(2, (T, SD)),
      normal(3, (R, _W, SD)),
      qsl,
      normal(4, (_S, D), 0.1),
      normal(5, (_S, D), 0.1),
      normal(6, (_S, D), 0.1),
      normal(7, (SD, _K), 0.25),
  )


def _pooled(args, *, has_history=None, pages_per_block=1, **kwargs):
  """Runs the kernel with each request's state in a scattered fp8 pool block.

  Returns (out, new windows, new contexts, expected contexts, pool, new pool).
  Unused blocks and bytes are random bits, including fp8 NaN patterns, so
  tests can check they survive.
  """
  key, value, hidden, windows, qsl, *weights = args
  R, _, SD = windows.shape
  T = key.shape[0]
  block_ids = jnp.arange(R, dtype=jnp.int32) * 2 + 1
  if has_history is None:
    has_history = jnp.ones(R, bool)
  ids = jax.random.randint(jax.random.key(3), (T,), 0, 248320, jnp.int32)
  ctx = jax.random.randint(jax.random.key(4), (R, 2), 0, 248320, jnp.int32)
  bits = jax.random.bits(
      jax.random.key(1), (2 * R + 1, 400, 1, 4, 256), jnp.uint8
  )
  pool = jax.lax.bitcast_convert_type(bits, jnp.float8_e4m3fn)
  pool = test_utils.windows_to_pool(pool, block_ids, windows, ctx)
  weights = ple_gate_conv.GateConvWeights.prepare(*weights)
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
      pages_per_block=pages_per_block,
      **kwargs,
  )
  new_pool = new_pages.reshape(pool.shape)
  new_windows = test_utils.pool_to_windows(new_pool, block_ids, SD)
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


if __name__ == "__main__":
  absltest.main()
