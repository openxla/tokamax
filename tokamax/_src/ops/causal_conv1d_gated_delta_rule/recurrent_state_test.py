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
"""Tests for packed GDN recurrent-state formats."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.causal_conv1d_gated_delta_rule import recurrent_state as rs

_SCALED_FORMATS = (rs.RecurrentStateFormat.FP8,)


def _rel_l2(ref: np.ndarray, got: np.ndarray) -> float:
  r = np.asarray(ref, dtype=np.float64)
  g = np.asarray(got, dtype=np.float64)
  return float(np.linalg.norm(r - g) / (np.linalg.norm(r) + 1e-12))


def _independent_fp8_quantize_ref(state_f32: np.ndarray) -> np.ndarray:
  """Independent NumPy reference for per-column power-of-two FP8 quantization."""
  x_bf16 = np.asarray(jnp.asarray(state_f32, jnp.bfloat16), dtype=np.float32)
  amax = np.max(np.abs(x_bf16), axis=-2, keepdims=True)
  clipped = np.clip(amax * (2.0 / 256.0), 2.0**-110, 2.0**120)
  scale = np.ldexp(1.0, np.floor(np.log2(clipped)).astype(np.int32)).astype(
      np.float32
  )
  q = jnp.asarray(x_bf16 / scale, dtype=jnp.float8_e4m3fn)
  return np.asarray(q, dtype=np.float32) * scale


def _pallas_stream_roundtrip(
    in_slot: jax.Array,
    seq_has_init_arr: jax.Array,
    *,
    fmt: rs.RecurrentStateFormat,
    n_v: int,
    d_k: int,
    d_v: int,
    window_size: int,
    with_carry_and_flush: bool = False,
) -> jax.Array:
  """Runs `RecurrentStateStream` on real Pallas VMEM refs."""
  n_seq = in_slot.shape[0]
  out_shape = (n_seq, window_size, *rs.slot_window_shape(fmt, n_v, d_k, d_v))

  def _kernel(in_ref, has_init_ref, out_ref, *scratch):
    carry_ref = scratch[0] if with_carry_and_flush else None
    seq_is_first_tile = (
        [has_init_ref[s] != 0 for s in range(n_seq)]
        if with_carry_and_flush
        else None
    )
    flush_cond = has_init_ref[0] != 0 if with_carry_and_flush else None
    with rs.RecurrentStateStream(
        in_ref,
        out_ref,
        fmt=fmt,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        window_size=window_size,
        seq_has_init=[has_init_ref[s] != 0 for s in range(n_seq)],
        carry_ref=carry_ref,
        seq_is_first_tile=seq_is_first_tile,
        flush_cond=flush_cond,
    ) as stream:
      for s in range(n_seq):
        for v in range(n_v):
          h = stream.load_head(s, v)
          for w_idx in range(window_size):
            stream.store_ckpt_head(s, v, w_idx, h * float(w_idx + 1))

  scratch_shapes = (
      (pltpu.VMEM((n_seq, n_v, d_k, d_v), jnp.float32),)
      if with_carry_and_flush
      else ()
  )
  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct(out_shape, jnp.uint32),
      in_specs=(
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.SMEM),
      ),
      out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      scratch_shapes=scratch_shapes,
  )(in_slot, seq_has_init_arr)


def _pallas_carry_roundtrip(
    in_slot: jax.Array,
    has_init_arr: jax.Array,
    *,
    fmt: rs.RecurrentStateFormat,
    n_v: int,
    d_k: int,
    d_v: int,
) -> jax.Array:
  """Runs `unpack_slot_to_carry` and `pack_carry_to_slot` on real VMEM refs."""
  out_shape = (1, 1, *rs.slot_window_shape(fmt, n_v, d_k, d_v))

  def _kernel(in_ref, has_init_ref, out_ref, carry_ref):
    rs.unpack_slot_to_carry(
        in_ref,
        carry_ref,
        has_init_ref[0] != 0,
        n_v=n_v,
        d_k=d_k,
        fmt=fmt,
    )
    rs.pack_carry_to_slot(
        carry_ref,
        out_ref,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        fmt=fmt,
    )

  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct(out_shape, jnp.uint32),
      in_specs=(
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.SMEM),
      ),
      out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      scratch_shapes=(pltpu.VMEM((1, n_v, d_k, d_v), jnp.float32),),
  )(in_slot, has_init_arr)


def _pallas_stream_carry_flush(
    in_slot: jax.Array,
    carry_in: jax.Array,
    out_init: jax.Array,
    flags: jax.Array,
    *,
    fmt: rs.RecurrentStateFormat,
    n_v: int,
    d_k: int,
    d_v: int,
    window_size: int,
) -> tuple[jax.Array, jax.Array]:
  """Runs `RecurrentStateStream` with carry and flush gating on VMEM refs."""
  out_shape = (1, window_size, *rs.slot_window_shape(fmt, n_v, d_k, d_v))

  def _kernel(
      in_ref, carry_in_ref, out_init_ref, flags_ref, carry_out_ref, out_ref
  ):
    carry_out_ref[...] = carry_in_ref[...]
    out_ref[...] = out_init_ref[...]
    with rs.RecurrentStateStream(
        in_ref,
        out_ref,
        fmt=fmt,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        window_size=window_size,
        seq_has_init=[flags_ref[0] != 0],
        carry_ref=carry_out_ref,
        seq_is_first_tile=[flags_ref[1] != 0],
        flush_cond=flags_ref[2] != 0,
    ) as stream:
      for v in range(n_v):
        h = stream.load_head(0, v)
        for w_idx in range(window_size):
          stream.store_ckpt_head(0, v, w_idx, h * float(w_idx + 1))

  return pl.pallas_call(
      _kernel,
      out_shape=(
          jax.ShapeDtypeStruct((1, n_v, d_k, d_v), jnp.float32),
          jax.ShapeDtypeStruct(out_shape, jnp.uint32),
      ),
      in_specs=(
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.SMEM),
      ),
      out_specs=(
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.VMEM),
      ),
  )(in_slot, carry_in, out_init, flags)


def _to_u32_slot(state: jax.Array, fmt: rs.RecurrentStateFormat) -> jax.Array:
  packed = rs.pack_state(state, fmt)
  if not rs.is_scaled(fmt):
    packed = rs._host_bitcast_dim_m2(packed, jnp.uint32)
  return packed[:, None]


def _from_u32_slot(
    slot_u32: jax.Array, fmt: rs.RecurrentStateFormat, *, n_v: int, d_k: int
) -> jax.Array:
  if rs.is_scaled(fmt):
    return rs.unpack_state(slot_u32, fmt, n_v=n_v, d_k=d_k)
  dtype = rs._unscaled_dtype(fmt)
  return rs._host_bitcast_dim_m2(slot_u32, dtype).astype(jnp.float32)


def _wide_state(seed: int, n_v: int = 8) -> jax.Array:
  rng = np.random.default_rng(seed)
  col_scale = np.exp(rng.uniform(np.log(1e-3), np.log(1e3), (1, 1, 1, 128)))
  state = rng.standard_normal((2, n_v, 128, 128)) * col_scale
  return jnp.asarray(state, jnp.float32)


class RecurrentStateTest(parameterized.TestCase):

  @parameterized.product(fmt=_SCALED_FORMATS, n_v=(4, 6, 8, 10, 16))
  def test_host_pack_matches_block_pack_and_unpack_head(self, fmt, n_v):
    state = _wide_state(0, n_v=n_v)
    packed = rs.pack_state(state, fmt)
    self.assertEqual(packed.dtype, jnp.uint32)
    self.assertEqual(packed.shape, (2, rs.packed_rows(fmt, n_v, 128), 128))

    rph = rs.data_rows_per_head(fmt, 128)
    data_rows = n_v * rph
    unpacked_all = rs.unpack_state(packed, fmt, n_v=n_v, d_k=128)
    unpack_head_fn = jax.jit(lambda r, s: rs.unpack_head(r, s, fmt))

    @jax.jit
    def store_all(state_in):
      slot = jax.new_ref(
          jnp.zeros((2, 1, rs.packed_rows(fmt, n_v, 128), 128), jnp.uint32)
      )
      for b in range(state_in.shape[0]):
        for v0 in range(0, n_v, 8):
          blk = min(8, n_v - v0)
          rs.store_head_block(
              slot,
              b,
              0,
              v0,
              [state_in[b, v0 + i] for i in range(blk)],
              n_v=n_v,
              d_k=128,
              d_v=128,
              fmt=fmt,
          )
      return slot[:, 0]

    # Pre-round to bfloat16 before `@jax.jit`: outside Pallas, XLA:TPU folds
    # `f32 -> bf16` into the following multiply, whereas Mosaic Pallas TPU and
    # `pack_state` both round to bfloat16 first (tested on real TPU below).
    stored = store_all(state.astype(jnp.bfloat16))
    np.testing.assert_array_equal(np.asarray(packed), np.asarray(stored))
    state_np = np.asarray(state, dtype=np.float32)
    unpacked_np = np.asarray(unpacked_all, dtype=np.float32)
    self.assertLess(_rel_l2(state_np, unpacked_np), 5e-2)
    ref_np = _independent_fp8_quantize_ref(state_np)
    np.testing.assert_array_equal(unpacked_np, ref_np)
    for b in range(state.shape[0]):
      for v in range(n_v):
        scale_f32 = jax.lax.bitcast_convert_type(
            stored[b, data_rows + v : data_rows + v + 1], jnp.float32
        )
        np.testing.assert_array_equal(
            np.asarray(unpacked_all[b, v]),
            np.asarray(
                unpack_head_fn(stored[b, v * rph : (v + 1) * rph], scale_f32)
            ),
        )

  @parameterized.parameters(*rs.RecurrentStateFormat)
  def test_zero_uint32_buffer_unpacks_to_zero(self, fmt):
    n_v, d_k, d_v = 8, 128, 128
    if rs.is_scaled(fmt):
      zeros = jnp.zeros((3, rs.packed_rows(fmt, n_v, d_k), d_v), jnp.uint32)
    else:
      dtype = (
          jnp.bfloat16 if fmt == rs.RecurrentStateFormat.BF16 else jnp.float32
      )
      zeros = jnp.zeros((3, n_v, d_k, d_v), dtype)
    unpacked = rs.unpack_state(zeros, fmt, n_v=n_v, d_k=d_k)
    self.assertEqual(unpacked.shape, (3, n_v, d_k, d_v))
    self.assertEqual(unpacked.dtype, jnp.float32)
    np.testing.assert_array_equal(np.asarray(unpacked), 0.0)

  @parameterized.parameters(_SCALED_FORMATS)
  def test_pack_unpack_matches_under_jit(self, fmt):
    state = _wide_state(1, n_v=8)
    eager = rs.unpack_state(rs.pack_state(state, fmt), fmt, n_v=8, d_k=128)
    jitted = jax.jit(
        lambda s: rs.unpack_state(rs.pack_state(s, fmt), fmt, n_v=8, d_k=128)
    )(state)
    np.testing.assert_array_equal(np.asarray(jitted), np.asarray(eager))

  def test_slot_bytes(self):
    n_v, d_k, d_v = 64, 128, 128
    self.assertEqual(
        rs.slot_bytes(rs.RecurrentStateFormat.F32, n_v, d_k, d_v),
        64 * 65536,
    )
    self.assertEqual(
        rs.slot_bytes(rs.RecurrentStateFormat.BF16, n_v, d_k, d_v),
        64 * 32768,
    )
    self.assertEqual(
        rs.slot_bytes(rs.RecurrentStateFormat.FP8, n_v, d_k, d_v),
        64 * 16896,
    )

  def test_slot_window_shape(self):
    n_v, d_k, d_v = 10, 128, 128
    self.assertEqual(
        rs.slot_window_shape(rs.RecurrentStateFormat.F32, n_v, d_k, d_v),
        (10, 128, 128),
    )
    self.assertEqual(
        rs.slot_window_shape(rs.RecurrentStateFormat.BF16, n_v, d_k, d_v),
        (10, 64, 128),
    )
    self.assertEqual(
        rs.slot_window_shape(rs.RecurrentStateFormat.FP8, n_v, d_k, d_v),
        (10 * 32 + 16, 128),
    )

  @parameterized.product(fmt=tuple(rs.RecurrentStateFormat), n_v=(6, 10))
  def test_recurrent_state_stream_roundtrip(self, fmt, n_v):
    d_k, d_v, window_size = 128, 128, 2
    state = _wide_state(3, n_v=n_v)
    in_slot = _to_u32_slot(state, fmt)
    # Poison sequence 1 with NaN bits to verify has_init=False masks raw bits.
    in_slot = in_slot.at[1].set(jnp.uint32(0xFFFFFFFF))
    out_shape = (2, window_size, *rs.slot_window_shape(fmt, n_v, d_k, d_v))
    expected_s0 = rs.unpack_state(
        rs.pack_state(state[:1], fmt), fmt, n_v=n_v, d_k=d_k
    )[0]

    @jax.jit
    def run(slot_in):
      in_ref = jax.new_ref(slot_in)
      out_ref = jax.new_ref(jnp.zeros(out_shape, jnp.uint32))
      with rs.RecurrentStateStream(
          in_ref,
          out_ref,
          fmt=fmt,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          window_size=window_size,
          seq_has_init=[jnp.bool_(True), jnp.bool_(False)],
      ) as stream:
        loaded = []
        for s in range(2):
          seq_heads = []
          for v in range(n_v):
            h = stream.load_head(s, v)
            seq_heads.append(h)
            for w_idx in range(window_size):
              stream.store_ckpt_head(s, v, w_idx, h * float(w_idx + 1))
          loaded.append(jnp.stack(seq_heads, axis=0))
      return jnp.stack(loaded, axis=0), out_ref[...]

    loaded, out_u32 = run(in_slot)
    np.testing.assert_array_equal(
        np.asarray(loaded[0]), np.asarray(expected_s0)
    )
    np.testing.assert_array_equal(np.asarray(loaded[1]), 0.0)
    unpacked_out = _from_u32_slot(out_u32, fmt, n_v=n_v, d_k=d_k)
    expected_w0 = rs.unpack_state(
        rs.pack_state(expected_s0, fmt), fmt, n_v=n_v, d_k=d_k
    )
    expected_w1 = rs.unpack_state(
        rs.pack_state(expected_s0 * 2.0, fmt), fmt, n_v=n_v, d_k=d_k
    )
    np.testing.assert_array_equal(
        np.asarray(unpacked_out[0, 0]), np.asarray(expected_w0)
    )
    np.testing.assert_array_equal(
        np.asarray(unpacked_out[0, 1]), np.asarray(expected_w1)
    )
    np.testing.assert_array_equal(np.asarray(unpacked_out[1]), 0.0)

  @parameterized.parameters(*rs.RecurrentStateFormat)
  def test_carry_pack_unpack_roundtrip(self, fmt):
    n_v, d_k, d_v = 6, 128, 128
    state = _wide_state(4, n_v=n_v)[:1]
    in_slot = _to_u32_slot(state, fmt)
    out_shape = (1, 1, *rs.slot_window_shape(fmt, n_v, d_k, d_v))

    @jax.jit
    def run(slot_in):
      in_ref = jax.new_ref(slot_in)
      carry_ref = jax.new_ref(jnp.zeros((1, n_v, d_k, d_v), jnp.float32))
      out_ref = jax.new_ref(jnp.zeros(out_shape, jnp.uint32))
      rs.unpack_slot_to_carry(
          in_ref,
          carry_ref,
          jnp.bool_(True),
          n_v=n_v,
          d_k=d_k,
          fmt=fmt,
      )
      rs.pack_carry_to_slot(
          carry_ref,
          out_ref,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          fmt=fmt,
      )
      return carry_ref[...], out_ref[...]

    carry, out_u32 = run(in_slot)
    expected = rs.unpack_state(rs.pack_state(state, fmt), fmt, n_v=n_v, d_k=d_k)
    np.testing.assert_array_equal(np.asarray(carry), np.asarray(expected))
    np.testing.assert_array_equal(
        np.asarray(out_u32), np.asarray(_to_u32_slot(expected, fmt))
    )

  def test_recurrent_state_stream_rejects_out_of_order_heads(self):
    n_v, d_k, d_v = 16, 128, 128
    fmt = rs.RecurrentStateFormat.FP8
    slot_shape = (2, 1, *rs.slot_window_shape(fmt, n_v, d_k, d_v))
    head = jnp.zeros((d_k, d_v), jnp.float32)

    def _make_stream():
      return rs.RecurrentStateStream(
          jax.new_ref(jnp.zeros(slot_shape, jnp.uint32)),
          jax.new_ref(jnp.zeros(slot_shape, jnp.uint32)),
          fmt=fmt,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          window_size=1,
          seq_has_init=[jnp.bool_(True), jnp.bool_(True)],
      )

    with self.assertRaisesRegex(ValueError, "ascending order"):
      _make_stream().store_ckpt_head(0, 1, 0, head)

    s_seq = _make_stream()
    s_seq.store_ckpt_head(0, 0, 0, head)
    with self.assertRaisesRegex(ValueError, "cannot switch"):
      s_seq.store_ckpt_head(1, 1, 0, head)

    s_blk = _make_stream()
    s_blk.store_ckpt_head(0, 0, 0, head)
    with self.assertRaisesRegex(ValueError, "cannot switch"):
      s_blk.store_ckpt_head(0, 9, 0, head)

    with self.assertRaisesRegex(ValueError, "Head index v"):
      _make_stream().load_head(0, n_v)
    with self.assertRaisesRegex(ValueError, "Head index v"):
      _make_stream().store_ckpt_head(0, n_v, 0, head)

  @parameterized.parameters(
      (rs.RecurrentStateFormat.FP8, 1),
      (rs.RecurrentStateFormat.FP8, 2),
      (rs.RecurrentStateFormat.F32, 2),
      (rs.RecurrentStateFormat.BF16, 2),
  )
  def test_recurrent_state_stream_carry_and_flush_cond(
      self, fmt: rs.RecurrentStateFormat, window_size: int
  ):
    n_v, d_k, d_v = 6, 128, 128
    state = _wide_state(7, n_v=n_v)[:1]
    in_slot = _to_u32_slot(state, fmt)
    carry_init = _wide_state(8, n_v=n_v)[:1]
    out_shape = (1, window_size, *rs.slot_window_shape(fmt, n_v, d_k, d_v))
    factors = [0.25 * (w + 1) for w in range(window_size)]
    last_factor = factors[-1]

    @jax.jit
    def run(slot_in, carry_in, is_first, flush_flag):
      in_ref = jax.new_ref(slot_in)
      out_ref = jax.new_ref(jnp.zeros(out_shape, jnp.uint32))
      carry_ref = jax.new_ref(carry_in)
      with rs.RecurrentStateStream(
          in_ref,
          out_ref,
          fmt=fmt,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          window_size=window_size,
          seq_has_init=[jnp.bool_(True)],
          carry_ref=carry_ref,
          seq_is_first_tile=[is_first],
          flush_cond=flush_flag,
      ) as stream:
        loaded = []
        for v in range(n_v):
          h = stream.load_head(0, v)
          loaded.append(h)
          for w_idx, factor in enumerate(factors):
            stream.store_ckpt_head(0, v, w_idx, h * factor)
      return jnp.stack(loaded, axis=0), carry_ref[...], out_ref[...]

    # First tile reads in_slot (not carry_ref) and carries the last window.
    loaded_first, carry_first, out_first_skipped = run(
        in_slot, carry_init, jnp.bool_(True), jnp.bool_(False)
    )
    want_from_slot = _from_u32_slot(in_slot[:, 0], fmt, n_v=n_v, d_k=d_k)[0]
    np.testing.assert_array_equal(
        np.asarray(loaded_first), np.asarray(want_from_slot)
    )
    np.testing.assert_array_equal(
        np.asarray(carry_first[0]), np.asarray(want_from_slot * last_factor)
    )
    np.testing.assert_array_equal(np.asarray(out_first_skipped), 0)

    # Non-first tile reads carry_ref and carries the last window.
    loaded_c, carry_after, out_skipped = run(
        in_slot, carry_init, jnp.bool_(False), jnp.bool_(False)
    )
    np.testing.assert_array_equal(
        np.asarray(loaded_c), np.asarray(carry_init[0])
    )
    np.testing.assert_array_equal(
        np.asarray(carry_after[0]), np.asarray(carry_init[0] * last_factor)
    )
    np.testing.assert_array_equal(np.asarray(out_skipped), 0)

    # flush_cond=True flushes every checkpoint window bit-exact.
    _, _, out_flushed = run(
        in_slot, carry_init, jnp.bool_(False), jnp.bool_(True)
    )
    for w_idx, factor in enumerate(factors):
      want_w = _to_u32_slot(carry_init * factor, fmt)[:, 0]
      np.testing.assert_array_equal(
          np.asarray(out_flushed[:, w_idx]), np.asarray(want_w)
      )

  def test_unpack_slot_to_carry_uninitialized_masks_nan(self):
    n_v, d_k, d_v = 6, 128, 128
    fmt = rs.RecurrentStateFormat.FP8
    slot_shape = (1, 1, *rs.slot_window_shape(fmt, n_v, d_k, d_v))
    poison = jnp.full(slot_shape, jnp.uint32(0xFFFFFFFF))

    @jax.jit
    def run(slot_in):
      in_ref = jax.new_ref(slot_in)
      carry_ref = jax.new_ref(jnp.full((1, n_v, d_k, d_v), jnp.nan))
      rs.unpack_slot_to_carry(
          in_ref,
          carry_ref,
          jnp.bool_(False),
          n_v=n_v,
          d_k=d_k,
          fmt=fmt,
      )
      return carry_ref[...]

    np.testing.assert_array_equal(np.asarray(run(poison)), 0.0)

  def test_resolve_format_and_slot_granules(self):
    self.assertEqual(
        rs.resolve_format("fp8", jnp.float32), rs.RecurrentStateFormat.FP8
    )
    self.assertEqual(rs.resolve_format(None, None), rs.RecurrentStateFormat.F32)
    self.assertEqual(
        rs.resolve_format(None, jnp.float32), rs.RecurrentStateFormat.F32
    )
    self.assertEqual(
        rs.resolve_format(None, jnp.bfloat16), rs.RecurrentStateFormat.BF16
    )
    with self.assertRaisesRegex(
        NotImplementedError, "Unsupported recurrent_dtype"
    ):
      rs.resolve_format(None, jnp.uint32)
    self.assertEqual(
        rs.slot_granules(rs.RecurrentStateFormat.FP8, 8, 128, 128, 128), 264
    )
    with self.assertRaisesRegex(ValueError, "divisible by lane_bytes"):
      rs.slot_granules(rs.RecurrentStateFormat.FP8, 8, 128, 63, 128)

  @parameterized.parameters(*rs.RecurrentStateFormat)
  def test_pallas_roundtrip_kernels_lower_for_tpu(
      self, fmt: rs.RecurrentStateFormat
  ):
    n_v, d_k, d_v = 6, 128, 128
    slot_spec = jax.ShapeDtypeStruct(
        (2, 1, *rs.slot_window_shape(fmt, n_v, d_k, d_v)), jnp.uint32
    )
    carry_slot_spec = jax.ShapeDtypeStruct(
        (1, 1, *rs.slot_window_shape(fmt, n_v, d_k, d_v)), jnp.uint32
    )
    mesh = jax.sharding.AbstractMesh(
        (),
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(mesh):
      stream_exported = jax.export.export(
          jax.jit(
              lambda s, h: _pallas_stream_roundtrip(
                  s,
                  h,
                  fmt=fmt,
                  n_v=n_v,
                  d_k=d_k,
                  d_v=d_v,
                  window_size=2,
                  with_carry_and_flush=True,
              )
          ),
          platforms=["tpu"],
      )(slot_spec, jax.ShapeDtypeStruct((2,), jnp.int32))
      carry_exported = jax.export.export(
          jax.jit(
              lambda s, h: _pallas_carry_roundtrip(
                  s, h, fmt=fmt, n_v=n_v, d_k=d_k, d_v=d_v
              )
          ),
          platforms=["tpu"],
      )(carry_slot_spec, jax.ShapeDtypeStruct((1,), jnp.int32))
    self.assertIn("tpu_custom_call", stream_exported.mlir_module())
    self.assertIn("tpu_custom_call", carry_exported.mlir_module())

  @parameterized.product(
      fmt=tuple(rs.RecurrentStateFormat),
      n_v=(6, 10),
  )
  def test_pallas_stream_and_carry_roundtrip_on_tpu(
      self, fmt: rs.RecurrentStateFormat, n_v: int
  ):
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU backend.")
    d_k, d_v, window_size = 128, 128, 2
    # Use wide, non-symmetric per-column values so row/column transposes fail.
    state = _wide_state(7, n_v=n_v)
    in_slot = _to_u32_slot(state, fmt)
    # Poison sequence 1 with all-1s (NaN bits) and verify has_init=0 zeroes it.
    poison_slot = in_slot.at[1].set(jnp.uint32(0xFFFFFFFF))
    has_init = jnp.array([1, 0], jnp.int32)

    got_stream = _pallas_stream_roundtrip(
        poison_slot,
        has_init,
        fmt=fmt,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        window_size=window_size,
    )
    want_in_0 = _from_u32_slot(in_slot[:1, 0], fmt, n_v=n_v, d_k=d_k)
    zero_slot = _to_u32_slot(jnp.zeros((1, n_v, d_k, d_v), jnp.float32), fmt)[
        0, 0
    ]
    for w_idx in range(window_size):
      want_w = _to_u32_slot(want_in_0 * float(w_idx + 1), fmt)[0, 0]
      np.testing.assert_array_equal(
          np.asarray(got_stream[0, w_idx]), np.asarray(want_w)
      )
      np.testing.assert_array_equal(
          np.asarray(got_stream[1, w_idx]), np.asarray(zero_slot)
      )

    got_carry = _pallas_carry_roundtrip(
        in_slot[:1],
        jnp.array([1], jnp.int32),
        fmt=fmt,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    # Re-packing already-unpacked FP8 values can pick a 2x larger power-of-two
    # column scale when the first pack rounded a column maximum onto a
    # power-of-two boundary. Compare against host-repacked `want_in_0` to check
    # bit-exact TPU-vs-host parity.
    np.testing.assert_array_equal(
        np.asarray(got_carry), np.asarray(_to_u32_slot(want_in_0, fmt))
    )
    got_carry_zero = _pallas_carry_roundtrip(
        poison_slot[1:2],
        jnp.array([0], jnp.int32),
        fmt=fmt,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    np.testing.assert_array_equal(
        np.asarray(got_carry_zero[0, 0]), np.asarray(zero_slot)
    )

    # Pack raw float32 state inside Pallas to verify Mosaic f32->bf16->fp8
    # rounding matches host `pack_state` bit-for-bit on TPU silicon.
    def _pack_raw_kernel(carry_in_ref, out_ref):
      rs.pack_carry_to_slot(
          carry_in_ref, out_ref, n_v=n_v, d_k=d_k, d_v=d_v, fmt=fmt
      )

    got_raw_pack = pl.pallas_call(
        _pack_raw_kernel,
        out_shape=jax.ShapeDtypeStruct(in_slot[:1].shape, jnp.uint32),
        in_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),),
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
    )(state[:1])
    np.testing.assert_array_equal(
        np.asarray(got_raw_pack), np.asarray(in_slot[:1])
    )

  @parameterized.parameters(*rs.RecurrentStateFormat)
  def test_pallas_stream_carry_and_flush_on_tpu(
      self, fmt: rs.RecurrentStateFormat
  ):
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU backend.")
    n_v, d_k, d_v, window_size = 6, 128, 128, 2
    in_slot = _to_u32_slot(_wide_state(11, n_v=n_v)[:1], fmt)
    carry_in = _wide_state(13, n_v=n_v)[:1]
    out_shape = (1, window_size, *rs.slot_window_shape(fmt, n_v, d_k, d_v))
    sentinel = jnp.full(out_shape, jnp.uint32(0xA5A5A5A5))

    # First tile with flush_cond=False reads in_slot and leaves out_slot alone.
    carry_first, out_first = _pallas_stream_carry_flush(
        in_slot,
        carry_in,
        sentinel,
        jnp.array([1, 1, 0], jnp.int32),
        fmt=fmt,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        window_size=window_size,
    )
    want_from_slot = _from_u32_slot(in_slot[:, 0], fmt, n_v=n_v, d_k=d_k)
    np.testing.assert_array_equal(
        np.asarray(carry_first), np.asarray(want_from_slot * 2.0)
    )
    np.testing.assert_array_equal(np.asarray(out_first), np.asarray(sentinel))

    # Non-first tile with flush_cond=False reads carry_in and skips out_slot.
    carry_mid, out_mid = _pallas_stream_carry_flush(
        in_slot,
        carry_in,
        sentinel,
        jnp.array([1, 0, 0], jnp.int32),
        fmt=fmt,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        window_size=window_size,
    )
    np.testing.assert_array_equal(
        np.asarray(carry_mid), np.asarray(carry_in * 2.0)
    )
    np.testing.assert_array_equal(np.asarray(out_mid), np.asarray(sentinel))

    # Non-first tile with flush_cond=True writes every checkpoint bit-exact.
    carry_last, out_last = _pallas_stream_carry_flush(
        in_slot,
        carry_in,
        sentinel,
        jnp.array([1, 0, 1], jnp.int32),
        fmt=fmt,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        window_size=window_size,
    )
    np.testing.assert_array_equal(
        np.asarray(carry_last), np.asarray(carry_in * 2.0)
    )
    for w_idx in range(window_size):
      want_w = _to_u32_slot(carry_in * float(w_idx + 1), fmt)[0, 0]
      np.testing.assert_array_equal(
          np.asarray(out_last[0, w_idx]), np.asarray(want_w)
      )

  def test_fp8_large_finite_values_stay_finite_and_preserve_nan(self):
    n_v, d_k, d_v = 2, 128, 128
    fmt = rs.RecurrentStateFormat.FP8
    bf16_max = float(jnp.finfo(jnp.bfloat16).max)
    # Up to 240 * 2**120 (~3.19e38), pack and unpack both stay finite without
    # overflowing float8_e4m3fn; up to bf16_max (~3.39e38), packed values stay
    # non-NaN.
    extreme_vals = np.array(
        [
            0.0,
            2.0**-126,
            464.0 * (2.0**118),
            -464.0 * (2.0**118),
            240.0 * (2.0**120),
            -240.0 * (2.0**120),
        ],
        dtype=np.float32,
    )
    state_np = np.zeros((1, n_v, d_k, d_v), dtype=np.float32)
    for col, val in enumerate(extreme_vals):
      state_np[0, 0, 0, col] = val
      state_np[0, 1, 1, col] = val
    state = jnp.asarray(state_np)

    packed = rs.pack_state(state, fmt)
    unpacked = rs.unpack_state(packed, fmt, n_v=n_v, d_k=d_k)
    self.assertTrue(bool(jnp.all(jnp.isfinite(unpacked))))
    np.testing.assert_array_equal(
        np.asarray(unpacked), _independent_fp8_quantize_ref(state_np)
    )

    @jax.jit
    def store_extreme(state_in):
      slot = jax.new_ref(
          jnp.zeros((1, 1, rs.packed_rows(fmt, n_v, d_k), d_v), jnp.uint32)
      )
      rs.store_head_block(
          slot,
          0,
          0,
          0,
          [state_in[0, 0], state_in[0, 1]],
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          fmt=fmt,
      )
      return slot[0, 0]

    np.testing.assert_array_equal(
        np.asarray(store_extreme(state)), np.asarray(packed[0])
    )

    # Full finite bfloat16 range (including +/-bf16_max) must pack with no NaN.
    max_bf16_state = (
        state.at[0, 0, 0, 6].set(bf16_max).at[0, 0, 0, 7].set(-bf16_max)
    )
    max_packed = rs.pack_state(max_bf16_state, fmt)
    np.testing.assert_array_equal(
        np.asarray(store_extreme(max_bf16_state)), np.asarray(max_packed[0])
    )
    max_unpacked = rs.unpack_state(max_packed, fmt, n_v=n_v, d_k=d_k)
    self.assertFalse(bool(jnp.any(jnp.isnan(max_unpacked))))

    # Explicit NaN inputs must remain NaN instead of being clamped away.
    nan_state = state.at[0, 0, 0, 0].set(jnp.nan)
    nan_unpacked = rs.unpack_state(
        rs.pack_state(nan_state, fmt), fmt, n_v=n_v, d_k=d_k
    )
    self.assertTrue(bool(jnp.isnan(nan_unpacked[0, 0, 0, 0])))
    self.assertTrue(bool(jnp.all(jnp.isfinite(nan_unpacked[0, 0, :, 1:]))))
    nan_stored_unpacked = rs.unpack_state(
        store_extreme(nan_state)[None], fmt, n_v=n_v, d_k=d_k
    )
    self.assertTrue(bool(jnp.isnan(nan_stored_unpacked[0, 0, 0, 0])))
    self.assertTrue(
        bool(jnp.all(jnp.isfinite(nan_stored_unpacked[0, 0, :, 1:])))
    )

  def test_recurrent_state_stream_rejects_unflushed_block(self):
    n_v, d_k, d_v = 8, 128, 128
    fmt = rs.RecurrentStateFormat.FP8
    slot_shape = (1, 1, *rs.slot_window_shape(fmt, n_v, d_k, d_v))
    head = jnp.zeros((d_k, d_v), jnp.float32)

    with self.assertRaisesRegex(ValueError, "unflushed buffered heads"):
      with rs.RecurrentStateStream(
          jax.new_ref(jnp.zeros(slot_shape, jnp.uint32)),
          jax.new_ref(jnp.zeros(slot_shape, jnp.uint32)),
          fmt=fmt,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          window_size=1,
          seq_has_init=[jnp.bool_(True)],
      ) as stream:
        stream.store_ckpt_head(0, 0, 0, head)

    # An exception raised inside the block must propagate without being masked.
    with self.assertRaisesRegex(RuntimeError, "inner boom"):
      with rs.RecurrentStateStream(
          jax.new_ref(jnp.zeros(slot_shape, jnp.uint32)),
          jax.new_ref(jnp.zeros(slot_shape, jnp.uint32)),
          fmt=fmt,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          window_size=1,
          seq_has_init=[jnp.bool_(True)],
      ) as stream:
        stream.store_ckpt_head(0, 0, 0, head)
        raise RuntimeError("inner boom")

  @parameterized.parameters(1, 4, 6, 8)
  def test_max_abs_8_heads_butterfly_matches_per_head_max(self, blk):
    state = _wide_state(2, n_v=blk)[0].astype(jnp.bfloat16)
    heads = [state[i] for i in range(blk)]
    got = np.asarray(rs._max_abs_8_heads(heads, 128), np.float32)
    self.assertEqual(got.shape, (8, 128))
    for i in range(blk):
      want_i = np.max(np.abs(np.asarray(heads[i], np.float32)), axis=0)
      np.testing.assert_array_equal(got[i], want_i)
    if blk < 8:
      np.testing.assert_array_equal(got[blk:], 0.0)

  def test_format_and_dtype_guards(self):
    dummy_ref = jax.new_ref(jnp.zeros((1, 1, 8, 128), jnp.uint32))
    with self.assertRaisesRegex(ValueError, "requires FP8"):
      rs.load_scale_tile(
          dummy_ref, 0, 0, 0, n_v=8, d_k=128, fmt=rs.RecurrentStateFormat.F32
      )
    with self.assertRaisesRegex(ValueError, "requires FP8"):
      rs.load_head(
          dummy_ref,
          0,
          0,
          0,
          n_v=8,
          d_k=128,
          fmt=rs.RecurrentStateFormat.F32,
          scale_row=jnp.ones((1, 128), jnp.float32),
      )
    with self.assertRaisesRegex(ValueError, "requires FP8"):
      rs.unpack_head(
          jnp.zeros((32, 128), jnp.uint32),
          jnp.ones((1, 128), jnp.float32),
          rs.RecurrentStateFormat.F32,
      )
    with self.assertRaisesRegex(ValueError, "requires FP8"):
      rs.store_head_block(
          dummy_ref,
          0,
          0,
          0,
          [jnp.zeros((128, 128), jnp.float32)] * 8,
          n_v=8,
          d_k=128,
          d_v=128,
          fmt=rs.RecurrentStateFormat.F32,
      )
    with self.assertRaisesRegex(ValueError, "seq_is_first_tile is required"):
      rs.RecurrentStateStream(
          dummy_ref,
          dummy_ref,
          fmt=rs.RecurrentStateFormat.FP8,
          n_v=8,
          d_k=128,
          d_v=128,
          window_size=1,
          seq_has_init=[jnp.bool_(True)],
          carry_ref=jax.new_ref(jnp.zeros((1, 8, 128, 128), jnp.float32)),
      )
    with self.assertRaisesRegex(ValueError, "uint32"):
      rs.unpack_state(
          jnp.zeros(
              (1, rs.packed_rows(rs.RecurrentStateFormat.FP8, 8, 128), 128),
              jnp.float32,
          ),
          rs.RecurrentStateFormat.FP8,
          n_v=8,
          d_k=128,
      )
    with self.assertRaisesRegex(ValueError, "Expected uint32 shape"):
      rs.unpack_state(
          jnp.zeros((1, 10, 128), jnp.uint32),
          rs.RecurrentStateFormat.FP8,
          n_v=8,
          d_k=128,
      )
    with self.assertRaisesRegex(ValueError, "multiple of 32"):
      rs.data_rows_per_head(rs.RecurrentStateFormat.FP8, 48)
    with self.assertRaisesRegex(ValueError, "must be even"):
      rs.data_rows_per_head(rs.RecurrentStateFormat.BF16, 127)
    with self.assertRaisesRegex(ValueError, "multiple of 8"):
      rs.load_scale_tile(
          dummy_ref, 0, 0, 4, n_v=8, d_k=128, fmt=rs.RecurrentStateFormat.FP8
      )
    with self.assertRaisesRegex(ValueError, "v0 must be in"):
      rs.load_scale_tile(
          dummy_ref, 0, 0, 8, n_v=8, d_k=128, fmt=rs.RecurrentStateFormat.FP8
      )
    with self.assertRaisesRegex(ValueError, "multiple of 8"):
      rs.store_head_block(
          dummy_ref,
          0,
          0,
          4,
          [jnp.zeros((128, 128), jnp.float32)],
          n_v=8,
          d_k=128,
          d_v=128,
          fmt=rs.RecurrentStateFormat.FP8,
      )
    with self.assertRaisesRegex(ValueError, "out of bounds"):
      rs.store_head_block(
          dummy_ref,
          0,
          0,
          8,
          [jnp.zeros((128, 128), jnp.float32)],
          n_v=8,
          d_k=128,
          d_v=128,
          fmt=rs.RecurrentStateFormat.FP8,
      )
    for bad_len in (0, 9):
      with self.assertRaisesRegex(ValueError, "heads_blk length"):
        rs.store_head_block(
            dummy_ref,
            0,
            0,
            0,
            [jnp.zeros((128, 128), jnp.float32)] * bad_len,
            n_v=8,
            d_k=128,
            d_v=128,
            fmt=rs.RecurrentStateFormat.FP8,
        )

  def test_layout_and_vmem_validation_guards(self):
    fp8 = rs.RecurrentStateFormat.FP8
    f32 = rs.RecurrentStateFormat.F32
    bf16 = rs.RecurrentStateFormat.BF16

    # Non-positive dimensions and lane counts in layout sizing helpers.
    for bad in (0, -32):
      with self.assertRaisesRegex(ValueError, "d_k must be positive"):
        rs.data_rows_per_head(fp8, bad)
      with self.assertRaisesRegex(ValueError, "n_v must be positive"):
        rs.scale_rows(f32, bad)
      with self.assertRaisesRegex(ValueError, "d_v must be positive"):
        rs.slot_bytes(fp8, 8, 128, bad)
      with self.assertRaisesRegex(ValueError, "num_lanes must be positive"):
        rs.slot_granules(fp8, 8, 128, 128, bad)
      with self.assertRaisesRegex(ValueError, "n_v must be positive"):
        rs.slot_window_shape(f32, bad, 128, 128)

    # Standalone VMEM helper bounds, head shapes, and positive n_v checks.
    slot_rows = rs.packed_rows(fp8, 8, 128)
    valid_slot = jax.new_ref(jnp.zeros((1, 1, slot_rows, 128), jnp.uint32))
    carry = jax.new_ref(jnp.zeros((1, 8, 128, 128), jnp.float32))
    with self.assertRaisesRegex(ValueError, "seq_idx"):
      rs.load_scale_tile(valid_slot, -1, 0, 0, n_v=8, d_k=128, fmt=fp8)
    with self.assertRaisesRegex(ValueError, "ckpt_idx"):
      rs.load_scale_tile(valid_slot, 0, 1, 0, n_v=8, d_k=128, fmt=fp8)
    with self.assertRaisesRegex(ValueError, "n_v must be positive"):
      rs.load_head(
          valid_slot,
          0,
          0,
          0,
          n_v=0,
          d_k=128,
          fmt=fp8,
          scale_row=jnp.ones((1, 128), jnp.float32),
      )
    with self.assertRaisesRegex(ValueError, "Head index v"):
      rs.load_head(
          valid_slot,
          0,
          0,
          -1,
          n_v=8,
          d_k=128,
          fmt=fp8,
          scale_row=jnp.ones((1, 128), jnp.float32),
      )
    # At n_v=32, d_k=128, scale rows occupy rows 1024..1055 (1 head tall);
    # v=32 must fail instead of reading the scale rows as packed FP8 data.
    slot_32 = jax.new_ref(
        jnp.zeros((1, 1, rs.packed_rows(fp8, 32, 128), 128), jnp.uint32)
    )
    with self.assertRaisesRegex(ValueError, "Head index v"):
      rs.load_head(
          slot_32,
          0,
          0,
          32,
          n_v=32,
          d_k=128,
          fmt=fp8,
          scale_row=jnp.ones((1, 128), jnp.float32),
      )
    short_slot = jax.new_ref(jnp.zeros((1, 1, 16, 128), jnp.uint32))
    with self.assertRaisesRegex(ValueError, "exceeds slot rows"):
      rs.load_head(
          short_slot,
          0,
          0,
          0,
          n_v=8,
          d_k=128,
          fmt=fp8,
          scale_row=jnp.ones((1, 128), jnp.float32),
      )
    with self.assertRaisesRegex(ValueError, "must have shape"):
      rs.store_head_block(
          valid_slot,
          0,
          0,
          0,
          [jnp.zeros((64, 128), jnp.float32)] * 8,
          n_v=8,
          d_k=128,
          d_v=128,
          fmt=fp8,
      )
    # Reject partial non-tail and short tail blocks so sibling scale rows are
    # never overwritten with zeros.
    for v0, bad_len, n_v in ((0, 4, 8), (0, 4, 10), (8, 1, 10), (8, 3, 10)):
      with self.assertRaisesRegex(ValueError, "heads_blk length must be"):
        rs.store_head_block(
            valid_slot,
            0,
            0,
            v0,
            [jnp.zeros((128, 128), jnp.float32)] * bad_len,
            n_v=n_v,
            d_k=128,
            d_v=128,
            fmt=fp8,
        )
    with self.assertRaisesRegex(ValueError, "n_v must be positive"):
      rs.unpack_slot_to_carry(
          valid_slot, carry, jnp.bool_(True), n_v=0, d_k=128, fmt=fp8
      )
    with self.assertRaisesRegex(ValueError, "n_v must be positive"):
      rs.pack_carry_to_slot(carry, valid_slot, n_v=0, d_k=128, d_v=128, fmt=fp8)

    # RecurrentStateStream constructor and method index bounds.
    with self.assertRaisesRegex(ValueError, "window_size must be positive"):
      rs.RecurrentStateStream(
          valid_slot,
          valid_slot,
          fmt=fp8,
          n_v=8,
          d_k=128,
          d_v=128,
          window_size=0,
          seq_has_init=[jnp.bool_(True)],
      )
    with self.assertRaisesRegex(ValueError, "seq_is_first_tile length"):
      rs.RecurrentStateStream(
          valid_slot,
          valid_slot,
          fmt=fp8,
          n_v=8,
          d_k=128,
          d_v=128,
          window_size=1,
          seq_has_init=[jnp.bool_(True)],
          carry_ref=carry,
          seq_is_first_tile=[jnp.bool_(True), jnp.bool_(False)],
      )
    stream = rs.RecurrentStateStream(
        valid_slot,
        valid_slot,
        fmt=fp8,
        n_v=8,
        d_k=128,
        d_v=128,
        window_size=1,
        seq_has_init=[jnp.bool_(True)],
    )
    with self.assertRaisesRegex(ValueError, "Sequence index s"):
      stream.load_head(-1, 0)
    with self.assertRaisesRegex(ValueError, "Checkpoint index w_idx"):
      stream.store_ckpt_head(0, 0, -1, jnp.zeros((128, 128), jnp.float32))

    # pack_state and unpack_state rank, dtype, and shape checks for all formats.
    with self.assertRaisesRegex(ValueError, "rank >= 3"):
      rs.pack_state(jnp.zeros((128, 128), jnp.float32), f32)
    with self.assertRaisesRegex(ValueError, "floating dtype"):
      rs.pack_state(jnp.zeros((1, 8, 128, 128), jnp.uint32), f32)
    with self.assertRaisesRegex(ValueError, "must be even"):
      rs.pack_state(jnp.zeros((1, 8, 127, 128), jnp.float32), bf16)
    with self.assertRaisesRegex(ValueError, "Expected float32 shape"):
      rs.unpack_state(
          jnp.zeros((1, 8, 128, 128), jnp.uint32), f32, n_v=8, d_k=128
      )
    with self.assertRaisesRegex(ValueError, "Expected bfloat16 shape"):
      rs.unpack_state(
          jnp.zeros((1, 8, 128, 128), jnp.float32), bf16, n_v=8, d_k=128
      )
    with self.assertRaisesRegex(ValueError, "Expected float32 shape"):
      rs.unpack_state(
          jnp.zeros((1, 4, 128, 128), jnp.float32), f32, n_v=8, d_k=128
      )
    with self.assertRaisesRegex(ValueError, "Expected float32 shape"):
      rs.unpack_state(jnp.zeros((128, 128), jnp.float32), f32, n_v=8, d_k=128)
    with self.assertRaisesRegex(ValueError, "d_v must be positive"):
      rs.unpack_state(
          jnp.zeros((1, 8, 128, 0), jnp.float32), f32, n_v=8, d_k=128
      )


if __name__ == "__main__":
  absltest.main()
