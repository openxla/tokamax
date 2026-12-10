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
"""4.50-bit LSINT4 weight codec, packer, and Pallas TPU tile decoder.

Weight representation:
  Each expert matrix uses bilinear scaling ``W ≈ diag(S) * C * diag(F)``:
    * ``S`` (``[K]`` or ``[E, K]``, optional) is a per-channel input smoothing
      scale applied to activations before dynamic FP8 quantization.
    * ``F`` (``[E, N]``) is a per-output-channel dequantization scale applied
      after MXU accumulation.
    * ``C`` (``[E, K, N]``) is stored in 4.50-bpw LSINT4 with group size
      ``g = 8`` along contraction axis ``K``: eight 4-bit symmetric half-integer
      codes ``FP8_E4M3FN(code + 0.5)`` (``code in [-8, 7]``) plus one 4-bit
      selector ``t in {0..15}`` indexing a 16-entry FP8 byte-offset table
      ``d[0..15]`` (``0 <= d[t] <= 47`` for carry-free, NaN-free byte addition).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
from jax import lax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

GROUP_SIZE = 8
MXU_PACKED_ROWS = 72
DEFAULT_ROW_SCALE_GAMMA = 4.85
DEFAULT_OFFSET_LUT: tuple[int, ...] = (
    0,
    8,
    12,
    16,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
)

# Exact `float8_e4m3fn` raw byte patterns for two's-complement `u4 in 0..15`
# representing `s4 + 0.5` for `s4 in [-8, 7]`:
#   u4 =  0.. 7 (+0.5 .. +7.5): [0x30, 0x3C, 0x42, 0x46, 0x49, 0x4B, 0x4D, 0x4F]
#   u4 =  8..15 (-7.5 .. -0.5): [0xCF, 0xCD, 0xCB, 0xC9, 0xC6, 0xC2, 0xBC, 0xB0]
HALF_INT_U4_F8_BYTES_U8: tuple[int, ...] = (
    0x30,
    0x3C,
    0x42,
    0x46,
    0x49,
    0x4B,
    0x4D,
    0x4F,
    0xCF,
    0xCD,
    0xCB,
    0xC9,
    0xC6,
    0xC2,
    0xBC,
    0xB0,
)


def validate_offset_lut(
    offset_lut: Sequence[int] | np.ndarray | None = None,
) -> tuple[int, ...]:
  """Validates a 16-entry `d[t]` byte-offset LUT (`0 <= d[t] <= 47`)."""
  lut = (
      DEFAULT_OFFSET_LUT
      if offset_lut is None
      else tuple(int(v) for v in offset_lut)
  )
  if len(lut) != 16:
    raise ValueError(f"offset_lut must have length 16, got {len(lut)}.")
  for idx_t, val in enumerate(lut):
    if not (0 <= val <= 47):
      raise ValueError(
          f"Unsafe offset_lut[{idx_t}]={val}; must satisfy 0 <= d[t] <= 47."
      )
  return lut


def _half_int_rows_i32_jax() -> jax.Array:
  """Builds the fixed `(16, 128) int32` half-integer FP8 byte table via iota."""
  rows16 = [int(np.int8(np.uint8(b))) for b in HALF_INT_U4_F8_BYTES_U8]
  words = [
      int(
          np.uint32(rows16[4 * w + 0] & 0xFF)
          | (np.uint32(rows16[4 * w + 1] & 0xFF) << np.uint32(8))
          | (np.uint32(rows16[4 * w + 2] & 0xFF) << np.uint32(16))
          | (np.uint32(rows16[4 * w + 3] & 0xFF) << np.uint32(24))
      )
      for w in range(4)
  ]
  r = lax.broadcasted_iota(jnp.int32, (16, 128), 0)
  g = r >> 2
  packed = jnp.uint32(words[3])
  for w in range(2, -1, -1):
    packed = jnp.where(g == w, jnp.uint32(words[w]), packed)
  byte_u = (packed >> jnp.uint32((r & 3) << 3)) & jnp.uint32(0xFF)
  return jnp.int32(byte_u) - jnp.where(
      byte_u >= jnp.uint32(0x80), jnp.int32(256), jnp.int32(0)
  )


def build_offset_lut_vmem(
    offset_lut: jax.Array | Sequence[int] | np.ndarray | None = None,
) -> jax.Array:
  """Builds the `(32, 128) int32` VMEM LUT from a static or runtime `d[0..15]`.

  Rows `0:16` hold `d[0..15]` (dynamic if `offset_lut` is a runtime `jax.Array`
  of shape `(16,)`), and rows `16:32` hold the fixed signed `int8` patterns for
  `FP8_E4M3FN(code + 0.5)`.
  """
  if isinstance(offset_lut, jax.Array):
    if offset_lut.shape != (16,):
      raise ValueError(
          f"Runtime offset_lut must have shape (16,), got {offset_lut.shape}."
      )
    d_rows = jnp.broadcast_to(offset_lut.astype(jnp.int32)[:, None], (16, 128))
  else:
    lut = validate_offset_lut(offset_lut)
    words = [
        int(
            np.uint32(lut[4 * w + 0] & 0xFF)
            | (np.uint32(lut[4 * w + 1] & 0xFF) << np.uint32(8))
            | (np.uint32(lut[4 * w + 2] & 0xFF) << np.uint32(16))
            | (np.uint32(lut[4 * w + 3] & 0xFF) << np.uint32(24))
        )
        for w in range(4)
    ]
    r = lax.broadcasted_iota(jnp.int32, (16, 128), 0)
    g = r >> 2
    packed = jnp.uint32(words[3])
    for w in range(2, -1, -1):
      packed = jnp.where(g == w, jnp.uint32(words[w]), packed)
    d_rows = ((packed >> jnp.uint32((r & 3) << 3)) & jnp.uint32(0xFF)).astype(
        jnp.int32
    )
  return jnp.concatenate([d_rows, _half_int_rows_i32_jax()], axis=0)


def _build_f8_e4m3_tables() -> np.ndarray:
  vals = np.zeros(256, dtype=np.float32)
  for b in range(256):
    s = -1.0 if (b & 0x80) else 1.0
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 15 and m == 7:
      vals[b] = np.nan
    elif e == 0:
      vals[b] = s * (2.0**-6) * (m / 8.0)
    else:
      vals[b] = s * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
  return vals


F8_E4M3_TABLE = _build_f8_e4m3_tables()
F8_POS_TABLE = F8_E4M3_TABLE[:127].astype(np.float32)


def float32_to_f8e4m3_bytes_np(x: np.ndarray) -> np.ndarray:
  """IEEE round-to-nearest-even `float32` -> raw `uint8` `float8_e4m3fn`."""
  x_f32 = np.asarray(x, dtype=np.float32)
  flat = x_f32.reshape(-1)
  sign_bit = np.where(
      np.signbit(flat) & (flat != 0.0), np.uint8(0x80), np.uint8(0x00)
  )
  ax = np.minimum(np.abs(flat), np.float32(448.0))
  idx_hi = np.clip(np.searchsorted(F8_POS_TABLE, ax, side="left"), 0, 126)
  idx_lo = np.maximum(idx_hi - 1, 0)
  v_lo = F8_POS_TABLE[idx_lo]
  v_hi = F8_POS_TABLE[idx_hi]
  d_lo = np.abs(ax - v_lo)
  d_hi = np.abs(v_hi - ax)
  choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
  mag_byte = np.where(choose_hi, idx_hi, idx_lo).astype(np.uint8)
  out = np.where(ax == 0.0, np.uint8(0), sign_bit | mag_byte)
  return out.reshape(x_f32.shape)


def _bf16_round_np(x: np.ndarray) -> np.ndarray:
  u = np.asarray(x, dtype=np.float32).view(np.uint32)
  u16 = (
      (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))
      >> np.uint32(16)
  ).astype(np.uint16)
  return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def quantize_row_scale_np(
    raw_scale: np.ndarray, row_scale_dtype: str = "bfloat16"
) -> np.ndarray:
  """Quantizes per-row scales `[E, N]` to `bfloat16` or `float32`."""
  s = np.maximum(np.asarray(raw_scale, dtype=np.float32), np.float32(1e-30))
  if row_scale_dtype == "float32":
    return s
  if row_scale_dtype == "bfloat16":
    return _bf16_round_np(s)
  raise ValueError(f"Unsupported row_scale_dtype={row_scale_dtype!r}.")


def permute_k_tiles_np(
    arr: np.ndarray,
    group_k: int = GROUP_SIZE,
    axis: int = -1,
    inverse: bool = False,
) -> np.ndarray:
  """Within-256 contraction tile transpose `(256 // g, g) <-> (g, 256 // g)`."""
  axis = axis % arr.ndim
  dim = arr.shape[axis]
  if dim % 256 != 0 or 256 % group_k != 0:
    raise ValueError(f"Expected dim % 256 == 0, got dim={dim}.")
  n_ks = dim // 256
  n_g = 256 // group_k
  sub_shape = (n_ks, n_g, group_k) if not inverse else (n_ks, group_k, n_g)
  new_shape = arr.shape[:axis] + sub_shape + arr.shape[axis + 1 :]
  swapped = np.swapaxes(arr.reshape(new_shape), axis + 1, axis + 2)
  return np.ascontiguousarray(swapped.reshape(arr.shape))


def permute_k_tiles_jax(
    arr: jax.Array,
    group_k: int = GROUP_SIZE,
    axis: int = -1,
    inverse: bool = False,
) -> jax.Array:
  """JAX equivalent of `permute_k_tiles_np`."""
  axis = axis % arr.ndim
  dim = arr.shape[axis]
  if dim % 256 != 0 or 256 % group_k != 0:
    raise ValueError(f"Expected dim % 256 == 0, got dim={dim}.")
  n_ks = dim // 256
  n_g = 256 // group_k
  sub_shape = (n_ks, n_g, group_k) if not inverse else (n_ks, group_k, n_g)
  new_shape = arr.shape[:axis] + sub_shape + arr.shape[axis + 1 :]
  return jnp.swapaxes(arr.reshape(new_shape), axis + 1, axis + 2).reshape(
      arr.shape
  )


def permute_gate_up_cols_np(
    arr: np.ndarray,
    dn_group_k: int = GROUP_SIZE,
    axis: int = -1,
    inverse: bool = False,
) -> np.ndarray:
  """Permutes `gate [0:I]` and `up [I:2I]` columns to match `W_down` order."""
  axis = axis % arr.ndim
  n_dim = arr.shape[axis]
  if n_dim % 2 != 0 or (n_dim // 2) % 256 != 0:
    raise ValueError(f"Expected even N with (N // 2) % 256 == 0, got {n_dim}.")
  half = n_dim // 2
  sl_g = [slice(None)] * arr.ndim
  sl_u = [slice(None)] * arr.ndim
  sl_g[axis] = slice(0, half)
  sl_u[axis] = slice(half, n_dim)
  g_p = permute_k_tiles_np(arr[tuple(sl_g)], dn_group_k, axis=axis, inverse=inverse)
  u_p = permute_k_tiles_np(arr[tuple(sl_u)], dn_group_k, axis=axis, inverse=inverse)
  return np.concatenate([g_p, u_p], axis=axis)


def permute_gate_up_cols_jax(
    arr: jax.Array,
    dn_group_k: int = GROUP_SIZE,
    axis: int = -1,
    inverse: bool = False,
) -> jax.Array:
  """JAX equivalent of `permute_gate_up_cols_np`."""
  axis = axis % arr.ndim
  n_dim = arr.shape[axis]
  half = n_dim // 2
  g_p = permute_k_tiles_jax(
      lax.slice_in_dim(arr, 0, half, axis=axis),
      dn_group_k,
      axis=axis,
      inverse=inverse,
  )
  u_p = permute_k_tiles_jax(
      lax.slice_in_dim(arr, half, n_dim, axis=axis),
      dn_group_k,
      axis=axis,
      inverse=inverse,
  )
  return jnp.concatenate([g_p, u_p], axis=axis)


def quantize_activations_fp8_jax(
    x_bf16: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Dynamic per-token FP8 quantization (`nextafter(amax / 448, +inf)`)."""
  amax = jnp.max(jnp.abs(x_bf16), axis=-1, keepdims=True).astype(jnp.float32)
  raw_sc = amax * jnp.float32(1.0 / 448.0)
  sc_next = lax.bitcast_convert_type(
      lax.bitcast_convert_type(raw_sc, jnp.uint32) + jnp.uint32(1), jnp.float32
  )
  scale = jnp.where(amax > 0.0, sc_next, jnp.float32(1.0))
  norm_bf = (x_bf16.astype(jnp.float32) / scale).astype(jnp.bfloat16)
  q_f8 = jnp.clip(
      norm_bf, jnp.bfloat16(-448.0), jnp.bfloat16(448.0)
  ).astype(jnp.float8_e4m3fn)
  return q_f8, scale


def lsint4_decode_table_np(
    offset_lut: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
  """Returns the `[16(t), 16(q)] float32` LSINT4 codebook table."""
  d_u8 = np.asarray(validate_offset_lut(offset_lut), dtype=np.uint8)[:, None]
  half_int_vals = (
      (np.arange(16, dtype=np.int32) - 8).astype(np.float32) + np.float32(0.5)
  )
  b_hw = float32_to_f8e4m3_bytes_np(half_int_vals)[None, :]
  return F8_E4M3_TABLE[(b_hw + d_u8).astype(np.uint8)].astype(np.float32)


def _apply_channel_scale_inv_np(
    w_f32: np.ndarray, s_k: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
  if s_k is None:
    return w_f32, None
  e_cnt, k_dim, _ = w_f32.shape
  s_arr = np.asarray(s_k, dtype=np.float32)
  if s_arr.ndim == 1:
    s_k_f32 = s_arr.reshape(k_dim)
    return w_f32 / s_k_f32[None, :, None], s_k_f32
  if s_arr.shape[0] == 1 and e_cnt > 1:
    s_k_f32 = np.repeat(s_arr.reshape(1, k_dim), e_cnt, axis=0)
  else:
    s_k_f32 = s_arr.reshape(e_cnt, k_dim)
  return w_f32 / s_k_f32[:, :, None], s_k_f32


@dataclass(frozen=True)
class EncodedLsint4Weights:
  """Quantized 4.50-bpw LSINT4 weights and original-order FP8-MXU reference."""

  q_codes: np.ndarray
  microscales_raw: np.ndarray
  row_scale_eff: np.ndarray
  s_k: np.ndarray | None
  w_deq_orig_order: np.ndarray
  w_mxu_f32: np.ndarray


@dataclass(frozen=True)
class PackedLsint4MoeWeights:
  """Ready-to-run packed LSINT4 MoE weights and aligned per-row scales."""

  w_gu_packed: np.ndarray
  w_gu_scale: np.ndarray
  w_dn_packed: np.ndarray
  w_dn_scale: np.ndarray
  offset_lut: np.ndarray


def encode_lsint4_weights_np(
    w_ekn: np.ndarray,
    s_k: np.ndarray | None = None,
    row_scale_dtype: str = "bfloat16",
    scale_search: str = "mse",
    permute_n_for_down_group: int | None = None,
    offset_lut: Sequence[int] | np.ndarray | None = None,
) -> EncodedLsint4Weights:
  """Quantizes `w_ekn [E, K, N]` into 4.50-bpw LSINT4 (`W ≈ diag(S)*C*diag(F)`)."""
  w_f32 = np.asarray(w_ekn, dtype=np.float32)
  e_cnt, k_dim, n_dim = w_f32.shape
  if k_dim % 256 != 0 or n_dim % 256 != 0:
    raise ValueError(f"Expected K, N % 256 == 0, got {(k_dim, n_dim)}.")

  w_bar, s_k_f32 = _apply_channel_scale_inv_np(w_f32, s_k)
  col_amax = np.max(np.abs(w_bar), axis=1)
  tab = lsint4_decode_table_np(offset_lut=offset_lut)
  peak = float(np.max(np.abs(tab)))
  order = np.argsort(tab, axis=1, kind="stable")
  tab_sorted = np.take_along_axis(tab, order, axis=1)

  col_rms = np.maximum(
      np.sqrt(np.mean(np.square(w_bar.astype(np.float64)), axis=1)).astype(
          np.float32
      ),
      1e-24,
  )
  f_rms = col_rms * np.float32(DEFAULT_ROW_SCALE_GAMMA / peak)
  f_amax = np.maximum(col_amax / np.float32(peak), 1e-24)

  if scale_search == "amax":
    f_candidates = [quantize_row_scale_np(f_amax, row_scale_dtype)]
  else:
    f_lo = np.minimum(f_rms, f_amax)
    f_mid = np.sqrt(f_lo * f_amax).astype(np.float32)
    f_candidates = [
        quantize_row_scale_np(np.maximum(f_lo, 1e-24), row_scale_dtype),
        quantize_row_scale_np(np.maximum(f_mid, 1e-24), row_scale_dtype),
        quantize_row_scale_np(f_amax, row_scale_dtype),
    ]

  order_u8 = order.astype(np.uint8)
  n_groups = k_dim // GROUP_SIZE
  m_bytes = np.zeros((e_cnt, n_groups, n_dim), dtype=np.uint8)
  q_spec_best = np.zeros((e_cnt, n_groups, GROUP_SIZE, n_dim), dtype=np.uint8)
  best_f = np.zeros((e_cnt, n_dim), dtype=np.float32)

  for e in range(e_cnt):
    w_e = w_bar[e]
    best_r_err = np.full((n_dim,), np.inf, dtype=np.float64)
    best_f_e = f_candidates[0][e]
    best_t_e = np.zeros((n_groups, n_dim), dtype=np.uint8)
    best_q_e = np.zeros((n_groups, GROUP_SIZE, n_dim), dtype=np.uint8)

    for f_cand in f_candidates:
      fc_e = f_cand[e]
      w_grp = (w_e / fc_e[None, :]).reshape(n_groups, GROUP_SIZE, n_dim)
      b_err = np.full((n_groups, n_dim), np.inf, dtype=np.float32)
      b_t = np.zeros((n_groups, n_dim), dtype=np.uint8)
      b_q = np.zeros((n_groups, GROUP_SIZE, n_dim), dtype=np.uint8)
      for t_code in range(16):
        sv = tab_sorted[t_code]
        mids = np.float32(0.5) * (sv[:-1] + sv[1:])
        idx = np.searchsorted(mids, w_grp, side="left")
        rec = sv[idx]
        err = np.sum(np.square(w_grp - rec), axis=1)
        better = err < b_err
        b_err = np.where(better, err, b_err)
        b_t = np.where(better, np.uint8(t_code), b_t)
        b_q = np.where(better[:, None, :], order_u8[t_code][idx], b_q)
      tot_r_err = np.sum(b_err.astype(np.float64), axis=0) * np.square(
          fc_e.astype(np.float64)
      )
      imp = tot_r_err < best_r_err
      best_r_err = np.where(imp, tot_r_err, best_r_err)
      best_f_e = np.where(imp, fc_e, best_f_e)
      best_t_e = np.where(imp[None, :], b_t, best_t_e)
      best_q_e = np.where(imp[None, None, :], b_q, best_q_e)

    best_f[e] = best_f_e
    m_bytes[e] = best_t_e
    q_spec_best[e] = best_q_e

  q_orig = (
      ((q_spec_best.astype(np.int32) - 8) & 0xF).astype(np.uint8)
  ).reshape(e_cnt, k_dim, n_dim)
  w_mxu_f32 = (
      tab[m_bytes[:, :, None, :].astype(np.int64), q_spec_best.astype(np.int64)]
      .reshape(e_cnt, k_dim, n_dim)
      .astype(np.float32)
  )
  row_scale_eff = quantize_row_scale_np(best_f, row_scale_dtype)

  w_deq_orig = w_mxu_f32 * row_scale_eff[:, None, :]
  if s_k_f32 is not None:
    w_deq_orig = w_deq_orig * (
        s_k_f32[None, :, None] if s_k_f32.ndim == 1 else s_k_f32[:, :, None]
    )

  q_perm = permute_k_tiles_np(q_orig, GROUP_SIZE, axis=1)
  m_perm = m_bytes
  rs_perm = row_scale_eff
  if permute_n_for_down_group is not None:
    q_perm = permute_gate_up_cols_np(q_perm, permute_n_for_down_group, axis=2)
    m_perm = permute_gate_up_cols_np(m_perm, permute_n_for_down_group, axis=2)
    rs_perm = permute_gate_up_cols_np(rs_perm, permute_n_for_down_group, axis=1)

  return EncodedLsint4Weights(
      q_codes=q_perm,
      microscales_raw=m_perm,
      row_scale_eff=rs_perm,
      s_k=s_k_f32,
      w_deq_orig_order=w_deq_orig,
      w_mxu_f32=w_mxu_f32,
  )


def pack_lsint4_weights_u32_np(enc: EncodedLsint4Weights) -> np.ndarray:
  """Packs encoded weights into `uint32[E, (K//256)*(N//512), 2, 72, 128]`."""
  q_ekn = enc.q_codes
  m_ehk = enc.microscales_raw
  e_cnt, k_dim, n_dim = q_ekn.shape
  if k_dim % 256 != 0 or n_dim % 512 != 0:
    raise ValueError(
        f"Expected K % 256 == 0 and N % 512 == 0, got {(k_dim, n_dim)}."
    )
  n_ks = k_dim // 256
  n_nb = n_dim // 512

  q_nibs = (q_ekn.astype(np.uint8) & np.uint8(0x0F)).reshape(
      e_cnt, n_ks, 2, 32, 4, n_nb, 2, 2, 128
  )
  q_t = np.transpose(q_nibs, (0, 1, 5, 6, 7, 2, 3, 4, 8))
  w_paired_u8 = (
      q_t[..., 0, :, :, :] | (q_t[..., 1, :, :, :] << np.uint8(4))
  ).astype(np.uint32)
  w_b_shifts = (np.arange(4, dtype=np.uint32) * np.uint32(8))[
      None, None, None, None, None, None, :, None
  ]
  w_64 = np.sum(w_paired_u8 << w_b_shifts, axis=-2, dtype=np.uint32).reshape(
      e_cnt, n_ks, n_nb, 2, 64, 128
  )

  m_t = np.transpose(
      (m_ehk.astype(np.uint8) & np.uint8(0x0F)).reshape(
          e_cnt, n_ks, 32, n_nb, 2, 2, 128
      ),
      (0, 1, 3, 4, 5, 2, 6),
  )
  paired_u8 = (
      (m_t[..., 0, :, :] | (m_t[..., 1, :, :] << np.uint8(4)))
      .reshape(e_cnt, n_ks, n_nb, 2, 8, 4, 128)
      .astype(np.uint32)
  )
  b_shifts = (np.arange(4, dtype=np.uint32) * np.uint32(8))[
      None, None, None, None, None, :, None
  ]
  sc_8 = np.sum(paired_u8 << b_shifts, axis=5, dtype=np.uint32)

  return np.concatenate([w_64, sc_8], axis=4).reshape(
      e_cnt, n_ks * n_nb, 2, MXU_PACKED_ROWS, 128
  )


def pack_lsint4_moe_weights_np(
    w_gu: np.ndarray,
    w_dn: np.ndarray,
    *,
    s_gu: np.ndarray | None = None,
    s_dn: np.ndarray | None = None,
    offset_lut: Sequence[int] | np.ndarray | None = None,
    row_scale_dtype: str = "bfloat16",
    scale_search: str = "mse",
) -> PackedLsint4MoeWeights:
  """Encodes and packs `w_gu [E, H, 2*I]` and `w_dn [E, I, H]` for `lsint4_moe`."""
  lut = validate_offset_lut(offset_lut)
  enc_gu = encode_lsint4_weights_np(
      w_gu,
      s_k=s_gu,
      row_scale_dtype=row_scale_dtype,
      scale_search=scale_search,
      permute_n_for_down_group=GROUP_SIZE,
      offset_lut=lut,
  )
  enc_dn = encode_lsint4_weights_np(
      w_dn,
      s_k=s_dn,
      row_scale_dtype=row_scale_dtype,
      scale_search=scale_search,
      permute_n_for_down_group=None,
      offset_lut=lut,
  )
  rs_dt = np.float32 if row_scale_dtype == "float32" else jnp.bfloat16
  return PackedLsint4MoeWeights(
      w_gu_packed=pack_lsint4_weights_u32_np(enc_gu),
      w_gu_scale=np.asarray(enc_gu.row_scale_eff, dtype=rs_dt),
      w_dn_packed=pack_lsint4_weights_u32_np(enc_dn),
      w_dn_scale=np.asarray(enc_dn.row_scale_eff, dtype=rs_dt),
      offset_lut=np.asarray(lut, dtype=np.int32),
  )


def decode_mxu_bytes_np(
    tile: np.ndarray,
    offsets: Sequence[int] | np.ndarray = DEFAULT_OFFSET_LUT,
) -> np.ndarray:
  """Decodes one `[72, 128]` LSINT4 MXU tile into raw `uint8[256, 256]` FP8."""
  if tile.shape != (MXU_PACKED_ROWS, 128) or tile.dtype not in (
      np.uint32,
      np.int32,
  ):
    raise ValueError(
        f"Expected uint32/int32[72, 128] tile, got {tile.shape} {tile.dtype}."
    )
  tile_u32 = np.ascontiguousarray(tile).view(np.uint32)
  base_bytes = np.asarray(HALF_INT_U4_F8_BYTES_U8, dtype=np.uint8)
  off_u8 = np.asarray(validate_offset_lut(offsets), dtype=np.uint8)
  shifts = np.arange(4, dtype=np.uint32)[None, :, None] * np.uint32(8)
  weights = (
      ((tile_u32[:64, None, :] >> shifts) & np.uint32(255))
      .astype(np.uint8)
      .reshape(2, 128, 128)
  )
  selectors = (
      ((tile_u32[64:, None, :] >> shifts) & np.uint32(255))
      .astype(np.uint8)
      .reshape(32, 128)
  )
  nibble = np.concatenate((weights & np.uint8(15), weights >> np.uint8(4)), axis=1)
  t = np.stack((selectors & np.uint8(15), selectors >> np.uint8(4)))
  res = base_bytes[nibble] + np.tile(off_u8[t], (1, 8, 1))
  return np.concatenate((res[0], res[1]), axis=1)


def decode_packed_lsint4_jax(
    packed: jax.Array,
    k_dim: int,
    n_dim: int,
    offset_lut: jax.Array | Sequence[int] | np.ndarray | None = None,
    *,
    unpermute_gate_up_cols: bool = False,
) -> jax.Array:
  """Pure-JAX dynamic decoder for `[E, tiles, 2, 72, 128]` -> `[E, K, N]` FP8.

  Supports a runtime `offset_lut` `jax.Array` of shape `(16,)` without
  compile-time specialization on `d[0..15]`.
  """
  e_cnt = packed.shape[0]
  n_ks = k_dim // 256
  n_nb = n_dim // 512
  packed_u32 = lax.bitcast_convert_type(packed, jnp.uint32).reshape(
      e_cnt, n_ks, n_nb, 2, MXU_PACKED_ROWS, 128
  )
  if isinstance(offset_lut, jax.Array):
    off_u8 = offset_lut.astype(jnp.uint8)
  else:
    off_u8 = jnp.asarray(validate_offset_lut(offset_lut), dtype=jnp.uint8)
  base_u8 = jnp.asarray(HALF_INT_U4_F8_BYTES_U8, dtype=jnp.uint8)

  shifts = (jnp.arange(4, dtype=jnp.uint32) * jnp.uint32(8))[
      None, None, None, None, None, :, None
  ]
  w_bytes = (
      ((packed_u32[..., :64, None, :] >> shifts) & jnp.uint32(0xFF))
      .astype(jnp.uint8)
      .reshape(e_cnt, n_ks, n_nb, 2, 2, 128, 128)
  )
  sc_bytes = (
      ((packed_u32[..., 64:, None, :] >> shifts) & jnp.uint32(0xFF))
      .astype(jnp.uint8)
      .reshape(e_cnt, n_ks, n_nb, 2, 32, 128)
  )
  nibs = jnp.concatenate(
      [w_bytes & jnp.uint8(0x0F), w_bytes >> jnp.uint8(4)], axis=-2
  )  # [E, n_ks, n_nb, 2(mxu), 2(col128), 256(k), 128(n)]
  t_sel = jnp.stack(
      [sc_bytes & jnp.uint8(0x0F), sc_bytes >> jnp.uint8(4)], axis=-3
  )  # [E, n_ks, n_nb, 2(mxu), 2(col128), 32(g), 128(n)]
  d_tile = jnp.tile(off_u8[t_sel], (1, 1, 1, 1, 1, 8, 1))
  f8_bytes = (base_u8[nibs] + d_tile).astype(jnp.uint8)
  f8 = lax.bitcast_convert_type(f8_bytes, jnp.float8_e4m3fn)
  # [E, n_ks, n_nb, 2, 2, 256, 128] -> [E, n_ks, 256, n_nb, 2, 2, 128] -> [E, K, N]
  w_ekn = (
      jnp.transpose(f8, (0, 1, 5, 2, 3, 4, 6))
      .reshape(e_cnt, k_dim, n_dim)
  )
  w_ekn = permute_k_tiles_jax(w_ekn, GROUP_SIZE, axis=1, inverse=True)
  if unpermute_gate_up_cols:
    w_ekn = permute_gate_up_cols_jax(w_ekn, GROUP_SIZE, axis=2, inverse=True)
  return w_ekn


def dynamic_gather_2d_pallas(
    lut: jax.Array, idx: jax.Array, axis: int = 0
) -> jax.Array:
  """1-VREG `lax.gather` (`PROMISE_IN_BOUNDS`) lowering to `tpu.dynamic_gather`."""
  batch_dim = 1 - axis
  dnums = lax.GatherDimensionNumbers(
      offset_dims=(),
      collapsed_slice_dims=(axis,),
      start_index_map=(axis,),
      operand_batching_dims=(batch_dim,),
      start_indices_batching_dims=(batch_dim,),
  )
  return lax.gather(
      lut,
      idx[:, :, None],
      dnums,
      slice_sizes=(1, 1),
      mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
  )


def decode_lsint4_mxu_tile_pallas(
    mxu_ref: jax.Array, lut0: jax.Array
) -> jax.Array:
  """Decodes one `[72, 128] uint32/int32` LSINT4 tile into `[256, 256]` FP8."""
  lut_d = lut0[0:16, :]
  lut_c = lut0[16:32, :]
  w0_w32 = mxu_ref[0:32, :]
  w1_w32 = mxu_ref[32:64, :]
  sc8_w32 = mxu_ref[64:72, :]
  w_dt = w0_w32.dtype
  mask_0f = jnp.asarray(0x0F0F0F0F, dtype=w_dt)
  sh4 = jnp.asarray(4, dtype=w_dt)
  lo0 = pltpu.bitcast(w0_w32 & mask_0f, jnp.int8)
  hi0 = pltpu.bitcast((w0_w32 >> sh4) & mask_0f, jnp.int8)
  lo1 = pltpu.bitcast(w1_w32 & mask_0f, jnp.int8)
  hi1 = pltpu.bitcast((w1_w32 >> sh4) & mask_0f, jnp.int8)
  c0 = pltpu.bitcast(
      jnp.concatenate(
          [
              dynamic_gather_2d_pallas(lut_c, lo0, axis=0),
              dynamic_gather_2d_pallas(lut_c, hi0, axis=0),
          ],
          axis=0,
      ),
      jnp.uint32,
  )
  c1 = pltpu.bitcast(
      jnp.concatenate(
          [
              dynamic_gather_2d_pallas(lut_c, lo1, axis=0),
              dynamic_gather_2d_pallas(lut_c, hi1, axis=0),
          ],
          axis=0,
      ),
      jnp.uint32,
  )
  t0 = pltpu.bitcast(sc8_w32 & mask_0f, jnp.int8)
  t1 = pltpu.bitcast((sc8_w32 >> sh4) & mask_0f, jnp.int8)
  d0 = pltpu.bitcast(dynamic_gather_2d_pallas(lut_d, t0, axis=0), jnp.uint32)
  d1 = pltpu.bitcast(dynamic_gather_2d_pallas(lut_d, t1, axis=0), jnp.uint32)
  return jnp.concatenate(
      [
          pltpu.bitcast(c0 + jnp.tile(d0, (8, 1)), jnp.float8_e4m3fn),
          pltpu.bitcast(c1 + jnp.tile(d1, (8, 1)), jnp.float8_e4m3fn),
      ],
      axis=1,
  )


def push_lsint4_mxu_tile_pallas(
    slot_ref, tile_idx: int, staging_reg: int, lut0: jax.Array
) -> None:
  """Decodes and pushes one `[2, 72, 128]` LSINT4 tile pair to Dual-MXU."""
  r0 = decode_lsint4_mxu_tile_pallas(slot_ref[tile_idx, 0, :, :], lut0=lut0)
  pltpu.matmul_push_rhs(r0, staging_register=staging_reg, mxu_index=0)
  r1 = decode_lsint4_mxu_tile_pallas(slot_ref[tile_idx, 1, :, :], lut0=lut0)
  pltpu.matmul_push_rhs(r1, staging_register=staging_reg, mxu_index=1)


def nextafter_div448_pallas(row_amax_128: jax.Array) -> jax.Array:
  """Hardware `nextafter(row_amax / 448.0, +inf)` with `amax == 0 -> 1.0`."""
  raw_sc = row_amax_128 * jnp.float32(1.0 / 448.0)
  sc_next = pltpu.bitcast(
      pltpu.bitcast(raw_sc, jnp.uint32) + jnp.uint32(1), jnp.float32
  )
  return jnp.where(row_amax_128 > 0.0, sc_next, jnp.float32(1.0))
