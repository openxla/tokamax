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
"""Fused Pallas/Mosaic TPU forward and backward kernels for Muir attention."""

import dataclasses
import functools
import math
from typing import Literal

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.muir import reference

Array = jax.Array

# Matches the TPU 8-sublane T(8, 128) VMEM tile so strictly lower-triangular
# 8x8 leaf blocks invert exactly in 2 Neumann squarings ((I - L)(I + L^2)(I + L^4)).
_LEAF_SIZE = 8
# Default TPU (sublane, lane) vector tile alignment matching
# pltpu.get_tpu_info().num_sublanes / .num_lanes (also used for CPU interpret).
_SUBLANE_ALIGN = 8
_TPU_LANE_ALIGN = 128
_LOG2E = 1.0 / math.log(2.0)
_TPU_VMEM_USAGE_FRACTION = 0.9
_MB2_MIN_VMEM_CAPACITY_BYTES = 32 * 1024 * 1024

_RmsMode = Literal["none", "1d", "2d_shared", "2d_full"]


@dataclasses.dataclass(frozen=True)
class TpuLimits:
  """Subset of TPU hardware parameters used to size Muir Pallas tiles.

  Attributes:
    vmem_capacity_bytes: Total VMEM capacity per TensorCore in bytes.
    vmem_limit_bytes: Usable VMEM budget passed to Mosaic compiler parameters.
    num_sublanes: Hardware sublane tile size along the minor-1 dimension.
    num_lanes: Hardware lane tile size along the minor-0 dimension.
  """

  vmem_capacity_bytes: int
  vmem_limit_bytes: int
  num_sublanes: int
  num_lanes: int


def get_tpu_limits(*, interpret: bool = False) -> TpuLimits:
  """Returns TPU VMEM and lane limits, with a safe fallback in interpret mode."""
  try:
    tpu_info = pltpu.get_tpu_info()
  except (RuntimeError, ValueError):
    if not interpret:
      raise
    vmem_capacity = 16 * 1024 * 1024
    return TpuLimits(
        vmem_capacity_bytes=vmem_capacity,
        vmem_limit_bytes=int(vmem_capacity * _TPU_VMEM_USAGE_FRACTION),
        num_sublanes=_SUBLANE_ALIGN,
        num_lanes=_TPU_LANE_ALIGN,
    )
  vmem_capacity = int(tpu_info.vmem_capacity_bytes)
  return TpuLimits(
      vmem_capacity_bytes=vmem_capacity,
      vmem_limit_bytes=int(vmem_capacity * _TPU_VMEM_USAGE_FRACTION),
      num_sublanes=int(tpu_info.num_sublanes),
      num_lanes=int(tpu_info.num_lanes),
  )


def _align_up(value: int, multiple: int) -> int:
  """Rounds ``value`` up to the next multiple of ``multiple``."""
  return ((value + multiple - 1) // multiple) * multiple


def _select_mini_batch(
    bh: int,
    requested_mb: int | None,
    orig_dtype: jax.typing.DTypeLike,
    use_interpret: bool,
    *,
    d_k: int = _TPU_LANE_ALIGN,
    d_v: int = _TPU_LANE_ALIGN,
    chunk_size: int = 256,
    vmem_capacity_bytes: int | None = None,
) -> int:
  """Selects head mini-batch ``MB`` dividing ``B * H`` from VMEM capacity."""
  if requested_mb is not None:
    if requested_mb < 1 or bh % requested_mb != 0:
      raise ValueError(
          f"mini_batch={requested_mb} must be >= 1 and divide B*H={bh}."
      )
    return requested_mb
  if vmem_capacity_bytes is None:
    vmem_capacity_bytes = get_tpu_limits(
        interpret=use_interpret
    ).vmem_capacity_bytes
  if (
      not use_interpret
      and orig_dtype == jnp.bfloat16
      and bh % 2 == 0
      and d_k <= _TPU_LANE_ALIGN
      and d_v <= _TPU_LANE_ALIGN
      and chunk_size <= 256
      and vmem_capacity_bytes >= _MB2_MIN_VMEM_CAPACITY_BYTES
  ):
    return 2
  return 1


def _estimate_tile_vmem_bytes(
    *,
    mb: int,
    chunk_size: int,
    d_k: int,
    d_v: int,
    work_dtype: jax.typing.DTypeLike,
    rematerialize: bool,
    has_rms: bool,
    has_gate: bool,
) -> int:
  """Estimates peak Pallas kernel VMEM footprint (bytes) for fwd/bwd tiles."""
  elem_bytes = jnp.dtype(work_dtype).itemsize
  f32_bytes = 4
  has_epilogue = has_rms or has_gate

  # Backward dominates forward in tile count; count double-buffered chunk DMA
  # refs, single-buffered edge/scratch refs, and core float32 working tiles.
  streamed = (
      6 * mb * chunk_size * d_k * elem_bytes  # q_hat, k, k_hat + grads
      + 2 * mb * chunk_size * d_k * f32_bytes  # log_alpha + d_log_alpha
      + 2 * mb * chunk_size * d_v * elem_bytes  # do_out + dv_hat
      + mb * d_k * d_v * f32_bytes  # s_saved
  )
  if rematerialize:
    streamed += mb * chunk_size * d_v * elem_bytes  # v_hat
  else:
    streamed += 2 * mb * chunk_size * chunk_size * elem_bytes  # M, T^{-1}
    streamed += mb * chunk_size * (d_v + d_k) * elem_bytes  # Z = [U, Y]
    if has_epilogue:
      streamed += mb * chunk_size * d_v * elem_bytes  # o_raw_saved
  if has_gate:
    streamed += 2 * mb * chunk_size * d_v * elem_bytes  # out_gate + dout_gate

  fixed = 3 * mb * d_k * d_v * f32_bytes  # ds_final, ds_init, ds_scratch
  if has_rms:
    fixed += 3 * mb * _SUBLANE_ALIGN * d_v * f32_bytes  # w_rms + grads/scratch

  temps = (
      2 * mb * chunk_size * chunk_size * f32_bytes
      + 2 * mb * chunk_size * d_k * f32_bytes
      + mb * d_k * d_v * f32_bytes
  )
  return 2 * streamed + fixed + temps


def _safe_sigmoid_f32(x_f32: Array) -> Array:
  """Evaluates float32 sigmoid via clamped VPU ``exp2`` without ``inf`` NaNs."""
  x_f32 = jnp.asarray(x_f32, dtype=jnp.float32)
  clamped = jnp.clip(x_f32, -80.0, 80.0)
  return 1.0 / (1.0 + jnp.exp2(-_LOG2E * clamped))


def _safe_exp2_neg(x_f32: Array) -> Array:
  """Evaluates ``2 ** min(x, 0)`` safely across arbitrarily negative decays."""
  x_f32 = jnp.asarray(x_f32, dtype=jnp.float32)
  clamped = jnp.clip(x_f32, -125.0, 0.0)
  return jnp.where(x_f32 <= -125.0, 0.0, jnp.exp2(clamped))


# ==============================================================================
# MXU Mixed-Precision and Split-BFloat16 Primitives
# ==============================================================================


def _dot_batched(
    lhs: Array,
    rhs: Array,
    *,
    lhs_t: bool = False,
    rhs_t: bool = False,
    high_prec: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.float32,
) -> Array:
  """Executes 3D batched GEMM ``[MB, M, K] @ [MB, K, N]`` with fp32 accum."""
  ca = (1,) if lhs_t else (2,)
  cb = (2,) if rhs_t else (1,)
  if high_prec:
    in_dt = jnp.float32
    prec = jax.lax.Precision.HIGHEST
  else:
    in_dt = jnp.bfloat16
    prec = jax.lax.Precision.DEFAULT
  return jax.lax.dot_general(
      lhs.astype(in_dt),
      rhs.astype(in_dt),
      ((ca, cb), ((0,), (0,))),
      precision=prec,
      preferred_element_type=jnp.float32,
  ).astype(out_dtype)


def _split_f32_to_bf16(x_f32: Array, *, parts: int = 2) -> tuple[Array, ...]:
  """Splits ``float32`` into 2 (16-bit) or 3 (exact 24-bit) ``bfloat16`` parts."""
  rem = x_f32.astype(jnp.float32)
  chunks = []
  for i in range(parts):
    part = rem.astype(jnp.bfloat16)
    chunks.append(part)
    if i + 1 < parts:
      part_f32 = part.astype(jnp.float32)
      rem = jnp.where(jnp.isfinite(part_f32), rem - part_f32, 0.0)
  return tuple(chunks)


def _dot_mixed(
    lhs: Array,
    rhs: Array,
    *,
    lhs_f32: bool = False,
    rhs_f32: bool = False,
    lhs_t: bool = False,
    rhs_t: bool = False,
    high_prec: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.float32,
    exact_triple: bool = False,
) -> Array:
  """Contracts 3D tensors, splitting ``float32`` operands into ``bf16`` parts."""
  if high_prec or (not lhs_f32 and not rhs_f32):
    return _dot_batched(
        lhs,
        rhs,
        lhs_t=lhs_t,
        rhs_t=rhs_t,
        high_prec=high_prec,
        out_dtype=out_dtype,
    )
  ca = (1,) if lhs_t else (2,)
  cb = (2,) if rhs_t else (1,)
  num_parts = 3 if exact_triple else 2

  if lhs_f32 and rhs_f32:
    lhs_hi, lhs_lo = _split_f32_to_bf16(lhs, parts=2)
    rhs_hi, _ = _split_f32_to_bf16(rhs, parts=2)
    term_hi = _dot_mixed(
        lhs_hi,
        rhs,
        lhs_f32=False,
        rhs_f32=True,
        lhs_t=lhs_t,
        rhs_t=rhs_t,
        high_prec=False,
        out_dtype=jnp.float32,
    )
    term_lo = _dot_batched(
        lhs_lo,
        rhs_hi,
        lhs_t=lhs_t,
        rhs_t=rhs_t,
        high_prec=False,
        out_dtype=jnp.float32,
    )
    return (term_hi + term_lo).astype(out_dtype)

  if rhs_f32:
    rhs_parts = _split_f32_to_bf16(rhs, parts=num_parts)
    concat_axis = 1 if rhs_t else 2
    n_out = rhs.shape[concat_axis]
    rhs_cat = jnp.concatenate(rhs_parts, axis=concat_axis)
    out_cat = jax.lax.dot_general(
        lhs.astype(jnp.bfloat16),
        rhs_cat,
        ((ca, cb), ((0,), (0,))),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    acc = out_cat[:, :, :n_out]
    for i in range(1, num_parts):
      acc = acc + out_cat[:, :, i * n_out : (i + 1) * n_out]
    return acc.astype(out_dtype)

  lhs_parts = _split_f32_to_bf16(lhs, parts=num_parts)
  concat_axis = 2 if lhs_t else 1
  n_rows = lhs.shape[concat_axis]
  lhs_cat = jnp.concatenate(lhs_parts, axis=concat_axis)
  out_cat = jax.lax.dot_general(
      lhs_cat,
      rhs.astype(jnp.bfloat16),
      ((ca, cb), ((0,), (0,))),
      precision=jax.lax.Precision.DEFAULT,
      preferred_element_type=jnp.float32,
  )
  acc = out_cat[:, :n_rows, :]
  for i in range(1, num_parts):
    acc = acc + out_cat[:, i * n_rows : (i + 1) * n_rows, :]
  return acc.astype(out_dtype)


def _dot_const(
    op_a: Array,
    op_b: Array,
    *,
    const_side: Literal["lhs", "rhs"] = "lhs",
    lhs_t: bool = False,
    high_prec: bool = False,
    exact_triple: bool = False,
) -> Array:
  """Applies an exact ``0/1`` 2D mask against a 3D ``float32`` tensor."""
  if const_side == "lhs":
    mb = op_b.shape[0]
    mask_3d = jnp.broadcast_to(
        op_a[None, :, :], (mb, op_a.shape[0], op_a.shape[1])
    )
    return _dot_mixed(
        mask_3d,
        op_b,
        lhs_f32=False,
        rhs_f32=True,
        lhs_t=lhs_t,
        high_prec=high_prec,
        out_dtype=jnp.float32,
        exact_triple=exact_triple,
    )
  mb = op_a.shape[0]
  mask_3d = jnp.broadcast_to(
      op_b[None, :, :], (mb, op_b.shape[0], op_b.shape[1])
  )
  return _dot_mixed(
      op_a,
      mask_3d,
      lhs_f32=True,
      rhs_f32=False,
      lhs_t=lhs_t,
      high_prec=high_prec,
      out_dtype=jnp.float32,
      exact_triple=exact_triple,
  )


# ==============================================================================
# Tile Normalization and Boundary-Pivoted Block-Doubling Solver
# ==============================================================================


def _rms_normalize_tile(
    x_f32: Array,
    valid_vv_f32: Array,
    *,
    d_v: int,
    orig_d_v: int,
    rms_eps: float,
    high_prec: bool,
) -> tuple[Array, Array, Array]:
  """Normalizes ``[MB, C, d_v]`` rows to unit RMS without fp32 overflow."""
  if orig_d_v < d_v:
    col_mask = (
        jax.lax.broadcasted_iota(jnp.int32, x_f32.shape, 2) < orig_d_v
    ).astype(jnp.float32)
    x_valid = x_f32 * col_mask
  else:
    x_valid = x_f32
  # Prescale rows with max|x| > 2**50 by exact power-of-two 2**-70 so squaring
  # cannot overflow float32; channels < 2**20 contribute < (2**-30)**2 = 2**-60
  # << eps_f32 to the row mean-square, so their underflow cannot affect RMS.
  is_huge = (jnp.abs(x_valid) > (2.0**50)).astype(jnp.float32)
  valid_vv_3d = jnp.broadcast_to(
      valid_vv_f32[None, :, :], (x_f32.shape[0], d_v, d_v)
  )
  row_has_huge = (
      _dot_batched(
          is_huge, valid_vv_3d, high_prec=high_prec, out_dtype=jnp.float32
      )
      > 0.0
  )
  pre_scale = jnp.where(row_has_huge, 2.0**-70, 1.0)
  eps_scaled = jnp.where(row_has_huge, 0.0, rms_eps)
  x_scaled = x_valid * pre_scale
  mean_sq = _dot_const(
      jnp.square(x_scaled), valid_vv_f32, const_side="rhs", high_prec=high_prec
  ) * (1.0 / float(orig_d_v))
  rstd_scaled = jax.lax.rsqrt(jnp.maximum(mean_sq, 0.0) + eps_scaled)
  x_hat = x_scaled * rstd_scaled
  return x_hat, rstd_scaled, pre_scale


def _level_pivot_decays(
    lam2: Array,
    row_cc: Array,
    col_cc: Array,
    row_ck: Array,
    n: Array | int,
    *,
    high_prec: bool,
) -> tuple[Array, Array, Array, Array]:
  """Computes level-``n`` pivot matrix, pivot log-decay, and ``(pi_r, pi_l)``."""
  two_n = 2 * n
  piv_col = (row_cc // two_n) * two_n + (n - 1)
  piv_mat_f32 = (col_cc == piv_col).astype(jnp.float32)
  lam2_piv = _dot_const(
      piv_mat_f32, lam2, high_prec=high_prec, exact_triple=True
  )

  is_right = ((row_ck // n) % 2) == 1
  delta_lam2 = jnp.where(is_right, lam2 - lam2_piv, lam2_piv - lam2)
  pi = _safe_exp2_neg(delta_lam2)
  pi_r = jnp.where(is_right, pi, 0.0)
  pi_l = jnp.where(is_right, 0.0, pi)
  return piv_mat_f32, lam2_piv, pi_r, pi_l


def _half_pivot_decays(
    lam2: Array,
    *,
    half: int,
    high_prec: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
  """Computes top-level split pivot matrix, log-decays, and ``(pi_r, pi_l)``."""
  lam2_l = lam2[:, :half, :]
  lam2_r = lam2[:, half:, :]
  col_half = jax.lax.broadcasted_iota(jnp.int32, (half, half), 1)
  piv_half_f32 = (col_half == (half - 1)).astype(jnp.float32)
  lam2_piv_h = _dot_const(
      piv_half_f32, lam2_l, high_prec=high_prec, exact_triple=True
  )
  pi_r_h = _safe_exp2_neg(lam2_r - lam2_piv_h)
  pi_l_h = _safe_exp2_neg(lam2_piv_h - lam2_l)
  return piv_half_f32, lam2_piv_h, lam2_l, lam2_r, pi_r_h, pi_l_h


def _build_tree_forward_batched(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    lam2: Array,
    row_cc: Array,
    col_cc: Array,
    *,
    mb: int,
    chunk_size: int,
    d_k: int,
    orig_dtype: jax.typing.DTypeLike,
    high_prec: bool,
) -> tuple[Array, Array]:
  """Builds causal readout ``M`` and strict-lower erasure ``L`` via binary tree.

  Computes ``M[t, s] = q_hat_t^T (prod_{u=s+1}^t alpha_u) k_s`` for ``t >= s``
  and ``L[t, s] = k_hat_t^T (prod_{u=s+1}^t alpha_u) k_s`` for ``t > s`` across
  ``log2(chunk_size)`` boundary-pivoted levels so every exponential argument is
  non-positive.
  """
  q_f32 = q_hat.astype(jnp.float32)
  k_f32 = k.astype(jnp.float32)
  kh_f32 = k_hat.astype(jnp.float32)
  level_dtype = jnp.float32 if high_prec else orig_dtype

  qk_diag = _dot_batched(
      q_hat, k, rhs_t=True, high_prec=high_prec, out_dtype=jnp.float32
  )
  eye_f32 = (row_cc == col_cc).astype(jnp.float32)[None, :, :]
  l_mat = jnp.zeros((mb, chunk_size, chunk_size), dtype=jnp.float32)
  m_mat = qk_diag * eye_f32

  row_ck = jax.lax.broadcasted_iota(jnp.int32, (mb, chunk_size, d_k), 1)
  unsplit_limit = min(chunk_size, _TPU_LANE_ALIGN)

  n = 1
  while n < unsplit_limit:
    two_n = 2 * n
    _, _, pi_r, pi_l = _level_pivot_decays(
        lam2, row_cc, col_cc, row_ck, n, high_prec=high_prec
    )

    k_pi_l = (k_f32 * pi_l).astype(level_dtype)
    lhs_packed = jnp.concatenate(
        [
            (kh_f32 * pi_r).astype(level_dtype),
            (q_f32 * pi_r).astype(level_dtype),
        ],
        axis=1,
    )
    lm_cross = _dot_batched(
        lhs_packed,
        k_pi_l,
        rhs_t=True,
        high_prec=high_prec,
        out_dtype=jnp.float32,
    )
    l_level = lm_cross[:, :chunk_size, :]
    m_level = lm_cross[:, chunk_size:, :]

    same_2n_f32 = ((row_cc // two_n) == (col_cc // two_n)).astype(jnp.float32)[
        None, :, :
    ]
    l_mat = l_mat + l_level * same_2n_f32
    m_mat = m_mat + m_level * same_2n_f32
    n *= 2

  if chunk_size > _TPU_LANE_ALIGN:
    if chunk_size != 2 * _TPU_LANE_ALIGN:
      raise ValueError(
          f"Top-level 2x2 split requires chunk_size == {2 * _TPU_LANE_ALIGN},"
          f" got {chunk_size}."
      )
    half = chunk_size // 2
    _, _, _, _, pi_r_h, pi_l_h = _half_pivot_decays(
        lam2, half=half, high_prec=high_prec
    )
    k_pi_l_h = (k_f32[:, :half, :] * pi_l_h).astype(level_dtype)
    lhs_h = jnp.concatenate(
        [
            (kh_f32[:, half:, :] * pi_r_h).astype(level_dtype),
            (q_f32[:, half:, :] * pi_r_h).astype(level_dtype),
        ],
        axis=1,
    )
    lm_21 = _dot_batched(
        lhs_h,
        k_pi_l_h,
        rhs_t=True,
        high_prec=high_prec,
        out_dtype=jnp.float32,
    )
    l_21 = lm_21[:, :half, :]
    m_21 = lm_21[:, half:, :]
    l_bot = jnp.concatenate([l_21, l_mat[:, half:, half:]], axis=2)
    m_bot = jnp.concatenate([m_21, m_mat[:, half:, half:]], axis=2)
    l_mat = jnp.concatenate([l_mat[:, :half, :], l_bot], axis=1)
    m_mat = jnp.concatenate([m_mat[:, :half, :], m_bot], axis=1)

  return m_mat.astype(orig_dtype), l_mat


def _solve_unit_lower_block_doubling_batched(
    l_mat: Array,
    rhs: Array,
    row_cc: Array,
    col_cc: Array,
    *,
    chunk_size: int,
    orig_dtype: jax.typing.DTypeLike,
    high_prec: bool,
    return_inverse: bool,
) -> tuple[Array, Array | None]:
  """Solves ``(I + L) Z = rhs`` via 8x8 leaf Neumann + 2x2 block doubling."""
  eye = (row_cc == col_cc).astype(jnp.float32)[None, :, :]
  same_leaf = ((row_cc // _LEAF_SIZE) == (col_cc // _LEAF_SIZE)).astype(
      jnp.float32
  )[None, :, :]

  l_leaf = l_mat * same_leaf
  p_leaf = -l_leaf
  t_inv_f32 = eye + p_leaf
  for _ in range(2):
    p_leaf = _dot_batched(p_leaf, p_leaf, high_prec=True, out_dtype=jnp.float32)
    t_inv_f32 = _dot_batched(
        t_inv_f32, eye + p_leaf, high_prec=True, out_dtype=jnp.float32
    )
  t_inv = t_inv_f32.astype(orig_dtype)

  unsplit_limit = min(chunk_size, _TPU_LANE_ALIGN)
  n = _LEAF_SIZE
  while n < unsplit_limit:
    two_n = 2 * n
    cross_n = (
        ((row_cc // two_n) == (col_cc // two_n))
        & ((row_cc % two_n) >= n)
        & ((col_cc % two_n) < n)
    ).astype(jnp.float32)[None, :, :]
    l_n = (l_mat * cross_n).astype(orig_dtype)
    l_tinv = _dot_batched(l_n, t_inv, high_prec=high_prec, out_dtype=orig_dtype)
    delta_inv = _dot_batched(
        t_inv, l_tinv, high_prec=high_prec, out_dtype=jnp.float32
    )
    t_inv = (t_inv.astype(jnp.float32) - delta_inv * cross_n).astype(orig_dtype)
    n *= 2

  if chunk_size > _TPU_LANE_ALIGN:
    if chunk_size != 2 * _TPU_LANE_ALIGN:
      raise ValueError(
          f"Top-level 2x2 split requires chunk_size == {2 * _TPU_LANE_ALIGN},"
          f" got {chunk_size}."
      )
    half = chunk_size // 2
    t_11 = t_inv[:, :half, :half]
    t_22 = t_inv[:, half:, half:]
    l_21 = l_mat[:, half:, :half].astype(orig_dtype)
    l_t11 = _dot_batched(l_21, t_11, high_prec=high_prec, out_dtype=orig_dtype)
    x_21 = -_dot_batched(
        t_22, l_t11, high_prec=high_prec, out_dtype=jnp.float32
    )
    z_12 = jnp.zeros_like(t_11)
    t_top = jnp.concatenate([t_11, z_12], axis=2)
    t_bot = jnp.concatenate([x_21.astype(orig_dtype), t_22], axis=2)
    t_inv = jnp.concatenate([t_top, t_bot], axis=1)

  z_sol = _dot_batched(t_inv, rhs, high_prec=high_prec, out_dtype=orig_dtype)
  return z_sol, (t_inv if return_inverse else None)


def _tree_backward_batched(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    lam2: Array,
    dm: Array,
    dl: Array,
    row_cc: Array,
    col_cc: Array,
    *,
    mb: int,
    chunk_size: int,
    d_k: int,
    orig_dtype: jax.typing.DTypeLike,
    high_prec: bool,
) -> tuple[Array, Array, Array, Array]:
  """Analytical VJP of ``_build_tree_forward_batched`` across ``log2(C)``."""
  q_f32 = q_hat.astype(jnp.float32)
  k_f32 = k.astype(jnp.float32)
  kh_f32 = k_hat.astype(jnp.float32)
  dm_f32 = dm.astype(jnp.float32)
  dl_f32 = dl.astype(jnp.float32)
  level_dtype = jnp.float32 if high_prec else orig_dtype

  eye_f32 = (row_cc == col_cc).astype(jnp.float32)[None, :, :]
  dm_diag = (dm_f32 * eye_f32).astype(level_dtype)
  dq = _dot_batched(dm_diag, k, high_prec=high_prec, out_dtype=jnp.float32)
  dk = _dot_batched(
      dm_diag, q_hat, lhs_t=True, high_prec=high_prec, out_dtype=jnp.float32
  )
  dkh = jnp.zeros((mb, chunk_size, d_k), dtype=jnp.float32)
  dlam = jnp.zeros((mb, chunk_size, d_k), dtype=jnp.float32)

  row_ck = jax.lax.broadcasted_iota(jnp.int32, (mb, chunk_size, d_k), 1)

  def _bwd_level_step(
      n: Array | int, acc: tuple[Array, Array, Array, Array]
  ) -> tuple[Array, Array, Array, Array]:
    dq_acc, dk_acc, dkh_acc, dlam_acc = acc
    two_n = 2 * n
    piv_mat_f32, lam2_piv, pi_r, pi_l = _level_pivot_decays(
        lam2, row_cc, col_cc, row_ck, n, high_prec=high_prec
    )

    cross_f32 = (
        ((row_cc // two_n) == (col_cc // two_n))
        & ((row_cc % two_n) >= n)
        & ((col_cc % two_n) < n)
    ).astype(jnp.float32)[None, :, :]
    dl_n = (dl_f32 * cross_f32).astype(level_dtype)
    dm_n = (dm_f32 * cross_f32).astype(level_dtype)

    k_pi_l = (k_f32 * pi_l).astype(level_dtype)
    kh_pi_r = (kh_f32 * pi_r).astype(level_dtype)
    q_pi_r = (q_f32 * pi_r).astype(level_dtype)

    dlm_n = jnp.concatenate([dl_n, dm_n], axis=1)
    dkhq_r_pi = _dot_batched(
        dlm_n, k_pi_l, high_prec=high_prec, out_dtype=jnp.float32
    )
    dkh_r_pi = dkhq_r_pi[:, :chunk_size, :]
    dq_r_pi = dkhq_r_pi[:, chunk_size:, :]
    khq_pi_r = jnp.concatenate([kh_pi_r, q_pi_r], axis=1)
    dk_l_pi = _dot_batched(
        dlm_n, khq_pi_r, lhs_t=True, high_prec=high_prec, out_dtype=jnp.float32
    )

    # d(2^{Delta lam2})/d(lam) = ln(2) * log2(e) * pi = pi.
    active_r = (lam2 <= lam2_piv).astype(jnp.float32)
    active_l = (lam2_piv <= lam2).astype(jnp.float32)
    flux_r = active_r * (dkh_r_pi * kh_f32 + dq_r_pi * q_f32) * pi_r
    flux_l = active_l * (dk_l_pi * k_f32) * pi_l
    piv_flux = _dot_const(
        piv_mat_f32, flux_l - flux_r, lhs_t=True, high_prec=high_prec
    )

    return (
        dq_acc + dq_r_pi * pi_r,
        dk_acc + dk_l_pi * pi_l,
        dkh_acc + dkh_r_pi * pi_r,
        dlam_acc + flux_r - flux_l + piv_flux,
    )

  if high_prec and chunk_size >= 256:
    num_levels = int(math.log2(chunk_size))
    dq, dk, dkh, dlam = jax.lax.fori_loop(
        0,
        num_levels,
        lambda lvl, acc: _bwd_level_step(
            jax.lax.shift_left(jnp.int32(1), lvl), acc
        ),
        (dq, dk, dkh, dlam),
    )
  else:
    unsplit_limit = min(chunk_size, _TPU_LANE_ALIGN)
    n = 1
    while n < unsplit_limit:
      dq, dk, dkh, dlam = _bwd_level_step(n, (dq, dk, dkh, dlam))
      n *= 2
    if chunk_size > _TPU_LANE_ALIGN:
      half = chunk_size // 2
      piv_half_f32, lam2_piv_h, lam2_l, lam2_r, pi_r_h, pi_l_h = (
          _half_pivot_decays(lam2, half=half, high_prec=high_prec)
      )
      dl_21 = dl_f32[:, half:, :half].astype(level_dtype)
      dm_21 = dm_f32[:, half:, :half].astype(level_dtype)

      k_l_f32 = k_f32[:, :half, :]
      kh_r_f32 = kh_f32[:, half:, :]
      q_r_f32 = q_f32[:, half:, :]
      k_pi_l_h = (k_l_f32 * pi_l_h).astype(level_dtype)
      kh_pi_r_h = (kh_r_f32 * pi_r_h).astype(level_dtype)
      q_pi_r_h = (q_r_f32 * pi_r_h).astype(level_dtype)

      dlm_21 = jnp.concatenate([dl_21, dm_21], axis=1)
      dkhq_r_pi = _dot_batched(
          dlm_21, k_pi_l_h, high_prec=high_prec, out_dtype=jnp.float32
      )
      dkh_r_pi = dkhq_r_pi[:, :half, :]
      dq_r_pi = dkhq_r_pi[:, half:, :]
      khq_pi_r = jnp.concatenate([kh_pi_r_h, q_pi_r_h], axis=1)
      dk_l_pi = _dot_batched(
          dlm_21,
          khq_pi_r,
          lhs_t=True,
          high_prec=high_prec,
          out_dtype=jnp.float32,
      )

      active_r = (lam2_r <= lam2_piv_h).astype(jnp.float32)
      active_l = (lam2_piv_h <= lam2_l).astype(jnp.float32)
      flux_r = active_r * (dkh_r_pi * kh_r_f32 + dq_r_pi * q_r_f32) * pi_r_h
      flux_l = active_l * (dk_l_pi * k_l_f32) * pi_l_h
      piv_flux_l = _dot_const(
          piv_half_f32, flux_l - flux_r, lhs_t=True, high_prec=high_prec
      )

      dq = jnp.concatenate(
          [dq[:, :half, :], dq[:, half:, :] + dq_r_pi * pi_r_h], axis=1
      )
      dk = jnp.concatenate(
          [dk[:, :half, :] + dk_l_pi * pi_l_h, dk[:, half:, :]], axis=1
      )
      dkh = jnp.concatenate(
          [dkh[:, :half, :], dkh[:, half:, :] + dkh_r_pi * pi_r_h], axis=1
      )
      dlam = jnp.concatenate(
          [
              dlam[:, :half, :] - flux_l + piv_flux_l,
              dlam[:, half:, :] + flux_r,
          ],
          axis=1,
      )

  return dq, dk, dkh, dlam


def _expand_w_rms(w_tile: Array, mb: int, chunk_size: int) -> Array:
  """Expands a ``[w_mb, 8, d_v]`` RMS scale tile to ``[mb, chunk_size, d_v]``."""
  w_f32 = w_tile.astype(jnp.float32)
  return jnp.tile(
      w_f32, (mb // w_f32.shape[0], chunk_size // _SUBLANE_ALIGN, 1)
  )


# ==============================================================================
# Fused Forward VMEM Pallas Kernel
# ==============================================================================


def _muir_pallas_fwd_kernel(
    q_hat_ref,
    k_ref,
    k_hat_ref,
    v_hat_ref,
    log_alpha_ref,
    s_init_ref,
    w_rms_ref,
    out_gate_ref,
    o_ref,
    s_final_ref,
    s_saved_ref,
    m_saved_ref,
    t_inv_saved_ref,
    z_saved_ref,
    o_raw_saved_ref,
    s_scratch_ref,
    *,
    mb: int,
    num_chunks: int,
    chunk_size: int,
    d_k: int,
    d_v: int,
    orig_d_v: int,
    rms_eps: float,
    high_prec: bool,
    save_residuals: bool,
    rematerialize: bool,
):
  """Batched forward Pallas TPU kernel over chunks with VMEM state."""
  c_idx = pl.program_id(1)
  orig_dtype = q_hat_ref.dtype

  @pl.when(c_idx == 0)
  def _init_state():
    s_scratch_ref[...] = s_init_ref[...].astype(jnp.float32)

  s_in = s_scratch_ref[...]
  if save_residuals:
    s_saved_ref[...] = s_in

  q_hat = q_hat_ref[...]
  k = k_ref[...]
  k_hat = k_hat_ref[...]
  v_hat = v_hat_ref[...]
  log2_alpha = log_alpha_ref[...].astype(jnp.float32) * _LOG2E

  row_cc = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, chunk_size), 0)
  col_cc = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, chunk_size), 1)
  tril_ones_f32 = (row_cc >= col_cc).astype(jnp.float32)
  # Use exact 3-part bf16 split for cumulative log-decays and end-of-chunk
  # retention so exponent-space values remain exact in float32.
  lam2 = _dot_const(
      tril_ones_f32, log2_alpha, high_prec=high_prec, exact_triple=True
  )

  pi = _safe_exp2_neg(lam2)
  last_col_f32 = (col_cc == (chunk_size - 1)).astype(jnp.float32)
  lam2_last_bcast = _dot_const(
      last_col_f32, lam2, high_prec=high_prec, exact_triple=True
  )
  pi_last_rows = _safe_exp2_neg(lam2_last_bcast)
  pi_to_end = _safe_exp2_neg(lam2_last_bcast - lam2)

  q_hat_pi = (q_hat.astype(jnp.float32) * pi).astype(orig_dtype)
  k_hat_pi = (k_hat.astype(jnp.float32) * pi).astype(orig_dtype)
  k_tilde = (k.astype(jnp.float32) * pi_to_end).astype(orig_dtype)

  m_mat, l_mat = _build_tree_forward_batched(
      q_hat,
      k,
      k_hat,
      lam2,
      row_cc,
      col_cc,
      mb=mb,
      chunk_size=chunk_size,
      d_k=d_k,
      orig_dtype=orig_dtype,
      high_prec=high_prec,
  )
  rhs = jnp.concatenate([v_hat, k_hat_pi], axis=2)
  need_inverse = save_residuals and (not rematerialize)
  z_sol, t_inv = _solve_unit_lower_block_doubling_batched(
      l_mat,
      rhs,
      row_cc,
      col_cc,
      chunk_size=chunk_size,
      orig_dtype=orig_dtype,
      high_prec=high_prec,
      return_inverse=need_inverse,
  )
  if need_inverse:
    assert t_inv is not None
    m_saved_ref[...] = m_mat
    t_inv_saved_ref[...] = t_inv
    z_saved_ref[...] = z_sol

  u_chunk = z_sol[:, :, :d_v]
  y_chunk = z_sol[:, :, d_v:]

  yq_s = _dot_mixed(
      jnp.concatenate([y_chunk, q_hat_pi], axis=1),
      s_in,
      rhs_f32=True,
      high_prec=high_prec,
      out_dtype=jnp.float32,
  )
  y_s = yq_s[:, :chunk_size, :]
  q_s = yq_s[:, chunk_size:, :]
  v_tilde = (u_chunk.astype(jnp.float32) - y_s).astype(orig_dtype)

  mk_vtilde = _dot_batched(
      jnp.concatenate([m_mat, jnp.transpose(k_tilde, (0, 2, 1))], axis=1),
      v_tilde,
      high_prec=high_prec,
      out_dtype=jnp.float32,
  )
  m_vtilde = mk_vtilde[:, :chunk_size, :]
  kt_vtilde = mk_vtilde[:, chunk_size:, :]

  o_raw = (q_s + m_vtilde).astype(orig_dtype)
  if o_raw_saved_ref is not None:
    o_raw_saved_ref[...] = o_raw

  if (w_rms_ref is not None) or (out_gate_ref is not None):
    y_f32 = o_raw.astype(jnp.float32)
    if w_rms_ref is not None:
      row_vv = jax.lax.broadcasted_iota(jnp.int32, (d_v, d_v), 0)
      col_vv = jax.lax.broadcasted_iota(jnp.int32, (d_v, d_v), 1)
      valid_vv_f32 = ((row_vv < orig_d_v) & (col_vv < orig_d_v)).astype(
          jnp.float32
      )
      y_hat, _, _ = _rms_normalize_tile(
          y_f32,
          valid_vv_f32,
          d_v=d_v,
          orig_d_v=orig_d_v,
          rms_eps=rms_eps,
          high_prec=high_prec,
      )
      y_f32 = y_hat * _expand_w_rms(w_rms_ref[...], mb, chunk_size)
    if out_gate_ref is not None:
      zg_f32 = out_gate_ref[...].astype(jnp.float32)
      y_f32 = y_f32 * zg_f32 * _safe_sigmoid_f32(zg_f32)
    out_chunk = y_f32.astype(orig_dtype)
  else:
    out_chunk = o_raw

  row_cv = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, d_v), 0)
  first_row_cv_f32 = (row_cv == 0).astype(jnp.float32)
  pi_end_kv = _dot_const(
      pi_last_rows,
      first_row_cv_f32,
      const_side="rhs",
      lhs_t=True,
      high_prec=high_prec,
      exact_triple=True,
  )
  s_out = pi_end_kv * s_in + kt_vtilde

  o_ref[...] = out_chunk
  s_scratch_ref[...] = s_out

  @pl.when(c_idx == num_chunks - 1)
  def _store_final_state():
    s_final_ref[...] = s_out


# ==============================================================================
# Fused Backward VMEM Pallas Kernel
# ==============================================================================


def _muir_pallas_bwd_kernel(
    q_hat_ref,
    k_ref,
    k_hat_ref,
    v_hat_ref,
    log_alpha_ref,
    s_saved_ref,
    m_saved_ref,
    t_inv_saved_ref,
    z_saved_ref,
    o_raw_saved_ref,
    w_rms_ref,
    out_gate_ref,
    do_ref,
    ds_final_ref,
    dq_hat_ref,
    dk_ref,
    dk_hat_ref,
    dv_hat_ref,
    d_log_alpha_ref,
    ds_init_ref,
    dw_rms_ref,
    dout_gate_ref,
    ds_scratch_ref,
    dw_rms_scratch_ref,
    *,
    mb: int,
    num_chunks: int,
    chunk_size: int,
    d_k: int,
    d_v: int,
    orig_d_v: int,
    rms_eps: float,
    high_prec: bool,
    rematerialize: bool,
):
  """Batched reverse-chunk Pallas TPU kernel with VMEM cotangent state."""
  step_idx = pl.program_id(1)
  orig_dtype = q_hat_ref.dtype

  @pl.when(step_idx == 0)
  def _init_cotangent_state():
    ds_scratch_ref[...] = ds_final_ref[...].astype(jnp.float32)
    if dw_rms_scratch_ref is not None:
      dw_rms_scratch_ref[...] = jnp.zeros(
          (mb, _SUBLANE_ALIGN, d_v), dtype=jnp.float32
      )

  ds_out = ds_scratch_ref[...]
  s_in = s_saved_ref[...].astype(jnp.float32)

  q_hat = q_hat_ref[...]
  k = k_ref[...]
  k_hat = k_hat_ref[...]
  log2_alpha = log_alpha_ref[...].astype(jnp.float32) * _LOG2E
  do_in = do_ref[...]

  row_cc = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, chunk_size), 0)
  col_cc = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, chunk_size), 1)
  tril_ones_f32 = (row_cc >= col_cc).astype(jnp.float32)
  lam2 = _dot_const(
      tril_ones_f32, log2_alpha, high_prec=high_prec, exact_triple=True
  )

  pi = _safe_exp2_neg(lam2)
  last_col_f32 = (col_cc == (chunk_size - 1)).astype(jnp.float32)
  lam2_last_bcast = _dot_const(
      last_col_f32, lam2, high_prec=high_prec, exact_triple=True
  )
  pi_last_rows = _safe_exp2_neg(lam2_last_bcast)
  diff2_to_end = lam2_last_bcast - lam2
  pi_to_end = _safe_exp2_neg(diff2_to_end)

  q_hat_pi = (q_hat.astype(jnp.float32) * pi).astype(orig_dtype)
  k_tilde = (k.astype(jnp.float32) * pi_to_end).astype(orig_dtype)

  if rematerialize:
    v_hat = v_hat_ref[...]
    k_hat_pi = (k_hat.astype(jnp.float32) * pi).astype(orig_dtype)
    m_mat, l_mat = _build_tree_forward_batched(
        q_hat,
        k,
        k_hat,
        lam2,
        row_cc,
        col_cc,
        mb=mb,
        chunk_size=chunk_size,
        d_k=d_k,
        orig_dtype=orig_dtype,
        high_prec=high_prec,
    )
    rhs = jnp.concatenate([v_hat, k_hat_pi], axis=2)
    z_sol, t_inv = _solve_unit_lower_block_doubling_batched(
        l_mat,
        rhs,
        row_cc,
        col_cc,
        chunk_size=chunk_size,
        orig_dtype=orig_dtype,
        high_prec=high_prec,
        return_inverse=True,
    )
    assert t_inv is not None
  else:
    m_mat = m_saved_ref[...]
    t_inv = t_inv_saved_ref[...]
    z_sol = z_saved_ref[...]

  u_chunk = z_sol[:, :, :d_v]
  y_chunk = z_sol[:, :, d_v:]
  y_s = _dot_mixed(
      y_chunk, s_in, rhs_f32=True, high_prec=high_prec, out_dtype=jnp.float32
  )
  v_tilde = (u_chunk.astype(jnp.float32) - y_s).astype(orig_dtype)

  if (w_rms_ref is not None) or (out_gate_ref is not None):
    if o_raw_saved_ref is not None:
      o_raw = o_raw_saved_ref[...]
    else:
      q_s = _dot_mixed(
          q_hat_pi,
          s_in,
          rhs_f32=True,
          high_prec=high_prec,
          out_dtype=jnp.float32,
      )
      m_vtilde = _dot_batched(
          m_mat, v_tilde, high_prec=high_prec, out_dtype=jnp.float32
      )
      o_raw = (q_s + m_vtilde).astype(orig_dtype)

    o_f32 = o_raw.astype(jnp.float32)
    dy_f32 = do_in.astype(jnp.float32)
    if w_rms_ref is not None:
      row_vv = jax.lax.broadcasted_iota(jnp.int32, (d_v, d_v), 0)
      col_vv = jax.lax.broadcasted_iota(jnp.int32, (d_v, d_v), 1)
      valid_vv_f32 = ((row_vv < orig_d_v) & (col_vv < orig_d_v)).astype(
          jnp.float32
      )
      o_hat, rstd_scaled, pre_scale = _rms_normalize_tile(
          o_f32,
          valid_vv_f32,
          d_v=d_v,
          orig_d_v=orig_d_v,
          rms_eps=rms_eps,
          high_prec=high_prec,
      )
      w_rms_f32 = _expand_w_rms(w_rms_ref[...], mb, chunk_size)
      o_rms = o_hat * w_rms_f32
    else:
      valid_vv_f32 = None
      rstd_scaled = None
      pre_scale = None
      o_hat = None
      w_rms_f32 = None
      o_rms = o_f32

    if out_gate_ref is not None:
      zg_f32 = out_gate_ref[...].astype(jnp.float32)
      sig_zg = _safe_sigmoid_f32(zg_f32)
      silu_zg = zg_f32 * sig_zg
      dsilu_dzg = sig_zg * (
          1.0 + jnp.clip(zg_f32, -80.0, 80.0) * (1.0 - sig_zg)
      )
      dout_gate_ref[...] = (dy_f32 * o_rms * dsilu_dzg).astype(
          dout_gate_ref.dtype
      )
      d_o_rms = dy_f32 * silu_zg
    else:
      d_o_rms = dy_f32

    if w_rms_ref is not None:
      assert (
          valid_vv_f32 is not None
          and rstd_scaled is not None
          and pre_scale is not None
          and o_hat is not None
          and w_rms_f32 is not None
          and dw_rms_scratch_ref is not None
      )
      # Fold chunk tokens into the 8-sublane VMEM accumulator to keep HBM and
      # VMEM traffic independent of chunk_size.
      dw_chunk = jnp.sum(
          (d_o_rms * o_hat).reshape(
              mb, chunk_size // _SUBLANE_ALIGN, _SUBLANE_ALIGN, d_v
          ),
          axis=1,
      )
      dw_rms_scratch_ref[...] = dw_rms_scratch_ref[...] + dw_chunk
      g_scaled = d_o_rms * w_rms_f32
      proj_rms = _dot_const(
          g_scaled * o_hat, valid_vv_f32, const_side="rhs", high_prec=high_prec
      ) * (1.0 / float(orig_d_v))
      do_chunk = ((g_scaled - o_hat * proj_rms) * rstd_scaled) * pre_scale
    else:
      do_chunk = d_o_rms
  else:
    do_chunk = do_in.astype(jnp.float32)

  mt_kt = jnp.concatenate([jnp.transpose(m_mat, (0, 2, 1)), k_tilde], axis=2)
  do_ds = jnp.concatenate([do_chunk, ds_out], axis=1)
  dv_tilde = _dot_mixed(
      mt_kt, do_ds, rhs_f32=True, high_prec=high_prec, out_dtype=jnp.float32
  )
  dk_tilde = _dot_mixed(
      v_tilde,
      ds_out,
      rhs_f32=True,
      rhs_t=True,
      high_prec=high_prec,
      out_dtype=jnp.float32,
  )
  dm_raw = _dot_mixed(
      do_chunk,
      v_tilde,
      lhs_f32=True,
      rhs_t=True,
      high_prec=high_prec,
      out_dtype=jnp.float32,
  )
  causal_f32 = (row_cc >= col_cc).astype(jnp.float32)[None, :, :]
  dm = dm_raw * causal_f32

  do_neg_dv = jnp.concatenate([do_chunk, -dv_tilde], axis=1)
  dqpi_dy = _dot_mixed(
      do_neg_dv,
      s_in,
      lhs_f32=True,
      rhs_f32=True,
      rhs_t=True,
      high_prec=high_prec,
      out_dtype=jnp.float32,
  )
  dq_hat_pi = dqpi_dy[:, :chunk_size, :]
  dy_chunk = dqpi_dy[:, chunk_size:, :]

  row_cv = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, d_v), 0)
  first_row_cv_f32 = (row_cv == 0).astype(jnp.float32)
  pi_end_kv = _dot_const(
      pi_last_rows,
      first_row_cv_f32,
      const_side="rhs",
      lhs_t=True,
      high_prec=high_prec,
      exact_triple=True,
  )
  q_neg_y = jnp.concatenate([q_hat_pi, -y_chunk], axis=1)
  do_dv = jnp.concatenate([do_chunk, dv_tilde], axis=1)
  ds_in = pi_end_kv * ds_out + _dot_mixed(
      q_neg_y,
      do_dv,
      rhs_f32=True,
      lhs_t=True,
      high_prec=high_prec,
      out_dtype=jnp.float32,
  )

  dz = jnp.concatenate([dv_tilde, dy_chunk], axis=2)
  drhs = _dot_mixed(
      t_inv,
      dz,
      rhs_f32=True,
      lhs_t=True,
      high_prec=high_prec,
      out_dtype=jnp.float32,
  )
  dv_hat = drhs[:, :, :d_v]
  dk_hat_pi = drhs[:, :, d_v:]

  dl_raw = _dot_mixed(
      drhs,
      z_sol,
      lhs_f32=True,
      rhs_t=True,
      high_prec=high_prec,
      out_dtype=jnp.float32,
  )
  stril_f32 = (row_cc > col_cc).astype(jnp.float32)[None, :, :]
  dl = -dl_raw * stril_f32

  dq_tree, dk_tree, dkh_tree, dlam_tree = _tree_backward_batched(
      q_hat,
      k,
      k_hat,
      lam2,
      dm,
      dl,
      row_cc,
      col_cc,
      mb=mb,
      chunk_size=chunk_size,
      d_k=d_k,
      orig_dtype=orig_dtype,
      high_prec=high_prec,
  )

  q_f32 = q_hat.astype(jnp.float32)
  k_f32 = k.astype(jnp.float32)
  kh_f32 = k_hat.astype(jnp.float32)

  dq_total = dq_tree + dq_hat_pi * pi
  dkh_total = dkh_tree + dk_hat_pi * pi
  dk_total = dk_tree + dk_tilde * pi_to_end

  last_row_cv_f32 = (row_cv == (chunk_size - 1)).astype(jnp.float32)
  d_pi_end_ck = _dot_const(
      last_row_cv_f32,
      jnp.transpose(ds_out * s_in, (0, 2, 1)),
      high_prec=high_prec,
  )
  d_pi = dq_hat_pi * q_f32 + dk_hat_pi * kh_f32 + d_pi_end_ck
  dlam_pi = (lam2 <= 0.0).astype(jnp.float32) * d_pi * pi

  row_ck = jax.lax.broadcasted_iota(jnp.int32, (mb, chunk_size, d_k), 1)
  active_end = ((row_ck < (chunk_size - 1)) & (diff2_to_end <= 0.0)).astype(
      jnp.float32
  )
  g_end = active_end * dk_tilde * k_f32 * pi_to_end
  dlam_ktilde = -g_end + _dot_const(
      last_col_f32, g_end, lhs_t=True, high_prec=high_prec
  )

  dlam_total = dlam_tree + dlam_pi + dlam_ktilde
  d_log_alpha = _dot_const(
      tril_ones_f32, dlam_total, lhs_t=True, high_prec=high_prec
  )

  dq_hat_ref[...] = dq_total.astype(dq_hat_ref.dtype)
  dk_ref[...] = dk_total.astype(dk_ref.dtype)
  dk_hat_ref[...] = dkh_total.astype(dk_hat_ref.dtype)
  dv_hat_ref[...] = dv_hat.astype(dv_hat_ref.dtype)
  d_log_alpha_ref[...] = d_log_alpha.astype(d_log_alpha_ref.dtype)

  ds_scratch_ref[...] = ds_in

  @pl.when(step_idx == num_chunks - 1)
  def _store_init_cotangents():
    ds_init_ref[...] = ds_in
    if dw_rms_ref is not None and dw_rms_scratch_ref is not None:
      dw_rms_ref[...] = dw_rms_scratch_ref[...]


def _make_w_rms_in_spec(
    w_rms_mode: _RmsMode,
    w_rms_groups: int,
    mb: int,
    d_v: int,
) -> pl.BlockSpec:
  """Constructs the compact 8-sublane BlockSpec for ``w_rms``."""
  if w_rms_mode == "1d":
    return pl.BlockSpec(
        (None, 1, None, _SUBLANE_ALIGN, d_v), lambda g, step: (0, 0, 0, 0, 0)
    )
  if w_rms_mode == "2d_shared":
    return pl.BlockSpec(
        (None, mb, None, _SUBLANE_ALIGN, d_v),
        lambda g, step: (g % w_rms_groups, 0, 0, 0, 0),
    )
  return pl.BlockSpec(
      (None, mb, None, _SUBLANE_ALIGN, d_v), lambda g, step: (g, 0, 0, 0, 0)
  )


def _run_pallas_fwd(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    v_hat: Array,
    log_alpha: Array,
    s_init: Array,
    w_rms: Array | None,
    out_gate: Array | None,
    *,
    chunk_size: int,
    orig_d_v: int,
    rms_eps: float,
    high_prec: bool,
    interpret: bool,
    save_residuals: bool,
    rematerialize: bool,
    w_rms_mode: _RmsMode,
    vmem_limit_bytes: int,
) -> tuple[Array, Array, tuple[Array, ...] | None]:
  """Launches ``_muir_pallas_fwd_kernel`` on ``[NG, MB, NC, C, D]`` tensors."""
  num_groups, mb, num_chunks, _, d_k = q_hat.shape
  d_v = v_hat.shape[-1]
  orig_dtype = v_hat.dtype
  has_rms = w_rms is not None
  has_gate = out_gate is not None
  has_epilogue = has_rms or has_gate
  save_o_raw = save_residuals and (not rematerialize) and has_epilogue

  spec_k = pl.BlockSpec(
      (None, mb, None, chunk_size, d_k), lambda g, c: (g, 0, c, 0, 0)
  )
  spec_v = pl.BlockSpec(
      (None, mb, None, chunk_size, d_v), lambda g, c: (g, 0, c, 0, 0)
  )
  spec_cc = pl.BlockSpec(
      (None, mb, None, chunk_size, chunk_size), lambda g, c: (g, 0, c, 0, 0)
  )
  spec_vk = pl.BlockSpec(
      (None, mb, None, chunk_size, d_v + d_k), lambda g, c: (g, 0, c, 0, 0)
  )
  spec_state_edge = pl.BlockSpec(
      (None, mb, None, d_k, d_v), lambda g, c: (g, 0, 0, 0, 0)
  )
  spec_state_chunk = pl.BlockSpec(
      (None, mb, None, d_k, d_v), lambda g, c: (g, 0, c, 0, 0)
  )

  in_specs = [spec_k, spec_k, spec_k, spec_v, spec_k, spec_state_edge]
  in_args = [q_hat, k, k_hat, v_hat, log_alpha, s_init]
  if has_rms:
    assert w_rms is not None
    in_specs.append(_make_w_rms_in_spec(w_rms_mode, w_rms.shape[0], mb, d_v))
    in_args.append(w_rms)
  if has_gate:
    in_specs.append(spec_v)
    in_args.append(out_gate)

  out_shapes = [
      jax.ShapeDtypeStruct(
          (num_groups, mb, num_chunks, chunk_size, d_v), orig_dtype
      ),
      jax.ShapeDtypeStruct((num_groups, mb, 1, d_k, d_v), jnp.float32),
  ]
  out_specs = [spec_v, spec_state_edge]
  if save_residuals:
    out_shapes.append(
        jax.ShapeDtypeStruct(
            (num_groups, mb, num_chunks, d_k, d_v), jnp.float32
        )
    )
    out_specs.append(spec_state_chunk)
    if not rematerialize:
      out_shapes.extend([
          jax.ShapeDtypeStruct(
              (num_groups, mb, num_chunks, chunk_size, chunk_size), orig_dtype
          ),
          jax.ShapeDtypeStruct(
              (num_groups, mb, num_chunks, chunk_size, chunk_size), orig_dtype
          ),
          jax.ShapeDtypeStruct(
              (num_groups, mb, num_chunks, chunk_size, d_v + d_k), orig_dtype
          ),
      ])
      out_specs.extend([spec_cc, spec_cc, spec_vk])
      if save_o_raw:
        out_shapes.append(
            jax.ShapeDtypeStruct(
                (num_groups, mb, num_chunks, chunk_size, d_v), orig_dtype
            )
        )
        out_specs.append(spec_v)

  def _kernel_entry(*all_refs):
    idx = 0
    qh_r = all_refs[idx]
    k_r = all_refs[idx + 1]
    kh_r = all_refs[idx + 2]
    vh_r = all_refs[idx + 3]
    loga_r = all_refs[idx + 4]
    s0_r = all_refs[idx + 5]
    idx += 6
    w_rms_r = all_refs[idx] if has_rms else None
    idx += int(has_rms)
    out_gate_r = all_refs[idx] if has_gate else None
    idx += int(has_gate)

    o_r = all_refs[idx]
    sf_r = all_refs[idx + 1]
    idx += 2
    s_saved_r = None
    m_saved_r = None
    t_inv_saved_r = None
    z_saved_r = None
    o_raw_saved_r = None
    if save_residuals:
      s_saved_r = all_refs[idx]
      idx += 1
      if not rematerialize:
        m_saved_r = all_refs[idx]
        t_inv_saved_r = all_refs[idx + 1]
        z_saved_r = all_refs[idx + 2]
        idx += 3
        if save_o_raw:
          o_raw_saved_r = all_refs[idx]
          idx += 1
    s_scratch_r = all_refs[idx]

    _muir_pallas_fwd_kernel(
        qh_r,
        k_r,
        kh_r,
        vh_r,
        loga_r,
        s0_r,
        w_rms_r,
        out_gate_r,
        o_r,
        sf_r,
        s_saved_r,
        m_saved_r,
        t_inv_saved_r,
        z_saved_r,
        o_raw_saved_r,
        s_scratch_r,
        mb=mb,
        num_chunks=num_chunks,
        chunk_size=chunk_size,
        d_k=d_k,
        d_v=d_v,
        orig_d_v=orig_d_v,
        rms_eps=rms_eps,
        high_prec=high_prec,
        save_residuals=save_residuals,
        rematerialize=rematerialize,
    )

  results = pl.pallas_call(
      _kernel_entry,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          grid=(num_groups, num_chunks),
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=[pltpu.VMEM((mb, d_k, d_v), jnp.float32)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
          disable_bounds_checks=True,
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      out_shape=out_shapes,
      interpret=interpret,
  )(*in_args)

  if save_residuals:
    return results[0], results[1], tuple(results[2:])
  return results[0], results[1], None


@functools.partial(
    jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12, 13, 14, 15)
)
def _muir_pallas_core(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    v_hat: Array,
    log_alpha: Array,
    s_init: Array,
    w_rms: Array | None,
    out_gate: Array | None,
    chunk_size: int,
    orig_d_v: int,
    rms_eps: float,
    high_prec: bool,
    interpret: bool,
    rematerialize: bool,
    w_rms_mode: _RmsMode,
    vmem_limit_bytes: int,
) -> tuple[Array, Array]:
  """Evaluates ``_run_pallas_fwd`` with custom VJP reverse-chunk kernel."""
  out, s_final, _ = _run_pallas_fwd(
      q_hat,
      k,
      k_hat,
      v_hat,
      log_alpha,
      s_init,
      w_rms,
      out_gate,
      chunk_size=chunk_size,
      orig_d_v=orig_d_v,
      rms_eps=rms_eps,
      high_prec=high_prec,
      interpret=interpret,
      save_residuals=False,
      rematerialize=rematerialize,
      w_rms_mode=w_rms_mode,
      vmem_limit_bytes=vmem_limit_bytes,
  )
  return out, s_final


def _muir_pallas_core_fwd(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    v_hat: Array,
    log_alpha: Array,
    s_init: Array,
    w_rms: Array | None,
    out_gate: Array | None,
    chunk_size: int,
    orig_d_v: int,
    rms_eps: float,
    high_prec: bool,
    interpret: bool,
    rematerialize: bool,
    w_rms_mode: _RmsMode,
    vmem_limit_bytes: int,
):
  """Forward pass of ``_muir_pallas_core`` streaming residuals to HBM."""
  out, s_final, extra_saved = _run_pallas_fwd(
      q_hat,
      k,
      k_hat,
      v_hat,
      log_alpha,
      s_init,
      w_rms,
      out_gate,
      chunk_size=chunk_size,
      orig_d_v=orig_d_v,
      rms_eps=rms_eps,
      high_prec=high_prec,
      interpret=interpret,
      save_residuals=True,
      rematerialize=rematerialize,
      w_rms_mode=w_rms_mode,
      vmem_limit_bytes=vmem_limit_bytes,
  )
  assert extra_saved is not None
  return (
      (out, s_final),
      (
          q_hat,
          k,
          k_hat,
          v_hat if rematerialize else None,
          log_alpha,
          w_rms,
          out_gate,
      )
      + extra_saved,
  )


def _muir_pallas_core_bwd(
    chunk_size: int,
    orig_d_v: int,
    rms_eps: float,
    high_prec: bool,
    interpret: bool,
    rematerialize: bool,
    w_rms_mode: _RmsMode,
    vmem_limit_bytes: int,
    res: tuple[Array | None, ...],
    cotangents: tuple[Array, Array],
):
  """Backward pass launching ``_muir_pallas_bwd_kernel`` in reverse order."""
  q_hat, k, k_hat, v_hat, log_alpha, w_rms, out_gate = res[:7]
  assert (
      q_hat is not None
      and k is not None
      and k_hat is not None
      and log_alpha is not None
  )
  has_rms = w_rms is not None
  has_gate = out_gate is not None
  has_epilogue = has_rms or has_gate

  extra = res[7:]
  s_saved = extra[0]
  assert s_saved is not None
  m_saved = None
  t_inv_saved = None
  z_saved = None
  o_raw_saved = None
  if not rematerialize:
    m_saved = extra[1]
    t_inv_saved = extra[2]
    z_saved = extra[3]
    if has_epilogue:
      o_raw_saved = extra[4]

  do_out, ds_final = cotangents
  num_groups, mb, num_chunks, _, d_k = q_hat.shape
  d_v = do_out.shape[-1]

  def _rev_chunk(g, step):
    return (g, 0, num_chunks - 1 - step, 0, 0)

  spec_k_rev = pl.BlockSpec((None, mb, None, chunk_size, d_k), _rev_chunk)
  spec_v_rev = pl.BlockSpec((None, mb, None, chunk_size, d_v), _rev_chunk)
  spec_cc_rev = pl.BlockSpec(
      (None, mb, None, chunk_size, chunk_size), _rev_chunk
  )
  spec_vk_rev = pl.BlockSpec(
      (None, mb, None, chunk_size, d_v + d_k), _rev_chunk
  )
  spec_state_rev = pl.BlockSpec((None, mb, None, d_k, d_v), _rev_chunk)
  spec_state_edge = pl.BlockSpec(
      (None, mb, None, d_k, d_v), lambda g, step: (g, 0, 0, 0, 0)
  )
  spec_dw_rms_out = pl.BlockSpec(
      (None, mb, None, _SUBLANE_ALIGN, d_v), lambda g, step: (g, 0, 0, 0, 0)
  )

  in_specs = [spec_k_rev, spec_k_rev, spec_k_rev]
  in_args = [q_hat, k, k_hat]
  if rematerialize:
    assert v_hat is not None
    in_specs.append(spec_v_rev)
    in_args.append(v_hat)
  in_specs.extend([spec_k_rev, spec_state_rev])
  in_args.extend([log_alpha, s_saved])
  if not rematerialize:
    assert (
        m_saved is not None and t_inv_saved is not None and z_saved is not None
    )
    in_specs.extend([spec_cc_rev, spec_cc_rev, spec_vk_rev])
    in_args.extend([m_saved, t_inv_saved, z_saved])
    if has_epilogue:
      assert o_raw_saved is not None
      in_specs.append(spec_v_rev)
      in_args.append(o_raw_saved)
  if has_rms:
    assert w_rms is not None
    in_specs.append(_make_w_rms_in_spec(w_rms_mode, w_rms.shape[0], mb, d_v))
    in_args.append(w_rms)
  if has_gate:
    in_specs.append(spec_v_rev)
    in_args.append(out_gate)
  in_specs.extend([spec_v_rev, spec_state_edge])
  in_args.extend([do_out, ds_final])

  out_shapes = [
      jax.ShapeDtypeStruct(q_hat.shape, q_hat.dtype),
      jax.ShapeDtypeStruct(k.shape, k.dtype),
      jax.ShapeDtypeStruct(k_hat.shape, k_hat.dtype),
      jax.ShapeDtypeStruct(do_out.shape, do_out.dtype),
      jax.ShapeDtypeStruct(log_alpha.shape, log_alpha.dtype),
      jax.ShapeDtypeStruct((num_groups, mb, 1, d_k, d_v), jnp.float32),
  ]
  out_specs = [
      spec_k_rev,
      spec_k_rev,
      spec_k_rev,
      spec_v_rev,
      spec_k_rev,
      spec_state_edge,
  ]
  if has_rms:
    out_shapes.append(
        jax.ShapeDtypeStruct(
            (num_groups, mb, 1, _SUBLANE_ALIGN, d_v), jnp.float32
        )
    )
    out_specs.append(spec_dw_rms_out)
  if has_gate:
    assert out_gate is not None
    out_shapes.append(jax.ShapeDtypeStruct(out_gate.shape, out_gate.dtype))
    out_specs.append(spec_v_rev)

  scratch_shapes = [pltpu.VMEM((mb, d_k, d_v), jnp.float32)]
  if has_rms:
    scratch_shapes.append(pltpu.VMEM((mb, _SUBLANE_ALIGN, d_v), jnp.float32))

  def _bwd_entry(*all_refs):
    idx = 0
    qh_r = all_refs[idx]
    k_r = all_refs[idx + 1]
    kh_r = all_refs[idx + 2]
    idx += 3
    vh_r = all_refs[idx] if rematerialize else None
    idx += int(rematerialize)
    loga_r = all_refs[idx]
    s_saved_r = all_refs[idx + 1]
    idx += 2

    m_r = None
    t_inv_r = None
    z_r = None
    o_raw_r = None
    if not rematerialize:
      m_r = all_refs[idx]
      t_inv_r = all_refs[idx + 1]
      z_r = all_refs[idx + 2]
      idx += 3
      if has_epilogue:
        o_raw_r = all_refs[idx]
        idx += 1

    w_rms_r = all_refs[idx] if has_rms else None
    idx += int(has_rms)
    out_gate_r = all_refs[idx] if has_gate else None
    idx += int(has_gate)

    do_r = all_refs[idx]
    dsf_r = all_refs[idx + 1]
    dqh_r = all_refs[idx + 2]
    dk_r = all_refs[idx + 3]
    dkh_r = all_refs[idx + 4]
    dvh_r = all_refs[idx + 5]
    dloga_r = all_refs[idx + 6]
    ds0_r = all_refs[idx + 7]
    idx += 8

    dw_rms_r = all_refs[idx] if has_rms else None
    idx += int(has_rms)
    dout_gate_r = all_refs[idx] if has_gate else None
    idx += int(has_gate)

    ds_scratch_r = all_refs[idx]
    dw_rms_scratch_r = all_refs[idx + 1] if has_rms else None

    _muir_pallas_bwd_kernel(
        qh_r,
        k_r,
        kh_r,
        vh_r,
        loga_r,
        s_saved_r,
        m_r,
        t_inv_r,
        z_r,
        o_raw_r,
        w_rms_r,
        out_gate_r,
        do_r,
        dsf_r,
        dqh_r,
        dk_r,
        dkh_r,
        dvh_r,
        dloga_r,
        ds0_r,
        dw_rms_r,
        dout_gate_r,
        ds_scratch_r,
        dw_rms_scratch_r,
        mb=mb,
        num_chunks=num_chunks,
        chunk_size=chunk_size,
        d_k=d_k,
        d_v=d_v,
        orig_d_v=orig_d_v,
        rms_eps=rms_eps,
        high_prec=high_prec,
        rematerialize=rematerialize,
    )

  results = pl.pallas_call(
      _bwd_entry,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          grid=(num_groups, num_chunks),
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
          disable_bounds_checks=True,
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      out_shape=out_shapes,
      interpret=interpret,
  )(*in_args)

  dq_hat, dk, dk_hat, dv_hat, d_log_alpha, ds_init = results[:6]
  out_idx = 6
  dw_rms = None
  if has_rms:
    assert w_rms is not None
    dw_rms_raw = results[out_idx]
    if w_rms_mode == "1d":
      dw_rms = jnp.sum(dw_rms_raw, axis=(0, 1), keepdims=True)
    elif w_rms_mode == "2d_shared":
      head_groups = w_rms.shape[0]
      dw_rms = jnp.sum(
          dw_rms_raw.reshape(
              num_groups // head_groups, head_groups, mb, 1, _SUBLANE_ALIGN, d_v
          ),
          axis=0,
      )
    else:
      dw_rms = dw_rms_raw
    dw_rms = dw_rms.astype(w_rms.dtype)
    out_idx += 1
  dout_gate = None
  if has_gate:
    dout_gate = results[out_idx]
  return dq_hat, dk, dk_hat, dv_hat, d_log_alpha, ds_init, dw_rms, dout_gate


_muir_pallas_core.defvjp(_muir_pallas_core_fwd, _muir_pallas_core_bwd)


# ==============================================================================
# Public Pallas Chunkwise Entrypoint
# ==============================================================================


def muir_pl_chunkwise(
    q_hat: Array,
    k: Array,
    k_hat: Array,
    v_hat: Array,
    log_alpha: Array,
    *,
    init_state: Array | None = None,
    output_final_state: bool = False,
    chunk_size: int = 256,
    mini_batch: int | None = None,
    high_prec: bool | None = None,
    interpret: bool | None = None,
    rematerialize: bool = False,
    vmem_limit_bytes: int | None = None,
    rms_scale: Array | None = None,
    rms_eps: float = 1e-5,
    out_gate: Array | None = None,
    head_major: bool = True,
) -> tuple[Array, Array | None]:
  """Evaluates Muir chunkwise recurrence via a VMEM-fused Pallas TPU kernel.

  Supports full reverse-mode differentiation through all sequence operands,
  optional ``init_state``, and optional fused ``rms_scale`` and ``out_gate``
  epilogue inputs.

  Args:
    q_hat: Gain-modulated queries ``[B, H, T, K]`` (or ``[B, T, H, K]`` when
      ``head_major=False``).
    k: Keys matching ``q_hat.shape``.
    k_hat: Erase-gated keys matching ``q_hat.shape``.
    v_hat: Write-gated values ``[B, H, T, V]`` (or ``[B, T, H, V]`` when
      ``head_major=False``).
    log_alpha: Non-positive per-channel log retention matching ``q_hat.shape``.
      Clamped to ``[-1000, 0]`` once before chunking using ``jnp.where`` to
      preserve left-sided derivatives at ``0``.
    init_state: Optional initial recurrent state ``[B, H, K, V]``.
    output_final_state: Whether to return the final ``float32`` state.
    chunk_size: Chunk size ``C`` in ``{128, 256}``.
    mini_batch: Optional head streams ``MB`` per program instance.
    high_prec: Optional MXU precision override.
    interpret: Whether to run in Pallas CPU interpret mode.
    rematerialize: Whether to recompute ``(M, T^{-1}, Z)`` in backward instead
      of saving them as HBM residuals.
    vmem_limit_bytes: Optional explicit VMEM budget passed to Pallas
      ``CompilerParams``. Defaults to 90% of ``pltpu.get_tpu_info()`` capacity.
    rms_scale: Optional per-head RMSNorm scale ``[V]`` or ``[H, V]``.
    rms_eps: Epsilon for optional fused RMSNorm.
    out_gate: Optional pre-SiLU output gate matching ``v_hat.shape``.
    head_major: When ``True``, inputs use ``[B, H, T, D]`` layout.

  Returns:
    ``(out, s_final)`` where ``out`` matches ``v_hat.shape`` and dtype, and
    ``s_final`` is ``[B, H, K, V]`` in ``float32`` when ``output_final_state``
    is ``True``, else ``None``.
  """
  if chunk_size not in (128, 256):
    raise ValueError(
        f"Pallas TPU chunk_size must be 128 or 256, got {chunk_size}."
    )
  if q_hat.ndim != 4:
    raise ValueError(
        f"Expected 4D sequence inputs, got q_hat.shape={q_hat.shape}."
    )

  if head_major:
    batch, num_heads, seq_len, d_k = q_hat.shape
  else:
    batch, seq_len, num_heads, d_k = q_hat.shape
  d_v = v_hat.shape[-1]
  seq_dtypes = (q_hat.dtype, k.dtype, k_hat.dtype, v_hat.dtype)
  if out_gate is not None:
    seq_dtypes += (out_gate.dtype,)
  for dt in (*seq_dtypes, log_alpha.dtype):
    if dt not in (jnp.bfloat16, jnp.float32):
      raise ValueError(f"Supported dtypes are bfloat16 and float32, got {dt}.")
  orig_dtype = v_hat.dtype
  promoted_dtype = jnp.result_type(*seq_dtypes)

  use_high_prec = (
      (promoted_dtype != jnp.bfloat16) if high_prec is None else high_prec
  )
  work_dtype = jnp.float32 if use_high_prec else promoted_dtype
  use_interpret = (
      (jax.default_backend() == "cpu") if interpret is None else interpret
  )
  tpu_limits = get_tpu_limits(interpret=use_interpret)
  resolved_vmem_limit = (
      tpu_limits.vmem_limit_bytes
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )

  if init_state is None:
    s0 = jnp.zeros((batch, num_heads, d_k, d_v), dtype=jnp.float32)
  else:
    s0 = init_state.astype(jnp.float32)

  if seq_len == 0:
    empty_shape = (
        (batch, num_heads, 0, d_v) if head_major else (batch, 0, num_heads, d_v)
    )
    empty_out = jnp.zeros(empty_shape, dtype=orig_dtype)
    return empty_out, (s0 if output_final_state else None)

  # Clamp log_alpha once before packing so forward and backward share identical
  # finite exponents and preserve the left-sided derivative at log_alpha == 0.
  log_alpha = reference.clamp_log_alpha(log_alpha)

  lane_align = tpu_limits.num_lanes
  sublane_align = tpu_limits.num_sublanes
  if sublane_align != _SUBLANE_ALIGN or lane_align != _TPU_LANE_ALIGN:
    raise NotImplementedError(
        f"Expected TPU ({_SUBLANE_ALIGN}, {_TPU_LANE_ALIGN}) tile layout, got"
        f" ({sublane_align}, {lane_align})."
    )
  k_pad = _align_up(d_k, lane_align)
  v_pad = _align_up(d_v, lane_align)
  t_pad = max(chunk_size, _align_up(seq_len, chunk_size))
  num_chunks = t_pad // chunk_size
  bh = batch * num_heads
  effective_vmem_capacity = (
      tpu_limits.vmem_capacity_bytes
      if vmem_limit_bytes is None
      else min(
          tpu_limits.vmem_capacity_bytes,
          math.ceil(vmem_limit_bytes / _TPU_VMEM_USAGE_FRACTION),
      )
  )
  mb = _select_mini_batch(
      bh,
      mini_batch,
      work_dtype,
      use_interpret,
      d_k=k_pad,
      d_v=v_pad,
      chunk_size=chunk_size,
      vmem_capacity_bytes=effective_vmem_capacity,
  )
  estimated_vmem_bytes = _estimate_tile_vmem_bytes(
      mb=mb,
      chunk_size=chunk_size,
      d_k=k_pad,
      d_v=v_pad,
      work_dtype=work_dtype,
      rematerialize=rematerialize,
      has_rms=rms_scale is not None,
      has_gate=out_gate is not None,
  )
  if estimated_vmem_bytes > resolved_vmem_limit:
    raise NotImplementedError(
        f"Estimated Pallas VMEM usage ({estimated_vmem_bytes} bytes) exceeds"
        f" vmem_limit_bytes ({resolved_vmem_limit} bytes) for chunk_size="
        f"{chunk_size}, d_k={k_pad}, d_v={v_pad}, mini_batch={mb}."
    )
  num_groups = bh // mb

  def _pack_token_tensor(x: Array, target_d: int, dt: jax.typing.DTypeLike):
    x_cast = x.astype(dt)
    if not head_major:
      x_cast = jnp.transpose(x_cast, (0, 2, 1, 3))
    pad_t = t_pad - seq_len
    pad_d = target_d - x_cast.shape[-1]
    if pad_t > 0 or pad_d > 0:
      x_cast = jnp.pad(x_cast, ((0, 0), (0, 0), (0, pad_t), (0, pad_d)))
    return x_cast.reshape(num_groups, mb, num_chunks, chunk_size, target_d)

  qh_p = _pack_token_tensor(q_hat, k_pad, work_dtype)
  k_p = _pack_token_tensor(k, k_pad, work_dtype)
  kh_p = _pack_token_tensor(k_hat, k_pad, work_dtype)
  vh_p = _pack_token_tensor(v_hat, v_pad, work_dtype)
  loga_p = _pack_token_tensor(log_alpha, k_pad, jnp.float32)

  w_rms_p = None
  w_rms_mode: _RmsMode = "none"
  if rms_scale is not None:
    w_f32 = rms_scale.astype(jnp.float32)
    if w_f32.ndim == 1:
      if w_f32.shape != (d_v,):
        raise ValueError(
            f"Expected rms_scale shape {(d_v,)} or {(num_heads, d_v)}, got"
            f" {rms_scale.shape}."
        )
      if v_pad > d_v:
        w_f32 = jnp.pad(w_f32, ((0, v_pad - d_v),))
      w_rms_p = jnp.broadcast_to(
          w_f32[None, None, None, None, :], (1, 1, 1, sublane_align, v_pad)
      )
      w_rms_mode = "1d"
    elif w_f32.ndim == 2:
      if w_f32.shape != (num_heads, d_v):
        raise ValueError(
            f"Expected rms_scale shape {(d_v,)} or {(num_heads, d_v)}, got"
            f" {rms_scale.shape}."
        )
      if v_pad > d_v:
        w_f32 = jnp.pad(w_f32, ((0, 0), (0, v_pad - d_v)))
      if num_heads % mb == 0:
        head_groups = num_heads // mb
        w_rms_p = jnp.broadcast_to(
            w_f32.reshape(head_groups, mb, 1, 1, v_pad),
            (head_groups, mb, 1, sublane_align, v_pad),
        )
        w_rms_mode = "2d_shared"
      else:
        w_bcast = jnp.broadcast_to(
            w_f32[None, :, None, None, :],
            (batch, num_heads, 1, sublane_align, v_pad),
        )
        w_rms_p = w_bcast.reshape(num_groups, mb, 1, sublane_align, v_pad)
        w_rms_mode = "2d_full"
    else:
      raise ValueError(
          "Expected 1D [V] or 2D [H, V] rms_scale, got"
          f" shape={rms_scale.shape}."
      )

  out_gate_p = (
      None
      if out_gate is None
      else _pack_token_tensor(out_gate, v_pad, work_dtype)
  )

  if k_pad > d_k or v_pad > d_v:
    s0_p = jnp.pad(s0, ((0, 0), (0, 0), (0, k_pad - d_k), (0, v_pad - d_v)))
  else:
    s0_p = s0
  s_init_p = s0_p.reshape(num_groups, mb, 1, k_pad, v_pad)

  out_p, s_final_p = _muir_pallas_core(
      qh_p,
      k_p,
      kh_p,
      vh_p,
      loga_p,
      s_init_p,
      w_rms_p,
      out_gate_p,
      chunk_size,
      d_v,
      rms_eps,
      use_high_prec,
      use_interpret,
      rematerialize,
      w_rms_mode,
      resolved_vmem_limit,
  )

  out_bh = out_p.reshape(batch, num_heads, t_pad, v_pad)[:, :, :seq_len, :d_v]
  out = (out_bh if head_major else jnp.transpose(out_bh, (0, 2, 1, 3))).astype(
      orig_dtype
  )
  if not output_final_state:
    return out, None
  s_final = s_final_p.reshape(batch, num_heads, k_pad, v_pad)[:, :, :d_k, :d_v]
  return out, s_final
