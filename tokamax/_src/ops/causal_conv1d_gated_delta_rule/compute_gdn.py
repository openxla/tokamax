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

"""Pure array Gated Delta Network (GDN) compute kernels."""

# Dimensions.
# B: sequence tile size.
# C: chunk size (tokens per tile).
# D_k: key/query head dimension.
# D_v: value head dimension.
# H_kq: number of key/query heads.
# H_v: number of value heads.
# H_tile: value head group tile size.

from collections.abc import Callable
import dataclasses

import jax
import jax.numpy as jnp
from tokamax._src import precision as precision_lib
from tokamax._src.ops.causal_conv1d_gated_delta_rule import config

_LOG2_E = 1.4426950408889634
_SINGLE_PASS_BF16_PRECISIONS = (
    (precision_lib.Precision.DEFAULT, precision_lib.Precision.DEFAULT),
    precision_lib.DotAlgorithmPreset.DEFAULT,
    precision_lib.DotAlgorithmPreset.BF16_BF16_F32,
    precision_lib.DotAlgorithmPreset.BF16_BF16_BF16,
)


@dataclasses.dataclass(frozen=True)
class ChunkMasks:
  """Precomputed triangular masks and iotas for chunked GDN."""

  iota_r: jax.Array
  iota_c: jax.Array
  identity_mask: jax.Array
  strictly_lower_mask: jax.Array
  lower_mask: jax.Array


def make_chunk_masks(chunk_size: int, compute_dtype: jnp.dtype) -> ChunkMasks:
  """Builds constant `[1, C, C]` masks and int32 iotas once per tile."""
  mask_dtype = get_mask_dtype(compute_dtype)
  iota_r_m = jax.lax.broadcasted_iota(
      mask_dtype, (1, chunk_size, chunk_size), 1
  )
  iota_c_m = jax.lax.broadcasted_iota(
      mask_dtype, (1, chunk_size, chunk_size), 2
  )
  iota_r = jax.lax.broadcasted_iota(jnp.int32, (1, chunk_size, chunk_size), 1)
  iota_c = jax.lax.broadcasted_iota(jnp.int32, (1, chunk_size, chunk_size), 2)
  return ChunkMasks(
      iota_r=iota_r,
      iota_c=iota_c,
      identity_mask=iota_r_m == iota_c_m,
      strictly_lower_mask=iota_r_m > iota_c_m,
      lower_mask=iota_r_m >= iota_c_m,
  )


def l2_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
  """L2-normalize along the last dim, accumulating in float32."""
  x_f32 = x.astype(jnp.float32)
  norm = jnp.sqrt(jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
  return (x_f32 / norm).astype(x.dtype)


def get_mask_dtype(dtype: jnp.dtype) -> jnp.dtype:
  match jnp.dtype(dtype).itemsize:
    case 4:
      return jnp.int32  # pyrefly: ignore[bad-return]
    case 2:
      return jnp.int16  # pyrefly: ignore[bad-return]
    case _:
      raise ValueError(f"Unsupported dtype: {dtype}")


def _is_power_of_two(n: int) -> bool:
  return n > 0 and (n & (n - 1)) == 0


def _mxu_operand_dtype(compute_dtype: jnp.dtype) -> jnp.dtype:
  """Returns bf16 for MXU operands under default/single-pass bf16 precision."""
  if jnp.dtype(compute_dtype) != jnp.float32:
    return compute_dtype
  prec = precision_lib.canonicalize_precision(None)
  if prec in _SINGLE_PASS_BF16_PRECISIONS:
    return jnp.dtype(jnp.bfloat16)
  return compute_dtype


def invert_triangular_matrix_doubling(
    t: jax.Array,
    chunk_masks: ChunkMasks | None = None,
    mxu_dtype: jnp.dtype | None = None,
    num_sublanes: int = 8,
) -> jax.Array:
  """Inverts unit lower-triangular [H, C, C] via Schur block-doubling.

  Args:
    t: Strictly lower-triangular matrix of shape `[H, C, C]` (unit diagonal is
      implicit).
    chunk_masks: Optional precomputed chunk iotas and triangular masks.
    mxu_dtype: Optional dtype for MXU operands; defaults to `t.dtype`.
    num_sublanes: TPU sublane count used to guard half-chunk slicing.

  Returns:
    Inverse `(I + t)^-1` of shape `[H, C, C]` in `mxu_dtype` (or `t.dtype`).
  """
  out_dtype = t.dtype if mxu_dtype is None else mxu_dtype
  _, _, chunk = t.shape
  if chunk == 1:
    return jnp.ones_like(t, dtype=out_dtype)
  if not _is_power_of_two(chunk):
    raise ValueError(f"chunk ({chunk}) must be a power of 2")

  t_mxu = t.astype(out_dtype)
  if chunk_masks is not None:
    iota_r = chunk_masks.iota_r
    iota_c = chunk_masks.iota_c
    identity_mask = chunk_masks.identity_mask
  else:
    iota_r = jax.lax.broadcasted_iota(jnp.int32, (1, chunk, chunk), 1)
    iota_c = jax.lax.broadcasted_iota(jnp.int32, (1, chunk, chunk), 2)
    identity_mask = iota_r == iota_c
  # Base step b = 2: inverse of [[1, 0], [t10, 1]] is [[1, 0], [-t10, 1]].
  diag_2x2_lower = ((iota_r >> 1) == (iota_c >> 1)) & (iota_r > iota_c)
  d_inv = jnp.where(
      diag_2x2_lower,
      -t_mxu,
      jnp.where(identity_mask, jnp.ones_like(t_mxu), jnp.zeros_like(t_mxu)),
  )

  block = 2
  shift = 1
  while block < chunk:
    if (
        block == chunk // 2
        and block >= num_sublanes
        and block % num_sublanes == 0
    ):
      half = chunk // 2
      in_left = iota_c[:, :1, :] < half
      td_bot = jax.lax.dot(
          jnp.where(in_left, t_mxu[:, half:, :], 0),
          d_inv,
          dimension_numbers=(((2,), (1,)), ((0,), (0,))),
          preferred_element_type=jnp.float32,
      ).astype(out_dtype)
      td_full = jnp.concat([jnp.zeros_like(td_bot), td_bot], axis=1)
      dtd_bot = jax.lax.dot(
          d_inv[:, half:, :],
          td_full,
          dimension_numbers=(((2,), (1,)), ((0,), (0,))),
          preferred_element_type=jnp.float32,
      ).astype(out_dtype)
      d_inv = jnp.concat(
          [d_inv[:, :half, :], d_inv[:, half:, :] - dtd_bot], axis=1
      )
    else:
      off_mask = ((iota_r >> (shift + 1)) == (iota_c >> (shift + 1))) & (
          (iota_r >> shift) > (iota_c >> shift)
      )
      t_off = jnp.where(off_mask, t_mxu, 0)
      td = jax.lax.dot(
          t_off,
          d_inv,
          dimension_numbers=(((2,), (1,)), ((0,), (0,))),
          preferred_element_type=jnp.float32,
      ).astype(out_dtype)
      dtd = jax.lax.dot(
          d_inv,
          td,
          dimension_numbers=(((2,), (1,)), ((0,), (0,))),
          preferred_element_type=jnp.float32,
      ).astype(out_dtype)
      d_inv = d_inv - dtd
    block *= 2
    shift += 1

  return d_inv


def fused_transpose_broadcast(
    x: jax.Array,
    src_dim: int,
    dst_dim: int,
    dst_start: int = 0,
    dst_size: int | None = None,
) -> jax.Array:
  """Perform 1D transpose where results are broadcasted along src_dim."""
  assert x.shape[dst_dim] == 1

  dtype = x.dtype
  mask_dtype = get_mask_dtype(dtype)
  mask_shape = [1] * x.ndim
  out_size = x.shape[src_dim] if dst_size is None else dst_size
  mask_shape[src_dim] = x.shape[src_dim]
  mask_shape[dst_dim] = out_size
  src_mask = jax.lax.broadcasted_iota(mask_dtype, mask_shape, src_dim)
  dst_mask = (
      jax.lax.broadcasted_iota(mask_dtype, mask_shape, dst_dim) + dst_start
  )
  mask = src_mask == dst_mask
  return jnp.where(mask, x, 0).sum(axis=src_dim, keepdims=True, dtype=dtype)


def _pack_v_head_pairs(x: jax.Array, v_per_kq_head: int) -> jax.Array:
  """Packs sibling V-head halves along the last axis.

  Requires an even `v_per_kq_head` dividing `x.shape[0]`. Maps
  `[num_v_heads, ..., d_v]` to `[num_v_heads // 2, ..., 2 * d_v]`, pairing
  head `g * v_per_kq_head + j` with `g * v_per_kq_head + v_per_kq_head // 2 +
  j`.
  """
  half_v = v_per_kq_head // 2
  group_starts = range(0, x.shape[0], v_per_kq_head)
  first_half = jnp.concat(
      [x[start : start + half_v] for start in group_starts], axis=0
  )
  second_half = jnp.concat(
      [x[start + half_v : start + v_per_kq_head] for start in group_starts],
      axis=0,
  )
  return jnp.concat([first_half, second_half], axis=-1)


def _unpack_v_head_pairs(x_pairs: jax.Array, v_per_kq_head: int) -> jax.Array:
  """Unpacks `[num_v_heads // 2, ..., 2 * d_v]` to `[num_v_heads, ..., d_v]`."""
  half_v = v_per_kq_head // 2
  first_half, second_half = jnp.split(x_pairs, 2, axis=-1)
  heads = []
  for start in range(0, x_pairs.shape[0], half_v):
    heads += [
        first_half[start : start + half_v],
        second_half[start : start + half_v],
    ]
  return jnp.concat(heads, axis=0)


def _dot_kq_with_v_heads(
    kq_operand: jax.Array,  # [num_kq_heads, ...]
    v_operand: jax.Array,  # [num_v_heads, ..., v_head_dim]
    dimension_numbers: jax.lax.DotDimensionNumbers,
    *,
    pair_v_heads: bool,
) -> jax.Array:
  """Contracts a per-KQ-head operand with a per-V-head operand.

  Assumes axis 0 is the batch/head axis in `dimension_numbers` and the
  trailing axis of `v_operand` (`v_head_dim`) is non-contracting. When
  `pair_v_heads` is True, packs sibling V heads in pairs along that trailing
  axis so each matmul fills `2 * v_head_dim` MXU columns.
  """
  v_per_kq_head = v_operand.shape[0] // kq_operand.shape[0]
  kq_repeats = v_per_kq_head // 2 if pair_v_heads else v_per_kq_head
  if kq_repeats > 1:
    kq_operand = jnp.repeat(kq_operand, kq_repeats, axis=0)
  if pair_v_heads:
    v_operand = _pack_v_head_pairs(v_operand, v_per_kq_head)
  out = jax.lax.dot(
      kq_operand,
      v_operand,
      dimension_numbers=dimension_numbers,
      preferred_element_type=jnp.float32,
  )
  if pair_v_heads:
    out = _unpack_v_head_pairs(out, v_per_kq_head)
  return out


def chunked_gdn_head_group_compute(
    q_group: jax.Array,  # [H_kq_group, C, D_k]
    k_group: jax.Array,  # [H_kq_group, C, D_k]
    v_group: jax.Array,  # [H_group, C, D_v]
    g_cum_sum_log2_all: jax.Array,  # [1, C, aligned_H_v]
    beta_all: jax.Array,  # [1, C, aligned_H_v]
    state_prev_group: jax.Array,  # [H_group, D_k, D_v]
    head_start: int,
    head_end: int,
    cfg: config.GDNConfig,
    chunk_masks: ChunkMasks | None = None,
    num_sublanes: int = 8,
) -> tuple[jax.Array, jax.Array]:
  """Runs chunked GDN recurrence on value heads `[head_start:head_end]`.

  Args:
    q_group: Query slice of shape `[H_kq_group, C, D_k]`.
    k_group: Key slice of shape `[H_kq_group, C, D_k]`.
    v_group: Value slice of shape `[H_group, C, D_v]`.
    g_cum_sum_log2_all: Cumulative log2 gate of shape `[1, C, aligned_H_v]`.
    beta_all: Beta gate of shape `[1, C, aligned_H_v]`.
    state_prev_group: Incoming recurrent state of shape `[H_group, D_k, D_v]`.
    head_start: First value head index in this group.
    head_end: Exclusive end value head index in this group.
    cfg: GDN kernel configuration.
    chunk_masks: Optional precomputed chunk iotas and triangular masks.
    num_sublanes: TPU sublane count forwarded to triangular inversion.

  Returns:
    Tuple `(out_group, state_group)` of shapes `[H_group, C, D_v]` and
    `[H_group, D_k, D_v]`.
  """
  head_count = head_end - head_start
  chunk_size = cfg.chunk_size
  compute_dtype = cfg.dtypes.compute
  if chunk_masks is None:
    chunk_masks = make_chunk_masks(chunk_size, compute_dtype)

  # Transpose only this head group's slice instead of materializing all aligned
  # heads across VMEM.
  g_cum_sum_log2 = fused_transpose_broadcast(
      g_cum_sum_log2_all,
      src_dim=2,
      dst_dim=0,
      dst_start=head_start,
      dst_size=head_count,
  )
  beta_group = fused_transpose_broadcast(
      beta_all,
      src_dim=2,
      dst_dim=0,
      dst_start=head_start,
      dst_size=head_count,
  )

  # [H_group, 1, C]
  g_cum_sum_log2_t = fused_transpose_broadcast(
      g_cum_sum_log2, src_dim=1, dst_dim=2
  )
  # Transpose beta upfront alongside g_cum_sum_log2_t so column-scaling k_k_t
  # stays lane-local on the VPU instead of row-scaling via XLU broadcasts.
  beta_t = fused_transpose_broadcast(beta_group, src_dim=1, dst_dim=2)
  # [H_group, C, C]
  g_cum_sum_diff_log2 = g_cum_sum_log2 - g_cum_sum_log2_t
  # [H_group, 1, C] — transposed backward decay for K^T without repeating K^T.
  gating_backward_t = jnp.exp2(g_cum_sum_log2[:, -1:] - g_cum_sum_log2_t)
  # [H_group, C, 1]
  gating_forward = jnp.exp2(g_cum_sum_log2)
  # [H_group, 1, 1]
  gating_last = gating_forward[:, -1:]

  strictly_lower_mask = chunk_masks.strictly_lower_mask
  lower_mask = chunk_masks.lower_mask
  # [H_group, C, C] — zero upper triangle before exp2 so masked entries stay 0.
  gating_map = jnp.where(
      lower_mask,
      jnp.exp2(jnp.where(lower_mask, g_cum_sum_diff_log2, 0)),
      0,
  )
  gating_map_masked = jnp.where(strictly_lower_mask, gating_map, 0)

  mxu_dtype = _mxu_operand_dtype(compute_dtype)

  # Fuse [K; Q] @ K^T per KQ head into one shared-RHS MXU push before
  # broadcasting across value heads.
  q_mxu = q_group.astype(mxu_dtype)
  k_mxu = k_group.astype(mxu_dtype)
  kq_group = jnp.concat([k_mxu, q_mxu], axis=1)
  kq_k_t = jax.lax.dot(
      kq_group,
      k_mxu,
      dimension_numbers=(((2,), (2,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  ).astype(compute_dtype)
  k_k_t, out_qk = jnp.split(kq_k_t, 2, axis=1)

  # [H_group, C, C]
  beta_k_k_t = jnp.repeat(k_k_t, cfg.v_per_kq_head, axis=0) * beta_t
  gating_beta_k_k_t = gating_map_masked * beta_k_k_t

  # [H_group, C, C]
  t_inv = invert_triangular_matrix_doubling(
      gating_beta_k_k_t,
      chunk_masks=chunk_masks,
      mxu_dtype=mxu_dtype,
      num_sublanes=num_sublanes,
  )

  # Contract unscaled [K; Q] against state_prev_group before the triangular
  # solve so the solve operates on the single v_head_dim-wide residual v_diff.
  # [H_group, 2 * C, D_v]
  kq_state = _dot_kq_with_v_heads(
      kq_group,
      state_prev_group.astype(mxu_dtype),
      (((2,), (1,)), ((0,), (0,))),
      pair_v_heads=cfg.pair_v_heads,
  )
  k_state, q_state = jnp.split(kq_state, 2, axis=1)
  out_updated = q_state * gating_forward

  # Form unscaled innovation residual v_diff = V - gf * (K @ S_prev), apply the
  # column-scaled T^-1, and post-multiply by beta_group.
  v_diff = (v_group - k_state * gating_forward).astype(mxu_dtype)
  u_ws = (
      jax.lax.dot(
          t_inv,
          v_diff,
          dimension_numbers=(((2,), (1,)), ((0,), (0,))),
          preferred_element_type=jnp.float32,
      ).astype(compute_dtype)
      * beta_group
  ).astype(mxu_dtype)

  # Transpose K once per KQ head, scale by backward decay, and fuse
  # [K^T; out_qk] @ u_ws into one shared-RHS matmul.
  k_t_gating = (
      jnp.repeat(k_group.swapaxes(1, 2), cfg.v_per_kq_head, axis=0)
      * gating_backward_t
  ).astype(mxu_dtype)
  out_qk = (jnp.repeat(out_qk, cfg.v_per_kq_head, axis=0) * gating_map).astype(
      mxu_dtype
  )
  k_t_and_out_qk = jnp.concat([k_t_gating, out_qk], axis=1)
  merged_state_out = jax.lax.dot(
      k_t_and_out_qk,
      u_ws,
      dimension_numbers=(((2,), (1,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  state_new, out_new = jnp.split(merged_state_out, [cfg.kq_head_dim], axis=1)

  state_group = state_prev_group * gating_last + state_new
  out_group = out_updated + out_new

  return out_group, state_group


def _cumsum_log2(
    gating_log: jax.Array,
    chunk_size: int,
    roll_fn: Callable[[jax.Array, int, int], jax.Array] = jnp.roll,
    num_sublanes: int = 8,
) -> jax.Array:
  """Computes log2 cumulative sum along axis 1 of `[1, C, D]`."""
  if chunk_size >= num_sublanes:
    # Kogge-Stone parallel prefix sum on [C, D] avoids a C-way concat
    # (https://en.wikipedia.org/wiki/Kogge%E2%80%93Stone_adder).
    g_cs = gating_log[0]
    row_iota = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, 1), 0)
    step = 1
    while step < chunk_size:
      shifted = roll_fn(g_cs, step, 0)
      g_cs = g_cs + jnp.where(row_iota >= step, shifted, 0)
      step *= 2
    return (g_cs * _LOG2_E)[None, :, :]
  g_cum_sum_list = [gating_log[:, :1]]
  for row in range(1, chunk_size):
    g_cum_sum_list.append(g_cum_sum_list[-1] + gating_log[:, row : row + 1])
  return jnp.concat(g_cum_sum_list, axis=1) * _LOG2_E


def prepare_chunked_gdn_gates(
    real_sizes: jax.Array,  # [1]
    b_large: jax.Array,  # [1, 1, C, aligned_H_v]
    a_large: jax.Array,  # [1, 1, C, aligned_H_v]
    a_log: jax.Array,  # [aligned_H_v]
    dt_bias: jax.Array,  # [aligned_H_v]
    cfg: config.GDNConfig,
    roll_fn: Callable[[jax.Array, int, int], jax.Array] = jnp.roll,
    num_sublanes: int = 8,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Precomputes per-token mask, log2 cumulative gate, and beta for 1 seq."""
  assert not cfg.use_recurrent

  compute_dtype = cfg.dtypes.compute
  mask_dtype = get_mask_dtype(compute_dtype)
  iota = jax.lax.broadcasted_iota(mask_dtype, (1, cfg.chunk_size, 1), 1)
  mask_3d = iota < real_sizes.reshape(1, 1, 1).astype(mask_dtype)

  b_seq = b_large[0].astype(compute_dtype)
  a_seq = a_large[0].astype(compute_dtype)
  a_log_bcast = a_log.reshape(1, 1, -1).astype(compute_dtype)
  dt_bias_bcast = dt_bias.reshape(1, 1, -1).astype(compute_dtype)

  beta_seq = jnp.where(mask_3d, jax.nn.sigmoid(b_seq), 0)
  gating_log = -jnp.exp(a_log_bcast) * jax.nn.softplus(a_seq + dt_bias_bcast)
  gating_log = jnp.where(mask_3d, gating_log, 0)
  g_cum_sum_log2 = _cumsum_log2(
      gating_log, cfg.chunk_size, roll_fn=roll_fn, num_sublanes=num_sublanes
  )

  return mask_3d, g_cum_sum_log2, beta_seq


def chunked_gdn_per_seq(
    q_large: jax.Array,  # [num_kq_heads, chunk, kq_head_dim]
    k_large: jax.Array,  # [num_kq_heads, chunk, kq_head_dim]
    v_large: jax.Array,  # [num_v_heads, chunk, v_head_dim]
    gating_log: jax.Array,  # [1, chunk, aligned_num_v_heads]
    beta: jax.Array,  # [1, chunk, aligned_num_v_heads]
    state_prev: jax.Array,  # [num_v_heads, kq_head_dim, v_head_dim]
    cfg: config.GDNConfig,
    chunk_masks: ChunkMasks | None = None,
    roll_fn: Callable[[jax.Array, int, int], jax.Array] = jnp.roll,
    num_sublanes: int = 8,
) -> tuple[jax.Array, jax.Array]:
  """Perform chunked GDN over input [num_heads, chunk, head_dim]."""
  g_cum_sum_log2 = _cumsum_log2(
      gating_log, cfg.chunk_size, roll_fn=roll_fn, num_sublanes=num_sublanes
  )

  return chunked_gdn_head_group_compute(
      q_group=q_large,
      k_group=k_large,
      v_group=v_large,
      g_cum_sum_log2_all=g_cum_sum_log2,
      beta_all=beta,
      state_prev_group=state_prev,
      head_start=0,
      head_end=cfg.num_v_heads,
      cfg=cfg,
      chunk_masks=chunk_masks,
      num_sublanes=num_sublanes,
  )


def chunked_gdn(
    real_sizes: jax.Array,
    q_large: jax.Array,
    k_large: jax.Array,
    v_large: jax.Array,
    b_large: jax.Array,
    a_large: jax.Array,
    state_prev: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.GDNConfig,
    roll_fn: Callable[[jax.Array, int, int], jax.Array] = jnp.roll,
    num_sublanes: int = 8,
) -> tuple[jax.Array, jax.Array]:
  """Perform chunked GDN over input [seq, num_heads, chunk, head_dim].

  The returned state is [seq, 1, num_v_heads, kq_head_dim, v_head_dim]: the
  chunked path only produces the final state, so it is never taken when
  more than one checkpoint per sequence is required.
  """

  assert not cfg.use_recurrent

  compute_dtype = cfg.dtypes.compute
  q_scale = cfg.kq_head_dim**-0.5
  chunk_masks = make_chunk_masks(cfg.chunk_size, compute_dtype)
  out_list = []
  state_list = []
  for idx in range(cfg.seq_tile_size):
    mask_3d, g_cum_sum_log2, beta_seq = prepare_chunked_gdn_gates(
        real_sizes=real_sizes[idx : idx + 1],
        b_large=b_large[idx : idx + 1],
        a_large=a_large[idx : idx + 1],
        a_log=a_log,
        dt_bias=dt_bias,
        cfg=cfg,
        roll_fn=roll_fn,
        num_sublanes=num_sublanes,
    )
    q_seq = (
        l2_norm(jnp.where(mask_3d, q_large[idx].astype(compute_dtype), 0))
        * q_scale
    )
    k_seq = l2_norm(jnp.where(mask_3d, k_large[idx].astype(compute_dtype), 0))
    v_seq = jnp.where(mask_3d, v_large[idx].astype(compute_dtype), 0)
    out, state = chunked_gdn_head_group_compute(
        q_group=q_seq,
        k_group=k_seq,
        v_group=v_seq,
        g_cum_sum_log2_all=g_cum_sum_log2,
        beta_all=beta_seq,
        state_prev_group=state_prev[idx],
        head_start=0,
        head_end=cfg.num_v_heads,
        cfg=cfg,
        chunk_masks=chunk_masks,
        num_sublanes=num_sublanes,
    )
    out_list.append(out.swapaxes(0, 1))
    state_list.append(state)
  out = jnp.stack(out_list, axis=0)
  # Single checkpoint per sequence, laid out like the recurrent path.
  state = jnp.stack(state_list, axis=0)[:, jnp.newaxis]
  return out, state


def recurrent_gdn(
    real_sizes: jax.Array,
    q_compact: jax.Array,
    k_compact: jax.Array,
    v_compact: jax.Array,
    b_compact: jax.Array,
    a_compact: jax.Array,
    state_prev: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
  """Perform recurrent GDN over input [seq, num_heads, chunk, 1, head_dim].

  The returned state has one checkpoint per window position: [seq,
  window_size, num_v_heads, kq_head_dim, v_head_dim]. Positions >=
  real_sizes repeat the last valid state; they are never written back to
  HBM.
  """

  mask_dtype = get_mask_dtype(cfg.dtypes.compute)
  iota = jax.lax.broadcasted_iota(
      mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1, 1), 2
  )
  mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(mask_dtype)

  a_log = a_log.reshape(1, 1, 1, -1).astype(cfg.dtypes.compute)
  dt_bias = dt_bias.reshape(1, 1, 1, -1).astype(cfg.dtypes.compute)
  q_scale = cfg.kq_head_dim**-0.5

  # Contract over kq_head_dim while batching across (seq_tile_size, num_v_heads)
  # and fusing [k_c, q_c] along the length-2 axis so each token step
  # issues one MXU contraction instead of two dependent ones.
  batch_dot_dims = (((3,), (2,)), ((0, 1), (0, 1)))
  out_list = []
  state_list = []
  state = state_prev
  for c_idx in range(cfg.chunk_size):
    mask_c = mask[:, :, c_idx]
    # [seqs, num_kq_heads, 1, kq_head_dim]
    q_c = jnp.where(
        mask_c, q_compact[:, :, c_idx].astype(cfg.dtypes.compute), 0
    )
    k_c = jnp.where(
        mask_c, k_compact[:, :, c_idx].astype(cfg.dtypes.compute), 0
    )
    # [seqs, num_v_heads, 1, v_head_dim]
    v_curr = jnp.where(
        mask_c, v_compact[:, :, c_idx].astype(cfg.dtypes.compute), 0
    )

    q_c = l2_norm(q_c) * q_scale
    k_c = l2_norm(k_c)

    b_c = b_compact[:, :, c_idx].astype(cfg.dtypes.compute)
    a_c = a_compact[:, :, c_idx].astype(cfg.dtypes.compute)
    beta_c = jnp.where(mask_c, jax.nn.sigmoid(b_c), 0)
    # Masked gating_c evaluates to exp(0)=1 (no decay for invalid rows).
    gating_c = jnp.where(
        mask_c, -jnp.exp(a_log) * jax.nn.softplus(a_c + dt_bias), 0
    )
    gating_c = jnp.exp(gating_c)

    # [seqs, num_v_heads, 1, 1]
    beta_curr = fused_transpose_broadcast(beta_c, src_dim=3, dst_dim=1)[
        :, : cfg.num_v_heads
    ]
    gating_curr = fused_transpose_broadcast(gating_c, src_dim=3, dst_dim=1)[
        :, : cfg.num_v_heads
    ]

    # [seqs, num_v_heads, kq_head_dim, v_head_dim]
    state_updated = state * gating_curr

    # [seqs, num_v_heads, 2, v_head_dim]
    kq_merged = jnp.repeat(
        jnp.concat([k_c, q_c], axis=2), cfg.v_per_kq_head, axis=1
    )
    kq_proj = jax.lax.dot_general(
        kq_merged,
        state_updated,
        dimension_numbers=batch_dot_dims,
        preferred_element_type=jnp.float32,
    ).astype(cfg.dtypes.compute)
    v_updated = kq_proj[:, :, :1, :]
    out_decayed = kq_proj[:, :, 1:, :]

    # [seqs, num_v_heads, 1, v_head_dim]
    v_diff = v_curr - v_updated
    v_new = beta_curr * v_diff
    qk_dot = jnp.repeat(
        jnp.sum(q_c * k_c, axis=-1, keepdims=True),
        cfg.v_per_kq_head,
        axis=1,
    )
    out = (out_decayed + qk_dot * v_new).astype(cfg.dtypes.compute)

    # [seqs, num_v_heads, kq_head_dim, v_head_dim]
    k_curr_t = jnp.repeat(
        fused_transpose_broadcast(k_c, src_dim=3, dst_dim=2),
        cfg.v_per_kq_head,
        axis=1,
    )
    state_new = k_curr_t * v_new
    state = state_updated + state_new

    out_list.append(out[:, :, 0, :])
    if c_idx >= cfg.chunk_size - cfg.window_size:
      state_list.append(state)

  return jnp.stack(out_list, axis=1), jnp.stack(state_list, axis=1)
