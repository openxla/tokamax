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
"""Pallas TPU analytical backward kernel for RWKV-7 (DPLR Delta Rule)."""

# Dimensions.
#   B      batch size
#   T      sequence length (nt * tt)
#   H      number of attention heads (nh * G * P)
#   K      key head dimension
#   V      value head dimension
#   P      lane head-packing factor (1 or 2)
#   G      head groups unrolled per grid step (head_groups)
#   tt     sequence chunk tile extent (chunk_size)
#   nt     grid extent over T: nt = T // tt
#   nh     grid extent over head blocks: nh = (H // P) // G

import functools
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_tpu_kernel as fwd_lib

# pylint: disable=invalid-name,protected-access

Array = jax.Array
_F32 = jnp.float32
_RCP_LN2 = fwd_lib._RCP_LN2
_CHUNK_SIZE = fwd_lib._CHUNK_SIZE


def _chunk_bwd_direct(
    s0: Array,
    q: Array,
    gk: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    rs: Array,
    do: Array,
    ds: Array,
    precision: jax.lax.Precision,
    data_precision: jax.lax.Precision,
    has_resets: bool,
    head_pack: int,
    inv_u: tuple[Array, Array],
    masks: tuple[Any, ...] | None = None,
    subblock: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
  """Explicit backward schedule for one chunk given forward `(inv, u)`."""
  del precision
  dot = functools.partial(fwd_lib._dot, precision=data_precision)
  dot_nt = functools.partial(fwd_lib._dot_nt, precision=data_precision)
  dot_tn = functools.partial(fwd_lib._dot_tn, precision=data_precision)
  ll, _ = q.shape
  stack = functools.partial(fwd_lib._stack_heads, head_pack=head_pack)
  unstack = functools.partial(fwd_lib._unstack_heads, head_pack=head_pack)
  inv, u_u = inv_u

  ld_raw = gk
  ld = jnp.minimum(ld_raw, 0.0)
  ld_mask = (ld_raw <= 0.0).astype(_F32)
  ld2 = ld * _RCP_LN2
  c2 = fwd_lib._cumsum_exact(ld2)
  c2_last = c2[ll - 1 : ll, :]
  row0 = jax.lax.broadcasted_iota(jnp.int32, c2.shape, 0) == 0

  if masks is None:
    masks = fwd_lib._chunk_masks(rs, ll, head_pack, has_resets)
  m_ab, from_s0_2, keep, s0_keep = masks
  m_ab_b = m_ab > 0.0
  m_strict_b = m_ab_b[:ll]
  m_incl_b = m_ab_b[ll:]

  if not subblock:
    m_idx = max(0, ll // 2 - 1)
    c2_mid = c2[m_idx : m_idx + 1, :]
    c2_tilde = c2 - c2_mid
    exp_c = jnp.exp2(c2_tilde)
    exp_neg_c = jnp.exp2(-c2_tilde)
    exp_c_m = jnp.exp2(c2_mid)
    exp_neg_c_m = jnp.exp2(-c2_mid)
    exp_c_prev = jnp.where(
        row0,
        jnp.broadcast_to(exp_neg_c_m, exp_c.shape),
        pltpu.roll(exp_c, 1, 0),
    )
    exp_last_mid = jnp.exp2(c2_last - c2_mid)
    a_e = alpha * exp_c_prev
    q_e = q * exp_c
    ar_e = jnp.concatenate([a_e, q_e], axis=0)

    tail = (exp_last_mid * exp_neg_c) * keep
    b_tail = beta * tail
    k_tail = k * tail
    bkt = jnp.concatenate([b_tail, k_tail], axis=0)
    uv = jnp.concatenate([u_u, v], axis=0)
    ds_s = stack(ds)
    duv = dot_nt(bkt, ds_s)
    dbkt = dot(uv, ds_s)
    du_s = duv[:ll]
    dv_s = duv[ll:]
    db_tail = dbkt[:ll]
    dk_tail = dbkt[ll:]

    b_neg = beta * exp_neg_c
    k_neg = k * exp_neg_c
    b_s = stack(b_neg)
    k_s = stack(k_neg)
    a_qb = jnp.where(m_incl_b, dot_nt(q_e, b_s), 0.0)
    ab_vk = jnp.where(m_ab_b, dot_nt(ar_e, k_s), 0.0)

    u_s = stack(u_u)
    da_qb = jnp.where(m_incl_b, dot_nt(do, u_s), 0.0)
    du = du_s + unstack(dot_tn(a_qb, do))
    z = unstack(dot_tn(inv, du))
    da_ab = jnp.where(m_strict_b, dot_nt(z, u_s), 0.0)
    dab_ub = jnp.concatenate([da_ab, da_qb], axis=0)

    zy = jnp.concatenate([z, do], axis=0)
    dv = dv_s + unstack(dot_tn(ab_vk, zy))
    dab_vk = jnp.where(m_ab_b, dot_nt(zy, stack(v)), 0.0)

    zy_s0 = zy * from_s0_2
    dar_e = (
        dot(zy_s0, stack(s0 * exp_c_m)) + dot(dab_ub, b_s) + dot(dab_vk, k_s)
    )
    da_e = dar_e[:ll]
    dq_e = dar_e[ll:]

    db_neg = unstack(dot_tn(dab_ub, ar_e))
    dk_neg = unstack(dot_tn(dab_vk, ar_e))

    s0_decay = (exp_c_m * exp_last_mid) * s0_keep
    ds0 = ds * s0_decay + unstack(dot_tn(zy_s0, ar_e)) * exp_c_m

    dalpha = da_e * exp_c_prev
    dq = dq_e * exp_c
    dbeta = db_neg * exp_neg_c + db_tail * tail
    dk = dk_neg * exp_neg_c + dk_tail * tail

    dc_tail = db_tail * b_tail + dk_tail * k_tail
    dc_last = jnp.sum(ds * s0, axis=0, keepdims=True) * s0_decay + jnp.sum(
        dc_tail, axis=0, keepdims=True
    )
    dc_prev = da_e * a_e
    dc = dc_prev + dq_e * q_e - (db_neg * b_neg + dk_neg * k_neg + dc_tail)
  else:
    c2_prev = jnp.where(row0, 0.0, pltpu.roll(c2, 1, 0))
    exp_c_s0 = jnp.exp2(c2)
    exp_c_prev_s0 = jnp.exp2(c2_prev)
    a_s0 = alpha * exp_c_prev_s0
    q_s0 = q * exp_c_s0
    ar_s0 = jnp.concatenate([a_s0, q_s0], axis=0)

    tail = jnp.exp2(c2_last - c2) * keep
    b_tail = beta * tail
    k_tail = k * tail
    bkt = jnp.concatenate([b_tail, k_tail], axis=0)
    uv = jnp.concatenate([u_u, v], axis=0)
    ds_s = stack(ds)
    duv = dot_nt(bkt, ds_s)
    dbkt = dot(uv, ds_s)
    du_s = duv[:ll]
    dv_s = duv[ll:]
    db_tail = dbkt[:ll]
    dk_tail = dbkt[ll:]

    bc = 16 if ll >= 32 else ll
    row_idx_k = jax.lax.broadcasted_iota(jnp.int32, c2.shape, 0)
    clip_lim = fwd_lib._EXP2_CLIP

    a_qb_parts = []
    a_ak_parts = []
    a_qk_parts = []
    for i_s in range(0, ll, bc):
      i_e = i_s + bc
      c2_ref = c2[i_s + bc // 2 : i_s + bc // 2 + 1, :]
      exp_c_i = jnp.exp2(jnp.clip(c2[i_s:i_e] - c2_ref, -clip_lim, clip_lim))
      exp_cp_i = jnp.exp2(
          jnp.clip(c2_prev[i_s:i_e] - c2_ref, -clip_lim, clip_lim)
      )
      a_e_i = alpha[i_s:i_e] * exp_cp_i
      q_e_i = q[i_s:i_e] * exp_c_i
      ar_e_i = jnp.concatenate([a_e_i, q_e_i], axis=0)
      valid_j = row_idx_k < i_e
      diff_j = jnp.where(
          valid_j, jnp.clip(c2_ref - c2, -clip_lim, clip_lim), 0.0
      )
      exp_neg_j = jnp.where(valid_j, jnp.exp2(diff_j), 0.0)
      b_s_j = stack(beta * exp_neg_j)
      k_s_j = stack(k * exp_neg_j)
      m_st_i = m_strict_b[i_s:i_e]
      m_in_i = m_incl_b[i_s:i_e]
      m_both_i = jnp.concatenate([m_st_i, m_in_i], axis=0)
      a_qb_parts.append(jnp.where(m_in_i, dot_nt(q_e_i, b_s_j), 0.0))
      ab_vk_i = jnp.where(m_both_i, dot_nt(ar_e_i, k_s_j), 0.0)
      a_ak_parts.append(ab_vk_i[:bc])
      a_qk_parts.append(ab_vk_i[bc:])

    a_qb = (
        a_qb_parts[0]
        if len(a_qb_parts) == 1
        else jnp.concatenate(a_qb_parts, axis=0)
    )
    ab_vk = jnp.concatenate(a_ak_parts + a_qk_parts, axis=0)

    u_s = stack(u_u)
    da_qb = jnp.where(m_incl_b, dot_nt(do, u_s), 0.0)
    du = du_s + unstack(dot_tn(a_qb, do))
    z = unstack(dot_tn(inv, du))
    da_ab = jnp.where(m_strict_b, dot_nt(z, u_s), 0.0)

    zy = jnp.concatenate([z, do], axis=0)
    dv = dv_s + unstack(dot_tn(ab_vk, zy))
    dab_vk = jnp.where(m_ab_b, dot_nt(zy, stack(v)), 0.0)

    zy_s0 = zy * from_s0_2
    dar_s0 = dot(zy_s0, stack(s0))
    da_s0 = dar_s0[:ll]
    dq_s0 = dar_s0[ll:]

    da_e_parts = []
    dq_e_parts = []
    dc_prev_e_parts = []
    dc_q_e_parts = []
    dbeta_e = jnp.zeros_like(beta)
    dk_e = jnp.zeros_like(k)
    dc_bk_e = jnp.zeros_like(k)
    for i_s in range(0, ll, bc):
      i_e = i_s + bc
      c2_ref = c2[i_s + bc // 2 : i_s + bc // 2 + 1, :]
      exp_c_i = jnp.exp2(jnp.clip(c2[i_s:i_e] - c2_ref, -clip_lim, clip_lim))
      exp_cp_i = jnp.exp2(
          jnp.clip(c2_prev[i_s:i_e] - c2_ref, -clip_lim, clip_lim)
      )
      a_e_i = alpha[i_s:i_e] * exp_cp_i
      q_e_i = q[i_s:i_e] * exp_c_i
      ar_e_i = jnp.concatenate([a_e_i, q_e_i], axis=0)
      valid_j = row_idx_k < i_e
      diff_j = jnp.where(
          valid_j, jnp.clip(c2_ref - c2, -clip_lim, clip_lim), 0.0
      )
      exp_neg_j = jnp.where(valid_j, jnp.exp2(diff_j), 0.0)
      b_neg_j = beta * exp_neg_j
      k_neg_j = k * exp_neg_j
      b_s_j = stack(b_neg_j)
      k_s_j = stack(k_neg_j)

      dab_ub_i = jnp.concatenate([da_ab[i_s:i_e], da_qb[i_s:i_e]], axis=0)
      dab_vk_i = jnp.concatenate(
          [dab_vk[i_s:i_e], dab_vk[ll + i_s : ll + i_e]], axis=0
      )
      dar_e_i = dot(dab_ub_i, b_s_j) + dot(dab_vk_i, k_s_j)
      da_e_i = dar_e_i[:bc]
      dq_e_i = dar_e_i[bc:]
      da_e_parts.append(da_e_i * exp_cp_i)
      dq_e_parts.append(dq_e_i * exp_c_i)
      dc_prev_e_parts.append(da_e_i * a_e_i)
      dc_q_e_parts.append(dq_e_i * q_e_i)

      db_j = unstack(dot_tn(dab_ub_i, ar_e_i))
      dk_j = unstack(dot_tn(dab_vk_i, ar_e_i))
      dbeta_e = dbeta_e + db_j * exp_neg_j
      dk_e = dk_e + dk_j * exp_neg_j
      dc_bk_e = dc_bk_e + db_j * b_neg_j + dk_j * k_neg_j

    s0_decay = jnp.exp2(c2_last) * s0_keep
    ds0 = ds * s0_decay + unstack(dot_tn(zy_s0, ar_s0))

    dalpha_e = (
        da_e_parts[0]
        if len(da_e_parts) == 1
        else jnp.concatenate(da_e_parts, axis=0)
    )
    dq_e_full = (
        dq_e_parts[0]
        if len(dq_e_parts) == 1
        else jnp.concatenate(dq_e_parts, axis=0)
    )
    dc_prev_e = (
        dc_prev_e_parts[0]
        if len(dc_prev_e_parts) == 1
        else jnp.concatenate(dc_prev_e_parts, axis=0)
    )
    dc_q_e = (
        dc_q_e_parts[0]
        if len(dc_q_e_parts) == 1
        else jnp.concatenate(dc_q_e_parts, axis=0)
    )

    dalpha = da_s0 * exp_c_prev_s0 + dalpha_e
    dq = dq_s0 * exp_c_s0 + dq_e_full
    dbeta = dbeta_e + db_tail * tail
    dk = dk_e + dk_tail * tail

    dc_tail = db_tail * b_tail + dk_tail * k_tail
    dc_last = jnp.sum(ds * s0, axis=0, keepdims=True) * s0_decay + jnp.sum(
        dc_tail, axis=0, keepdims=True
    )
    dc_prev = da_s0 * a_s0 + dc_prev_e
    dc = dc_prev + dq_s0 * q_s0 + dc_q_e - (dc_bk_e + dc_tail)

  dgk = (
      fwd_lib._ones_dot_exact(fwd_lib._tri_ones(ll, lower=False), dc)
      + (dc_last - dc_prev)
  ) * ld_mask
  return ds0, dq, dk, dv, dalpha, dbeta, dgk


def _rwkv7_bwd_kernel(
    # Inputs.
    q_ref,       # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    k_ref,       # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    v_ref,       # [1, tt, G*P*V] or [1, G, tt, V]   one chunk block
    alpha_ref,   # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    beta_ref,    # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    gk_ref,      # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    rs_ref,      # [1, tt, 1] f32                    one chunk block
    inv_ref,     # [1, G, 1, tt, P*sub_tt]           saved (I - A_ab)^{-1}
    u_ref,       # [1, G, 1, tt, P*V]                saved chunk u residual
    sc_ref,      # [1, G, 1, V, P*K] f32             saved chunk-entry state
    do_ref,      # [1, tt, G*P*V] or [1, G, tt, V]   output cotangent block
    dst_ref,     # [1, G, V, P*K] f32                final-state cotangent
    # Outputs.
    dq_ref,      # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    dk_ref,      # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    dv_ref,      # [1, tt, G*P*V] or [1, G, tt, V]   one chunk block
    dalpha_ref,  # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    dbeta_ref,   # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    dgk_ref,     # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    ds0_ref,     # [1, G, V, P*K] f32                initial-state cotangent
    # Scratch.
    ds_scratch,  # [G, V, P*K] f32                   persists across chunks
    *,
    precision: jax.lax.Precision,
    data_precision: jax.lax.Precision,
    has_resets: bool,
    head_pack: int,
    in_place: bool,
    chunk_len: int,
    k_width: int,
    v_width: int,
    subblock: bool = False,
):
  """Single-pass RWKV-7 reverse-chunk analytical backward kernel."""
  chunk_i = pl.program_id(2)

  @pl.when(chunk_i == 0)
  def _():
    ds_scratch[...] = dst_ref[0]

  groups, _, _ = ds_scratch.shape
  dstates = [ds_scratch[g] for g in range(groups)]
  use_block64 = fwd_lib._use_block64(
      chunk_len, head_pack, precision, data_precision
  )

  if use_block64:
    rs0 = rs_ref[0, :64, :]
    rs1 = rs_ref[0, 64:, :]
    masks0 = fwd_lib._chunk_masks(rs0, 64, head_pack, has_resets)
    masks1 = fwd_lib._chunk_masks(rs1, 64, head_pack, has_resets)
    _, _, keep0, s0_keep0 = masks0
    s_mids = []
    for g in range(groups):
      idx0_k = fwd_lib._tile_index(
          g, in_place=in_place, chunk_len=64, width=k_width, sub=0
      )
      idx0_v = fwd_lib._tile_index(
          g, in_place=in_place, chunk_len=64, width=v_width, sub=0
      )
      s_mids.append(
          fwd_lib._advance_state(
              sc_ref[0, g, 0],
              fwd_lib._load_f32(gk_ref, idx0_k),
              fwd_lib._load_f32(k_ref, idx0_k),
              fwd_lib._load_f32(v_ref, idx0_v),
              fwd_lib._load_f32(beta_ref, idx0_k),
              fwd_lib._load_f32(u_ref, (0, g, 0, slice(None, 64), slice(None))),
              keep0,
              s0_keep0,
              data_precision,
              head_pack,
          )
      )
    for g in range(groups):
      idx1_k = fwd_lib._tile_index(
          g, in_place=in_place, chunk_len=64, width=k_width, sub=1
      )
      idx1_v = fwd_lib._tile_index(
          g, in_place=in_place, chunk_len=64, width=v_width, sub=1
      )
      q1, k1, a1, b1, gk1 = (
          fwd_lib._load_f32(ref, idx1_k)
          for ref in (q_ref, k_ref, alpha_ref, beta_ref, gk_ref)
      )
      v1 = fwd_lib._load_f32(v_ref, idx1_v)
      do1 = fwd_lib._load_f32(do_ref, idx1_v)
      dstates[g], dq1, dk1, dv1, da1, db1, dgk1 = _chunk_bwd_direct(
          s_mids[g],
          q1,
          gk1,
          k1,
          v1,
          a1,
          b1,
          rs1,
          do1,
          dstates[g],
          precision,
          data_precision,
          has_resets,
          head_pack,
          inv_u=(
              fwd_lib._load_f32(
                  inv_ref, (0, g, 0, slice(64, None), slice(None))
              ),
              fwd_lib._load_f32(u_ref, (0, g, 0, slice(64, None), slice(None))),
          ),
          masks=masks1,
          subblock=subblock,
      )
      dq_ref[idx1_k] = dq1.astype(dq_ref.dtype)
      dk_ref[idx1_k] = dk1.astype(dk_ref.dtype)
      dv_ref[idx1_v] = dv1.astype(dv_ref.dtype)
      dalpha_ref[idx1_k] = da1.astype(dalpha_ref.dtype)
      dbeta_ref[idx1_k] = db1.astype(dbeta_ref.dtype)
      dgk_ref[idx1_k] = dgk1.astype(dgk_ref.dtype)
    for g in range(groups):
      idx0_k = fwd_lib._tile_index(
          g, in_place=in_place, chunk_len=64, width=k_width, sub=0
      )
      idx0_v = fwd_lib._tile_index(
          g, in_place=in_place, chunk_len=64, width=v_width, sub=0
      )
      q0, k0, a0, b0, gk0 = (
          fwd_lib._load_f32(ref, idx0_k)
          for ref in (q_ref, k_ref, alpha_ref, beta_ref, gk_ref)
      )
      v0 = fwd_lib._load_f32(v_ref, idx0_v)
      do0 = fwd_lib._load_f32(do_ref, idx0_v)
      dstates[g], dq0, dk0, dv0, da0, db0, dgk0 = _chunk_bwd_direct(
          sc_ref[0, g, 0],
          q0,
          gk0,
          k0,
          v0,
          a0,
          b0,
          rs0,
          do0,
          dstates[g],
          precision,
          data_precision,
          has_resets,
          head_pack,
          inv_u=(
              fwd_lib._load_f32(
                  inv_ref, (0, g, 0, slice(None, 64), slice(None))
              ),
              fwd_lib._load_f32(u_ref, (0, g, 0, slice(None, 64), slice(None))),
          ),
          masks=masks0,
          subblock=subblock,
      )
      dq_ref[idx0_k] = dq0.astype(dq_ref.dtype)
      dk_ref[idx0_k] = dk0.astype(dk_ref.dtype)
      dv_ref[idx0_v] = dv0.astype(dv_ref.dtype)
      dalpha_ref[idx0_k] = da0.astype(dalpha_ref.dtype)
      dbeta_ref[idx0_k] = db0.astype(dbeta_ref.dtype)
      dgk_ref[idx0_k] = dgk0.astype(dgk_ref.dtype)
  else:
    rs = rs_ref[0, :, :]
    masks = fwd_lib._chunk_masks(rs, chunk_len, head_pack, has_resets)
    for g in range(groups):
      idx_k = fwd_lib._tile_index(
          g, in_place=in_place, chunk_len=chunk_len, width=k_width
      )
      idx_v = fwd_lib._tile_index(
          g, in_place=in_place, chunk_len=chunk_len, width=v_width
      )
      q_i, k_i, a_i, b_i, gk_i = (
          fwd_lib._load_f32(ref, idx_k)
          for ref in (q_ref, k_ref, alpha_ref, beta_ref, gk_ref)
      )
      v_i = fwd_lib._load_f32(v_ref, idx_v)
      do_i = fwd_lib._load_f32(do_ref, idx_v)
      dstates[g], dq_i, dk_i, dv_i, da_i, db_i, dgk_i = _chunk_bwd_direct(
          sc_ref[0, g, 0],
          q_i,
          gk_i,
          k_i,
          v_i,
          a_i,
          b_i,
          rs,
          do_i,
          dstates[g],
          precision,
          data_precision,
          has_resets,
          head_pack,
          inv_u=(
              fwd_lib._load_f32(inv_ref, (0, g, 0)),
              fwd_lib._load_f32(u_ref, (0, g, 0)),
          ),
          masks=masks,
          subblock=subblock,
      )
      dq_ref[idx_k] = dq_i.astype(dq_ref.dtype)
      dk_ref[idx_k] = dk_i.astype(dk_ref.dtype)
      dv_ref[idx_v] = dv_i.astype(dv_ref.dtype)
      dalpha_ref[idx_k] = da_i.astype(dalpha_ref.dtype)
      dbeta_ref[idx_k] = db_i.astype(dbeta_ref.dtype)
      dgk_ref[idx_k] = dgk_i.astype(dgk_ref.dtype)

  for g in range(groups):
    ds_scratch[g] = dstates[g]
    ds0_ref[0, g] = dstates[g]


def rwkv7_pallas_bwd(
    q: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    do: Array,
    *,
    chunk_size: int = _CHUNK_SIZE,
    scale: float | None = None,
    initial_state: Array | None = None,
    reset: Array | None = None,
    a_ab_inv: Array | None = None,
    merged_out: Array | None = None,
    s_in: Array | None = None,
    d_final_state: Array | None = None,
    precision: str | jax.lax.Precision | None = None,
    two_pass_bf16: bool | None = None,
    head_pack: int | None = None,
    head_groups: int | None = None,
    interpret: bool | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array | None]:
  """Computes RWKV-7 analytical backward pass using the Pallas TPU kernel."""
  B, T, H, K = q.shape
  _, _, _, V = v.shape
  if B == 0 or T == 0 or H == 0:
    raise NotImplementedError("Empty dimensions are not supported on TPU.")
  tt = chunk_size
  if (
      tt < fwd_lib.MIN_CHUNK_LEN
      or tt > fwd_lib.MAX_CHUNK_LEN
      or (tt & (tt - 1)) != 0
  ):
    raise NotImplementedError(
        f"chunk_size must be a power of 2 in [{fwd_lib.MIN_CHUNK_LEN},"
        f" {fwd_lib.MAX_CHUNK_LEN}], got {tt}."
    )
  if T % tt != 0:
    raise ValueError(f"seq_len ({T}) must be divisible by chunk_size ({tt}).")
  if scale is None:
    scale = K**-0.5

  use_interpret = (
      jax.default_backend() != "tpu" if interpret is None else interpret
  )
  solve_prec, data_prec = fwd_lib.resolve_precisions(precision, q.dtype)
  hp = fwd_lib.resolve_head_pack(H, K, V, tt, head_pack)
  in_place = (
      (hp * K) % fwd_lib._LANES == 0
      and (hp * V) % fwd_lib._LANES == 0
      and tt >= fwd_lib._MIN_ROWS_16BIT
  )
  hg = fwd_lib.resolve_head_groups(
      B, H, hp, in_place, head_groups, interpret=use_interpret
  )
  if (
      head_groups is None
      and fwd_lib._use_block64(tt, hp, solve_prec, data_prec)
      and q.dtype.itemsize >= 4
      and hg > 6
  ):
    total_groups = H // hp
    hg = max(g for g in range(1, min(6, hg) + 1) if total_groups % g == 0)

  lay = fwd_lib._Layout(
      (B, T, H, K),
      V,
      chunk_len=tt,
      head_pack=hp,
      head_groups=hg,
      reverse=True,
      precision=solve_prec,
      data_precision=data_prec,
  )

  inv_dtype, u_dtype = fwd_lib._residual_dtypes(
      in_place, tt, q.dtype, data_prec
  )
  if (
      a_ab_inv is None
      or merged_out is None
      or s_in is None
      or a_ab_inv.shape != lay.inv_shape(inv_dtype).shape
      or merged_out.shape != lay.u_shape(u_dtype).shape
      or s_in.shape != lay.state_shape(lay.nc).shape
  ):
    _, _, a_ab_inv, merged_out, s_in = fwd_lib.rwkv7_pallas_fwd(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=tt,
        scale=scale,
        initial_state=initial_state,
        reset=reset,
        precision=precision,
        two_pass_bf16=two_pass_bf16,
        head_pack=head_pack,
        head_groups=head_groups,
        interpret=interpret,
        return_residuals=True,
    )
  assert a_ab_inv is not None
  assert merged_out is not None
  assert s_in is not None

  q_scaled = q if scale == 1.0 else (q.astype(_F32) * scale).astype(q.dtype)
  q_in = lay.tokens_in_k(q_scaled)
  k_in = lay.tokens_in_k(k)
  v_in = lay.tokens_in_v(v)
  a_in = lay.tokens_in_k(alpha)
  b_in = lay.tokens_in_k(beta)
  gk_in = lay.tokens_in_k(gk)
  do_in = lay.tokens_in_v(do)

  has_resets = reset is not None
  rs_in = (
      jnp.zeros((B, T, 1), dtype=_F32)
      if reset is None
      else reset.astype(_F32)[..., None]
  )
  if d_final_state is None:
    dst_vk = jnp.zeros((B, H, V, K), dtype=_F32)
  else:
    dst_vk = jnp.swapaxes(d_final_state.astype(_F32), -1, -2)
  dst_in = fwd_lib._pack_states(dst_vk, hp)

  out_shape = [
      lay.token_shape_k(q.dtype),
      lay.token_shape_k(k.dtype),
      lay.token_shape_v(v.dtype),
      lay.token_shape_k(alpha.dtype),
      lay.token_shape_k(beta.dtype),
      lay.token_shape_k(gk.dtype),
      lay.state_shape(),
  ]

  if fwd_lib._use_block64(tt, hp, solve_prec, data_prec):
    sub_tt = 64
    bwd_flops = (
        2
        * B
        * H
        * lay.nc
        * (
            2
            * (
                12 * sub_tt * sub_tt * K
                + 6 * sub_tt * sub_tt * V
                + 8 * sub_tt * K * V
            )
            + 2 * sub_tt * K * V
        )
    )
  else:
    sub_tt = tt
    bwd_flops = (
        2
        * B
        * H
        * lay.nc
        * (12 * tt * tt * K + 6 * tt * tt * V + 8 * tt * K * V)
    )
  bwd_bytes = sum(
      int(x.size) * jnp.dtype(x.dtype).itemsize
      for x in (
          q_in,
          k_in,
          v_in,
          a_in,
          b_in,
          gk_in,
          rs_in,
          a_ab_inv,
          merged_out,
          s_in,
          do_in,
          dst_in,
      )
  ) + sum(int(s.size) * jnp.dtype(s.dtype).itemsize for s in out_shape)
  bwd_cost = pl.CostEstimate(
      flops=bwd_flops,
      transcendentals=4 * B * T * H * K,
      bytes_accessed=bwd_bytes,
  )

  def _launch_bwd(subblock: bool) -> list[Array]:
    return pl.pallas_call(
        functools.partial(
            _rwkv7_bwd_kernel,
            precision=solve_prec,
            data_precision=data_prec,
            has_resets=has_resets,
            head_pack=hp,
            in_place=lay.in_place,
            chunk_len=tt,
            k_width=lay.k_width,
            v_width=lay.v_width,
            subblock=subblock,
        ),
        grid=lay.grid,
        in_specs=[
            lay.tile_k,
            lay.tile_k,
            lay.tile_v,
            lay.tile_k,
            lay.tile_k,
            lay.tile_k,
            lay.reset,
            lay.chunk_inv,
            lay.chunk_u,
            lay.chunk_state,
            lay.tile_v,
            lay.state,
        ],
        out_specs=[
            lay.tile_k,
            lay.tile_k,
            lay.tile_v,
            lay.tile_k,
            lay.tile_k,
            lay.tile_k,
            lay.state,
        ],
        out_shape=out_shape,
        scratch_shapes=[lay.state_scratch()],
        compiler_params=lay.compiler_params(q.dtype.itemsize),
        cost_estimate=bwd_cost,
        interpret=use_interpret,
    )(
        q_in,
        k_in,
        v_in,
        a_in,
        b_in,
        gk_in,
        rs_in,
        a_ab_inv,
        merged_out,
        s_in,
        do_in,
        dst_in,
    )

  dq_out, dk_out, dv_out, da_out, db_out, dgk_out, ds0_out = jax.lax.cond(
      fwd_lib._needs_subblock(gk_in, sub_tt),
      lambda: _launch_bwd(True),
      lambda: _launch_bwd(False),
  )

  dq_raw = lay.tokens_out_k(dq_out)
  dq = (
      dq_raw.astype(q.dtype)
      if scale == 1.0
      else (dq_raw.astype(_F32) * scale).astype(q.dtype)
  )
  dk = lay.tokens_out_k(dk_out).astype(k.dtype)
  dv = lay.tokens_out_v(dv_out).astype(v.dtype)
  dalpha = lay.tokens_out_k(da_out).astype(alpha.dtype)
  dbeta = lay.tokens_out_k(db_out).astype(beta.dtype)
  dgk = lay.tokens_out_k(dgk_out).astype(gk.dtype)
  if initial_state is not None:
    d_s0 = jnp.swapaxes(fwd_lib._unpack_states(ds0_out, hp), -1, -2).astype(
        initial_state.dtype
    )
  else:
    d_s0 = None
  return dq, dk, dv, dalpha, dbeta, dgk, d_s0
