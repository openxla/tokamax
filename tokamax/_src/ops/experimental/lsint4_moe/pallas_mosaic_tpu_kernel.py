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
"""Minimal standalone TPU v7 Pallas Mosaic kernel for 4.50-bpw LSINT4 MoE."""

from __future__ import annotations

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.lsint4_moe import codec


def _make_pi8_matrix(dtype) -> jax.Array:
  """Builds the `(256, 256)` contraction-group transpose matrix `pi_8`."""
  r = lax.broadcasted_iota(jnp.int32, (256, 256), 0)
  c = lax.broadcasted_iota(jnp.int32, (256, 256), 1)
  return jnp.where(c == (((r & 7) << 5) | (r >> 3)), 1.0, 0.0).astype(dtype)


def _compute_active_experts_in_smem(
    ids_smem,
    active_ids_smem,
    est: jax.Array,
    n_valid: jax.Array,
    e_local: int,
    k_pad: int,
) -> jax.Array:
  """Compacts active local expert IDs `[0..n_act-1]` in SMEM on the scalar unit."""
  u_eloc = jnp.uint32(e_local)
  u_mask_hi = jnp.uint32(31)

  def _row_mask(t, mask):
    m = mask
    for k in range(k_pad):
      le_u = jnp.uint32(ids_smem[t, k] - est)
      bit = jnp.where(
          le_u < u_eloc, jnp.uint32(1) << (le_u & u_mask_hi), jnp.uint32(0)
      )
      m = m | bit
    return m

  bmask = jnp.int32(lax.fori_loop(0, n_valid, _row_mask, jnp.uint32(0)))

  def _pack_act(e, cnt):
    has_e = ((bmask >> e) & jnp.int32(1)) != 0

    @pl.when(has_e)
    def _w_act():
      active_ids_smem[cnt] = e

    return cnt + jnp.where(has_e, jnp.int32(1), jnp.int32(0))

  return lax.fori_loop(0, e_local, _pack_act, jnp.int32(0))


def _resolve_ksplit(n_ks: int, requested: int | None) -> int:
  if requested is not None:
    if requested <= 0 or n_ks % requested != 0:
      raise ValueError(
          f"ksplit={requested} must positively divide n_ks={n_ks}."
      )
    return requested
  for cand in (4, 2, 1):
    if n_ks % cand == 0:
      return cand
  return 1


def _lsint4_moe_chunk(
    hidden: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w_gu_packed: jax.Array,
    w_gu_scale: jax.Array,
    w_dn_packed: jax.Array,
    w_dn_scale: jax.Array,
    lut_vmem_in: jax.Array,
    *,
    s_gu: jax.Array | None,
    s_dn: jax.Array | None,
    expert_start: jax.Array,
    routed_scale: float,
    num_valid_tokens: jax.Array | None,
    m_cap: int,
    n_ring_banks: int,
    gu_ksplit: int | None,
    dn_ksplit: int | None,
) -> jax.Array:
  """Executes one `<= m_cap` token batch of LSINT4 MoE in a single Pallas call."""
  t_tokens, h_dim = hidden.shape
  top_k = topk_ids.shape[1]
  e_local = w_gu_packed.shape[0]
  inter_dim = w_gu_scale.shape[-1] // 2

  if e_local <= 0 or e_local > 32:
    raise NotImplementedError(
        f"Pallas Mosaic TPU LSINT4 MoE supports 1 <= E <= 32, got E={e_local}."
    )
  if top_k <= 0 or top_k > 128:
    raise NotImplementedError(
        f"Pallas Mosaic TPU LSINT4 MoE supports 1 <= top_k <= 128, got {top_k}."
    )

  k_pad = 1 << (max(8, top_k) - 1).bit_length()
  m_eff = max(8, ((t_tokens + 7) // 8) * 8)
  mxu_m = max(32, ((m_eff + 31) // 32) * 32)
  m_reps = m_eff // 8

  gu_n_ks = h_dim // 256
  gu_n_nb = (2 * inter_dim) // 512
  dn_n_ks = inter_dim // 256
  dn_n_nb = h_dim // 512
  gu_ks = _resolve_ksplit(gu_n_ks, gu_ksplit)
  dn_ks = _resolve_ksplit(dn_n_ks, dn_ksplit)
  gu_ks_chunk = gu_n_ks // gu_ks
  dn_ks_chunk = dn_n_ks // dn_ks
  gu_tiles = gu_ks_chunk * gu_n_nb
  dn_tiles = dn_ks_chunk * dn_n_nb
  slot_ksplit = max(gu_ks, dn_ks)
  slot_tiles = max(gu_tiles, dn_tiles)
  w_dt = w_gu_packed.dtype
  rs_dtype = w_gu_scale.dtype
  mxu_rows = codec.MXU_PACKED_ROWS

  # Handle shared `[H]` s_gu beforehand in natural channel order; per-expert
  # `[E, H]` s_gu is permuted to `pi_8` order and applied per active expert.
  per_expert_s_gu = s_gu is not None and s_gu.ndim == 2
  has_s_dn = s_dn is not None
  per_expert_s_dn = has_s_dn and s_dn.ndim == 2

  x_in = hidden.astype(jnp.bfloat16)
  if s_gu is not None and s_gu.ndim == 1:
    x_in = (x_in * s_gu.astype(jnp.bfloat16)[None, :]).astype(jnp.bfloat16)
  if t_tokens < m_eff:
    x_in = jnp.pad(x_in, ((0, m_eff - t_tokens), (0, 0)))

  ids_in = topk_ids.astype(jnp.int32)
  ws_in = topk_weights.astype(jnp.float32)
  if t_tokens < m_eff or top_k < k_pad:
    ids_in = jnp.pad(
        ids_in, ((0, m_eff - t_tokens), (0, k_pad - top_k)), constant_values=-1
    )
    ws_in = jnp.pad(ws_in, ((0, m_eff - t_tokens), (0, k_pad - top_k)))

  est_1 = jnp.asarray(expert_start, dtype=jnp.int32).reshape((1,))
  has_rt_nvalid = num_valid_tokens is not None
  nv_1 = (
      jnp.minimum(
          jnp.asarray(num_valid_tokens, dtype=jnp.int32).reshape((1,)),
          jnp.int32(t_tokens),
      )
      if has_rt_nvalid
      else None
  )

  rs_gu_al = jnp.broadcast_to(
      w_gu_scale[:, None, :], (e_local, 8, 2 * inter_dim)
  )
  rs_dn_al = jnp.broadcast_to(w_dn_scale[:, None, :], (e_local, 8, h_dim))

  s_gu_pi = (
      codec.permute_k_tiles_jax(
          s_gu.astype(jnp.bfloat16), codec.GROUP_SIZE, axis=1
      )
      if per_expert_s_gu
      else None
  )
  if has_s_dn:
    s_dn_pi = codec.permute_k_tiles_jax(
        s_dn.astype(jnp.bfloat16), codec.GROUP_SIZE, axis=-1
    )
    if per_expert_s_dn:
      s_dn_al = jnp.broadcast_to(s_dn_pi[:, None, :], (e_local, 8, inter_dim))
    else:
      s_dn_al = jnp.broadcast_to(s_dn_pi[None, None, :], (1, 8, inter_dim))
  else:
    s_dn_al = None

  r_scale = float(routed_scale)
  n_sm_accs = max(gu_n_nb, dn_n_nb)
  n_pp = 2 if per_expert_s_gu else 1
  num_sp = 2 + (1 if has_rt_nvalid else 0)

  def _pop_m(acc_ref):
    out = pltpu.matmul_pop(acc_ref)
    return out[:m_eff, :] if m_eff < mxu_m else out

  def _pad_f8_mxu(arr):
    return (
        jnp.pad(arr, ((0, mxu_m - m_eff), (0, 0))) if m_eff < mxu_m else arr
    )

  def _run_expert_chunk(
      lhs_vmem,
      slot_idx,
      w_slot_ref,
      s_const: int,
      ks_chunk: int,
      n_nb: int,
      accs0,
      accs1,
      lut0,
  ):
    ks_base = s_const * ks_chunk
    codec.push_lsint4_mxu_tile_pallas(w_slot_ref, 0, 0, lut0)
    for ks_loc in range(ks_chunk):
      ks_abs = ks_base + ks_loc
      lhs = lhs_vmem[pl.ds(slot_idx * mxu_m, mxu_m), ks_abs * 256 : (ks_abs + 1) * 256]
      is_last = ks_loc == ks_chunk - 1
      for nb in range(n_nb):
        rc, rn = nb % 2, (nb + 1) % 2
        if nb + 1 < n_nb:
          codec.push_lsint4_mxu_tile_pallas(
              w_slot_ref, ks_loc * n_nb + nb + 1, rn, lut0
          )
        elif not is_last:
          codec.push_lsint4_mxu_tile_pallas(
              w_slot_ref, (ks_loc + 1) * n_nb, rn, lut0
          )
        pltpu.matmul_acc_lhs(accs0[nb], lhs, load_staged_rhs=rc)
        pltpu.matmul_acc_lhs(accs1[nb], lhs, load_staged_rhs=rc)

  def _body(*args):
    idx = 0
    est_smem = args[idx]; idx += 1
    n_valid_smem = args[idx] if has_rt_nvalid else None; idx += int(has_rt_nvalid)
    ids_smem = args[idx]; idx += 1
    ids_vmem = args[idx]; idx += 1
    ws_vmem = args[idx]; idx += 1
    x_raw_vmem = args[idx]; idx += 1
    lut_vmem = args[idx]; idx += 1
    w_gu_hbm = args[idx]; idx += 1
    rs_gu_hbm = args[idx]; idx += 1
    w_dn_hbm = args[idx]; idx += 1
    rs_dn_hbm = args[idx]; idx += 1
    s_gu_hbm = args[idx] if per_expert_s_gu else None; idx += int(per_expert_s_gu)
    s_dn_hbm = args[idx] if has_s_dn else None; idx += int(has_s_dn)
    out_hbm = args[idx]; idx += 1
    (
        active_ids_smem,
        w_slots,
        rs_slots,
        s_gu_vmem,
        s_dn_vmem,
        x_pi_bf16_vmem,
        a_pingpong_vmem,
        a_tmp_bf16_vmem,
        a_sc_pingpong,
        h_inter_vmem,
        h_scale_vmem,
        w_route_vmem,
        y_acc_f32_vmem,
        y_out_vmem,
        w_sems,
        rs_sems,
        pe_sems,
        io_sems,
    ) = args[idx:]

    accs0 = [
        jax.empty_ref(
            jax.ShapeDtypeStruct((mxu_m, 256), jnp.float32),
            memory_space=pltpu.ACC(0),
        )
        for _ in range(n_sm_accs)
    ]
    accs1 = [
        jax.empty_ref(
            jax.ShapeDtypeStruct((mxu_m, 256), jnp.float32),
            memory_space=pltpu.ACC(1),
        )
        for _ in range(n_sm_accs)
    ]
    est = est_smem[0]
    n_valid = (
        lax.min(n_valid_smem[0], jnp.int32(t_tokens))
        if has_rt_nvalid
        else jnp.int32(t_tokens)
    )

    if per_expert_s_gu:
      pltpu.make_async_copy(s_gu_hbm, s_gu_vmem, pe_sems.at[0]).start()
    if has_s_dn:
      pltpu.make_async_copy(s_dn_hbm, s_dn_vmem, pe_sems.at[1]).start()

    n_act = _compute_active_experts_in_smem(
        ids_smem, active_ids_smem, est, n_valid, e_local, k_pad
    )
    tot_stages = n_act << 1

    def _start_w_chunk(v_idx, s_chunk: int):
      bk_v = lax.rem(v_idx, n_ring_banks)
      if s_chunk < gu_ks:
        @pl.when(v_idx < n_act)
        def _st_gu():
          eid_v = active_ids_smem[v_idx]
          pltpu.make_async_copy(
              w_gu_hbm.at[eid_v, pl.ds(s_chunk * gu_tiles, gu_tiles)],
              w_slots.at[bk_v, s_chunk, pl.ds(0, gu_tiles)],
              w_sems.at[bk_v, s_chunk],
          ).start()

      if s_chunk < dn_ks:
        @pl.when((v_idx >= n_act) & (v_idx < tot_stages))
        def _st_dn():
          eid_v = active_ids_smem[v_idx - n_act]
          pltpu.make_async_copy(
              w_dn_hbm.at[eid_v, pl.ds(s_chunk * dn_tiles, dn_tiles)],
              w_slots.at[bk_v, s_chunk, pl.ds(0, dn_tiles)],
              w_sems.at[bk_v, s_chunk],
          ).start()

    def _start_meta(v_idx):
      bk_v = lax.rem(v_idx, n_ring_banks)

      @pl.when(v_idx < n_act)
      def _st_gu_m():
        eid_v = active_ids_smem[v_idx]
        pltpu.make_async_copy(
            rs_gu_hbm.at[eid_v],
            rs_slots.at[bk_v, :, 0 : 2 * inter_dim],
            rs_sems.at[bk_v],
        ).start()

      @pl.when((v_idx >= n_act) & (v_idx < tot_stages))
      def _st_dn_m():
        eid_v = active_ids_smem[v_idx - n_act]
        pltpu.make_async_copy(
            rs_dn_hbm.at[eid_v],
            rs_slots.at[bk_v, :, 0:h_dim],
            rs_sems.at[bk_v],
        ).start()

    for b in range(n_ring_banks):
      @pl.when(b < tot_stages)
      def _init_b(b_c=b):
        _start_meta(b_c)
        for sc in range(slot_ksplit):
          _start_w_chunk(b_c, sc)

    # Precompute per-expert token routing weights [e_local * m_eff, 128].
    ids_t = ids_vmem[0:m_eff, :]
    ws_t = ws_vmem[0:m_eff, :].astype(jnp.float32) * jnp.float32(r_scale)
    k_tiles = 128 // k_pad
    v_tok = (lax.broadcasted_iota(jnp.int32, (m_eff, 128), 0) < n_valid) & (
        lax.broadcasted_iota(jnp.int32, (m_eff, 128), 1) < k_pad
    )
    ids_128 = jnp.tile(ids_t, (1, k_tiles)) - est
    ws_128 = jnp.where(v_tok, jnp.tile(ws_t, (1, k_tiles)), 0.0)
    for e in range(e_local):
      w_e_sum = jnp.sum(
          jnp.where(ids_128 == e, ws_128, 0.0), axis=1, keepdims=True
      )
      w_route_vmem[e * m_eff : (e + 1) * m_eff, :] = jnp.broadcast_to(
          w_e_sum.astype(jnp.bfloat16), (m_eff, 128)
      )

    y_acc_f32_vmem[:, :] = jnp.zeros((m_eff, h_dim), dtype=jnp.float32)

    # Apply pi_8 contraction-axis permutation (and shared FP8 quantization).
    pi_val = _make_pi8_matrix(
        jnp.bfloat16 if per_expert_s_gu else jnp.float8_e4m3fn
    )
    pltpu.matmul_push_rhs(pi_val, staging_register=0, mxu_index=0)
    pltpu.matmul_push_rhs(pi_val, staging_register=0, mxu_index=1)
    v_mask = lax.broadcasted_iota(jnp.int32, (mxu_m, 256), 0) < n_valid
    z_bf = jnp.bfloat16(0.0)

    if not per_expert_s_gu:
      am_bf = jnp.zeros((m_eff, 128), dtype=jnp.bfloat16)
      for kg in range(h_dim // 512):
        c0_lo, c0_hi = (2 * kg) * 256, (2 * kg + 1) * 256
        c1_lo, c1_hi = (2 * kg + 1) * 256, (2 * kg + 2) * 256
        raw0 = x_raw_vmem[0:m_eff, c0_lo:c0_hi]
        raw1 = x_raw_vmem[0:m_eff, c1_lo:c1_hi]
        if m_eff < mxu_m:
          raw0 = jnp.pad(raw0, ((0, mxu_m - m_eff), (0, 0)))
          raw1 = jnp.pad(raw1, ((0, mxu_m - m_eff), (0, 0)))
        b0 = jnp.where(v_mask, raw0, z_bf).astype(jnp.bfloat16)[0:m_eff, :]
        b1 = jnp.where(v_mask, raw1, z_bf).astype(jnp.bfloat16)[0:m_eff, :]
        am_bf = jnp.maximum(
            am_bf,
            jnp.maximum(
                jnp.maximum(jnp.abs(b0[:, 0:128]), jnp.abs(b0[:, 128:256])),
                jnp.maximum(jnp.abs(b1[:, 0:128]), jnp.abs(b1[:, 128:256])),
            ),
        )
      sc_sm = codec.nextafter_div448_pallas(
          jnp.broadcast_to(
              jnp.max(am_bf, axis=1, keepdims=True).astype(jnp.float32),
              (m_eff, 128),
          )
      )
      a_sc_pingpong[0:m_eff, :] = sc_sm
      inv_sm = jnp.concatenate(
          [jnp.float32(1.0) / sc_sm, jnp.float32(1.0) / sc_sm], axis=1
      )
      if m_eff < mxu_m:
        inv_sm = jnp.pad(
            inv_sm, ((0, mxu_m - m_eff), (0, 0)), constant_values=1.0
        )
      for kg in range(h_dim // 512):
        c0_lo, c0_hi = (2 * kg) * 256, (2 * kg + 1) * 256
        c1_lo, c1_hi = (2 * kg + 1) * 256, (2 * kg + 2) * 256
        raw0 = x_raw_vmem[0:m_eff, c0_lo:c0_hi]
        raw1 = x_raw_vmem[0:m_eff, c1_lo:c1_hi]
        if m_eff < mxu_m:
          raw0 = jnp.pad(raw0, ((0, mxu_m - m_eff), (0, 0)))
          raw1 = jnp.pad(raw1, ((0, mxu_m - m_eff), (0, 0)))
        r0 = jnp.where(v_mask, raw0, z_bf).astype(jnp.float32)
        r1 = jnp.where(v_mask, raw1, z_bf).astype(jnp.float32)
        f0 = jnp.clip(
            (r0 * inv_sm).astype(jnp.bfloat16),
            jnp.bfloat16(-448.0),
            jnp.bfloat16(448.0),
        ).astype(jnp.float8_e4m3fn)
        f1 = jnp.clip(
            (r1 * inv_sm).astype(jnp.bfloat16),
            jnp.bfloat16(-448.0),
            jnp.bfloat16(448.0),
        ).astype(jnp.float8_e4m3fn)
        lsr = 0 if kg == 0 else None
        pltpu.matmul_acc_lhs(accs0[0], f0, load_staged_rhs=lsr)
        pltpu.matmul_acc_lhs(accs1[0], f1, load_staged_rhs=lsr)
        a_pingpong_vmem[0:mxu_m, c0_lo:c0_hi] = pltpu.matmul_pop(
            accs0[0]
        ).astype(jnp.float8_e4m3fn)
        a_pingpong_vmem[0:mxu_m, c1_lo:c1_hi] = pltpu.matmul_pop(
            accs1[0]
        ).astype(jnp.float8_e4m3fn)
    else:
      for kg in range(h_dim // 512):
        c0_lo, c0_hi = (2 * kg) * 256, (2 * kg + 1) * 256
        c1_lo, c1_hi = (2 * kg + 1) * 256, (2 * kg + 2) * 256
        raw0 = x_raw_vmem[0:m_eff, c0_lo:c0_hi]
        raw1 = x_raw_vmem[0:m_eff, c1_lo:c1_hi]
        if m_eff < mxu_m:
          raw0 = jnp.pad(raw0, ((0, mxu_m - m_eff), (0, 0)))
          raw1 = jnp.pad(raw1, ((0, mxu_m - m_eff), (0, 0)))
        f0 = jnp.where(v_mask, raw0, z_bf).astype(jnp.bfloat16)
        f1 = jnp.where(v_mask, raw1, z_bf).astype(jnp.bfloat16)
        lsr = 0 if kg == 0 else None
        pltpu.matmul_acc_lhs(accs0[0], f0, load_staged_rhs=lsr)
        pltpu.matmul_acc_lhs(accs1[0], f1, load_staged_rhs=lsr)
        x_pi_bf16_vmem[0:m_eff, c0_lo:c0_hi] = _pop_m(accs0[0]).astype(
            jnp.bfloat16
        )
        x_pi_bf16_vmem[0:m_eff, c1_lo:c1_hi] = _pop_m(accs1[0]).astype(
            jnp.bfloat16
        )

    def _quant_pe_slot(eid_q, slot_p):
      amax_bf = jnp.zeros((m_eff, 128), dtype=jnp.bfloat16)
      e_blk = eid_q >> 3
      e_sub = jnp.broadcast_to(eid_q & 7, (8, 256))
      for kg in range(h_dim // 512):
        c0_lo, c0_hi = (2 * kg) * 256, (2 * kg + 1) * 256
        c1_lo, c1_hi = (2 * kg + 1) * 256, (2 * kg + 2) * 256
        sg0_8 = codec.dynamic_gather_2d_pallas(
            s_gu_vmem[pl.ds(e_blk * 8, 8), c0_lo:c0_hi].astype(jnp.float32),
            e_sub,
            axis=0,
        ).astype(jnp.bfloat16)
        sg1_8 = codec.dynamic_gather_2d_pallas(
            s_gu_vmem[pl.ds(e_blk * 8, 8), c1_lo:c1_hi].astype(jnp.float32),
            e_sub,
            axis=0,
        ).astype(jnp.bfloat16)
        t0 = x_pi_bf16_vmem[0:m_eff, c0_lo:c0_hi] * jnp.tile(
            sg0_8, (m_reps, 1)
        )
        t1 = x_pi_bf16_vmem[0:m_eff, c1_lo:c1_hi] * jnp.tile(
            sg1_8, (m_reps, 1)
        )
        a_tmp_bf16_vmem[0:m_eff, c0_lo:c0_hi] = t0
        a_tmp_bf16_vmem[0:m_eff, c1_lo:c1_hi] = t1
        amax_bf = jnp.maximum(
            amax_bf,
            jnp.maximum(
                jnp.maximum(jnp.abs(t0[:, 0:128]), jnp.abs(t0[:, 128:256])),
                jnp.maximum(jnp.abs(t1[:, 0:128]), jnp.abs(t1[:, 128:256])),
            ),
        )
      sc_128 = codec.nextafter_div448_pallas(
          jnp.broadcast_to(
              jnp.max(amax_bf, axis=1, keepdims=True).astype(jnp.float32),
              (m_eff, 128),
          )
      )
      a_sc_pingpong[pl.ds(slot_p * m_eff, m_eff), :] = sc_128
      inv_256 = jnp.concatenate(
          [jnp.float32(1.0) / sc_128, jnp.float32(1.0) / sc_128], axis=1
      )
      for kg in range(h_dim // 512):
        c0_lo, c0_hi = (2 * kg) * 256, (2 * kg + 1) * 256
        c1_lo, c1_hi = (2 * kg + 1) * 256, (2 * kg + 2) * 256
        t0 = a_tmp_bf16_vmem[0:m_eff, c0_lo:c0_hi].astype(jnp.float32)
        t1 = a_tmp_bf16_vmem[0:m_eff, c1_lo:c1_hi].astype(jnp.float32)
        q0 = jnp.clip(
            (t0 * inv_256).astype(jnp.bfloat16),
            jnp.bfloat16(-448.0),
            jnp.bfloat16(448.0),
        ).astype(jnp.float8_e4m3fn)
        q1 = jnp.clip(
            (t1 * inv_256).astype(jnp.bfloat16),
            jnp.bfloat16(-448.0),
            jnp.bfloat16(448.0),
        ).astype(jnp.float8_e4m3fn)
        a_pingpong_vmem[pl.ds(slot_p * mxu_m, mxu_m), c0_lo:c0_hi] = (
            _pad_f8_mxu(q0)
        )
        a_pingpong_vmem[pl.ds(slot_p * mxu_m, mxu_m), c1_lo:c1_hi] = (
            _pad_f8_mxu(q1)
        )

    if per_expert_s_gu:
      pltpu.make_async_copy(s_gu_hbm, s_gu_vmem, pe_sems.at[0]).wait()

      @pl.when(n_act > 0)
      def _q0():
        _quant_pe_slot(active_ids_smem[0], 0)

    if has_s_dn:
      pltpu.make_async_copy(s_dn_hbm, s_dn_vmem, pe_sems.at[1]).wait()

    # Load dynamic per-layer d[0..15] + fixed half-int FP8 LUT once into VREGs.
    lut0 = lut_vmem[:, :].astype(jnp.int8)
    half_gu_nb = gu_n_nb // 2

    def _run_gu_step(e_idx, _):
      eid = active_ids_smem[e_idx]
      bk = lax.rem(e_idx, n_ring_banks)
      v_nxt = e_idx + n_ring_banks
      cur_p = (e_idx & 1) if per_expert_s_gu else 0
      nxt_p = 1 - cur_p
      for s in range(gu_ks):
        pltpu.make_async_copy(
            w_gu_hbm.at[eid, pl.ds(s * gu_tiles, gu_tiles)],
            w_slots.at[bk, s, pl.ds(0, gu_tiles)],
            w_sems.at[bk, s],
        ).wait()
        _run_expert_chunk(
            a_pingpong_vmem,
            cur_p,
            w_slots.at[bk, s],
            s,
            gu_ks_chunk,
            gu_n_nb,
            accs0,
            accs1,
            lut0,
        )

        @pl.when(v_nxt < tot_stages)
        def _pre_imm(sc=s):
          _start_w_chunk(v_nxt, sc)

      if per_expert_s_gu:
        @pl.when(e_idx + 1 < n_act)
        def _q_nxt():
          _quant_pe_slot(active_ids_smem[e_idx + 1], nxt_p)

      pltpu.make_async_copy(
          rs_gu_hbm.at[eid],
          rs_slots.at[bk, :, 0 : 2 * inter_dim],
          rs_sems.at[bk],
      ).wait()

      as_128 = a_sc_pingpong[pl.ds(cur_p * m_eff, m_eff), :]
      as_256 = jnp.concatenate([as_128, as_128], axis=1)
      h_amax_bf = jnp.zeros((m_eff, 128), dtype=jnp.bfloat16)
      th_pairs = []
      sdn_idx = eid if per_expert_s_dn else 0
      for nb in range(half_gu_nb):
        rg0 = rs_slots[bk, :, nb * 512 : nb * 512 + 256].astype(jnp.float32)
        rg1 = rs_slots[bk, :, nb * 512 + 256 : (nb + 1) * 512].astype(
            jnp.float32
        )
        ru0 = rs_slots[
            bk, :, inter_dim + nb * 512 : inter_dim + nb * 512 + 256
        ].astype(jnp.float32)
        ru1 = rs_slots[
            bk, :, inter_dim + nb * 512 + 256 : inter_dim + (nb + 1) * 512
        ].astype(jnp.float32)
        if has_s_dn:
          ru0 = ru0 * s_dn_vmem[sdn_idx, :, nb * 512 : nb * 512 + 256].astype(
              jnp.float32
          )
          ru1 = ru1 * s_dn_vmem[
              sdn_idx, :, nb * 512 + 256 : (nb + 1) * 512
          ].astype(jnp.float32)
        g0 = _pop_m(accs0[nb]) * (jnp.tile(rg0, (m_reps, 1)) * as_256)
        g1 = _pop_m(accs1[nb]) * (jnp.tile(rg1, (m_reps, 1)) * as_256)
        u0 = _pop_m(accs0[nb + half_gu_nb]) * (
            jnp.tile(ru0, (m_reps, 1)) * as_256
        )
        u1 = _pop_m(accs1[nb + half_gu_nb]) * (
            jnp.tile(ru1, (m_reps, 1)) * as_256
        )
        th0 = (jax.nn.silu(g0) * u0).astype(jnp.bfloat16)
        th1 = (jax.nn.silu(g1) * u1).astype(jnp.bfloat16)
        th_pairs.append((th0, th1))
        h_amax_bf = jnp.maximum(
            h_amax_bf,
            jnp.maximum(
                jnp.maximum(jnp.abs(th0[:, 0:128]), jnp.abs(th0[:, 128:256])),
                jnp.maximum(jnp.abs(th1[:, 0:128]), jnp.abs(th1[:, 128:256])),
            ),
        )
      hsc_128 = codec.nextafter_div448_pallas(
          jnp.broadcast_to(
              jnp.max(h_amax_bf, axis=1, keepdims=True).astype(jnp.float32),
              (m_eff, 128),
          )
      )
      h_scale_vmem[pl.ds(eid * m_eff, m_eff), :] = hsc_128
      inv_h256 = jnp.concatenate(
          [jnp.float32(1.0) / hsc_128, jnp.float32(1.0) / hsc_128], axis=1
      )
      for nb in range(half_gu_nb):
        th0 = th_pairs[nb][0].astype(jnp.float32)
        th1 = th_pairs[nb][1].astype(jnp.float32)
        qh0 = jnp.clip(
            (th0 * inv_h256).astype(jnp.bfloat16),
            jnp.bfloat16(-448.0),
            jnp.bfloat16(448.0),
        ).astype(jnp.float8_e4m3fn)
        qh1 = jnp.clip(
            (th1 * inv_h256).astype(jnp.bfloat16),
            jnp.bfloat16(-448.0),
            jnp.bfloat16(448.0),
        ).astype(jnp.float8_e4m3fn)
        h_inter_vmem[
            pl.ds(eid * mxu_m, mxu_m), nb * 512 : nb * 512 + 256
        ] = _pad_f8_mxu(qh0)
        h_inter_vmem[
            pl.ds(eid * mxu_m, mxu_m), nb * 512 + 256 : (nb + 1) * 512
        ] = _pad_f8_mxu(qh1)

      @pl.when(v_nxt < tot_stages)
      def _pre_m():
        _start_meta(v_nxt)

      return None

    lax.fori_loop(0, n_act, _run_gu_step, None)

    def _run_dn_step(d_idx, _):
      v_cur = n_act + d_idx
      v_nxt = v_cur + n_ring_banks
      eid = active_ids_smem[d_idx]
      bk = lax.rem(v_cur, n_ring_banks)
      for sd in range(dn_ks):
        pltpu.make_async_copy(
            w_dn_hbm.at[eid, pl.ds(sd * dn_tiles, dn_tiles)],
            w_slots.at[bk, sd, pl.ds(0, dn_tiles)],
            w_sems.at[bk, sd],
        ).wait()
        _run_expert_chunk(
            h_inter_vmem,
            eid,
            w_slots.at[bk, sd],
            sd,
            dn_ks_chunk,
            dn_n_nb,
            accs0,
            accs1,
            lut0,
        )

        @pl.when(v_nxt < tot_stages)
        def _pre_dn_imm(scd=sd):
          _start_w_chunk(v_nxt, scd)

      pltpu.make_async_copy(
          rs_dn_hbm.at[eid], rs_slots.at[bk, :, 0:h_dim], rs_sems.at[bk]
      ).wait()
      hs_128 = h_scale_vmem[pl.ds(eid * m_eff, m_eff), :]
      hs_256 = jnp.concatenate([hs_128, hs_128], axis=1)
      rw_128 = w_route_vmem[pl.ds(eid * m_eff, m_eff), :].astype(jnp.float32)
      rw_256 = jnp.concatenate([rw_128, rw_128], axis=1)
      for nb in range(dn_n_nb):
        ws_d0 = (
            jnp.tile(
                rs_slots[bk, :, nb * 512 : nb * 512 + 256].astype(jnp.float32),
                (m_reps, 1),
            )
            * hs_256
        )
        ws_d1 = (
            jnp.tile(
                rs_slots[bk, :, nb * 512 + 256 : (nb + 1) * 512].astype(
                    jnp.float32
                ),
                (m_reps, 1),
            )
            * hs_256
        )
        yb0 = (_pop_m(accs0[nb]) * ws_d0).astype(jnp.bfloat16)
        yb1 = (_pop_m(accs1[nb]) * ws_d1).astype(jnp.bfloat16)
        y_acc_f32_vmem[:, nb * 512 : nb * 512 + 256] = (
            y_acc_f32_vmem[:, nb * 512 : nb * 512 + 256]
            + yb0.astype(jnp.float32) * rw_256
        )
        y_acc_f32_vmem[:, nb * 512 + 256 : (nb + 1) * 512] = (
            y_acc_f32_vmem[:, nb * 512 + 256 : (nb + 1) * 512]
            + yb1.astype(jnp.float32) * rw_256
        )

      @pl.when(v_nxt < tot_stages)
      def _pre_m_dn():
        _start_meta(v_nxt)

      return None

    lax.fori_loop(0, n_act, _run_dn_step, None)

    for kg in range(h_dim // 512):
      sem_k = kg & 1
      if kg >= 2:
        pk = kg - 2
        pltpu.make_async_copy(
            y_out_vmem.at[0:m_eff, pl.ds(pk * 512, 512)],
            out_hbm.at[:, pl.ds(pk * 512, 512)],
            io_sems.at[sem_k],
        ).wait()
      y_out_vmem[0:m_eff, kg * 512 : (kg + 1) * 512] = y_acc_f32_vmem[
          :, kg * 512 : (kg + 1) * 512
      ].astype(jnp.bfloat16)
      pltpu.make_async_copy(
          y_out_vmem.at[0:m_eff, pl.ds(kg * 512, 512)],
          out_hbm.at[:, pl.ds(kg * 512, 512)],
          io_sems.at[sem_k],
      ).start()
    for pk in range(max(0, h_dim // 512 - 2), h_dim // 512):
      pltpu.make_async_copy(
          y_out_vmem.at[0:m_eff, pl.ds(pk * 512, 512)],
          out_hbm.at[:, pl.ds(pk * 512, 512)],
          io_sems.at[pk & 1],
      ).wait()

  in_specs = [
      pl.BlockSpec((m_eff, k_pad), lambda *_: (0, 0)),
      pl.BlockSpec((m_eff, k_pad), lambda *_: (0, 0)),
      pl.BlockSpec((m_eff, h_dim), lambda *_: (0, 0)),
      pl.BlockSpec((32, 128), lambda *_: (0, 0)),
      pl.BlockSpec(memory_space=pltpu.HBM),
      pl.BlockSpec(memory_space=pltpu.HBM),
      pl.BlockSpec(memory_space=pltpu.HBM),
      pl.BlockSpec(memory_space=pltpu.HBM),
  ]
  if per_expert_s_gu:
    in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
  if has_s_dn:
    in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

  e_pad8 = ((e_local + 7) // 8) * 8
  rs_cols = max(h_dim, 2 * inter_dim)
  sdn_rows = e_local if per_expert_s_dn else 1
  scratch_shapes = [
      pltpu.SMEM((e_local,), jnp.int32),
      pltpu.VMEM(
          (n_ring_banks, slot_ksplit, slot_tiles, 2, mxu_rows, 128), w_dt
      ),
      pltpu.VMEM((n_ring_banks, 8, rs_cols), rs_dtype),
      pltpu.VMEM(
          (e_pad8, h_dim) if per_expert_s_gu else (8, 128), jnp.bfloat16
      ),
      pltpu.VMEM(
          (sdn_rows, 8, inter_dim) if has_s_dn else (1, 8, 128), jnp.bfloat16
      ),
      pltpu.VMEM(
          (m_eff, h_dim) if per_expert_s_gu else (8, 128), jnp.bfloat16
      ),
      pltpu.VMEM((n_pp * mxu_m, h_dim), jnp.float8_e4m3fn),
      pltpu.VMEM(
          (m_eff, h_dim) if per_expert_s_gu else (8, 128), jnp.bfloat16
      ),
      pltpu.VMEM((n_pp * m_eff, 128), jnp.float32),
      pltpu.VMEM((e_local * mxu_m, inter_dim), jnp.float8_e4m3fn),
      pltpu.VMEM((e_local * m_eff, 128), jnp.float32),
      pltpu.VMEM((e_local * m_eff, 128), jnp.bfloat16),
      pltpu.VMEM((m_eff, h_dim), jnp.float32),
      pltpu.VMEM((m_eff, h_dim), jnp.bfloat16),
      pltpu.SemaphoreType.DMA((n_ring_banks, slot_ksplit)),
      pltpu.SemaphoreType.DMA((n_ring_banks,)),
      pltpu.SemaphoreType.DMA((2,)),
      pltpu.SemaphoreType.DMA((2,)),
  ]

  if per_expert_s_gu and e_local < e_pad8:
    s_gu_pi = jnp.pad(s_gu_pi, ((0, e_pad8 - e_local), (0, 0)))

  call_args = [est_1]
  if has_rt_nvalid:
    call_args.append(nv_1)
  call_args.extend(
      [ids_in, ids_in, ws_in, x_in, lut_vmem_in, w_gu_packed, rs_gu_al, w_dn_packed, rs_dn_al]
  )
  if per_expert_s_gu:
    call_args.append(s_gu_pi)
  if has_s_dn:
    call_args.append(s_dn_al)

  out = pl.pallas_call(
      _body,
      out_shape=jax.ShapeDtypeStruct((m_eff, h_dim), jnp.bfloat16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=num_sp,
          grid=(1,),
          in_specs=in_specs,
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          disable_bounds_checks=True, disable_semaphore_checks=True
      ),
      name=f"lsint4_moe_e{e_local}_m{m_eff}_h{h_dim}_i{inter_dim}",
  )(*call_args)
  return out[:t_tokens] if t_tokens < m_eff else out


def lsint4_moe_pallas(
    hidden: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w_gu_packed: jax.Array,
    w_gu_scale: jax.Array,
    w_dn_packed: jax.Array,
    w_dn_scale: jax.Array,
    *,
    s_gu: jax.Array | None = None,
    s_dn: jax.Array | None = None,
    offset_lut: jax.Array | None = None,
    expert_start: jax.Array | int = 0,
    routed_scale: float = 1.0,
    num_valid_tokens: jax.Array | int | None = None,
    m_cap: int = 64,
    n_ring_banks: int = 2,
    gu_ksplit: int | None = None,
    dn_ksplit: int | None = None,
) -> jax.Array:
  """Runs the standalone LSINT4 MoE Pallas kernel (chunked over `m_cap` rows)."""
  tokens = hidden.shape[0]
  est = jnp.asarray(expert_start, dtype=jnp.int32)
  lut_vmem = codec.build_offset_lut_vmem(offset_lut)

  if tokens <= m_cap:
    return _lsint4_moe_chunk(
        hidden,
        topk_ids,
        topk_weights,
        w_gu_packed,
        w_gu_scale,
        w_dn_packed,
        w_dn_scale,
        lut_vmem,
        s_gu=s_gu,
        s_dn=s_dn,
        expert_start=est,
        routed_scale=routed_scale,
        num_valid_tokens=num_valid_tokens,
        m_cap=m_cap,
        n_ring_banks=n_ring_banks,
        gu_ksplit=gu_ksplit,
        dn_ksplit=dn_ksplit,
    )

  n_chunks = (tokens + m_cap - 1) // m_cap
  pad_rows = n_chunks * m_cap - tokens
  h_pad = jnp.pad(hidden, ((0, pad_rows), (0, 0))) if pad_rows else hidden
  id_pad = (
      jnp.pad(topk_ids, ((0, pad_rows), (0, 0)), constant_values=-1)
      if pad_rows
      else topk_ids
  )
  w_pad = (
      jnp.pad(topk_weights, ((0, pad_rows), (0, 0)))
      if pad_rows
      else topk_weights
  )
  nv_total = (
      jnp.asarray(num_valid_tokens, dtype=jnp.int32).reshape(())
      if num_valid_tokens is not None
      else jnp.int32(tokens)
  )

  outs = []
  for c in range(n_chunks):
    r0 = c * m_cap
    nv_c = jnp.clip(nv_total - jnp.int32(r0), 0, m_cap)
    outs.append(
        _lsint4_moe_chunk(
            h_pad[r0 : r0 + m_cap],
            id_pad[r0 : r0 + m_cap],
            w_pad[r0 : r0 + m_cap],
            w_gu_packed,
            w_gu_scale,
            w_dn_packed,
            w_dn_scale,
            lut_vmem,
            s_gu=s_gu,
            s_dn=s_dn,
            expert_start=est,
            routed_scale=routed_scale,
            num_valid_tokens=nv_c,
            m_cap=m_cap,
            n_ring_banks=n_ring_banks,
            gu_ksplit=gu_ksplit,
            dn_ksplit=dn_ksplit,
        )
    )
  out_all = jnp.concatenate(outs, axis=0)
  return out_all[:tokens] if pad_rows else out_all
