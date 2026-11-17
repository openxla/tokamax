# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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
"""Native Pallas Mosaic TPU backward (VJP) FlashAttention kernel."""

import dataclasses
import functools
import math
from typing import Any

import jax
from jax import lax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.attention import base
from tokamax._src.ops.attention import pallas_mosaic_tpu_common as common


def can_fold_vjp_gqa(
    q_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    *,
    bias: Any = None,
    mask: base.Mask | None = None,
    k_indices: Any = None,
) -> bool:
  """Returns True when VJP GQA folding fits 2D aux/dbias DMA & HBM limits."""
  q_len, num_q_heads, d_qk = q_shape[-3:]
  kv_len, num_kv_heads, d_out = v_shape[-3:]
  group_size = num_q_heads // num_kv_heads
  mask_use = base.Mask() if mask is None else mask
  if not common.can_fold_gqa(
      group_size,
      num_kv_heads=num_kv_heads,
      mask=mask_use,
      k_indices=k_indices,
  ):
    return False
  for aux in (bias, mask_use.bool_mask):
    if aux is not None and getattr(aux, "ndim", 0) >= 2 and aux.shape[-1] > 1:
      h_dim = aux.shape[-3] if aux.ndim >= 3 else 1
      if h_dim > 1 and aux.shape[-2] == 1 and q_len > 1:
        return False
  q_pad_ub = common.align_up(q_len * group_size, 1024)
  kv_pad_ub = common.align_up(kv_len, 1024)
  dma_cap = (1 << 32) - (1 << 20)
  d_pad = common.align_up(max(d_qk, d_out), common.NUM_LANES)
  kv_pad_dkv = common.align_up(kv_len, 2048)
  # Folding shrinks repeated dK/dV buffers by group_size; allow it when
  # unfolded dK/dV would exceed the DMA cap and folded aux still fits.
  if kv_pad_dkv * num_q_heads * d_pad * 4 >= dma_cap:
    bias_ok = (
        not common.is_2d_aux(bias, group_size)
        or num_kv_heads * q_pad_ub * kv_pad_ub * 4 < dma_cap
    )
    bm = mask_use.bool_mask
    bm_h = (
        1 if (bm is None or bm.ndim < 3 or bm.shape[-3] == 1) else num_kv_heads
    )
    mask_ok = (
        not common.is_2d_aux(bm, group_size)
        or bm_h * q_pad_ub * kv_pad_ub < dma_cap
    )
    if bias_ok and mask_ok:
      return True
  if (
      common.is_2d_aux(bias, group_size)
      and q_pad_ub * kv_pad_ub * 4 > 16 * 1024**2
  ):
    return False
  if (
      common.is_2d_aux(mask_use.bool_mask, group_size)
      and q_pad_ub * kv_pad_ub > 64 * 1024**2
  ):
    return False
  return True


def estimate_vjp_vmem_bytes(
    *,
    bq: int,
    bkv: int,
    block_b: int,
    d_qk_pad: int,
    d_out_pad: int,
    q_bytes: int,
    k_bytes: int,
    v_bytes: int,
    do_bytes: int,
    has_2d_bias: bool,
    has_2d_mask: bool,
    bias_bytes: int = 4,
    has_1d_bias: bool = False,
    bias_b_bcast: bool = False,
    single_tile: bool = False,
    bkv_c: int | None = None,
    dq_ring: bool = False,
) -> int:
  """Conservatively estimates peak VMEM bytes for the fused VJP kernel."""
  buf = 1 if single_tile else 2
  q_win = buf * block_b * bq * (d_qk_pad * q_bytes + d_out_pad * do_bytes)
  kv_win = buf * block_b * bkv * (d_qk_pad * k_bytes + d_out_pad * v_bytes)
  mld_win = buf * 3 * block_b * common.NUM_SUBLANES * bq * 4

  aux_win = 0
  if has_2d_bias:
    bb_bias = 1 if bias_b_bcast else block_b
    aux_win += buf * bb_bias * bq * bkv * (bias_bytes + 4)
  elif has_1d_bias and not single_tile:
    aux_win += block_b * bq * common.NUM_LANES * 4
  if has_2d_mask:
    aux_win += buf * block_b * bq * bkv

  if single_tile:
    out_win = block_b * (
        bq * d_qk_pad * 4 + bkv * d_qk_pad * 4 + bkv * d_out_pad * 4
    )
    scratch = 256 * 1024
  else:
    dkv_win = (
        block_b
        * bkv
        * (d_qk_pad * (buf * k_bytes + 4) + d_out_pad * (buf * v_bytes + 4))
    )
    dq_buf = 2 * buf if dq_ring else buf
    out_win = dkv_win + dq_buf * block_b * bq * d_qk_pad * 4
    scratch = 512 * 1024

  eff_bkv_c = bkv if bkv_c is None else min(bkv, bkv_c)
  spill = max(0, block_b * 5 * bq * eff_bkv_c * 4 - 3 * 1024 * 1024)
  return q_win + kv_win + mld_win + aux_win + out_win + scratch + spill


def _vmem_limit_bytes(tpu_spec: common.TpuSpec, est: int) -> int:
  cap = int(tpu_spec.vmem_bytes * 0.9)
  return min(cap, max(32 * 1024 * 1024, 2 * est))


def clamp_vjp_tiling(
    *,
    bq: int,
    bkv: int,
    bkv_c: int,
    block_b: int,
    b_total: int,
    folded_q_len: int,
    orig_kv_len: int,
    d_qk_pad: int,
    d_out_pad: int,
    q_bytes: int,
    k_bytes: int,
    v_bytes: int,
    do_bytes: int,
    has_2d_bias: bool,
    has_2d_mask: bool,
    vmem_bytes: int,
    bias_bytes: int = 4,
    has_1d_bias: bool = False,
    bias_b_bcast: bool = False,
) -> tuple[int, int, int, int]:
  """Clamps `(bq, bkv, bkv_c, block_b)` to sequence & VMEM limits."""
  q_nat = max(common.NUM_LANES, common.align_up(folded_q_len, common.NUM_LANES))
  kv_nat = max(common.NUM_LANES, common.align_up(orig_kv_len, common.NUM_LANES))
  budget = int(vmem_bytes * 0.68)

  def _fits(c_bq: int, c_bkv: int, c_bkvc: int, c_bb: int, _: int) -> bool:
    return (
        estimate_vjp_vmem_bytes(
            bq=c_bq,
            bkv=c_bkv,
            bkv_c=c_bkvc,
            block_b=c_bb,
            d_qk_pad=d_qk_pad,
            d_out_pad=d_out_pad,
            q_bytes=q_bytes,
            k_bytes=k_bytes,
            v_bytes=v_bytes,
            do_bytes=do_bytes,
            has_2d_bias=has_2d_bias,
            bias_bytes=bias_bytes,
            has_1d_bias=has_1d_bias,
            has_2d_mask=has_2d_mask,
            bias_b_bcast=bias_b_bcast,
            single_tile=(c_bq == q_nat and c_bkv == kv_nat),
        )
        <= budget
    )

  bq, bkv, bkv_c, bb, _ = common.clamp_tiling(
      bq=bq,
      bkv=bkv,
      bkv_c=bkv_c,
      block_b=block_b,
      b_total=b_total,
      folded_q_len=folded_q_len,
      orig_kv_len=orig_kv_len,
      max_d=max(d_qk_pad, d_out_pad),
      vmem_bytes=vmem_bytes,
      fits_fn=_fits,
      is_vjp=True,
  )
  return bq, bkv, bkv_c, bb


# ---------------------------------------------------------------------------
# Row-statistics helpers & backward subtile evaluator.
# ---------------------------------------------------------------------------


def _prepare_row_stat_4d(
    stat_bht: jax.Array,
    *,
    b_total: int,
    eff_num_kv_heads: int,
    orig_q_len: int,
    eff_group_size: int,
    q_pad: int,
    pad_value: float,
) -> jax.Array:
  """Packs `(B, H_q, T_q)` row stats into `(B, H_kv, 8, q_pad)` `f32`."""
  s = stat_bht.astype(jnp.float32)
  if eff_group_size > 1:
    s5 = s.reshape(b_total, eff_num_kv_heads, eff_group_size, orig_q_len)
    s_fold = jnp.swapaxes(s5, 2, 3).reshape(
        b_total, eff_num_kv_heads, orig_q_len * eff_group_size
    )
  else:
    s_fold = s.reshape(b_total, eff_num_kv_heads, orig_q_len)
  if s_fold.shape[2] < q_pad:
    s_fold = jnp.pad(
        s_fold,
        ((0, 0), (0, 0), (0, q_pad - s_fold.shape[2])),
        constant_values=pad_value,
    )
  with common.shape_lib.upcast_broadcast():
    return jnp.broadcast_to(
        s_fold[:, :, None, :],
        (b_total, eff_num_kv_heads, common.NUM_SUBLANES, q_pad),
    )


def _unpack_row_stat_tile(stat_ref: Any, b_local: int) -> jax.Array:
  """Unpacks `(8, bq)` VMEM ref slice to lane-replicated `(bq, 128)` VREG."""
  return jnp.tile(
      stat_ref[b_local, 0, :, :],
      (common.NUM_LANES // common.NUM_SUBLANES, 1),
  ).T


def _row_m2_inv_l(
    m_vec: jax.Array, l_vec: jax.Array
) -> tuple[jax.Array, jax.Array]:
  m_safe = jnp.where(jnp.isneginf(m_vec), common.MASK_VALUE, m_vec)
  return m_safe * common.LOG2E, jnp.where(l_vec > 0.0, 1.0 / l_vec, 0.0)


def _row_stats_kvq(
    m_ref: Any, l_ref: Any, d_ref: Any, bl: int, *, q_off: int = 0
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
  sl = slice(q_off, None)
  return (
      m_ref[bl, 0, :1, sl],
      None if l_ref is None else l_ref[bl, 0, :1, sl],
      None if d_ref is None else d_ref[bl, 0, :1, sl],
  )


def _load_q_tile(ref: Any, prep: common.PreparedQKV, bl: int) -> jax.Array:
  return ref[0 if prep.b_bcast else bl, 0, :, :]


def _load_kv_subtile(
    ref: Any, prep: common.PreparedQKV, bl: int, slice_k: slice
) -> jax.Array:
  bi = 0 if prep.b_bcast else bl
  if prep.layout == common.QKVLayout.HEAD_DIM_MINOR:
    return ref[bi, 0, slice_k, :]
  return ref[bi, 0, :, slice_k]


def _cast_out(val_f32: jax.Array, dtype: jnp.dtype) -> jax.Array:
  return val_f32 if dtype == jnp.float32 else val_f32.astype(dtype)


def _use_transposed_score_dot(
    score: jax.Array, tensor: jax.Array, tensor_ax: int
) -> bool:
  """Returns whether `(tensor_t @ score).T` transposes fewer bytes."""
  s_bytes = score.dtype.itemsize
  t_bytes = tensor.dtype.itemsize
  d = tensor.shape[1 - tensor_ax]
  if s_bytes < 2 or t_bytes < 2 or d % common.NUM_SUBLANES != 0:
    return False
  m, n = score.shape
  if n <= m:
    return False
  direct_bytes = s_bytes * m * n
  transposed_bytes = (
      (0 if tensor_ax == 1 else t_bytes * m * d)
      + jnp.dtype(jnp.float32).itemsize * d * n
  )
  return transposed_bytes < direct_bytes


def _layout_dot(
    out_sm: bool,
    score: jax.Array,
    tensor: jax.Array,
    score_ax: int,
    tensor_ax: int,
    prec: Any,
    *,
    raw_score: jax.Array | None = None,
    score_spec: common.DotSpec | None = None,
) -> jax.Array:
  """Contracts `score` and `tensor`, matching `out_sm` operand order."""
  if out_sm:
    return lax.dot_general(
        tensor,
        score,
        (((tensor_ax,), (score_ax,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
  if score_ax == 0:
    if _use_transposed_score_dot(score, tensor, tensor_ax):
      t_lhs = tensor if tensor_ax == 1 else tensor.T
      return lax.dot_general(
          t_lhs,
          score,
          (((1,), (0,)), ((), ())),
          precision=prec,
          preferred_element_type=jnp.float32,
      ).T
    if (
        raw_score is not None
        and score_spec is not None
        and score.dtype.itemsize < 2
    ):
      lhs = common.cast_dot_operand(raw_score.T, score_spec)
    else:
      lhs = score.T
    return lax.dot_general(
        lhs,
        tensor,
        (((1,), (tensor_ax,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
  return lax.dot_general(
      score,
      tensor,
      (((score_ax,), (tensor_ax,)), ((), ())),
      precision=prec,
      preferred_element_type=jnp.float32,
  )


@dataclasses.dataclass(frozen=True, slots=True)
class _BwdPlan:
  """All static parameters and prepared operands for `_run_bwd_fused`."""

  tpu_spec: common.TpuSpec
  vmem_est: int
  q_prep: common.PreparedQKV
  k_prep: common.PreparedQKV
  v_prep: common.PreparedQKV
  do_prep: common.PreparedQKV
  m_4d: jax.Array
  l_4d: jax.Array | None
  d_4d: jax.Array | None
  use_kvq: bool
  mask_preps: common.MaskPreps
  mask: base.Mask
  q_indices: jax.Array | None
  k_indices: jax.Array | None
  b_total: int
  bb: int
  eff_num_kv_heads: int
  bq: int
  bkv: int
  bkv_c: int
  q_pad: int
  kv_pad: int
  orig_q_len: int
  folded_q_len: int
  orig_kv_len: int
  eff_group_size: int
  qk_dot_spec: common.DotSpec
  pv_dot_spec: common.DotSpec
  logits_scale: float
  logits_soft_cap: float | None
  use_base2_exp: bool
  use_experimental_scheduler: bool
  dq_part_hbm_dtype: jnp.dtype
  dk_hbm_dtype: jnp.dtype
  dv_hbm_dtype: jnp.dtype
  mat_db_hbm_dtype: jnp.dtype
  dq_ring: bool
  q_prescaled_hbm: bool = False
  q_prescaled_log2e: bool = False


def _causal_subtile_active(
    *,
    qb: int | jax.Array,
    k_offset: int | jax.Array,
    bq: int,
    bkv_c: int,
    eff_group_size: int,
    orig_q_len: int,
    orig_kv_len: int,
    static_c_off: int,
    has_win: bool = False,
    static_c_win: int = 0,
) -> jax.Array:
  """Returns whether a causal `(bq, bkv_c)` subtile has any unmasked entry."""
  q_min_t = (qb * bq) // eff_group_size
  q_max_t = jnp.minimum(((qb + 1) * bq - 1) // eff_group_size, orig_q_len - 1)
  k_max_t = jnp.minimum(k_offset + bkv_c - 1, orig_kv_len - 1)
  act = (
      (q_min_t <= q_max_t)
      & (k_offset <= k_max_t)
      & (k_offset <= q_max_t + static_c_off)
  )
  if has_win:
    act = (
        act
        & (static_c_win > 0)
        & (k_max_t >= q_min_t + static_c_off - static_c_win + 1)
    )
  return act


def _eval_bwd_subtile_kvq(
    q_raw: jax.Array,
    k_raw: jax.Array,
    v_raw: jax.Array,
    do_raw: jax.Array,
    m_or_lse_row: jax.Array,
    inv_l_row: jax.Array | None,
    d_row: jax.Array | None,
    *,
    plan: _BwdPlan,
    qb: int | jax.Array,
    k_offset: int | jax.Array,
    bq: int,
    folded_q_len: int,
    eff_group_size: int,
    skip_bounds: bool,
    has_causal: bool,
    recompute_d: bool,
    check_q_bound: bool,
    check_kv_bound: bool,
    prescale_q: bool = False,
    all_rows_cols_active: bool = False,
    on_dv: Any = None,
    on_dk: Any = None,
    on_dq: Any = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Evaluates one backward subtile with scores laid out as `[kv, q]`.

  dK and dV are then plain matmuls and row stats broadcast along sublanes.
  dQ is returned without `logits_scale`; dK carries `scale` when `prescale_q`
  is True and no scale otherwise.
  """
  sm = common.QKVLayout.SEQ_MINOR
  q_sm = plan.q_prep.layout == sm
  k_sm = plan.k_prep.layout == sm
  v_sm = plan.v_prep.layout == sm
  do_sm = plan.do_prep.layout == sm
  qc, kc, vc, doc = (0 if is_sm else 1 for is_sm in (q_sm, k_sm, v_sm, do_sm))
  qk_p = (plan.qk_dot_spec.lax_precision,) * 2
  pv_p = (plan.pv_dot_spec.lax_precision,) * 2
  bkv_c = plan.bkv_c

  scale = (
      float(plan.logits_scale * common.LOG2E)
      if plan.use_base2_exp
      else float(plan.logits_scale)
  )
  q_c = common.cast_dot_operand(q_raw, plan.qk_dot_spec)
  if plan.q_prescaled_log2e:
    q_qk = q_c
  elif plan.q_prescaled_hbm:
    q_qk = (
        (q_c.astype(jnp.float32) * jnp.float32(common.LOG2E)).astype(q_c.dtype)
        if plan.use_base2_exp
        else q_c
    )
  elif prescale_q and scale != 1.0:
    q_c = (q_c.astype(jnp.float32) * jnp.float32(scale)).astype(q_c.dtype)
    q_qk = q_c
  else:
    q_qk = q_c
  k_c = common.cast_dot_operand(k_raw, plan.qk_dot_spec)
  s = lax.dot_general(
      k_c,
      q_qk,
      (((kc,), (qc,)), ((), ())),
      precision=qk_p,
      preferred_element_type=jnp.float32,
  )
  if not prescale_q and scale != 1.0:
    s = s * scale
  valid = None
  if not skip_bounds:
    kv_pos = k_offset + lax.broadcasted_iota(jnp.int32, (bkv_c, bq), 0)
    r_pos = qb * bq + lax.broadcasted_iota(jnp.int32, (bkv_c, bq), 1)
    if check_q_bound:
      valid = r_pos < folded_q_len
    if check_kv_bound:
      kv_ok = kv_pos < plan.orig_kv_len
      valid = kv_ok if valid is None else (valid & kv_ok)
    if has_causal:
      q_idx = (
          r_pos
          if eff_group_size == 1
          else lax.shift_right_arithmetic(
              r_pos, jnp.int32(eff_group_size.bit_length() - 1)
          )
      )
      c_ok = q_idx >= (kv_pos - plan.mask_preps.static_c_off)
      valid = c_ok if valid is None else (valid & c_ok)

  p = (
      jnp.exp2(s - m_or_lse_row)
      if plan.use_base2_exp
      else jnp.exp(s - m_or_lse_row)
  )
  if valid is not None:
    p = jnp.where(valid, p, 0.0)
  if inv_l_row is not None:
    p = p * inv_l_row

  if valid is not None and not all_rows_cols_active:
    d_qk_pad = plan.q_prep.padded_head_dim
    d_out_pad = plan.v_prep.padded_head_dim
    vf = valid.astype(jnp.float32)
    q_max = jnp.max(vf, axis=0, keepdims=True)
    kv_128 = jnp.broadcast_to(
        jnp.max(vf, axis=1, keepdims=True), (bkv_c, common.NUM_LANES)
    )
    q_128: Any = (
        None
        if (q_sm and do_sm)
        else jnp.broadcast_to(q_max, (common.NUM_LANES, bq)).T
    )
    q_act = (
        jnp.broadcast_to(q_max, q_c.shape) > 0.0
        if q_sm
        else common.tile_q_col(q_128, d_qk_pad) > 0.0
    )
    do_act = (
        jnp.broadcast_to(q_max, do_raw.shape) > 0.0
        if do_sm
        else common.tile_q_col(q_128, d_out_pad) > 0.0
    )
    k_act = (
        common.tile_row_seq_minor(kv_128, d_qk_pad) > 0.0
        if k_sm
        else common.tile_q_col(kv_128, d_qk_pad) > 0.0
    )
    v_act = (
        common.tile_row_seq_minor(kv_128, d_out_pad) > 0.0
        if v_sm
        else common.tile_q_col(kv_128, d_out_pad) > 0.0
    )
    q_c = jnp.where(q_act, q_c, jnp.zeros_like(q_c))
    k_c = jnp.where(k_act, k_c, jnp.zeros_like(k_c))
    v_c = common.cast_dot_operand(
        jnp.where(v_act, v_raw, jnp.zeros_like(v_raw)), plan.pv_dot_spec
    )
    do_c = common.cast_dot_operand(
        jnp.where(do_act, do_raw, jnp.zeros_like(do_raw)), plan.pv_dot_spec
    )
  else:
    v_c = common.cast_dot_operand(v_raw, plan.pv_dot_spec)
    do_c = common.cast_dot_operand(do_raw, plan.pv_dot_spec)

  doq, qq, kk = 1 - doc, 1 - qc, 1 - kc
  dv: Any = None
  if on_dv is not None:
    p_c = common.cast_dot_operand(p, plan.pv_dot_spec)
    dv = _layout_dot(v_sm, p_c, do_c, 1, doq, pv_p)
    on_dv(dv)

  dp = lax.dot_general(
      v_c,
      do_c,
      (((vc,), (doc,)), ((), ())),
      precision=pv_p,
      preferred_element_type=jnp.float32,
  )
  if recompute_d:
    p_dp = p * dp
    if valid is not None:
      p_dp = jnp.where(valid, p_dp, 0.0)
    d_row = jnp.sum(p_dp, axis=0, keepdims=True)
  assert d_row is not None
  ds = p * (dp - d_row)
  if valid is not None:
    ds = jnp.where(valid, ds, 0.0)
  ds_c = common.cast_dot_operand(ds, plan.qk_dot_spec)

  if on_dv is None:
    p_c = common.cast_dot_operand(p, plan.pv_dot_spec)
    dv = _layout_dot(v_sm, p_c, do_c, 1, doq, pv_p)

  dk = _layout_dot(k_sm, ds_c, q_c, 1, qq, qk_p)
  if on_dk is not None:
    on_dk(dk)
  dq = _layout_dot(
      q_sm,
      ds_c,
      k_c,
      0,
      kk,
      qk_p,
      raw_score=ds,
      score_spec=plan.qk_dot_spec,
  )
  if on_dq is not None:
    on_dq(dq)
  return dq, dk, dv


def _eval_bwd_subtile(
    q_raw: jax.Array,
    k_raw: jax.Array,
    v_raw: jax.Array,
    do_raw: jax.Array,
    m_vec: jax.Array,
    l_vec: jax.Array,
    d_vec: jax.Array | None,
    *,
    plan: _BwdPlan,
    mask_refs: tuple[Any, ...],
    qb: int | jax.Array,
    k_offset: int | jax.Array,
    bq: int,
    slice_k: slice,
    bl: int,
    skip_bounds: bool,
    recompute_d: bool,
    m2_inv_l: tuple[jax.Array, jax.Array] | None,
    all_rows_cols_active: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Evaluates one `[q, kv]` backward subtile for `(dQ, dK, dV, dS)`."""
  sm = common.QKVLayout.SEQ_MINOR
  q_sm = plan.q_prep.layout == sm
  k_sm = plan.k_prep.layout == sm
  v_sm = plan.v_prep.layout == sm
  do_sm = plan.do_prep.layout == sm
  bkv_c = plan.bkv_c
  d_qk_pad = plan.q_prep.padded_head_dim
  d_out_pad = plan.v_prep.padded_head_dim
  qk_p = (plan.qk_dot_spec.lax_precision,) * 2
  pv_p = (plan.pv_dot_spec.lax_precision,) * 2

  q_cast = common.cast_dot_operand(q_raw, plan.qk_dot_spec)
  k_cast = common.cast_dot_operand(k_raw, plan.qk_dot_spec)
  s_m, valid, tanh_val = common.eval_tile_logits_and_mask(
      q_cast,
      k_cast,
      q_layout=plan.q_prep.layout,
      k_layout=plan.k_prep.layout,
      qk_dot_spec=plan.qk_dot_spec,
      logits_scale=plan.logits_scale,
      logits_soft_cap=plan.logits_soft_cap,
      qb=qb,
      k_offset=k_offset,
      bq=bq,
      bkv_c=bkv_c,
      slice_k=slice_k,
      b_local=bl,
      folded_q_len=plan.folded_q_len,
      orig_kv_len=plan.orig_kv_len,
      group_size=plan.eff_group_size,
      skip_causal_bounds_mask=skip_bounds,
      mask_preps=plan.mask_preps,
      mask_refs=mask_refs,
      fuse_log2e=m2_inv_l is not None,
  )

  # Zero inactive rows/cols before matmuls so NaN/Inf in masked inputs is safe.
  if valid is not None and not all_rows_cols_active:
    vf = valid.astype(jnp.float32)
    col_max = jnp.max(vf, axis=0, keepdims=True)
    row_128 = jnp.broadcast_to(
        jnp.max(vf, axis=1, keepdims=True), (bq, common.NUM_LANES)
    )
    q_act = (
        common.tile_row_seq_minor(row_128, d_qk_pad) > 0.0
        if q_sm
        else common.tile_q_col(row_128, d_qk_pad) > 0.0
    )
    do_act = (
        common.tile_row_seq_minor(row_128, d_out_pad) > 0.0
        if do_sm
        else common.tile_q_col(row_128, d_out_pad) > 0.0
    )
    col_128: Any = (
        None
        if (k_sm and v_sm)
        else jnp.broadcast_to(col_max, (common.NUM_LANES, bkv_c)).T
    )
    k_act = (
        jnp.broadcast_to(col_max, k_cast.shape) > 0.0
        if k_sm
        else common.tile_q_col(col_128, d_qk_pad) > 0.0
    )
    v_act = (
        jnp.broadcast_to(col_max, v_raw.shape) > 0.0
        if v_sm
        else common.tile_q_col(col_128, d_out_pad) > 0.0
    )
    q_safe = jnp.where(q_act, q_cast, jnp.zeros_like(q_cast))
    k_safe = jnp.where(k_act, k_cast, jnp.zeros_like(k_cast))
    v_safe = common.cast_dot_operand(
        jnp.where(v_act, v_raw, jnp.zeros_like(v_raw)), plan.pv_dot_spec
    )
    do_safe = common.cast_dot_operand(
        jnp.where(do_act, do_raw, jnp.zeros_like(do_raw)), plan.pv_dot_spec
    )
  else:
    q_safe, k_safe = q_cast, k_cast
    v_safe = common.cast_dot_operand(v_raw, plan.pv_dot_spec)
    do_safe = common.cast_dot_operand(do_raw, plan.pv_dot_spec)

  if m2_inv_l is not None:
    p_un = jnp.exp2(s_m - common.tile_q_col(m2_inv_l[0], bkv_c))
    if valid is not None:
      p_un = jnp.where(valid, p_un, 0.0)
    p_pre = p_un * common.tile_q_col(m2_inv_l[1], bkv_c)
  else:
    exp_fn = (
        (lambda x: jnp.exp2(x * common.LOG2E))
        if plan.use_base2_exp
        else jnp.exp
    )
    m_safe = jnp.where(jnp.isneginf(m_vec), common.MASK_VALUE, m_vec)
    p_un = exp_fn(s_m - common.tile_q_col(m_safe, bkv_c))
    if valid is not None:
      p_un = jnp.where(valid, p_un, 0.0)
    inv_l = jnp.where(l_vec > 0.0, 1.0 / l_vec, 0.0)
    p_pre = p_un * common.tile_q_col(inv_l, bkv_c)

  dp = lax.dot_general(
      do_safe,
      v_safe,
      (((0 if do_sm else 1,), (0 if v_sm else 1,)), ((), ())),
      precision=pv_p,
      preferred_element_type=jnp.float32,
  )
  if recompute_d:
    d_row = jnp.broadcast_to(
        jnp.sum(p_pre * dp, axis=1, keepdims=True), (bq, common.NUM_LANES)
    )
    d_tiled = common.tile_q_col(d_row, bkv_c)
  else:
    assert d_vec is not None
    d_tiled = common.tile_q_col(d_vec, bkv_c)
  ds = p_pre * (dp - d_tiled)
  if valid is not None:
    ds = jnp.where(valid, ds, 0.0)
  if plan.logits_soft_cap is not None and tanh_val is not None:
    t_safe = tanh_val if valid is None else jnp.where(valid, tanh_val, 0.0)
    ds = ds * (1.0 - t_safe * t_safe)

  ds_c = common.cast_dot_operand(ds, plan.qk_dot_spec)
  p_c = common.cast_dot_operand(p_pre, plan.pv_dot_spec)
  dq = _layout_dot(q_sm, ds_c, k_safe, 1, 1 if k_sm else 0, qk_p)
  dv = _layout_dot(
      v_sm,
      p_c,
      do_safe,
      0,
      1 if do_sm else 0,
      pv_p,
      raw_score=p_pre,
      score_spec=plan.pv_dot_spec,
  )
  dk = _layout_dot(
      k_sm,
      ds_c,
      q_safe,
      0,
      1 if q_sm else 0,
      qk_p,
      raw_score=ds,
      score_spec=plan.qk_dot_spec,
  )
  return dq, dk, dv, ds


def _mask_inactive_kv_q_partials(
    partials: jax.Array,
    *,
    sched_mode: str,
    static_sched: common.StaticTileSchedule | None,
    num_kv_blocks: int,
    num_q_blocks: int,
    b_total: int,
    eff_num_kv_heads: int,
    bq: int,
    q_minor: bool,
    other_dim: int,
) -> jax.Array:
  """Zeroes unvisited `(kvb, qb)` slices of a 5D partial buffer."""
  if sched_mode != "S":
    return partials
  assert static_sched is not None
  act = static_sched.active_mask(num_kv_blocks, num_q_blocks)
  if act is None:
    return partials
  full_2d = (
      (other_dim, num_q_blocks * bq)
      if q_minor
      else (num_q_blocks * bq, other_dim)
  )
  if q_minor:
    p6 = partials.reshape(
        num_kv_blocks, b_total, eff_num_kv_heads, other_dim, num_q_blocks, bq
    )
    mask = act[:, None, None, None, :, None]
  else:
    p6 = partials.reshape(
        num_kv_blocks, b_total, eff_num_kv_heads, num_q_blocks, bq, other_dim
    )
    mask = act[:, None, None, :, None, None]
  return jnp.where(mask, p6, jnp.zeros((), dtype=partials.dtype)).reshape(
      num_kv_blocks, b_total, eff_num_kv_heads, *full_2d
  )


# ---------------------------------------------------------------------------
# Single unified KV-outer fused backward kernel.
# ---------------------------------------------------------------------------


# Mosaic's `pl.Buffered(2)` pipeline completes step t's output writeback at the
# end of step t + 2 before step t + 3's input read. Consecutive visits to the
# same aliased `dq` HBM slot must stay at least this many grid steps apart.
_MIN_DOUBLE_BUFFERED_ALIAS_STEP_GAP = 3


def _dq_ring_slots(revisit_stride: int) -> int:
  """Returns minimum ring slots for a given `dq` revisit stride."""
  return (
      _MIN_DOUBLE_BUFFERED_ALIAS_STEP_GAP + revisit_stride - 1
  ) // revisit_stride


def _assign_static_dq_slots(np_table: Any) -> tuple[int, list[list[int]]]:
  """Assigns per-step `dq` ring slots with >=3 step gap per `(part, slot, qb)`.

  Every step (including `FLAG_EMPTY` and `FLAG_NOOP`) receives a slot because
  `pl.Buffered(2)` issues aliased HBM reads/writes on every grid step.

  Args:
    np_table: Host int32 schedule array of shape `(3, eff_parts, max_steps)`.

  Returns:
    `(ring_k, global_slots)` where `ring_k` is the slots per partition (1..3)
    and `global_slots` holds global slot index `p_idx * ring_k + local_slot`.
  """
  _, eff_parts, max_steps = np_table.shape
  gap = _MIN_DOUBLE_BUFFERED_ALIAS_STEP_GAP
  local_slots: list[list[int]] = []
  max_slot = 0
  for p_idx in range(eff_parts):
    last_step: dict[tuple[int, int], int] = {}
    p_slots: list[int] = []
    for step in range(max_steps):
      qb = int(np_table[1, p_idx, step])
      slot = 0
      while step - last_step.get((qb, slot), -gap) < gap:
        slot += 1
      p_slots.append(slot)
      last_step[(qb, slot)] = step
      if slot > max_slot:
        max_slot = slot
    local_slots.append(p_slots)
  ring_k = max_slot + 1
  global_slots = [
      [p_idx * ring_k + s for s in p_slots]
      for p_idx, p_slots in enumerate(local_slots)
  ]
  return ring_k, global_slots


def _run_bwd_fused(
    plan: _BwdPlan,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  """Single-pass KV-outer fused backward kernel producing `(dQ, dK, dV, db)`.

  Handles single-tile (zero VMEM scratch, single-buffered), multi-tile with
  partial `dQ` reduction, and multi-tile with aliased `pl.Buffered(2)`
  `dq_ring` accumulation.
  """
  b_total, bb = plan.b_total, plan.bb
  num_b_groups = b_total // bb
  bq, bkv, bkv_c = plan.bq, plan.bkv, plan.bkv_c
  q_pad, kv_pad = plan.q_pad, plan.kv_pad
  num_q_blocks = q_pad // bq
  num_kv_blocks = kv_pad // bkv
  num_sub_kv = bkv // bkv_c
  eff_h = plan.eff_num_kv_heads
  d_qk_pad = plan.q_prep.padded_head_dim
  d_out_pad = plan.v_prep.padded_head_dim
  bias_prep = plan.mask_preps.bias

  is_single_tile = num_q_blocks == 1 and num_kv_blocks == 1
  dq_ring = plan.dq_ring and not is_single_tile and num_kv_blocks > 1
  bias_mode = None if bias_prep is None else bias_prep.mode
  fuse_col_db = bias_mode in ("col", "scalar")
  write_matrix_db = bias_mode == "matrix"
  write_row_db = bias_mode == "row"
  bcast_matrix_db = (
      write_matrix_db and bias_prep is not None and bias_prep.b_bcast
  )

  # Select KV-outer schedule ('S' static or 'U' uniform).
  sched_mode = "U"
  static_sched: common.StaticTileSchedule | None = None
  if (
      not is_single_tile
      and not write_matrix_db
      and not (plan.q_prep.values.dtype == jnp.float32 and num_kv_blocks == 1)
      and common.can_use_static_schedule(
          plan.mask, plan.q_indices, plan.k_indices
      )
  ):
    parts = (
        1
        if (num_b_groups * eff_h) >= plan.tpu_spec.num_cores
        else plan.tpu_spec.num_cores
    )
    static_sched = common.build_static_schedule(
        bq=bq,
        bkv=bkv,
        orig_q_len=plan.orig_q_len,
        orig_kv_len=plan.orig_kv_len,
        group_size=plan.eff_group_size,
        mask=plan.mask,
        num_parts=parts,
        kv_outer=True,
    )
    sched_mode = "S"

  ring_k = 1
  eff_parts = 1
  if is_single_tile:
    grid: tuple[int, ...] = (num_b_groups, eff_h)
    smem_args: tuple[jax.Array, ...] = ()

    def _idx_fn(bg, h_idx):
      return bg, h_idx, 0, 0

  elif sched_mode == "S":
    assert static_sched is not None
    eff_parts = static_sched.num_parts
    grid = (num_b_groups * eff_h * eff_parts, static_sched.max_steps)
    smem_args = (static_sched.table,)
    if dq_ring:
      ring_k, dq_slots = _assign_static_dq_slots(static_sched.np_table)
      if ring_k > 1:
        smem_args = (*smem_args, jnp.asarray(dq_slots, dtype=jnp.int32))

    def _idx_fn(bh_part, step, s_ref, *_):
      p_idx = lax.rem(bh_part, eff_parts)
      bh = lax.div(bh_part, eff_parts)
      return (
          lax.div(bh, eff_h),
          lax.rem(bh, eff_h),
          s_ref[1, p_idx, step],
          s_ref[0, p_idx, step],
      )

  else:
    smem_args = ()
    if dq_ring:
      grid = (num_b_groups * eff_h, num_kv_blocks, num_q_blocks)
      _bh_kv_step = lambda bh, kvb, step, *_: (bh, kvb, step)
    else:
      grid = (num_b_groups * eff_h * num_kv_blocks, num_q_blocks)
      _bh_kv_step = lambda bhkv, step, *_: (
          lax.div(bhkv, num_kv_blocks),
          lax.rem(bhkv, num_kv_blocks),
          step,
      )

    def _idx_fn(*args):
      bh, kvb, step = _bh_kv_step(*args)
      return lax.div(bh, eff_h), lax.rem(bh, eff_h), step, kvb

  q_pm = None if is_single_tile else pl.Buffered(2)
  kv_pm = pl.Buffered(2) if sched_mode == "S" else None
  row_stat_spec = pl.BlockSpec(
      (bb, 1, common.NUM_SUBLANES, bq),
      lambda *a: (_idx_fn(*a)[0], _idx_fn(*a)[1], 0, _idx_fn(*a)[2]),
      pipeline_mode=q_pm,
  )
  in_specs: tuple[Any, ...] = (
      common.make_qkv_block_spec(
          plan.q_prep,
          block_b=bb,
          b_seq=bq,
          idx_fn=_idx_fn,
          is_kv=False,
          pipeline_mode=q_pm,
      ),
      common.make_qkv_block_spec(
          plan.k_prep,
          block_b=bb,
          b_seq=bkv,
          idx_fn=_idx_fn,
          is_kv=True,
          pipeline_mode=kv_pm,
      ),
      common.make_qkv_block_spec(
          plan.v_prep,
          block_b=bb,
          b_seq=bkv,
          idx_fn=_idx_fn,
          is_kv=True,
          pipeline_mode=kv_pm,
      ),
      common.make_qkv_block_spec(
          plan.do_prep,
          block_b=bb,
          b_seq=bq,
          idx_fn=_idx_fn,
          is_kv=False,
          pipeline_mode=q_pm,
      ),
      row_stat_spec,
      None if plan.l_4d is None else row_stat_spec,
      None if plan.d_4d is None else row_stat_spec,
      *common.make_mask_block_specs(
          plan.mask_preps,
          block_b=bb,
          bq=bq,
          bkv=bkv,
          eff_num_kv_heads=eff_h,
          idx_fn=_idx_fn,
          q_pm=q_pm,
          kv_pm=kv_pm,
      ),
  )

  sm = common.QKVLayout.SEQ_MINOR
  q_sm = plan.q_prep.layout == sm
  k_sm = plan.k_prep.layout == sm
  v_sm = plan.v_prep.layout == sm
  do_sm = plan.do_prep.layout == sm
  can_diag_slice = (
      sched_mode == "S"
      and plan.eff_group_size == 1
      and not q_sm
      and not do_sm
      and num_sub_kv > 1
      and bq == bkv
      and plan.orig_kv_len == kv_pad
      and plan.orig_q_len == q_pad
      and plan.folded_q_len == q_pad
      and bkv_c >= 256
      and plan.mask_preps.has_causal
      and not plan.mask_preps.has_win
      and plan.mask_preps.static_c_off == 0
      and plan.mask_preps.has_no_aux_or_bounds()
  )
  dq_2d = (d_qk_pad, bq) if q_sm else (bq, d_qk_pad)
  dk_2d = (d_qk_pad, bkv) if k_sm else (bkv, d_qk_pad)
  dv_2d = (d_out_pad, bkv) if v_sm else (bkv, d_out_pad)
  dq_full_2d = (d_qk_pad, q_pad) if q_sm else (q_pad, d_qk_pad)
  dk_full_2d = (d_qk_pad, kv_pad) if k_sm else (kv_pad, d_qk_pad)
  dv_full_2d = (d_out_pad, kv_pad) if v_sm else (kv_pad, d_out_pad)

  use_m2 = plan.use_base2_exp and plan.logits_soft_cap is None
  prescale_q_kvq = plan.q_prescaled_hbm
  if plan.q_prescaled_log2e:
    dk_out_scale = common.LN2
  elif prescale_q_kvq:
    dk_out_scale = 1.0
  else:
    dk_out_scale = plan.logits_scale
  dq_defer_to_post = (
      plan.logits_scale != 1.0 and not is_single_tile and num_kv_blocks > 1
  )
  all_rc_active = (
      sched_mode == "S"
      and plan.folded_q_len == q_pad
      and plan.orig_kv_len == kv_pad
      and not plan.mask_preps.has_win
      and (
          not plan.mask_preps.has_causal
          or (
              plan.mask_preps.static_c_off == 0
              and bq == bkv_c * plan.eff_group_size
          )
      )
      and plan.mask_preps.has_no_aux_or_bounds()
  )
  if dq_ring:
    num_dq_slots = (
        eff_parts * ring_k
        if sched_mode == "S"
        else min(num_kv_blocks, _dq_ring_slots(num_q_blocks))
    )
  else:
    num_dq_slots = num_kv_blocks

  def _dk_map(*a):
    bg, h, _, kvb = _idx_fn(*a)
    return (bg, h, 0, kvb) if k_sm else (bg, h, kvb, 0)

  def _dv_map(*a):
    bg, h, _, kvb = _idx_fn(*a)
    return (bg, h, 0, kvb) if v_sm else (bg, h, kvb, 0)

  if is_single_tile:
    dq_spec = pl.BlockSpec((bb, 1, *dq_2d), lambda bg, h: (bg, h, 0, 0))
    dq_shape = jax.ShapeDtypeStruct(
        (b_total, eff_h, *dq_full_2d), plan.dq_part_hbm_dtype
    )
  elif dq_ring:
    if num_dq_slots == 1:
      def _dq_ring1_map(*a):
        bg, h, qb, _ = _idx_fn(*a)
        return (bg, h, 0, qb) if q_sm else (bg, h, qb, 0)

      dq_spec = pl.BlockSpec(
          (bb, 1, *dq_2d), _dq_ring1_map, pipeline_mode=pl.Buffered(2)
      )
      dq_shape = jax.ShapeDtypeStruct(
          (b_total, eff_h, *dq_full_2d), jnp.float32
      )
    else:
      if sched_mode == "S" and ring_k > 1:

        def _dq_ring_map(bh_part, step, s_ref, slot_ref):
          p_idx = lax.rem(bh_part, eff_parts)
          bh = lax.div(bh_part, eff_parts)
          bg, h = lax.div(bh, eff_h), lax.rem(bh, eff_h)
          qb = s_ref[1, p_idx, step]
          slot = slot_ref[p_idx, step]
          return (slot, bg, h, 0, qb) if q_sm else (slot, bg, h, qb, 0)

      elif sched_mode == "S":

        def _dq_ring_map(bh_part, step, s_ref):
          p_idx = lax.rem(bh_part, eff_parts)
          bh = lax.div(bh_part, eff_parts)
          bg, h = lax.div(bh, eff_h), lax.rem(bh, eff_h)
          qb = s_ref[1, p_idx, step]
          return (p_idx, bg, h, 0, qb) if q_sm else (p_idx, bg, h, qb, 0)

      else:

        def _dq_ring_map(*a):
          bg, h, qb, kvb = _idx_fn(*a)
          slot = lax.rem(kvb, num_dq_slots)
          return (slot, bg, h, 0, qb) if q_sm else (slot, bg, h, qb, 0)

      dq_spec = pl.BlockSpec(
          (1, bb, 1, *dq_2d),
          _dq_ring_map,
          pipeline_mode=pl.Buffered(2),
      )
      dq_shape = jax.ShapeDtypeStruct(
          (num_dq_slots, b_total, eff_h, *dq_full_2d), jnp.float32
      )
  else:
    def _dq_part_map(*a):
      bg, h, qb, kvb = _idx_fn(*a)
      return (kvb, bg, h, 0, qb) if q_sm else (kvb, bg, h, qb, 0)

    dq_spec = pl.BlockSpec((1, bb, 1, *dq_2d), _dq_part_map, pipeline_mode=q_pm)
    dq_shape = jax.ShapeDtypeStruct(
        (num_dq_slots, b_total, eff_h, *dq_full_2d), plan.dq_part_hbm_dtype
    )

  dk_spec = pl.BlockSpec((bb, 1, *dk_2d), _dk_map, pipeline_mode=kv_pm)
  dv_spec = pl.BlockSpec((bb, 1, *dv_2d), _dv_map, pipeline_mode=kv_pm)
  dk_shape = jax.ShapeDtypeStruct(
      (b_total, eff_h, *dk_full_2d), plan.dk_hbm_dtype
  )
  dv_shape = jax.ShapeDtypeStruct(
      (b_total, eff_h, *dv_full_2d), plan.dv_hbm_dtype
  )

  scratch_list: list[Any] = (
      []
      if is_single_tile
      else [
          pltpu.VMEM((bb, *dk_2d), jnp.float32),
          pltpu.VMEM((bb, *dv_2d), jnp.float32),
      ]
  )
  has_db_out = bias_prep is not None
  if fuse_col_db:
    db_spec = pl.BlockSpec(
        (bb, 1, common.NUM_SUBLANES, bkv),
        lambda *a: (_idx_fn(*a)[0], _idx_fn(*a)[1], 0, _idx_fn(*a)[3]),
        pipeline_mode=kv_pm,
    )
    db_shape = jax.ShapeDtypeStruct(
        (b_total, eff_h, common.NUM_SUBLANES, kv_pad), jnp.float32
    )
    if not is_single_tile:
      scratch_list.append(
          pltpu.VMEM((bb, common.NUM_SUBLANES, bkv), jnp.float32)
      )
  elif write_matrix_db:
    db_spec = pl.BlockSpec(
        (1 if bcast_matrix_db else bb, 1, bq, bkv),
        lambda *a: _idx_fn(*a),
        pipeline_mode=q_pm,
    )
    db_shape = jax.ShapeDtypeStruct(
        (num_b_groups if bcast_matrix_db else b_total, eff_h, q_pad, kv_pad),
        plan.mat_db_hbm_dtype,
    )
  elif write_row_db:
    if is_single_tile:
      db_spec = pl.BlockSpec(
          (bb, 1, common.NUM_SUBLANES, bq), lambda bg, h: (bg, h, 0, 0)
      )
      db_shape = jax.ShapeDtypeStruct(
          (b_total, eff_h, common.NUM_SUBLANES, q_pad), jnp.float32
      )
    else:
      db_spec = pl.BlockSpec(
          (1, bb, 1, common.NUM_SUBLANES, bq),
          lambda *a: (
              _idx_fn(*a)[3],
              _idx_fn(*a)[0],
              _idx_fn(*a)[1],
              0,
              _idx_fn(*a)[2],
          ),
          pipeline_mode=q_pm,
      )
      db_shape = jax.ShapeDtypeStruct(
          (num_kv_blocks, b_total, eff_h, common.NUM_SUBLANES, q_pad),
          jnp.float32,
      )
  else:
    db_spec = db_shape = None

  dq_sc_bytes = bb * bq * d_qk_pad * 4
  use_dq_scratch = (
      num_sub_kv > 1
      and plan.tpu_spec.generation >= 6
      and plan.vmem_est + dq_sc_bytes <= int(plan.tpu_spec.vmem_bytes * 0.85)
  )
  if use_dq_scratch:
    scratch_list.append(pltpu.VMEM((bb, *dq_2d), jnp.float32))

  out_specs: Any = (
      (dq_spec, dk_spec, dv_spec, db_spec)
      if has_db_out
      else (dq_spec, dk_spec, dv_spec)
  )
  out_shapes: Any = (
      (dq_shape, dk_shape, dv_shape, db_shape)
      if has_db_out
      else (dq_shape, dk_shape, dv_shape)
  )

  def _scale_dq(x: jax.Array) -> jax.Array:
    if dq_defer_to_post or plan.logits_scale == 1.0:
      return x
    return x * plan.logits_scale

  def _scale_dk(x: jax.Array) -> jax.Array:
    return x * dk_out_scale if dk_out_scale != 1.0 else x

  def _copy_dq_passthrough(dq_in_ref, dq_o):
    if not dq_ring:
      return
    for bl in range(bb):
      if num_dq_slots == 1:
        dq_o[bl, 0, :, :] = dq_in_ref[bl, 0, :, :]
      else:
        dq_o[0, bl, 0, :, :] = dq_in_ref[0, bl, 0, :, :]

  def _write_empty(dq_in_ref, out_refs):
    dq_o, dk_o, dv_o = out_refs[:3]
    db_o = out_refs[3] if has_db_out else None
    _copy_dq_passthrough(dq_in_ref, dq_o)
    z_dq = jnp.zeros(dq_2d, plan.dq_part_hbm_dtype)
    z_dk = jnp.zeros(dk_2d, plan.dk_hbm_dtype)
    z_dv = jnp.zeros(dv_2d, plan.dv_hbm_dtype)
    for bl in range(bb):
      if not dq_ring:
        dq_o[0, bl, 0, :, :] = z_dq
      dk_o[bl, 0, :, :] = z_dk
      dv_o[bl, 0, :, :] = z_dv
      if fuse_col_db and db_o is not None:
        db_o[bl, 0, :, :] = jnp.zeros((common.NUM_SUBLANES, bkv), jnp.float32)
      elif write_row_db and db_o is not None:
        db_o[0, bl, 0, :, :] = jnp.zeros((common.NUM_SUBLANES, bq), jnp.float32)

  def _active_step(
      qb, kvb, flags, in_refs, dq_in_ref, out_refs, scratch_refs
  ):
    q_ref, k_ref, v_ref, do_ref, m_ref, l_ref, d_ref = in_refs[:7]
    mask_refs = in_refs[7:17]
    is_init = (flags & common.FLAG_INIT) != 0
    is_write = (flags & common.FLAG_WRITE) != 0
    is_full = (flags & common.FLAG_FULL) != 0

    dq_o, dk_o, dv_o = out_refs[:3]
    db_o: Any = out_refs[3] if has_db_out else None
    dk_sc: Any = None if is_single_tile else scratch_refs[0]
    dv_sc: Any = None if is_single_tile else scratch_refs[1]
    db_sc: Any = (
        scratch_refs[2] if (fuse_col_db and not is_single_tile) else None
    )
    dq_sc: Any = scratch_refs[-1] if use_dq_scratch else None

    def _run_pass(skip_b: bool):
      mat_bcast_acc: Any = (
          jnp.zeros((bq, bkv), jnp.float32) if bcast_matrix_db else None
      )
      can_skip_sub = (
          num_sub_kv > 1
          and not skip_b
          and plan.mask_preps.has_causal
          and plan.mask_preps.c_off is None
          and plan.mask_preps.q_indices is None
          and plan.mask_preps.k_indices is None
          and (not plan.mask_preps.has_win or plan.mask_preps.c_win is None)
      )
      recompute_d = plan.d_4d is None
      direct_single_kvq = (
          plan.use_kvq
          and is_single_tile
          and num_sub_kv == 1
          and not recompute_d
          and plan.tpu_spec.generation >= 6
      )

      for bl in range(bb):
        m_vec: Any = None if plan.use_kvq else _unpack_row_stat_tile(m_ref, bl)
        l_vec: Any = None if plan.use_kvq else _unpack_row_stat_tile(l_ref, bl)
        d_vec: Any = (
            None
            if (plan.use_kvq or d_ref is None)
            else _unpack_row_stat_tile(d_ref, bl)
        )
        kvq_rows = (
            functools.partial(_row_stats_kvq, m_ref, l_ref, d_ref, bl)
            if plan.use_kvq
            else None
        )
        m2_inv_l = (
            _row_m2_inv_l(m_vec, l_vec)
            if (use_m2 and not plan.use_kvq)
            else None
        )

        dq_acc: Any = None
        dq_written = False
        mat_subs: list[jax.Array] = []
        row_db_acc = jnp.zeros((bq, common.NUM_LANES), jnp.float32)

        if not is_single_tile:

          def _zero_kv_scr(b_i: int = bl):
            dk_sc[b_i, :, :] = jnp.zeros(dk_2d, jnp.float32)
            dv_sc[b_i, :, :] = jnp.zeros(dv_2d, jnp.float32)
            if fuse_col_db and db_sc is not None:
              db_sc[b_i, :, :] = jnp.zeros(
                  (common.NUM_SUBLANES, bkv), jnp.float32
              )

          lax.cond(is_init, _zero_kv_scr, lambda: None)

        if use_dq_scratch and can_skip_sub:
          dq_sc[bl, :, :] = jnp.zeros(dq_2d, jnp.float32)

        for sub_idx in range(num_sub_kv):
          sub_off = sub_idx * bkv_c
          sl_k = slice(sub_off, sub_off + bkv_c)
          k_off = kvb * bkv + sub_off

          if can_diag_slice and not skip_b:
            r0, bq_rem = sub_off, bq - sub_off
            qi = 0 if plan.q_prep.b_bcast else bl
            doi = 0 if plan.do_prep.b_bcast else bl
            q_r = q_ref[qi, 0, r0:, :]
            do_r = do_ref[doi, 0, r0:, :]
            k_r = _load_kv_subtile(k_ref, plan.k_prep, bl, sl_k)
            v_r = _load_kv_subtile(v_ref, plan.v_prep, bl, sl_k)
            k_sl = (bl, slice(None), sl_k) if k_sm else (bl, sl_k, slice(None))
            v_sl = (bl, slice(None), sl_k) if v_sm else (bl, sl_k, slice(None))
            if kvq_rows is not None and use_dq_scratch:

              def _diag_dv(dv_v, v_s=v_sl):
                dv_sc[v_s] = dv_sc[v_s] + dv_v

              def _diag_dk(dk_v, k_s=k_sl):
                dk_sc[k_s] = dk_sc[k_s] + dk_v

              def _diag_dq(dq_v, b_i=bl, row0=r0):
                if row0 == 0 and not can_skip_sub:
                  dq_sc[b_i, :, :] = dq_v
                else:
                  dq_sc[b_i, row0:, :] = dq_sc[b_i, row0:, :] + dq_v

              _eval_bwd_subtile_kvq(
                  q_r,
                  k_r,
                  v_r,
                  do_r,
                  *kvq_rows(q_off=r0),
                  plan=plan,
                  qb=0,
                  k_offset=0,
                  bq=bq_rem,
                  folded_q_len=bq_rem,
                  eff_group_size=1,
                  skip_bounds=False,
                  has_causal=True,
                  recompute_d=False,
                  check_q_bound=False,
                  check_kv_bound=False,
                  prescale_q=prescale_q_kvq,
                  all_rows_cols_active=True,
                  on_dv=_diag_dv,
                  on_dk=_diag_dk,
                  on_dq=_diag_dq,
              )
              continue
            if kvq_rows is not None:
              dq_p, dk_p, dv_p = _eval_bwd_subtile_kvq(
                  q_r,
                  k_r,
                  v_r,
                  do_r,
                  *kvq_rows(q_off=r0),
                  plan=plan,
                  qb=0,
                  k_offset=0,
                  bq=bq_rem,
                  folded_q_len=bq_rem,
                  eff_group_size=1,
                  skip_bounds=False,
                  has_causal=True,
                  recompute_d=False,
                  check_q_bound=False,
                  check_kv_bound=False,
                  prescale_q=prescale_q_kvq,
                  all_rows_cols_active=True,
              )
            else:
              dq_p, dk_p, dv_p, _ = _eval_bwd_subtile(
                  q_r,
                  k_r,
                  v_r,
                  do_r,
                  m_vec[r0:, :],
                  l_vec[r0:, :],
                  None if d_vec is None else d_vec[r0:, :],
                  plan=plan,
                  mask_refs=mask_refs,
                  qb=jnp.int32(0),
                  k_offset=jnp.int32(0),
                  bq=bq_rem,
                  slice_k=sl_k,
                  bl=bl,
                  skip_bounds=False,
                  recompute_d=False,
                  m2_inv_l=(
                      None
                      if m2_inv_l is None
                      else (m2_inv_l[0][r0:, :], m2_inv_l[1][r0:, :])
                  ),
                  all_rows_cols_active=True,
              )
            if use_dq_scratch:
              if r0 == 0 and not can_skip_sub:
                dq_sc[bl, :, :] = dq_p
              else:
                dq_sc[bl, r0:, :] = dq_sc[bl, r0:, :] + dq_p
            else:
              dq_acc = (
                  dq_p
                  if r0 == 0
                  else jnp.concatenate(
                      [dq_acc[:r0, :], dq_acc[r0:, :] + dq_p], axis=0
                  )
              )
            dk_sc[k_sl] = dk_sc[k_sl] + dk_p
            dv_sc[v_sl] = dv_sc[v_sl] + dv_p
            continue

          if kvq_rows is not None and (use_dq_scratch or direct_single_kvq):
            if is_single_tile:
              k_sl = (
                  (bl, 0, slice(None), sl_k)
                  if k_sm
                  else (bl, 0, sl_k, slice(None))
              )
              v_sl = (
                  (bl, 0, slice(None), sl_k)
                  if v_sm
                  else (bl, 0, sl_k, slice(None))
              )
            else:
              k_sl = (
                  (bl, slice(None), sl_k) if k_sm else (bl, sl_k, slice(None))
              )
              v_sl = (
                  (bl, slice(None), sl_k) if v_sm else (bl, sl_k, slice(None))
              )

            def _do_sub_inplace(
                sk=sl_k,
                ko=k_off,
                b_i=bl,
                k_s=k_sl,
                v_s=v_sl,
                s_idx=sub_idx,
            ):
              q_r = _load_q_tile(q_ref, plan.q_prep, b_i)
              do_r = _load_q_tile(do_ref, plan.do_prep, b_i)
              k_r = _load_kv_subtile(k_ref, plan.k_prep, b_i, sk)
              v_r = _load_kv_subtile(v_ref, plan.v_prep, b_i, sk)

              def _acc_dv(dv_v):
                if is_single_tile:
                  dv_o[v_s] = _cast_out(dv_v, plan.dv_hbm_dtype)
                else:
                  dv_sc[v_s] = dv_sc[v_s] + dv_v

              def _acc_dk(dk_v):
                if is_single_tile:
                  dk_o[k_s] = _cast_out(_scale_dk(dk_v), plan.dk_hbm_dtype)
                else:
                  dk_sc[k_s] = dk_sc[k_s] + dk_v

              def _acc_dq(dq_v):
                if direct_single_kvq:
                  dq_o[b_i, 0, :, :] = _cast_out(
                      _scale_dq(dq_v), plan.dq_part_hbm_dtype
                  )
                elif s_idx == 0 and not can_skip_sub:
                  dq_sc[b_i, :, :] = dq_v
                else:
                  dq_sc[b_i, :, :] = dq_sc[b_i, :, :] + dq_v

              _eval_bwd_subtile_kvq(
                  q_r,
                  k_r,
                  v_r,
                  do_r,
                  *_row_stats_kvq(m_ref, l_ref, d_ref, b_i),
                  plan=plan,
                  qb=qb,
                  k_offset=ko,
                  bq=bq,
                  folded_q_len=plan.folded_q_len,
                  eff_group_size=plan.eff_group_size,
                  skip_bounds=skip_b,
                  has_causal=plan.mask_preps.has_causal,
                  recompute_d=recompute_d,
                  check_q_bound=plan.folded_q_len != q_pad,
                  check_kv_bound=plan.orig_kv_len != kv_pad,
                  prescale_q=prescale_q_kvq,
                  all_rows_cols_active=all_rc_active,
                  on_dv=_acc_dv,
                  on_dk=_acc_dk,
                  on_dq=_acc_dq,
              )

            if can_skip_sub:
              sub_act = _causal_subtile_active(
                  qb=qb,
                  k_offset=k_off,
                  bq=bq,
                  bkv_c=bkv_c,
                  eff_group_size=plan.eff_group_size,
                  orig_q_len=plan.orig_q_len,
                  orig_kv_len=plan.orig_kv_len,
                  static_c_off=plan.mask_preps.static_c_off,
                  has_win=plan.mask_preps.has_win,
                  static_c_win=plan.mask_preps.static_c_win,
              )
              lax.cond(sub_act, _do_sub_inplace, lambda: None)
            else:
              _do_sub_inplace()
            if direct_single_kvq:
              dq_written = True
            continue

          def _do_sub(sk=sl_k, ko=k_off, b_i=bl):
            q_r = _load_q_tile(q_ref, plan.q_prep, b_i)
            do_r = _load_q_tile(do_ref, plan.do_prep, b_i)
            k_r = _load_kv_subtile(k_ref, plan.k_prep, b_i, sk)
            v_r = _load_kv_subtile(v_ref, plan.v_prep, b_i, sk)
            if kvq_rows is not None:
              dq_v, dk_v, dv_v = _eval_bwd_subtile_kvq(
                  q_r,
                  k_r,
                  v_r,
                  do_r,
                  *kvq_rows(),
                  plan=plan,
                  qb=qb,
                  k_offset=ko,
                  bq=bq,
                  folded_q_len=plan.folded_q_len,
                  eff_group_size=plan.eff_group_size,
                  skip_bounds=skip_b,
                  has_causal=plan.mask_preps.has_causal,
                  recompute_d=recompute_d,
                  check_q_bound=plan.folded_q_len != q_pad,
                  check_kv_bound=plan.orig_kv_len != kv_pad,
                  prescale_q=prescale_q_kvq,
                  all_rows_cols_active=all_rc_active,
              )
              return dq_v, dk_v, dv_v, None
            return _eval_bwd_subtile(
                q_r,
                k_r,
                v_r,
                do_r,
                m_vec,
                l_vec,
                d_vec,
                plan=plan,
                mask_refs=mask_refs,
                qb=qb,
                k_offset=ko,
                bq=bq,
                slice_k=sk,
                bl=b_i,
                skip_bounds=skip_b,
                recompute_d=recompute_d,
                m2_inv_l=m2_inv_l,
                all_rows_cols_active=all_rc_active,
            )

          if can_skip_sub:
            sub_act = _causal_subtile_active(
                qb=qb,
                k_offset=k_off,
                bq=bq,
                bkv_c=bkv_c,
                eff_group_size=plan.eff_group_size,
                orig_q_len=plan.orig_q_len,
                orig_kv_len=plan.orig_kv_len,
                static_c_off=plan.mask_preps.static_c_off,
                has_win=plan.mask_preps.has_win,
                static_c_win=plan.mask_preps.static_c_win,
            )
            dk_s2 = (d_qk_pad, bkv_c) if k_sm else (bkv_c, d_qk_pad)
            dv_s2 = (d_out_pad, bkv_c) if v_sm else (bkv_c, d_out_pad)
            dq_p, dk_p, dv_p, ds_pre = lax.cond(
                sub_act,
                _do_sub,
                lambda: (
                    jnp.zeros(dq_2d, jnp.float32),
                    jnp.zeros(dk_s2, jnp.float32),
                    jnp.zeros(dv_s2, jnp.float32),
                    (
                        None
                        if kvq_rows is not None
                        else jnp.zeros((bq, bkv_c), jnp.float32)
                    ),
                ),
            )
          else:
            dq_p, dk_p, dv_p, ds_pre = _do_sub()

          if use_dq_scratch:
            if sub_idx == 0 and not can_skip_sub:
              dq_sc[bl, :, :] = dq_p
            else:
              dq_sc[bl, :, :] = dq_sc[bl, :, :] + dq_p
          else:
            dq_acc = dq_p if sub_idx == 0 else (dq_acc + dq_p)

          if is_single_tile:
            k_sl = (
                (bl, 0, slice(None), sl_k)
                if k_sm
                else (bl, 0, sl_k, slice(None))
            )
            v_sl = (
                (bl, 0, slice(None), sl_k)
                if v_sm
                else (bl, 0, sl_k, slice(None))
            )
            dk_o[k_sl] = _cast_out(_scale_dk(dk_p), plan.dk_hbm_dtype)
            dv_o[v_sl] = _cast_out(dv_p, plan.dv_hbm_dtype)
          else:
            k_sl = (bl, slice(None), sl_k) if k_sm else (bl, sl_k, slice(None))
            v_sl = (bl, slice(None), sl_k) if v_sm else (bl, sl_k, slice(None))
            dk_sc[k_sl] = dk_sc[k_sl] + dk_p
            dv_sc[v_sl] = dv_sc[v_sl] + dv_p

          if ds_pre is not None:
            if fuse_col_db:
              db_p = jnp.broadcast_to(
                  jnp.sum(ds_pre, axis=0, keepdims=True),
                  (common.NUM_SUBLANES, bkv_c),
              )
              if is_single_tile:
                db_o[bl, 0, :, sl_k] = db_p
              else:
                db_sc[bl, :, sl_k] = db_sc[bl, :, sl_k] + db_p
            elif write_row_db:
              row_db_acc = row_db_acc + jnp.broadcast_to(
                  jnp.sum(ds_pre, axis=1, keepdims=True),
                  (bq, common.NUM_LANES),
              )
            elif write_matrix_db:
              mat_subs.append(ds_pre)

        if not dq_written:
          dq_val = dq_sc[bl, :, :] if use_dq_scratch else dq_acc
          if dq_ring:
            if num_dq_slots == 1:
              dq_o[bl, 0, :, :] = dq_in_ref[bl, 0, :, :] + _scale_dq(dq_val)
            else:
              dq_o[0, bl, 0, :, :] = dq_in_ref[0, bl, 0, :, :] + _scale_dq(
                  dq_val
              )
          elif is_single_tile:
            dq_o[bl, 0, :, :] = _cast_out(
                _scale_dq(dq_val), plan.dq_part_hbm_dtype
            )
          else:
            dq_o[0, bl, 0, :, :] = _cast_out(
                _scale_dq(dq_val), plan.dq_part_hbm_dtype
            )

        if write_matrix_db:
          mat_t = (
              mat_subs[0]
              if num_sub_kv == 1
              else jnp.concatenate(mat_subs, axis=1)
          )
          if bcast_matrix_db:
            mat_bcast_acc = mat_bcast_acc + mat_t
          else:
            db_o[bl, 0, :, :] = _cast_out(mat_t, plan.mat_db_hbm_dtype)
        elif write_row_db:
          row_out = row_db_acc.T[: common.NUM_SUBLANES, :]
          if is_single_tile:
            db_o[bl, 0, :, :] = row_out
          else:
            db_o[0, bl, 0, :, :] = row_out

        if not is_single_tile:

          def _write_kv(b_i: int = bl):
            dk_o[b_i, 0, :, :] = _cast_out(
                _scale_dk(dk_sc[b_i, :, :]), plan.dk_hbm_dtype
            )
            dv_o[b_i, 0, :, :] = _cast_out(dv_sc[b_i, :, :], plan.dv_hbm_dtype)
            if fuse_col_db:
              db_o[b_i, 0, :, :] = db_sc[b_i, :, :]

          lax.cond(is_write, _write_kv, lambda: None)

      if bcast_matrix_db:
        db_o[0, 0, :, :] = _cast_out(mat_bcast_acc, plan.mat_db_hbm_dtype)

    if not plan.mask_preps.has_any_bounds_or_causal:
      _run_pass(True)
    elif sched_mode == "S":
      lax.cond(is_full, lambda: _run_pass(True), lambda: _run_pass(False))
    else:
      _run_pass(False)

  def _kernel(*all_refs):
    n_smem = len(smem_args)
    smem_refs = all_refs[:n_smem]
    rem = all_refs[n_smem:]
    in_refs = rem[:17]
    dq_in_ref = rem[17] if dq_ring else None
    n_in = 18 if dq_ring else 17
    n_out = 4 if has_db_out else 3
    out_refs = rem[n_in : n_in + n_out]
    scratch_refs = rem[n_in + n_out :]
    if is_single_tile:
      _active_step(
          0,
          0,
          common.FLAG_INIT | common.FLAG_WRITE,
          in_refs,
          None,
          out_refs,
          scratch_refs,
      )
      return

    pids = tuple(pl.program_id(i) for i in range(len(grid)))
    if sched_mode == "S":
      assert static_sched is not None
      s_ref = smem_refs[0]
      p_idx = lax.rem(pids[0], static_sched.num_parts)
      kvb = s_ref[0, p_idx, pids[1]]
      qb = s_ref[1, p_idx, pids[1]]
      fl = s_ref[2, p_idx, pids[1]]
      lax.cond(
          (fl & common.FLAG_NOOP) != 0,
          lambda: _copy_dq_passthrough(dq_in_ref, out_refs[0]),
          lambda: lax.cond(
              (fl & common.FLAG_EMPTY) != 0,
              lambda: _write_empty(dq_in_ref, out_refs),
              lambda: _active_step(
                  qb, kvb, fl, in_refs, dq_in_ref, out_refs, scratch_refs
              ),
          ),
      )
    else:
      _, kvb, step = _bh_kv_step(*pids)
      fl = jnp.where(
          step == 0, jnp.int32(common.FLAG_INIT), jnp.int32(0)
      ) | jnp.where(
          step == num_q_blocks - 1, jnp.int32(common.FLAG_WRITE), jnp.int32(0)
      )
      _active_step(step, kvb, fl, in_refs, dq_in_ref, out_refs, scratch_refs)

  in_arrays: tuple[Any, ...] = (
      plan.q_prep.values,
      plan.k_prep.values,
      plan.v_prep.values,
      plan.do_prep.values,
      plan.m_4d,
      plan.l_4d,
      plan.d_4d,
      *plan.mask_preps.arrays(),
  )
  io_aliases = {}
  if dq_ring:
    io_aliases = {len(jax.tree.leaves((smem_args, in_arrays))): 0}
    in_specs = (*in_specs, dq_spec)
    dim_sem = ("parallel", "arbitrary", "arbitrary")[: len(grid)]
  elif is_single_tile:
    dim_sem = ("parallel", "parallel")
  else:
    dim_sem = ("parallel", "arbitrary")

  pallas_fn = pl.pallas_call(
      _kernel,
      out_shape=out_shapes,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=len(smem_args),
          grid=grid,
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=tuple(scratch_list),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=dim_sem,
          vmem_limit_bytes=_vmem_limit_bytes(
              plan.tpu_spec,
              plan.vmem_est + (dq_sc_bytes if use_dq_scratch else 0),
          ),
          flags={
              "XLA_TPU_FORCE_LP_LLO_SCHEDULER": plan.use_experimental_scheduler
          },
      ),
      input_output_aliases=io_aliases,
      name="tokamax_pallas_mosaic_tpu_fa_bwd",
  )
  if dq_ring:
    flat_args, arg_tree = jax.tree.flatten((*smem_args, *in_arrays))

    @jax.custom_batching.custom_vmap
    def _run_dq_ring(*flat_in):
      args_unflat = jax.tree.unflatten(arg_tree, flat_in)
      dq_init = jnp.zeros(dq_shape.shape, dq_shape.dtype)
      return pallas_fn(*args_unflat, dq_init)

    @_run_dq_ring.def_vmap
    def _run_dq_ring_vmap(axis_size, in_batched, *flat_in):
      if not any(in_batched):
        single = _run_dq_ring(*flat_in)
        out = jax.tree.map(
            lambda x: jnp.broadcast_to(
                jnp.expand_dims(x, 0), (axis_size, *x.shape)
            ),
            single,
        )
        return out, jax.tree.map(lambda _: True, out)
      batched = tuple(
          arg
          for arg, is_batched in zip(flat_in, in_batched, strict=True)
          if is_batched
      )

      def _scan_step(_, b_slice):
        it = iter(b_slice)
        full = tuple(
            next(it) if is_batched else arg
            for arg, is_batched in zip(flat_in, in_batched, strict=True)
        )
        return None, _run_dq_ring(*full)

      _, out = lax.scan(_scan_step, None, batched)
      return out, jax.tree.map(lambda _: True, out)

    res = _run_dq_ring(*flat_args)
  else:
    res = pallas_fn(*smem_args, *in_arrays)

  dq_raw, dk_4d, dv_4d = res[0], res[1], res[2]
  db_raw = res[3] if has_db_out else None

  if is_single_tile:
    return dq_raw, dk_4d, dv_4d, db_raw

  if write_row_db and db_raw is not None:
    db_raw = _mask_inactive_kv_q_partials(
        db_raw,
        sched_mode=sched_mode,
        static_sched=static_sched,
        num_kv_blocks=num_kv_blocks,
        num_q_blocks=num_q_blocks,
        b_total=b_total,
        eff_num_kv_heads=eff_h,
        bq=bq,
        q_minor=True,
        other_dim=common.NUM_SUBLANES,
    )
    db_raw = db_raw[0] if num_kv_blocks == 1 else jnp.sum(db_raw, axis=0)

  if dq_ring:
    dq_4d = dq_raw if num_dq_slots == 1 else jnp.sum(dq_raw, axis=0)
    if dq_defer_to_post:
      dq_4d = dq_4d * plan.logits_scale
    return dq_4d, dk_4d, dv_4d, db_raw

  dq_masked = _mask_inactive_kv_q_partials(
      dq_raw,
      sched_mode=sched_mode,
      static_sched=static_sched,
      num_kv_blocks=num_kv_blocks,
      num_q_blocks=num_q_blocks,
      b_total=b_total,
      eff_num_kv_heads=eff_h,
      bq=bq,
      q_minor=q_sm,
      other_dim=d_qk_pad,
  )
  dq_4d = (
      dq_masked[0]
      if num_kv_blocks == 1
      else jnp.sum(dq_masked, axis=0, dtype=jnp.float32)
  )
  if dq_defer_to_post:
    dq_4d = dq_4d * plan.logits_scale
  return dq_4d, dk_4d, dv_4d, db_raw


# ---------------------------------------------------------------------------
# Postprocessing, batch chunking, and VJP entry point.
# ---------------------------------------------------------------------------


def _postprocess_dbias(
    dbias_raw: jax.Array,
    *,
    mode: str,
    orig_bias_shape: tuple[int, ...],
    orig_bias_dtype: jnp.dtype,
    batch_dims: tuple[int, ...],
    b_cur: int,
    eff_num_kv_heads: int,
    num_q_heads: int,
    orig_q_len: int,
    orig_kv_len: int,
    eff_group_size: int,
    b_bcast_reduced: bool = False,
) -> jax.Array:
  """Unpads, unfolds, and reduces `dbias_raw` to `orig_bias_shape`."""
  folded_q_len = orig_q_len * eff_group_size
  if mode == "matrix":
    db = dbias_raw[:, :, :folded_q_len, :orig_kv_len]
    if eff_group_size > 1:
      db_bhqk = jnp.swapaxes(
          db.reshape(
              b_cur, eff_num_kv_heads, orig_q_len, eff_group_size, orig_kv_len
          ),
          2,
          3,
      ).reshape(b_cur, num_q_heads, orig_q_len, orig_kv_len)
    else:
      db_bhqk = db
  elif mode == "row":
    db = dbias_raw[:, :, 0, :folded_q_len]
    if eff_group_size > 1:
      db_bhqk = jnp.swapaxes(
          db.reshape(b_cur, eff_num_kv_heads, orig_q_len, eff_group_size), 2, 3
      ).reshape(b_cur, num_q_heads, orig_q_len, 1)
    else:
      db_bhqk = db[:, :, :, None]
  else:
    db_bhqk = dbias_raw[:, :, 0:1, :orig_kv_len]

  if b_bcast_reduced:
    db_bhqk = jnp.sum(db_bhqk.astype(jnp.float32), axis=0, keepdims=True)
    eff_batch_dims = (1,) * len(batch_dims)
  else:
    eff_batch_dims = batch_dims

  full_rank = len(eff_batch_dims) + 3
  padded_orig = (1,) * (full_rank - len(orig_bias_shape)) + orig_bias_shape
  db_full = db_bhqk.reshape(*eff_batch_dims, *db_bhqk.shape[1:])
  sum_axes = tuple(
      ax
      for ax in range(full_rank)
      if padded_orig[ax] == 1 and db_full.shape[ax] > 1
  )
  if sum_axes:
    db_full = jnp.sum(db_full.astype(jnp.float32), axis=sum_axes, keepdims=True)
  out_db = db_full.reshape(orig_bias_shape)
  return (
      out_db
      if out_db.dtype == orig_bias_dtype
      else out_db.astype(orig_bias_dtype)
  )


def _reduce_scanned_grad(
    grad_chunks: jax.Array,
    *,
    b_total: int,
    batch_dims: tuple[int, ...],
    orig_shape: tuple[int, ...],
    orig_dtype: jnp.dtype,
    tail_rank: int,
) -> jax.Array:
  """Unpads and reduces batch-scanned gradients to `orig_shape`."""
  tail = grad_chunks.shape[-tail_rank:]
  flat = grad_chunks.reshape(-1, *tail)[:b_total]
  full = flat.reshape(*batch_dims, *tail)
  full_rank = len(batch_dims) + tail_rank
  padded_orig = (1,) * (full_rank - len(orig_shape)) + orig_shape
  sum_axes = tuple(
      ax
      for ax in range(full_rank)
      if padded_orig[ax] == 1 and full.shape[ax] > 1
  )
  if sum_axes:
    full = jnp.sum(full.astype(jnp.float32), axis=sum_axes, keepdims=True)
  out_g = full.reshape(orig_shape)
  return out_g if out_g.dtype == orig_dtype else out_g.astype(orig_dtype)


def _estimate_vjp_hbm_bytes(
    *,
    q: jax.Array,
    v: jax.Array,
    bias: jax.Array | None,
    mask: base.Mask,
    k_indices: Any,
    block_q: int,
    block_kv: int,
    block_b: int,
    d_qk_pad: int,
    d_out_pad: int,
    eff_group_size: int,
    eff_num_kv_heads: int,
    no_db_reduce: bool,
) -> tuple[int, int]:
  """Returns `(total_bytes, max_single_buf_bytes)` for batch chunking."""
  del mask, k_indices
  b_total = max(1, math.prod(q.shape[:-3]))
  orig_q_len, num_q_heads, _ = q.shape[-3:]
  orig_kv_len = v.shape[-3]
  el = max(2, common.elem_bytes(q.dtype))
  q_pad = common.align_up(
      orig_q_len * eff_group_size, max(block_q, common.NUM_LANES)
  )
  kv_pad = common.align_up(orig_kv_len, max(block_kv, common.NUM_LANES))
  q_buf = b_total * eff_num_kv_heads * q_pad * d_qk_pad * el
  k_buf = b_total * eff_num_kv_heads * kv_pad * d_qk_pad * el
  v_buf = b_total * eff_num_kv_heads * kv_pad * d_out_pad * el
  do_buf = b_total * eff_num_kv_heads * q_pad * d_out_pad * el
  stat_len = common.align_up(orig_q_len, common.NUM_LANES)
  stat_buf = 3 * b_total * num_q_heads * stat_len * 4
  bufs = [q_buf, q_buf, k_buf, k_buf, v_buf, v_buf, do_buf, stat_buf]
  if bias is not None and common.is_2d_aux(bias, eff_group_size):
    eff_bb = max(
        1, block_b if b_total % block_b == 0 else math.gcd(b_total, block_b)
    )
    b_bc = common.is_b_bcast(bias, b_total, 3)
    db_b = (b_total // eff_bb) if b_bc else b_total
    db_el = 2 if (no_db_reduce and jnp.dtype(bias.dtype) == jnp.bfloat16) else 4
    db_buf = db_b * eff_num_kv_heads * q_pad * kv_pad * db_el
    bufs.append(db_buf)
    if not b_bc:
      b_el = common.elem_bytes(bias.dtype)
      bufs.append(b_total * eff_num_kv_heads * q_pad * kv_pad * b_el)
  return sum(bufs), max(bufs)


def _needs_batch_reduce(
    x: jax.Array | None, batch_dims: tuple[int, ...], tail_rank: int = 3
) -> bool:
  """Returns True when `x` broadcasts across at least one batch axis."""
  if x is None or not batch_dims:
    return False
  full_rank = len(batch_dims) + tail_rank
  padded = (1,) * (full_rank - x.ndim) + x.shape
  return any(
      padded[ax] == 1 and batch_dim > 1
      for ax, batch_dim in enumerate(batch_dims)
  )


def _scan_vjp_batch_chunks(
    *,
    residuals: base.Residuals,
    out: jax.Array,
    dout: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array | None,
    mask: base.Mask,
    q_indices: jax.Array | None,
    k_indices: jax.Array | None,
    batch_dims: tuple[int, ...],
    b_total: int,
    b_chunk: int,
    num_chunks: int,
    pad_b: int,
    eff_bb: int,
    vjp_kwargs: dict[str, Any],
) -> base.DotProductAttentionGrads:
  """Runs `_flash_attention_vjp_core` over batch chunks via `lax.scan`."""

  def _fl(x: Any, tr: int, pad_val: float = 0.0) -> tuple[Any, bool]:
    return common.flatten_batch_leaf(x, batch_dims, tr, b_total, pad_b, pad_val)

  m_f, m_bc = _fl(residuals[0], 2, pad_val=jnp.inf)
  l_f, l_bc = _fl(residuals[1], 2, pad_val=1.0)
  swap_do = common.should_swap_seq_dim_to_minor(dout.shape[-3], dout.shape[-1])
  out_u, _ = common.flatten_batch_leaf(out, batch_dims, 3, b_total, 0)
  do_u, do_bc = common.flatten_batch_leaf(dout, batch_dims, 3, b_total, 0)
  if swap_do:
    out_d, do_f, sum_ax = jnp.swapaxes(out_u, 1, 3), jnp.swapaxes(do_u, 1, 3), 1
  else:
    out_d, do_f, sum_ax = out_u, do_u, -1
  do32, o32 = do_f.astype(jnp.float32), out_d.astype(jnp.float32)
  prod = jnp.where(do32 == 0.0, 0.0, do32 * o32)
  d_sum = jnp.sum(jnp.where(jnp.isfinite(prod), prod, 0.0), axis=sum_ax)
  d_f = d_sum if swap_do else jnp.swapaxes(d_sum, -2, -1)
  d_bc = d_f.shape[0] == 1 and b_total > 1
  if pad_b > 0 and not d_bc:
    d_f = jnp.pad(d_f, ((0, pad_b), (0, 0), (0, 0)))
  if pad_b > 0 and not do_bc:
    do_f = jnp.pad(do_f, ((0, pad_b), (0, 0), (0, 0), (0, 0)))

  q_f, q_bc = _fl(q, 3)
  k_f, k_bc = _fl(k, 3)
  v_f, v_bc = _fl(v, 3)
  b_f, b_bc = _fl(bias, 3)
  if pad_b > 0 and m_bc and (b_bc or k_bc or v_bc):
    m_f = jnp.concatenate(
        [
            jnp.broadcast_to(m_f, (b_total, *m_f.shape[1:])),
            jnp.full((pad_b, *m_f.shape[1:]), jnp.inf, dtype=m_f.dtype),
        ],
        axis=0,
    )
    m_bc = False
  qi_f, qi_bc = _fl(q_indices, 2)
  ki_f, ki_bc = _fl(k_indices, 2)
  mask_f = common.flatten_mask_for_batch_scan(mask, batch_dims, b_total, pad_b)
  keep_f32_grads = (
      _needs_batch_reduce(q, batch_dims),
      _needs_batch_reduce(k, batch_dims),
      _needs_batch_reduce(v, batch_dims),
      _needs_batch_reduce(bias, batch_dims),
  )

  z1 = jnp.zeros((1,), jnp.float32)
  init_dk = jnp.zeros(k_f.shape, jnp.float32) if k_bc else z1
  init_dv = jnp.zeros(v_f.shape, jnp.float32) if v_bc else z1
  init_db = (
      jnp.zeros(b_f.shape, jnp.float32) if (bias is not None and b_bc) else z1
  )

  swap_dq = common.should_swap_seq_dim_to_minor(q.shape[-3], q.shape[-1]) and (
      pad_b > 0 or math.prod(q.shape[:-3]) != b_total
  )
  swap_dk = (
      not k_bc
      and common.should_swap_seq_dim_to_minor(k.shape[-3], k.shape[-1])
      and (pad_b > 0 or math.prod(k.shape[:-3]) != b_total)
  )
  swap_dv = (
      not v_bc
      and common.should_swap_seq_dim_to_minor(v.shape[-3], v.shape[-1])
      and (pad_b > 0 or math.prod(v.shape[:-3]) != b_total)
  )

  def _step(carry, c_idx: jax.Array):
    dk_acc, dv_acc, db_acc = carry
    b0 = c_idx * b_chunk
    sl = lambda x, bc: common.slice_batch_leaf(x, bc, b0, b_chunk)
    do_c = sl(do_f, do_bc)
    if swap_do:
      do_c = jnp.swapaxes(do_c, 1, 3)
    gc = _flash_attention_vjp_core(
        residuals=(sl(m_f, m_bc), sl(l_f, l_bc)),
        out=None,
        dout=do_c,
        q=sl(q_f, q_bc),
        k=sl(k_f, k_bc),
        v=sl(v_f, v_bc),
        bias=sl(b_f, b_bc),
        mask=common.slice_mask_for_batch_scan(mask_f, b0, b_chunk),
        q_indices=sl(qi_f, qi_bc),
        k_indices=sl(ki_f, ki_bc),
        block_b=eff_bb,
        _d_precomputed=sl(d_f, d_bc),
        _keep_f32_grads=keep_f32_grads,
        **vjp_kwargs,
    )
    dq_c, dk_c, dv_c, db_c = gc["q"], gc["k"], gc["v"], gc.get("bias")
    dk_n = dk_acc + dk_c.astype(jnp.float32) if k_bc else dk_acc
    dv_n = dv_acc + dv_c.astype(jnp.float32) if v_bc else dv_acc
    db_n = (
        db_acc + db_c.astype(jnp.float32)
        if (bias is not None and b_bc and db_c is not None)
        else db_acc
    )
    return (dk_n, dv_n, db_n), (
        jnp.swapaxes(dq_c, 1, 3) if swap_dq else dq_c,
        None if k_bc else (jnp.swapaxes(dk_c, 1, 3) if swap_dk else dk_c),
        None if v_bc else (jnp.swapaxes(dv_c, 1, 3) if swap_dv else dv_c),
        None if (bias is None or b_bc) else db_c,
    )

  (dk_sum, dv_sum, db_sum), (dq_ch, dk_ch, dv_ch, db_ch) = lax.scan(
      _step,
      (init_dk, init_dv, init_db),
      jnp.arange(num_chunks, dtype=jnp.int32),
  )
  if swap_dq:
    dq_ch = jnp.swapaxes(dq_ch, -3, -1)
  dq_fin = _reduce_scanned_grad(
      dq_ch,
      b_total=b_total,
      batch_dims=batch_dims,
      orig_shape=q.shape,
      orig_dtype=jnp.dtype(q.dtype),
      tail_rank=3,
  )
  if k_bc:
    dk_fin = dk_sum.reshape(k.shape).astype(k.dtype)
  else:
    if swap_dk:
      dk_ch = jnp.swapaxes(dk_ch, -3, -1)
    dk_fin = _reduce_scanned_grad(
        dk_ch,
        b_total=b_total,
        batch_dims=batch_dims,
        orig_shape=k.shape,
        orig_dtype=jnp.dtype(k.dtype),
        tail_rank=3,
    )
  if v_bc:
    dv_fin = dv_sum.reshape(v.shape).astype(v.dtype)
  else:
    if swap_dv:
      dv_ch = jnp.swapaxes(dv_ch, -3, -1)
    dv_fin = _reduce_scanned_grad(
        dv_ch,
        b_total=b_total,
        batch_dims=batch_dims,
        orig_shape=v.shape,
        orig_dtype=jnp.dtype(v.dtype),
        tail_rank=3,
    )
  db_fin = None
  if bias is not None:
    if b_bc:
      db_fin = db_sum.reshape(bias.shape).astype(bias.dtype)
    else:
      db_fin = _reduce_scanned_grad(
          db_ch,
          b_total=b_total,
          batch_dims=batch_dims,
          orig_shape=bias.shape,
          orig_dtype=jnp.dtype(bias.dtype),
          tail_rank=3,
      )
  return base.DotProductAttentionGrads(
      q=dq_fin, k=dk_fin, v=dv_fin, bias=db_fin
  )


def _flash_attention_vjp_core(
    *,
    tpu_spec: common.TpuSpec,
    residuals: base.Residuals,
    out: jax.Array | None,
    dout: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    precision: tuple[base.CanonicalPrecision, base.CanonicalPrecision],
    logits_scale: float,
    bias: jax.Array | None,
    logits_soft_cap: float | None,
    mask: base.Mask,
    q_indices: jax.Array | None,
    k_indices: jax.Array | None,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    block_b: int,
    q_layout: common.QKVLayout,
    k_layout: common.QKVLayout,
    v_layout: common.QKVLayout,
    use_experimental_scheduler: bool,
    use_base2_exp: bool = True,
    _d_precomputed: jax.Array | None = None,
    _keep_f32_grads: tuple[bool, bool, bool, bool] = (
        False,
        False,
        False,
        False,
    ),
) -> base.DotProductAttentionGrads:
  """Core single-launch Pallas Mosaic TPU FlashAttention VJP."""
  keep_dq_f32, keep_dk_f32, keep_dv_f32, keep_db_f32 = _keep_f32_grads
  batch_dims = q.shape[:-3]
  b_total = max(1, math.prod(batch_dims))
  orig_q_len, num_q_heads, orig_d_qk = q.shape[-3:]
  orig_kv_len, num_kv_heads, orig_d_out = v.shape[-3:]
  group_size = num_q_heads // num_kv_heads

  fold_gqa = can_fold_vjp_gqa(
      q.shape, v.shape, bias=bias, mask=mask, k_indices=k_indices
  )
  if fold_gqa:
    eff_group_size, eff_h = group_size, num_kv_heads
    k_use, v_use = k, v
  else:
    eff_group_size, eff_h = 1, num_q_heads
    k_use = common.repeat_kv_heads(k, group_size)
    v_use = common.repeat_kv_heads(v, group_size)

  folded_q_len = orig_q_len * eff_group_size
  qk_dot_spec = common.resolve_dot_spec(q.dtype, k.dtype, precision[0])
  pv_dot_spec = common.resolve_dot_spec(v.dtype, v.dtype, precision[1])
  dq_dtype, dk_dtype, dv_dtype = (
      jnp.dtype(q.dtype),
      jnp.dtype(k.dtype),
      jnp.dtype(v.dtype),
  )
  need_post_head_sum = (not fold_gqa) and (group_size > 1)
  dk_hbm_dtype = (
      jnp.dtype(jnp.float32)
      if (need_post_head_sum or keep_dk_f32)
      else dk_dtype
  )
  dv_hbm_dtype = (
      jnp.dtype(jnp.float32)
      if (need_post_head_sum or keep_dv_f32)
      else dv_dtype
  )

  q_layout, k_layout, v_layout, d_qk_pad, d_out_pad = (
      common.resolve_vjp_layouts_and_d_pad(
          orig_d_qk=orig_d_qk,
          orig_d_out=orig_d_out,
          eff_group_size=eff_group_size,
          q_layout=q_layout,
          k_layout=k_layout,
          v_layout=v_layout,
          tpu_spec=tpu_spec,
      )
  )
  do_layout = v_layout

  has_2d_bias = common.is_2d_aux(bias, eff_group_size)
  has_1d_bias = bias is not None and not has_2d_bias
  bias_bytes = 4 if bias is None else common.elem_bytes(bias.dtype)
  has_2d_mask = common.is_2d_aux(mask.bool_mask, eff_group_size)
  bias_b_bcast = has_2d_bias and common.is_b_bcast(bias, b_total, 3)

  q_b, k_b, v_b, do_b = (common.elem_bytes(x.dtype) for x in (q, k, v, dout))
  bq, bkv, bkv_c, bb = clamp_vjp_tiling(
      bq=block_q,
      bkv=block_kv,
      bkv_c=block_kv_compute,
      block_b=block_b,
      b_total=b_total,
      folded_q_len=folded_q_len,
      orig_kv_len=orig_kv_len,
      d_qk_pad=d_qk_pad,
      d_out_pad=d_out_pad,
      q_bytes=q_b,
      k_bytes=k_b,
      v_bytes=v_b,
      do_bytes=do_b,
      has_2d_bias=has_2d_bias,
      bias_bytes=bias_bytes,
      has_1d_bias=has_1d_bias,
      has_2d_mask=has_2d_mask,
      vmem_bytes=tpu_spec.vmem_bytes,
      bias_b_bcast=bias_b_bcast,
  )

  q_pad = common.align_up(folded_q_len, bq)
  kv_pad = common.align_up(orig_kv_len, bkv)
  num_q_blocks = q_pad // bq
  num_kv_blocks = kv_pad // bkv
  num_b_groups = b_total // bb

  mask_preps = common.prepare_mask_and_bounds(
      bias=bias,
      mask=mask,
      q_indices=q_indices,
      k_indices=k_indices,
      batch_dims=batch_dims,
      orig_q_len=orig_q_len,
      folded_q_len=folded_q_len,
      orig_kv_len=orig_kv_len,
      q_pad=q_pad,
      kv_pad=kv_pad,
      eff_num_kv_heads=eff_h,
      eff_group_size=eff_group_size,
  )

  use_base2_exp = use_base2_exp and dq_dtype == jnp.bfloat16
  use_kvq = (
      logits_soft_cap is None
      and not mask_preps.has_win
      and mask_preps.has_no_aux_or_bounds()
  )
  q_elems = b_total * orig_q_len * num_q_heads * orig_d_qk
  prescale_q_hbm = (
      tpu_spec.generation >= 6
      and (orig_kv_len >= 2048 or not mask_preps.has_causal)
      and q_elems <= 128 * 1024 * 1024
      and use_kvq
      and logits_scale != 1.0
      and 1e-4 <= abs(logits_scale) <= 0.5
      and qk_dot_spec.operand_dtype == jnp.bfloat16
  )

  prescale_q_hbm_log2e = (
      prescale_q_hbm and orig_kv_len >= 2048 and use_base2_exp
  )
  if prescale_q_hbm_log2e:
    q_hbm_scale = float(logits_scale * common.LOG2E)
  elif prescale_q_hbm:
    q_hbm_scale = float(logits_scale)
  else:
    q_hbm_scale = None

  q_prep = common.prepare_qkv(
      q,
      name="q",
      target_batch_dims=batch_dims,
      seq_pad=q_pad,
      num_kv_heads=eff_h,
      group_size=eff_group_size,
      is_q=True,
      requested_layout=q_layout,
      dot_spec=qk_dot_spec,
      tpu_spec=tpu_spec,
      min_d_pad=d_qk_pad,
      prescale=q_hbm_scale,
      allow_bf16_prescale=not prescale_q_hbm_log2e,
  )
  k_prep = common.prepare_qkv(
      k_use,
      name="k",
      target_batch_dims=batch_dims,
      seq_pad=kv_pad,
      num_kv_heads=eff_h,
      group_size=eff_group_size,
      is_q=False,
      requested_layout=k_layout,
      dot_spec=qk_dot_spec,
      tpu_spec=tpu_spec,
      min_d_pad=d_qk_pad,
  )
  v_prep = common.prepare_qkv(
      v_use,
      name="v",
      target_batch_dims=batch_dims,
      seq_pad=kv_pad,
      num_kv_heads=eff_h,
      group_size=eff_group_size,
      is_q=False,
      requested_layout=v_layout,
      dot_spec=pv_dot_spec,
      tpu_spec=tpu_spec,
      min_d_pad=d_out_pad,
  )
  do_prep = common.prepare_qkv(
      dout,
      name="dout",
      target_batch_dims=batch_dims,
      seq_pad=q_pad,
      num_kv_heads=eff_h,
      group_size=eff_group_size,
      is_q=True,
      requested_layout=do_layout,
      dot_spec=pv_dot_spec,
      tpu_spec=tpu_spec,
      min_d_pad=d_out_pad,
  )

  # Precompute `d_i = sum_d(dout * out)` and pack `(m/lse, l, d)`.
  m_raw, l_raw = residuals
  stat_kw = dict(
      b_total=b_total,
      eff_num_kv_heads=eff_h,
      orig_q_len=orig_q_len,
      eff_group_size=eff_group_size,
      q_pad=q_pad,
  )
  fuse_lse = use_kvq and (
      dq_dtype == jnp.bfloat16 or tpu_spec.generation >= 6
  )
  if fuse_lse:
    m_bht = m_raw.reshape(b_total, num_q_heads, orig_q_len).astype(jnp.float32)
    l_bht = l_raw.reshape(b_total, num_q_heads, orig_q_len).astype(jnp.float32)
    valid_stat = (l_bht > 0.0) & jnp.isfinite(l_bht) & jnp.isfinite(m_bht)
    l_safe = jnp.where(valid_stat, l_bht, 1.0)
    m_safe = jnp.where(valid_stat, m_bht, 0.0)
    lse_valid = (
        m_safe * common.LOG2E + jnp.log2(l_safe)
        if use_base2_exp
        else m_safe + jnp.log(l_safe)
    )
    lse_bht = jnp.where(valid_stat, lse_valid, 1e30)
    m_4d = _prepare_row_stat_4d(lse_bht, pad_value=1e30, **stat_kw)
    l_4d: jax.Array | None = None
  else:
    m_4d = _prepare_row_stat_4d(
        m_raw.reshape(b_total, num_q_heads, orig_q_len),
        pad_value=common.MASK_VALUE,
        **stat_kw,
    )
    l_4d = _prepare_row_stat_4d(
        l_raw.reshape(b_total, num_q_heads, orig_q_len),
        pad_value=0.0,
        **stat_kw,
    )
    if use_kvq:
      m_4d = jnp.where(jnp.isneginf(m_4d), common.MASK_VALUE, m_4d)
      if use_base2_exp:
        m_4d = m_4d * common.LOG2E
      l_4d = jnp.where(l_4d > 0.0, 1.0 / l_4d, 0.0)
  # Precompute `d_i` on gen 6+ `>= 512x512` single-KV tiles to avoid holding
  # `p_pre` and `dp` live together; keep `recompute_d` when `bias` is present
  # so `sum_j P * (dP - D)` cancels in f32 for reduced `dbias`.
  recompute_d = (
      num_kv_blocks == 1
      and bkv == bkv_c
      and (
          tpu_spec.generation < 6
          or mask_preps.bias is not None
          or bq * bkv_c < 512 * 512
      )
  )
  if recompute_d:
    d_4d: jax.Array | None = None
  else:
    if _d_precomputed is not None:
      with common.shape_lib.upcast_broadcast():
        d_bht = jnp.broadcast_to(
            _d_precomputed, (b_total, num_q_heads, orig_q_len)
        ).astype(jnp.float32)
    else:
      assert out is not None
      do32, o32 = dout.astype(jnp.float32), out.astype(jnp.float32)
      prod = jnp.where(do32 == 0.0, 0.0, do32 * o32)
      d_btq = jnp.sum(jnp.where(jnp.isfinite(prod), prod, 0.0), axis=-1)
      d_bht = jnp.swapaxes(
          d_btq.reshape(b_total, orig_q_len, num_q_heads), 1, 2
      )
    d_4d = _prepare_row_stat_4d(d_bht, pad_value=0.0, **stat_kw)

  # Choose matrix dbias storage dtype and validate HBM/DMA limits.
  bcast_mat_db = (
      mask_preps.bias is not None
      and mask_preps.bias.mode == "matrix"
      and mask_preps.bias.b_bcast
  )
  db_b_dim = num_b_groups if bcast_mat_db else b_total
  orig_b_dtype = (
      jnp.dtype(bias.dtype) if bias is not None else jnp.dtype(jnp.float32)
  )
  full_b_rank = len(batch_dims) + 3
  pad_b_shape = (
      (1,) * (full_b_rank - len(bias.shape)) + bias.shape
      if bias is not None
      else ()
  )
  no_db_reduce = (
      not keep_db_f32
      and bias is not None
      and pad_b_shape == (
          *batch_dims,
          num_q_heads,
          orig_q_len,
          orig_kv_len,
      )
  )
  mat_db_hbm_dtype = (
      jnp.dtype(jnp.bfloat16)
      if (
          mask_preps.bias is not None
          and mask_preps.bias.mode == "matrix"
          and orig_b_dtype == jnp.bfloat16
          and no_db_reduce
      )
      else jnp.dtype(jnp.float32)
  )
  vmap_f = common.outer_vmap_factor(
      (q, k, v, dout, bias, mask, q_indices, k_indices)
  )
  dma_cap = max(1, ((1 << 32) - (1 << 20)) // max(1, vmap_f))
  if mask_preps.bias is not None and mask_preps.bias.mode == "matrix":
    raw_db_bytes = (
        db_b_dim * eff_h * q_pad * kv_pad * common.elem_bytes(mat_db_hbm_dtype)
    )
    if raw_db_bytes > dma_cap:
      raise NotImplementedError(
          "Matrix `dbias` buffer exceeds Mosaic TPU DMA/HBM limit."
      )

  is_single_tile = num_q_blocks == 1 and num_kv_blocks == 1
  if is_single_tile:
    use_dq_ring = False
    dq_part_hbm_dtype = jnp.dtype(jnp.float32) if keep_dq_f32 else dq_dtype
  else:
    if num_kv_blocks == 1 and not keep_dq_f32:
      dq_part_hbm_dtype = dq_dtype
    else:
      dq_part_hbm_dtype = jnp.dtype(jnp.float32)
    dq_part_bytes = (
        vmap_f
        * num_kv_blocks
        * b_total
        * eff_h
        * q_pad
        * d_qk_pad
        * common.elem_bytes(dq_part_hbm_dtype)
    )
    dq_part_cap = min(2560 * 1024 * 1024, int(tpu_spec.hbm_bytes * 0.16))
    k_mult = num_kv_blocks * (
        common.elem_bytes(dq_part_hbm_dtype) // common.elem_bytes(dq_dtype)
    )
    max_k_mult = 4
    use_dq_ring = (
        vmap_f == 1
        and num_kv_blocks > 1
        and (k_mult > max_k_mult or dq_part_bytes > dq_part_cap)
    )
    if use_dq_ring:
      dq_part_hbm_dtype = jnp.dtype(jnp.float32)

  vmem_est = estimate_vjp_vmem_bytes(
      bq=bq,
      bkv=bkv,
      bkv_c=bkv_c,
      block_b=bb,
      d_qk_pad=d_qk_pad,
      d_out_pad=d_out_pad,
      q_bytes=q_b,
      k_bytes=k_b,
      v_bytes=v_b,
      do_bytes=do_b,
      has_2d_bias=has_2d_bias,
      bias_bytes=bias_bytes,
      has_1d_bias=has_1d_bias,
      has_2d_mask=has_2d_mask,
      bias_b_bcast=bcast_mat_db,
      single_tile=is_single_tile,
      dq_ring=use_dq_ring,
  )
  sm = common.QKVLayout.SEQ_MINOR
  q_sm = q_prep.layout == sm
  k_sm = k_prep.layout == sm
  v_sm = v_prep.layout == sm
  plan = _BwdPlan(
      tpu_spec=tpu_spec,
      vmem_est=vmem_est,
      q_prep=q_prep,
      k_prep=k_prep,
      v_prep=v_prep,
      do_prep=do_prep,
      m_4d=m_4d,
      l_4d=l_4d,
      d_4d=d_4d,
      use_kvq=use_kvq,
      mask_preps=mask_preps,
      mask=mask,
      q_indices=q_indices,
      k_indices=k_indices,
      b_total=b_total,
      bb=bb,
      eff_num_kv_heads=eff_h,
      bq=bq,
      bkv=bkv,
      bkv_c=bkv_c,
      q_pad=q_pad,
      kv_pad=kv_pad,
      orig_q_len=orig_q_len,
      folded_q_len=folded_q_len,
      orig_kv_len=orig_kv_len,
      eff_group_size=eff_group_size,
      qk_dot_spec=qk_dot_spec,
      pv_dot_spec=pv_dot_spec,
      logits_scale=logits_scale,
      logits_soft_cap=logits_soft_cap,
      use_base2_exp=use_base2_exp,
      use_experimental_scheduler=use_experimental_scheduler,
      dq_part_hbm_dtype=dq_part_hbm_dtype,
      dk_hbm_dtype=dk_hbm_dtype,
      dv_hbm_dtype=dv_hbm_dtype,
      mat_db_hbm_dtype=mat_db_hbm_dtype,
      dq_ring=use_dq_ring,
      q_prescaled_hbm=prescale_q_hbm and q_prep.scale is None,
      q_prescaled_log2e=prescale_q_hbm_log2e and q_prep.scale is None,
  )
  dq_4d, dk_4d, dv_4d, db_raw = _run_bwd_fused(plan)

  dbias_final = (
      _postprocess_dbias(
          db_raw,
          mode=mask_preps.bias.mode,
          orig_bias_shape=bias.shape,
          orig_bias_dtype=(
              jnp.dtype(jnp.float32) if keep_db_f32 else orig_b_dtype
          ),
          batch_dims=batch_dims,
          b_cur=db_b_dim if bcast_mat_db else b_total,
          eff_num_kv_heads=eff_h,
          num_q_heads=num_q_heads,
          orig_q_len=orig_q_len,
          orig_kv_len=orig_kv_len,
          eff_group_size=eff_group_size,
          b_bcast_reduced=bcast_mat_db,
      )
      if (
          bias is not None
          and mask_preps.bias is not None
          and db_raw is not None
      )
      else None
  )

  # Unpad and unfold `dq`, `dk`, `dv` back to `(*B, T, H, D)`.
  if eff_group_size > 1:
    dq_5d = dq_4d[:, :, :folded_q_len, :orig_d_qk].reshape(
        b_total, eff_h, orig_q_len, eff_group_size, orig_d_qk
    )
    dq_out = jnp.transpose(dq_5d, (0, 2, 1, 3, 4)).reshape(
        *batch_dims, orig_q_len, num_q_heads, orig_d_qk
    )
  elif q_sm:
    dq_out = jnp.transpose(
        dq_4d[:, :, :orig_d_qk, :folded_q_len], (0, 3, 1, 2)
    ).reshape(*batch_dims, orig_q_len, num_q_heads, orig_d_qk)
  else:
    dq_out = jnp.swapaxes(dq_4d[:, :, :folded_q_len, :orig_d_qk], 1, 2).reshape(
        *batch_dims, orig_q_len, num_q_heads, orig_d_qk
    )
  dq_target = jnp.dtype(jnp.float32) if keep_dq_f32 else dq_dtype
  if dq_out.dtype != dq_target:
    dq_out = dq_out.astype(dq_target)

  dk_trim = (
      jnp.transpose(dk_4d[:, :, :orig_d_qk, :orig_kv_len], (0, 3, 1, 2))
      if k_sm
      else jnp.swapaxes(dk_4d[:, :, :orig_kv_len, :orig_d_qk], 1, 2)
  )
  dv_trim = (
      jnp.transpose(dv_4d[:, :, :orig_d_out, :orig_kv_len], (0, 3, 1, 2))
      if v_sm
      else jnp.swapaxes(dv_4d[:, :, :orig_kv_len, :orig_d_out], 1, 2)
  )
  dk_target = jnp.dtype(jnp.float32) if keep_dk_f32 else dk_dtype
  dv_target = jnp.dtype(jnp.float32) if keep_dv_f32 else dv_dtype
  if need_post_head_sum:
    dk_out = jnp.sum(
        dk_trim.reshape(
            *batch_dims, orig_kv_len, num_kv_heads, group_size, orig_d_qk
        ),
        axis=-2,
    ).astype(dk_target)
    dv_out = jnp.sum(
        dv_trim.reshape(
            *batch_dims, orig_kv_len, num_kv_heads, group_size, orig_d_out
        ),
        axis=-2,
    ).astype(dv_target)
  else:
    dk_out = dk_trim.reshape(*batch_dims, orig_kv_len, num_kv_heads, orig_d_qk)
    dv_out = dv_trim.reshape(*batch_dims, orig_kv_len, num_kv_heads, orig_d_out)
    if dk_out.dtype != dk_target:
      dk_out = dk_out.astype(dk_target)
    if dv_out.dtype != dv_target:
      dv_out = dv_out.astype(dv_target)

  return base.DotProductAttentionGrads(
      q=dq_out, k=dk_out, v=dv_out, bias=dbias_final
  )


def flash_attention_vjp(
    *,
    residuals: base.Residuals,
    out: jax.Array,
    dout: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    precision: tuple[base.CanonicalPrecision, base.CanonicalPrecision],
    logits_scale: float,
    bias: jax.Array | None,
    logits_soft_cap: float | None,
    mask: base.Mask,
    q_indices: jax.Array | None,
    k_indices: jax.Array | None,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    block_b: int,
    q_layout: common.QKVLayout = common.QKVLayout.HEAD_DIM_MINOR,
    k_layout: common.QKVLayout = common.QKVLayout.HEAD_DIM_MINOR,
    v_layout: common.QKVLayout = common.QKVLayout.HEAD_DIM_MINOR,
    use_experimental_scheduler: bool = False,
    use_base2_exp: bool = True,
) -> base.DotProductAttentionGrads:
  """Executes native Pallas Mosaic TPU FlashAttention VJP."""
  tpu_spec = common.get_tpu_spec()
  batch_dims = q.shape[:-3]
  b_total = max(1, math.prod(batch_dims))
  orig_q_len, num_q_heads, orig_d_qk = q.shape[-3:]
  orig_kv_len, num_kv_heads, orig_d_out = v.shape[-3:]
  group_size = num_q_heads // num_kv_heads
  vmap_f = common.outer_vmap_factor(
      (q, k, v, dout, bias, mask, q_indices, k_indices)
  )

  vjp_kwargs = dict(
      tpu_spec=tpu_spec,
      precision=precision,
      logits_scale=logits_scale,
      logits_soft_cap=logits_soft_cap,
      block_q=block_q,
      block_kv=block_kv,
      block_kv_compute=block_kv_compute,
      q_layout=q_layout,
      k_layout=k_layout,
      v_layout=v_layout,
      use_experimental_scheduler=use_experimental_scheduler,
      use_base2_exp=use_base2_exp,
  )

  if b_total > 1:
    fold_gqa = can_fold_vjp_gqa(
        q.shape, v.shape, bias=bias, mask=mask, k_indices=k_indices
    )
    eff_g = group_size if fold_gqa else 1
    eff_h = num_kv_heads if fold_gqa else num_q_heads
    _, _, _, d_qk_pad, d_out_pad = common.resolve_vjp_layouts_and_d_pad(
        orig_d_qk=orig_d_qk,
        orig_d_out=orig_d_out,
        eff_group_size=eff_g,
        q_layout=q_layout,
        k_layout=k_layout,
        v_layout=v_layout,
        tpu_spec=tpu_spec,
    )
    full_rank = len(batch_dims) + 3
    no_db_reduce = bias is not None and (
        (1,) * (full_rank - len(bias.shape)) + bias.shape
    ) == (*batch_dims, num_q_heads, orig_q_len, orig_kv_len)
    has_2d_b = common.is_2d_aux(bias, eff_g)
    has_1d_b = bias is not None and not has_2d_b
    has_2d_m = common.is_2d_aux(mask.bool_mask, eff_g)
    b_bc = common.is_b_bcast(bias, b_total, 3)
    q_b, k_b, v_b, do_b = (common.elem_bytes(x.dtype) for x in (q, k, v, dout))
    bq_c, bkv_c_out, _, bb_c = clamp_vjp_tiling(
        bq=block_q,
        bkv=block_kv,
        bkv_c=block_kv_compute,
        block_b=block_b,
        b_total=b_total,
        folded_q_len=orig_q_len * eff_g,
        orig_kv_len=orig_kv_len,
        d_qk_pad=d_qk_pad,
        d_out_pad=d_out_pad,
        q_bytes=q_b,
        k_bytes=k_b,
        v_bytes=v_b,
        do_bytes=do_b,
        has_2d_bias=has_2d_b,
        bias_bytes=4 if bias is None else common.elem_bytes(bias.dtype),
        has_1d_bias=has_1d_b,
        bias_b_bcast=b_bc and has_2d_b,
        has_2d_mask=has_2d_m,
        vmem_bytes=tpu_spec.vmem_bytes,
    )
    raw_tot, raw_max = _estimate_vjp_hbm_bytes(
        q=q,
        v=v,
        bias=bias,
        mask=mask,
        k_indices=k_indices,
        block_q=bq_c,
        block_kv=bkv_c_out,
        block_b=bb_c,
        d_qk_pad=d_qk_pad,
        d_out_pad=d_out_pad,
        eff_group_size=eff_g,
        eff_num_kv_heads=eff_h,
        no_db_reduce=no_db_reduce,
    )
    if tpu_spec.hbm_bytes >= 64 * 1024**3 and bias is None:
      scan_cap, chunk_budget = 32 * 1024**3, 8 * 1024**3
    elif tpu_spec.hbm_bytes <= 18 * 1024**3:
      scan_cap = 3 * 1024**3 if bias is not None else 6 * 1024**3
      chunk_budget = 512 * 1024**2
    else:
      scan_cap, chunk_budget = 8 * 1024**3, 1024 * 1024**2
    dma_limit = (1 << 32) - (1 << 20)
    plan = common.choose_batch_chunk(
        b_total=b_total,
        block_b=bb_c,
        est_bytes=vmap_f * raw_tot,
        max_buf_bytes=vmap_f * raw_max,
        scan_cap=scan_cap,
        chunk_budget=chunk_budget,
        dma_limit=dma_limit,
    )
    if plan is not None:
      b_chunk, num_chunks, pad_b, eff_bb = plan
      return _scan_vjp_batch_chunks(
          residuals=residuals,
          out=out,
          dout=dout,
          q=q,
          k=k,
          v=v,
          bias=bias,
          mask=mask,
          q_indices=q_indices,
          k_indices=k_indices,
          batch_dims=batch_dims,
          b_total=b_total,
          b_chunk=b_chunk,
          num_chunks=num_chunks,
          pad_b=pad_b,
          eff_bb=eff_bb,
          vjp_kwargs=vjp_kwargs,
      )

  return _flash_attention_vjp_core(
      residuals=residuals,
      out=out,
      dout=dout,
      q=q,
      k=k,
      v=v,
      bias=bias,
      mask=mask,
      q_indices=q_indices,
      k_indices=k_indices,
      block_b=block_b,
      **vjp_kwargs,
  )
