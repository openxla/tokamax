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
"""Native Pallas Mosaic TPU forward FlashAttention kernel."""

import math
from typing import Any

import jax
from jax import lax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.attention import base
from tokamax._src.ops.attention import pallas_mosaic_tpu_common as common


def estimate_fwd_vmem_bytes(
    *,
    bq: int,
    bkv: int,
    block_b: int,
    num_stages: int = 2,
    d_qk_pad: int,
    d_out_pad: int,
    q_bytes: int,
    k_bytes: int,
    v_bytes: int,
    out_bytes: int,
    has_2d_bias: bool,
    has_2d_mask: bool,
    bias_bytes: int = 4,
    q_b_bcast: bool = False,
    k_b_bcast: bool = False,
    v_b_bcast: bool = False,
    bias_b_bcast: bool = False,
    mask_b_bcast: bool = False,
    has_q_scale: bool = False,
    has_k_scale: bool = False,
    has_v_scale: bool = False,
    return_residuals: bool = False,
    has_scratch: bool = True,
    bkv_c: int | None = None,
) -> int:
  """Conservatively estimates peak VMEM bytes for a forward tile config."""
  buf = 1 if num_stages <= 1 else 2
  bb_q = 1 if q_b_bcast else block_b
  bb_k = 1 if k_b_bcast else block_b
  bb_v = 1 if v_b_bcast else block_b
  bb_bias = 1 if bias_b_bcast else block_b
  bb_mask = 1 if mask_b_bcast else block_b

  total = (
      buf * bb_q * bq * d_qk_pad * q_bytes
      + buf * bb_k * bkv * d_qk_pad * k_bytes
      + buf * bb_v * bkv * d_out_pad * v_bytes
      + buf * block_b * bq * d_out_pad * out_bytes
  )
  if return_residuals:
    total += buf * block_b * common.NUM_SUBLANES * bq * 4
  if has_q_scale:
    total += buf * bb_q * bq * d_qk_pad * 4
  if has_k_scale:
    total += buf * bb_k * bkv * d_qk_pad * 4
  if has_v_scale:
    total += buf * bb_v * bkv * d_out_pad * 4
  if has_2d_bias:
    total += buf * bb_bias * bq * bkv * bias_bytes
  if has_2d_mask:
    total += buf * bb_mask * bq * bkv
  if has_scratch:
    total += block_b * bq * (d_out_pad + 2 * common.NUM_LANES) * 4

  eff_bkv_c = bkv if bkv_c is None else min(bkv, bkv_c)
  live_vreg_bytes = block_b * 3 * bq * eff_bkv_c * 4
  return total + max(0, live_vreg_bytes - 3 * 1024 * 1024) + 256 * 1024


def _qkv_val_bytes(x: Any, dot_spec: common.DotSpec) -> int:
  if common.is_quantized(x):
    return 1
  if jnp.dtype(x.dtype) == jnp.float32 and (
      dot_spec.operand_dtype != jnp.bfloat16
  ):
    return 4
  return 2


def clamp_fwd_tiling(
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
    out_bytes: int,
    has_2d_bias: bool,
    has_2d_mask: bool,
    bias_bytes: int,
    q_b_bcast: bool = False,
    k_b_bcast: bool = False,
    v_b_bcast: bool = False,
    bias_b_bcast: bool = False,
    mask_b_bcast: bool = False,
    has_q_scale: bool = False,
    has_k_scale: bool = False,
    has_v_scale: bool = False,
    return_residuals: bool = False,
    tpu_spec: common.TpuSpec,
) -> tuple[int, int, int, int, int]:
  """Clamps `(bq, bkv, bkv_c, block_b, eff_stages)` to sequence & VMEM."""
  budget = int(tpu_spec.vmem_bytes * 0.78)

  def _fits(c_bq: int, c_bkv: int, c_bkvc: int, c_bb: int, c_st: int) -> bool:
    has_scr = (
        orig_kv_len > c_bkv
        or c_bkvc < c_bkv
        or (tpu_spec.generation < 6 and c_bq * c_bkvc >= 1024 * 1024)
    )
    return (
        estimate_fwd_vmem_bytes(
            bq=c_bq,
            bkv=c_bkv,
            bkv_c=c_bkvc,
            block_b=c_bb,
            num_stages=c_st,
            d_qk_pad=d_qk_pad,
            d_out_pad=d_out_pad,
            q_bytes=q_bytes,
            k_bytes=k_bytes,
            v_bytes=v_bytes,
            out_bytes=out_bytes,
            has_2d_bias=has_2d_bias,
            has_2d_mask=has_2d_mask,
            bias_bytes=bias_bytes,
            q_b_bcast=q_b_bcast,
            k_b_bcast=k_b_bcast,
            v_b_bcast=v_b_bcast,
            bias_b_bcast=bias_b_bcast,
            mask_b_bcast=mask_b_bcast,
            has_q_scale=has_q_scale,
            has_k_scale=has_k_scale,
            has_v_scale=has_v_scale,
            return_residuals=return_residuals,
            has_scratch=has_scr,
        )
        <= budget
    )

  return common.clamp_tiling(
      bq=bq,
      bkv=bkv,
      bkv_c=bkv_c,
      block_b=block_b,
      b_total=b_total,
      folded_q_len=folded_q_len,
      orig_kv_len=orig_kv_len,
      max_d=max(d_qk_pad, d_out_pad),
      vmem_bytes=tpu_spec.vmem_bytes,
      fits_fn=_fits,
      is_vjp=False,
      keep_512_long=True,
  )


def _estimate_fwd_hbm_bytes(
    *,
    q: Any,
    k: Any,
    v: Any,
    bias: jax.Array | None,
    mask: base.Mask,
    b_total: int,
    eff_h_q: int,
    num_kv_heads: int,
    eff_group_size: int,
    q_pad: int,
    kv_pad: int,
    d_qk_pad: int,
    d_out_pad: int,
    q_bytes: int,
    k_bytes: int,
    v_bytes: int,
    out_bytes: int,
    return_residuals: bool,
) -> tuple[int, int]:
  """Returns `(total_working_bytes, max_single_buf_bytes)` for chunking."""
  q_buf = (
      0
      if common.is_b_bcast(q, b_total, 3)
      else b_total * eff_h_q * q_pad * d_qk_pad * q_bytes
  )
  k_buf = (
      0
      if common.is_b_bcast(k, b_total, 3)
      else b_total * num_kv_heads * kv_pad * d_qk_pad * k_bytes
  )
  v_buf = (
      0
      if common.is_b_bcast(v, b_total, 3)
      else b_total * num_kv_heads * kv_pad * d_out_pad * v_bytes
  )
  out_buf = b_total * eff_h_q * q_pad * d_out_pad * out_bytes
  res_buf = (
      b_total * eff_h_q * common.NUM_SUBLANES * q_pad * 4
      if return_residuals
      else 0
  )
  bufs = [q_buf, k_buf, v_buf, out_buf, res_buf]
  for aux, is_i8 in ((bias, False), (mask.bool_mask, True)):
    if aux is None or common.is_b_bcast(aux, b_total, 3):
      continue
    h_dim = aux.shape[-3] if aux.ndim >= 3 else 1
    h_a = 1 if h_dim == 1 else eff_h_q
    el_a = 1 if is_i8 else common.elem_bytes(aux.dtype)
    if common.is_2d_aux(aux, eff_group_size):
      bufs.append(b_total * h_a * q_pad * kv_pad * el_a)
    else:
      bufs.append(
          b_total * h_a * common.NUM_SUBLANES * max(q_pad, kv_pad) * el_a
      )
  return sum(bufs), max(bufs)


def _scan_fwd_batch_chunks(
    *,
    q: Any,
    k: Any,
    v: Any,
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
    orig_q_len: int,
    num_q_heads: int,
    orig_d_out: int,
    return_residuals: bool,
    fwd_kwargs: dict[str, Any],
) -> tuple[jax.Array, base.Residuals | None]:
  """Runs `flash_attention_fwd` over batch chunks via `lax.scan`."""

  def _fl(x: Any, tr: int) -> tuple[Any, bool]:
    return common.flatten_batch_leaf(x, batch_dims, tr, b_total, pad_b)

  q_f = _fl(q, 3)
  k_f = _fl(k, 3)
  v_f = _fl(v, 3)
  b_f = _fl(bias, 3)
  qi_f = _fl(q_indices, 2)
  ki_f = _fl(k_indices, 2)
  mask_f = common.flatten_mask_for_batch_scan(mask, batch_dims, b_total, pad_b)
  swap_d_t = common.should_swap_seq_dim_to_minor(orig_q_len, orig_d_out)

  def _step(_, c_idx: jax.Array):
    b0 = c_idx * b_chunk
    sl = lambda pair: common.slice_batch_leaf(pair[0], pair[1], b0, b_chunk)
    o_c, res_c = flash_attention_fwd(
        sl(q_f),
        sl(k_f),
        sl(v_f),
        bias=sl(b_f),
        mask=common.slice_mask_for_batch_scan(mask_f, b0, b_chunk),
        q_indices=sl(qi_f),
        k_indices=sl(ki_f),
        block_b=eff_bb,
        return_residuals=return_residuals,
        _allow_batch_scan=False,
        **fwd_kwargs,
    )
    return None, (jnp.swapaxes(o_c, 1, 3) if swap_d_t else o_c, res_c)

  _, (o_chunks, res_chunks) = lax.scan(
      _step, None, jnp.arange(num_chunks, dtype=jnp.int32)
  )
  b_pad = num_chunks * b_chunk
  if swap_d_t:
    o_flat = o_chunks.reshape(b_pad, orig_d_out, num_q_heads, orig_q_len)
    if pad_b > 0:
      o_flat = o_flat[:b_total]
    o_flat = jnp.swapaxes(o_flat, 1, 3)
  else:
    o_flat = o_chunks.reshape(b_pad, orig_q_len, num_q_heads, orig_d_out)
    if pad_b > 0:
      o_flat = o_flat[:b_total]
  out_full = o_flat.reshape(*batch_dims, orig_q_len, num_q_heads, orig_d_out)
  if not return_residuals:
    return out_full, None
  assert res_chunks is not None
  m_flat = res_chunks[0].reshape(b_pad, num_q_heads, orig_q_len)[:b_total]
  l_flat = res_chunks[1].reshape(b_pad, num_q_heads, orig_q_len)[:b_total]
  return out_full, (
      m_flat.reshape(*batch_dims, num_q_heads, orig_q_len),
      l_flat.reshape(*batch_dims, num_q_heads, orig_q_len),
  )


def _build_fwd_schedule(
    *,
    tpu_spec: common.TpuSpec,
    mask: base.Mask,
    mask_preps: common.MaskPreps,
    q_indices: jax.Array | None,
    k_indices: jax.Array | None,
    out_dtype: jnp.dtype,
    num_b_groups: int,
    bb: int,
    eff_num_kv_heads: int,
    num_q_blocks: int,
    num_kv_blocks: int,
    bq: int,
    bkv: int,
    orig_q_len: int,
    orig_kv_len: int,
    eff_group_size: int,
) -> tuple[
    str,
    common.StaticTileSchedule | None,
    jax.Array | None,
    Any,
    tuple[Any, ...],
    Any,
]:
  """Selects static ('S'), dynamic ('D'), or uniform ('U') Q-outer schedule."""
  batch_traced = common.is_batch_traced((mask, q_indices, k_indices))
  force_uniform = num_kv_blocks == 1 and out_dtype == jnp.float32
  sched_mode = "U"
  static_sched: common.StaticTileSchedule | None = None
  dyn_bounds: jax.Array | None = None

  if not force_uniform and common.can_use_static_schedule(
      mask, q_indices, k_indices
  ):
    sched_parts = (
        1
        if (num_b_groups * eff_num_kv_heads) >= tpu_spec.num_cores
        else tpu_spec.num_cores
    )
    static_sched = common.build_static_schedule(
        bq=bq,
        bkv=bkv,
        orig_q_len=orig_q_len,
        orig_kv_len=orig_kv_len,
        group_size=eff_group_size,
        mask=mask,
        num_parts=sched_parts,
        kv_outer=False,
    )
    sched_mode = "S"
  elif not batch_traced and not force_uniform:
    dyn_bounds = common.compute_dynamic_block_bounds(
        num_b_groups=num_b_groups,
        block_b=bb,
        num_heads=eff_num_kv_heads,
        num_q_blocks=num_q_blocks,
        num_kv_blocks=num_kv_blocks,
        bq=bq,
        bkv=bkv,
        orig_q_len=orig_q_len,
        orig_kv_len=orig_kv_len,
        group_size=eff_group_size,
        mask=mask,
        mask_preps=mask_preps,
    )
    if dyn_bounds is not None:
      sched_mode = "D"

  if sched_mode == "S":
    assert static_sched is not None
    eff_parts = static_sched.num_parts
    grid = (num_b_groups * eff_num_kv_heads * eff_parts, static_sched.max_steps)
    smem_args: tuple[Any, ...] = (static_sched.table,)

    def _idx_fn(bh_part, step, sched_ref):
      p_idx = lax.rem(bh_part, eff_parts)
      bh = lax.div(bh_part, eff_parts)
      return (
          lax.div(bh, eff_num_kv_heads),
          lax.rem(bh, eff_num_kv_heads),
          sched_ref[0, p_idx, step],
          sched_ref[1, p_idx, step],
      )

  elif sched_mode == "D":
    assert dyn_bounds is not None
    grid = (num_b_groups * eff_num_kv_heads * num_q_blocks, num_kv_blocks)
    smem_args = (dyn_bounds,)

    def _idx_fn(bhq, step, bounds_ref):
      qb = lax.rem(bhq, num_q_blocks)
      bh = lax.div(bhq, num_q_blocks)
      bg, h_idx = lax.div(bh, eff_num_kv_heads), lax.rem(bh, eff_num_kv_heads)
      lo, hi = bounds_ref[0, bg, h_idx, qb], bounds_ref[1, bg, h_idx, qb]
      n_act = hi - lo
      kvb = jnp.where(
          n_act <= 0,
          jnp.int32(0),
          jnp.where(step < n_act, lo + step, jnp.maximum(hi - 1, 0)),
      )
      return bg, h_idx, qb, kvb

  else:
    grid = (num_b_groups * eff_num_kv_heads * num_q_blocks, num_kv_blocks)
    smem_args = ()

    def _idx_fn(bhq, step):
      qb = lax.rem(bhq, num_q_blocks)
      bh = lax.div(bhq, num_q_blocks)
      return (
          lax.div(bh, eff_num_kv_heads),
          lax.rem(bh, eff_num_kv_heads),
          qb,
          step,
      )

  return sched_mode, static_sched, dyn_bounds, grid, smem_args, _idx_fn


def _unpad_fwd_outputs(
    pallas_out: Any,
    *,
    return_residuals: bool,
    out_seq_minor: bool,
    batch_dims: tuple[int, ...],
    b_total: int,
    eff_num_kv_heads: int,
    eff_group_size: int,
    num_q_heads: int,
    orig_q_len: int,
    folded_q_len: int,
    orig_d_out: int,
    out_dtype: jnp.dtype,
) -> tuple[jax.Array, base.Residuals | None]:
  """Unpads and unfolds Pallas forward outputs back to `(*B, T, H, d)`."""
  if return_residuals:
    out_4d, res_4d = pallas_out
  else:
    out_4d, res_4d = pallas_out, None

  if out_seq_minor:
    out_bthd = jnp.transpose(
        out_4d[:, :, :orig_d_out, :folded_q_len], (0, 3, 1, 2)
    ).reshape(*batch_dims, orig_q_len, num_q_heads, orig_d_out)
  elif eff_group_size > 1:
    out_5d = out_4d[:, :, :folded_q_len, :orig_d_out].reshape(
        b_total, eff_num_kv_heads, orig_q_len, eff_group_size, orig_d_out
    )
    out_bthd = jnp.transpose(out_5d, (0, 2, 1, 3, 4)).reshape(
        *batch_dims, orig_q_len, num_q_heads, orig_d_out
    )
  else:
    out_bthd = jnp.swapaxes(
        out_4d[:, :, :folded_q_len, :orig_d_out], 1, 2
    ).reshape(*batch_dims, orig_q_len, num_q_heads, orig_d_out)
  if out_bthd.dtype != out_dtype:
    out_bthd = out_bthd.astype(out_dtype)

  if not return_residuals:
    return out_bthd, None

  assert res_4d is not None
  m_trim = res_4d[:, :, 0, :folded_q_len]
  l_trim = res_4d[:, :, 1, :folded_q_len]
  if eff_group_size > 1:
    m_res = jnp.swapaxes(
        m_trim.reshape(b_total, eff_num_kv_heads, orig_q_len, eff_group_size),
        2,
        3,
    ).reshape(*batch_dims, num_q_heads, orig_q_len)
    l_res = jnp.swapaxes(
        l_trim.reshape(b_total, eff_num_kv_heads, orig_q_len, eff_group_size),
        2,
        3,
    ).reshape(*batch_dims, num_q_heads, orig_q_len)
  else:
    m_res = m_trim.reshape(*batch_dims, num_q_heads, orig_q_len)
    l_res = l_trim.reshape(*batch_dims, num_q_heads, orig_q_len)
  return out_bthd, (m_res, l_res)


def flash_attention_fwd(
    q: Any,
    k: Any,
    v: Any,
    *,
    precision: tuple[base.CanonicalPrecision, base.CanonicalPrecision],
    logits_scale: float,
    bias: jax.Array | None,
    logits_soft_cap: float | None,
    mask: base.Mask,
    q_indices: jax.Array | None,
    k_indices: jax.Array | None,
    normalize_output: bool,
    return_residuals: bool,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    block_b: int,
    q_layout: common.QKVLayout = common.QKVLayout.HEAD_DIM_MINOR,
    k_layout: common.QKVLayout = common.QKVLayout.HEAD_DIM_MINOR,
    v_layout: common.QKVLayout = common.QKVLayout.HEAD_DIM_MINOR,
    fold_q_seq_len: bool | None = None,
    use_experimental_scheduler: bool = True,
    use_base2_exp: bool = True,
    _allow_batch_scan: bool = True,
) -> tuple[jax.Array, base.Residuals | None]:
  """Executes native Pallas Mosaic TPU forward FlashAttention."""
  q = common.resolve_qarray(q, "q")
  k = common.resolve_qarray(k, "k")
  v = common.resolve_qarray(v, "v")
  tpu_spec = common.get_tpu_spec()
  batch_dims = q.shape[:-3]
  b_total = max(1, math.prod(batch_dims))
  orig_q_len, num_q_heads, orig_d_qk = q.shape[-3:]
  orig_kv_len, num_kv_heads, orig_d_out = v.shape[-3:]
  group_size = num_q_heads // num_kv_heads
  if not normalize_output:
    q_layout = k_layout = v_layout = common.QKVLayout.HEAD_DIM_MINOR

  q_is_quant = common.is_quantized(q)
  k_is_quant = common.is_quantized(k)
  v_is_quant = common.is_quantized(v)
  can_fold = common.can_fold_gqa(
      group_size,
      num_kv_heads=num_kv_heads,
      mask=mask,
      k_indices=k_indices,
      orig_q_len=orig_q_len,
      bias=bias,
  )
  fold_gqa = bool(
      can_fold
      and (orig_q_len < 512 if fold_q_seq_len is None else fold_q_seq_len)
  )
  eff_group_size = group_size if fold_gqa else 1
  eff_num_kv_heads = num_kv_heads if fold_gqa else num_q_heads
  kv_head_div = 1 if fold_gqa else group_size
  folded_q_len = orig_q_len * eff_group_size

  qk_dot_spec = common.resolve_dot_spec(q.dtype, k.dtype, precision[0])
  pv_dot_spec = common.resolve_dot_spec(v.dtype, v.dtype, precision[1])
  out_dtype = jnp.dtype(q.dtype)
  out_bytes = common.elem_bytes(out_dtype)
  q_bytes = _qkv_val_bytes(q, qk_dot_spec)
  k_bytes = _qkv_val_bytes(k, qk_dot_spec)
  v_bytes = _qkv_val_bytes(v, pv_dot_spec)

  _, out_seq_minor, d_qk_pad, d_out_pad = common.resolve_fwd_d_pad(
      q,
      k,
      v,
      orig_d_qk=orig_d_qk,
      orig_d_out=orig_d_out,
      eff_group_size=eff_group_size,
      q_layout=q_layout,
      k_layout=k_layout,
      v_layout=v_layout,
      tpu_spec=tpu_spec,
      normalize_output=normalize_output,
  )

  # Chunk large batches when working buffers exceed HBM.
  vmap_f = common.outer_vmap_factor((q, k, v, bias, mask, q_indices, k_indices))
  if _allow_batch_scan and b_total > 1:
    q_pad_est = common.align_up(folded_q_len, max(block_q, common.NUM_LANES))
    kv_pad_est = common.align_up(orig_kv_len, max(block_kv, common.NUM_LANES))
    raw_tot, raw_max = _estimate_fwd_hbm_bytes(
        q=q,
        k=k,
        v=v,
        bias=bias,
        mask=mask,
        b_total=b_total,
        eff_h_q=eff_num_kv_heads,
        num_kv_heads=num_kv_heads,
        eff_group_size=eff_group_size,
        q_pad=q_pad_est,
        kv_pad=kv_pad_est,
        d_qk_pad=d_qk_pad,
        d_out_pad=d_out_pad,
        q_bytes=q_bytes,
        k_bytes=k_bytes,
        v_bytes=v_bytes,
        out_bytes=out_bytes,
        return_residuals=return_residuals,
    )
    if tpu_spec.hbm_bytes <= 18 * 1024**3:
      scan_cap, chunk_budget = 3 * 1024**3, 1 * 1024**3
    elif return_residuals:
      scan_cap = max(3 * 1024**3, int(tpu_spec.hbm_bytes * 0.40))
      if bias is not None or out_dtype == jnp.float32:
        scan_cap = min(scan_cap, 3 * 1024**3)
      chunk_budget = scan_cap * 2 // 3
    else:
      scan_cap = max(2 * 1024**3, int(tpu_spec.hbm_bytes * 0.45))
      chunk_budget = scan_cap * 2 // 3
    dma_limit = (1 << 32) - (1 << 20)
    plan = common.choose_batch_chunk(
        b_total=b_total,
        block_b=block_b,
        est_bytes=vmap_f * raw_tot,
        max_buf_bytes=vmap_f * raw_max,
        scan_cap=scan_cap,
        chunk_budget=chunk_budget,
        dma_limit=dma_limit,
    )
    if plan is not None:
      b_chunk, num_chunks, pad_b, eff_bb = plan
      return _scan_fwd_batch_chunks(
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
          orig_q_len=orig_q_len,
          num_q_heads=num_q_heads,
          orig_d_out=orig_d_out,
          return_residuals=return_residuals,
          fwd_kwargs=dict(
              precision=precision,
              logits_scale=logits_scale,
              logits_soft_cap=logits_soft_cap,
              normalize_output=normalize_output,
              block_q=block_q,
              block_kv=block_kv,
              block_kv_compute=block_kv_compute,
              q_layout=q_layout,
              k_layout=k_layout,
              v_layout=v_layout,
              fold_q_seq_len=fold_q_seq_len,
              use_experimental_scheduler=use_experimental_scheduler,
              use_base2_exp=use_base2_exp,
          ),
      )

  has_2d_bias = common.is_2d_aux(bias, eff_group_size)
  has_2d_mask = common.is_2d_aux(mask.bool_mask, eff_group_size)
  bias_bytes = 4 if bias is None else common.elem_bytes(bias.dtype)
  bias_b_bcast = common.is_b_bcast(bias, b_total, 3)
  mask_b_bcast = common.is_b_bcast(mask.bool_mask, b_total, 3)

  bq, bkv, bkv_c, bb, eff_stages = clamp_fwd_tiling(
      bq=block_q,
      bkv=block_kv,
      bkv_c=block_kv_compute,
      block_b=block_b,
      b_total=b_total,
      folded_q_len=folded_q_len,
      orig_kv_len=orig_kv_len,
      d_qk_pad=d_qk_pad,
      d_out_pad=d_out_pad,
      q_bytes=q_bytes,
      k_bytes=k_bytes,
      v_bytes=v_bytes,
      out_bytes=out_bytes,
      has_2d_bias=has_2d_bias,
      has_2d_mask=has_2d_mask,
      bias_bytes=bias_bytes,
      q_b_bcast=common.is_b_bcast(q, b_total, 3),
      k_b_bcast=common.is_b_bcast(k, b_total, 3),
      v_b_bcast=common.is_b_bcast(v, b_total, 3),
      bias_b_bcast=bias_b_bcast,
      mask_b_bcast=mask_b_bcast,
      has_q_scale=q_is_quant,
      has_k_scale=k_is_quant,
      has_v_scale=v_is_quant,
      return_residuals=return_residuals,
      tpu_spec=tpu_spec,
  )

  q_pad = common.align_up(folded_q_len, bq)
  kv_pad = common.align_up(orig_kv_len, bkv)
  num_q_blocks = q_pad // bq
  num_kv_blocks = kv_pad // bkv
  num_b_groups = b_total // bb
  num_sub_kv = bkv // bkv_c

  allow_b_bcast = b_total > 1
  use_base2_exp = use_base2_exp and out_dtype == jnp.bfloat16
  fuse_log2e = normalize_output and use_base2_exp and logits_soft_cap is None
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
      eff_num_kv_heads=eff_num_kv_heads,
      eff_group_size=eff_group_size,
  )
  q_elems = b_total * orig_q_len * num_q_heads * orig_d_qk
  q_prescale_hbm = (
      tpu_spec.generation >= 6
      and (orig_kv_len >= 2048 or not mask_preps.has_causal)
      and q_elems <= 128 * 1024 * 1024
      and logits_soft_cap is None
      and not mask_preps.has_win
      and mask_preps.has_no_aux_or_bounds()
      and logits_scale != 1.0
      and 1e-4 <= abs(logits_scale) <= 0.5
      and qk_dot_spec.operand_dtype == jnp.bfloat16
  )
  q_prescale_hbm_log2e = q_prescale_hbm and orig_kv_len >= 2048 and fuse_log2e
  if q_prescale_hbm_log2e:
    q_hbm_scale = float(logits_scale * common.LOG2E)
  elif q_prescale_hbm:
    q_hbm_scale = float(logits_scale)
  else:
    q_hbm_scale = None
  q_prep = common.prepare_qkv(
      q,
      name="q",
      target_batch_dims=batch_dims,
      seq_pad=q_pad,
      num_kv_heads=eff_num_kv_heads,
      group_size=eff_group_size,
      is_q=True,
      requested_layout=q_layout,
      dot_spec=qk_dot_spec,
      tpu_spec=tpu_spec,
      allow_b_bcast=allow_b_bcast,
      min_d_pad=d_qk_pad,
      prescale=q_hbm_scale,
      allow_bf16_prescale=not q_prescale_hbm_log2e,
  )
  q_prescaled = q_prescale_hbm and q_prep.scale is None
  q_prescaled_log2e = q_prescale_hbm_log2e and q_prep.scale is None
  k_prep = common.prepare_qkv(
      k,
      name="k",
      target_batch_dims=batch_dims,
      seq_pad=kv_pad,
      num_kv_heads=num_kv_heads,
      group_size=eff_group_size,
      is_q=False,
      requested_layout=k_layout,
      dot_spec=qk_dot_spec,
      tpu_spec=tpu_spec,
      allow_b_bcast=allow_b_bcast,
      min_d_pad=q_prep.padded_head_dim,
  )
  v_prep = common.prepare_qkv(
      v,
      name="v",
      target_batch_dims=batch_dims,
      seq_pad=kv_pad,
      num_kv_heads=num_kv_heads,
      group_size=eff_group_size,
      is_q=False,
      requested_layout=v_layout,
      dot_spec=pv_dot_spec,
      tpu_spec=tpu_spec,
      allow_b_bcast=allow_b_bcast,
      min_d_pad=d_out_pad,
  )

  sched_mode, static_sched, _, grid, smem_args, idx_fn = _build_fwd_schedule(
      tpu_spec=tpu_spec,
      mask=mask,
      mask_preps=mask_preps,
      q_indices=q_indices,
      k_indices=k_indices,
      out_dtype=out_dtype,
      num_b_groups=num_b_groups,
      bb=bb,
      eff_num_kv_heads=eff_num_kv_heads,
      num_q_blocks=num_q_blocks,
      num_kv_blocks=num_kv_blocks,
      bq=bq,
      bkv=bkv,
      orig_q_len=orig_q_len,
      orig_kv_len=orig_kv_len,
      eff_group_size=eff_group_size,
  )

  pm = pl.Buffered(1) if eff_stages == 1 else pl.Buffered(2)
  q_pm = pm if (sched_mode == "S" or num_kv_blocks == 1) else None
  kv_pm = pm
  in_specs = (
      common.make_qkv_block_spec(
          q_prep,
          block_b=bb,
          b_seq=bq,
          idx_fn=idx_fn,
          is_kv=False,
          pipeline_mode=q_pm,
      ),
      common.make_scale_block_spec(
          q_prep.scale,
          block_b=bb,
          b_seq=bq,
          d_pad=q_prep.padded_head_dim,
          idx_fn=idx_fn,
          is_kv=False,
          pipeline_mode=q_pm,
      ),
      common.make_qkv_block_spec(
          k_prep,
          block_b=bb,
          b_seq=bkv,
          idx_fn=idx_fn,
          is_kv=True,
          head_group_div=kv_head_div,
          pipeline_mode=kv_pm,
      ),
      common.make_scale_block_spec(
          k_prep.scale,
          block_b=bb,
          b_seq=bkv,
          d_pad=k_prep.padded_head_dim,
          idx_fn=idx_fn,
          is_kv=True,
          head_group_div=kv_head_div,
          pipeline_mode=kv_pm,
      ),
      common.make_qkv_block_spec(
          v_prep,
          block_b=bb,
          b_seq=bkv,
          idx_fn=idx_fn,
          is_kv=True,
          head_group_div=kv_head_div,
          pipeline_mode=kv_pm,
      ),
      common.make_scale_block_spec(
          v_prep.scale,
          block_b=bb,
          b_seq=bkv,
          d_pad=v_prep.padded_head_dim,
          idx_fn=idx_fn,
          is_kv=True,
          head_group_div=kv_head_div,
          pipeline_mode=kv_pm,
      ),
      *common.make_mask_block_specs(
          mask_preps,
          block_b=bb,
          bq=bq,
          bkv=bkv,
          eff_num_kv_heads=eff_num_kv_heads,
          idx_fn=idx_fn,
          q_pm=q_pm,
          kv_pm=kv_pm,
      ),
  )

  def _out_map(*args):
    bg, h_idx, qb, _ = idx_fn(*args)
    return (bg, h_idx, 0, qb) if out_seq_minor else (bg, h_idx, qb, 0)

  def _res_map(*args):
    bg, h_idx, qb, _ = idx_fn(*args)
    return (bg, h_idx, 0, qb)

  acc_shape = (
      (v_prep.padded_head_dim, bq)
      if out_seq_minor
      else (bq, v_prep.padded_head_dim)
  )
  acc_int_shape = (bq, v_prep.padded_head_dim)
  out_spec = pl.BlockSpec((bb, 1, *acc_shape), _out_map, pipeline_mode=q_pm)
  if out_seq_minor:
    out_dims = (b_total, eff_num_kv_heads, v_prep.padded_head_dim, q_pad)
  else:
    out_dims = (b_total, eff_num_kv_heads, q_pad, v_prep.padded_head_dim)
  out_shape_main = jax.ShapeDtypeStruct(out_dims, out_dtype)
  if return_residuals:
    res_spec = pl.BlockSpec(
        (bb, 1, common.NUM_SUBLANES, bq), _res_map, pipeline_mode=q_pm
    )
    res_shape = jax.ShapeDtypeStruct(
        (b_total, eff_num_kv_heads, common.NUM_SUBLANES, q_pad), jnp.float32
    )
    out_specs: Any = (out_spec, res_spec)
    out_shapes: Any = (out_shape_main, res_shape)
  else:
    out_specs, out_shapes = out_spec, out_shape_main

  m_init_scalar = (
      -jnp.inf
      if not normalize_output
      else (common.MASK_VALUE_LOG2 if fuse_log2e else common.MASK_VALUE)
  )
  if fuse_log2e:
    exp_fn = jnp.exp2
  elif use_base2_exp:
    exp_fn = lambda x: jnp.exp2(x * common.LOG2E)
  else:
    exp_fn = jnp.exp

  q_hm = q_prep.layout == common.QKVLayout.HEAD_DIM_MINOR
  k_hm = k_prep.layout == common.QKVLayout.HEAD_DIM_MINOR
  v_hm = v_prep.layout == common.QKVLayout.HEAD_DIM_MINOR
  q_contract = 1 if q_hm else 0
  k_contract = 1 if k_hm else 0
  v_contract = 0 if v_hm else 1

  can_skip_subtile = (
      num_sub_kv > 1
      and mask_preps.has_causal
      and mask_preps.c_off is None
      and mask_preps.q_indices is None
      and mask_preps.k_indices is None
  )
  can_diag_subtile_slice = (
      sched_mode == "S"
      and normalize_output
      and eff_group_size == 1
      and num_sub_kv > 1
      and bq == bkv
      and orig_kv_len == kv_pad
      and folded_q_len == q_pad
      and bkv_c >= 256
      and (bkv_c // 2) % common.NUM_LANES == 0
      and mask_preps.has_causal
      and not mask_preps.has_win
      and mask_preps.static_c_off == 0
      and mask_preps.has_no_aux_or_bounds()
  )
  v_always_active = (
      sched_mode == "S"
      and orig_kv_len == kv_pad
      and folded_q_len == q_pad
      and eff_group_size == 1
      and bq == bkv
      and not mask_preps.has_win
      and (not mask_preps.has_causal or mask_preps.static_c_off == 0)
      and mask_preps.has_no_aux_or_bounds()
  )
  # The MXU rounds an f32 LHS to bf16 at default precision, saving a VPU pass.
  pv_f32_lhs = (
      pv_dot_spec.operand_dtype == jnp.bfloat16
      and pv_dot_spec.lax_precision == jax.lax.Precision.DEFAULT
  )
  has_scratch = (
      num_kv_blocks > 1
      or num_sub_kv > 1
      or (tpu_spec.generation < 6 and bq * bkv_c >= 1024 * 1024)
  )
  single_tile = not has_scratch
  if has_scratch:
    scratch_shapes: tuple[Any, ...] = (
        pltpu.VMEM((bb, *acc_int_shape), jnp.float32),
        pltpu.VMEM((bb, bq, common.NUM_LANES), jnp.float32),
        pltpu.VMEM((bb, bq, common.NUM_LANES), jnp.float32),
    )
  else:
    scratch_shapes = ()

  def _load_q(q_ref, q_sc_ref, bl: int, sl: slice = slice(None)) -> jax.Array:
    qi = 0 if q_prep.b_bcast else bl
    raw = q_ref[qi, 0, sl, :] if q_hm else q_ref[qi, 0, :, sl]
    if q_prep.scale is not None:
      raw = common.dequantize_tile(
          raw,
          q_sc_ref,
          q_prep.scale,
          b_local=bl,
          seq_slice=sl,
          target_dtype=q_prep.dequant_dtype,
      )
    q_tile = common.cast_dot_operand(raw, qk_dot_spec)
    if q_prescaled and fuse_log2e and not q_prescaled_log2e:
      if q_tile.dtype == jnp.bfloat16:
        q_tile = q_tile * jnp.bfloat16(common.LOG2E)
      else:
        q_tile = (
            q_tile.astype(jnp.float32) * jnp.float32(common.LOG2E)
        ).astype(q_tile.dtype)
    return q_tile

  def _load_kv(
      ref,
      sc_ref,
      prep: common.PreparedQKV,
      spec: common.DotSpec,
      bl: int,
      sl: slice,
  ) -> jax.Array:
    ki = 0 if prep.b_bcast else bl
    raw = (
        ref[ki, 0, sl, :]
        if prep.layout == common.QKVLayout.HEAD_DIM_MINOR
        else ref[ki, 0, :, sl]
    )
    if prep.scale is not None:
      raw = common.dequantize_tile(
          raw,
          sc_ref,
          prep.scale,
          b_local=bl,
          seq_slice=sl,
          target_dtype=prep.dequant_dtype,
      )
    return common.cast_dot_operand(raw, spec)

  def _zero_inactive_v(v_tile: jax.Array, valid: jax.Array | None) -> jax.Array:
    if valid is None or v_always_active:
      return v_tile
    col_max = jnp.max(valid.astype(jnp.float32), axis=0, keepdims=True)
    if not v_hm:
      v_active = jnp.broadcast_to(col_max, v_tile.shape) > 0.0
    else:
      col_128 = jnp.broadcast_to(col_max, (common.NUM_LANES, bkv_c)).T
      v_active = common.tile_q_col(col_128, v_prep.padded_head_dim) > 0.0
    return jnp.where(v_active, v_tile, jnp.zeros_like(v_tile))

  def _scale_acc(acc_v: jax.Array, row_128: jax.Array) -> jax.Array:
    return acc_v * common.tile_q_col(row_128, v_prep.padded_head_dim)

  def _write_empty(out_refs) -> None:
    o_ref = out_refs[0] if return_residuals else out_refs
    z_out = jnp.zeros(acc_shape, dtype=out_dtype)
    if return_residuals:
      sublanes = lax.broadcasted_iota(
          jnp.int32, (common.NUM_SUBLANES, bq), 0
      )
      res_emp = jnp.where(
          sublanes == 0, jnp.float32(-jnp.inf), jnp.float32(0.0)
      )
    else:
      res_emp = None
    for bl in range(bb):
      o_ref[bl, 0, :, :] = z_out
      if return_residuals:
        out_refs[1][bl, 0, :, :] = res_emp

  def _compute_step(qb, kvb, flags, in_refs, out_refs, scratch_refs) -> None:
    q_ref, q_sc_ref, k_ref, k_sc_ref, v_ref, v_sc_ref = in_refs[:6]
    mask_refs = in_refs[6:16]
    acc_ref: Any = scratch_refs[0] if has_scratch else None
    m_ref: Any = scratch_refs[1] if has_scratch else None
    l_ref: Any = scratch_refs[2] if has_scratch else None
    is_init = (flags & common.FLAG_INIT) != 0
    is_write = (flags & common.FLAG_WRITE) != 0
    is_full = (flags & common.FLAG_FULL) != 0
    o_ref = out_refs[0] if return_residuals else out_refs

    def _zero_state() -> tuple[Any, Any, Any]:
      return (
          jnp.zeros(acc_int_shape, jnp.float32),
          jnp.full((bq, common.NUM_LANES), m_init_scalar, jnp.float32),
          jnp.zeros((bq, common.NUM_LANES), jnp.float32),
      )

    def _load_scr(b_i: int) -> tuple[Any, Any, Any]:
      return acc_ref[b_i, :, :], m_ref[b_i, :, :], l_ref[b_i, :, :]

    def _store_scr(b_i: int, state: tuple[Any, Any, Any]) -> None:
      acc_ref[b_i, :, :], m_ref[b_i, :, :], l_ref[b_i, :, :] = state

    def _write_residuals(b_i: int, m_v: jax.Array, l_v: jax.Array) -> None:
      # Pack m (lanes 0..7) and l (lanes 8..15) to transpose once, then store
      # m in sublane 0 and l in sublanes 1..7 of a single (8, bq) residual tile.
      lanes = lax.broadcasted_iota(jnp.int32, m_v.shape, 1)
      rows = jnp.where(lanes >= common.NUM_SUBLANES, l_v, m_v).T
      m_rows = rows[: common.NUM_SUBLANES, :]
      l_rows = rows[common.NUM_SUBLANES : 2 * common.NUM_SUBLANES, :]
      m_nat = m_rows * common.LN2 if fuse_log2e else m_rows
      m_out = jnp.where(l_rows > 0.0, m_nat, -jnp.inf)
      sublanes = lax.broadcasted_iota(jnp.int32, m_out.shape, 0)
      out_refs[1][b_i, 0, :, :] = jnp.where(sublanes == 0, m_out, l_rows)

    def _write_final(b_i: int, state: tuple[Any, Any, Any]) -> None:
      a_v, m_v, l_v = state
      out_f32 = (
          _scale_acc(a_v, jnp.where(l_v > 0.0, 1.0 / l_v, 0.0))
          if normalize_output
          else a_v
      )
      if out_seq_minor:
        out_f32 = out_f32.T
      o_ref[b_i, 0, :, :] = (
          out_f32 if out_dtype == jnp.float32 else out_f32.astype(out_dtype)
      )
      if return_residuals:
        _write_residuals(b_i, m_v, l_v)

    def _softmax_step(
        s_m: jax.Array,
        valid: jax.Array | None,
        m_c: Any,
        l_c: Any,
        rows: int,
        init_only: bool,
    ) -> tuple[jax.Array, jax.Array, Any, jax.Array]:
      if normalize_output:
        m_t = jnp.broadcast_to(
            jnp.max(s_m, axis=1, keepdims=True), (rows, common.NUM_LANES)
        )
        m_n = (
            jnp.maximum(m_t, m_init_scalar)
            if init_only
            else jnp.maximum(m_c, m_t)
        )
        alpha = None if init_only else exp_fn(m_c - m_n)
        p_pre = exp_fn(s_m - common.tile_q_col(m_n, bkv_c))
      else:
        s_max = s_m if valid is None else jnp.where(valid, s_m, -jnp.inf)
        m_t = jnp.broadcast_to(
            jnp.max(s_max, axis=1, keepdims=True), (rows, common.NUM_LANES)
        )
        m_n = m_t if init_only else jnp.maximum(m_c, m_t)
        alpha = (
            None if init_only else jnp.where(m_c == m_n, 1.0, exp_fn(m_c - m_n))
        )
        m_sh = jnp.where(jnp.isneginf(m_n), common.MASK_VALUE, m_n)
        p_pre = exp_fn(s_m - common.tile_q_col(m_sh, bkv_c))
      if valid is not None:
        p_pre = jnp.where(valid, p_pre, 0.0)
      l_t = jnp.broadcast_to(
          jnp.sum(p_pre, axis=1, keepdims=True), (rows, common.NUM_LANES)
      )
      l_n = l_t if init_only else (l_c * alpha + l_t)
      p_c = (
          p_pre
          if (pv_f32_lhs and p_pre.dtype == jnp.float32)
          else common.cast_dot_operand(p_pre, pv_dot_spec)
      )
      return m_n, l_n, alpha, p_c

    def _run_pass(skip_bounds: bool) -> None:
      for bl in range(bb):

        def _eval_sub(
            state: tuple[Any, Any, Any], sk: slice, ko, b_i: int = bl
        ) -> tuple[Any, Any, Any]:
          acc_c, m_c, l_c = state
          q_cur = _load_q(q_ref, q_sc_ref, b_i)
          k_t = _load_kv(k_ref, k_sc_ref, k_prep, qk_dot_spec, b_i, sk)
          v_t = _load_kv(v_ref, v_sc_ref, v_prep, pv_dot_spec, b_i, sk)
          s_m, valid, _ = common.eval_tile_logits_and_mask(
              q_cur,
              k_t,
              q_layout=q_prep.layout,
              k_layout=k_prep.layout,
              qk_dot_spec=qk_dot_spec,
              logits_scale=logits_scale,
              logits_soft_cap=logits_soft_cap,
              qb=qb,
              k_offset=ko,
              bq=bq,
              bkv_c=bkv_c,
              slice_k=sk,
              b_local=b_i,
              folded_q_len=folded_q_len,
              orig_kv_len=orig_kv_len,
              group_size=eff_group_size,
              skip_causal_bounds_mask=skip_bounds,
              mask_preps=mask_preps,
              mask_refs=mask_refs,
              fuse_log2e=fuse_log2e,
              q_prescaled=q_prescaled,
          )
          m_n, l_n, alpha, p_c = _softmax_step(
              s_m, valid, m_c, l_c, bq, single_tile
          )
          v_s = _zero_inactive_v(v_t, valid)
          pv = lax.dot_general(
              p_c,
              v_s,
              (((1,), (1 if out_seq_minor else v_contract,)), ((), ())),
              precision=(pv_dot_spec.lax_precision,) * 2,
              preferred_element_type=jnp.float32,
          )
          acc_n = pv if single_tile else (_scale_acc(acc_c, alpha) + pv)
          return acc_n, m_n, l_n

        if single_tile:
          _write_final(
              bl, _eval_sub((None, None, None), slice(0, bkv_c), kvb * bkv)
          )
        elif num_sub_kv == 1:
          st = lax.cond(is_init, _zero_state, lambda b_i=bl: _load_scr(b_i))
          st = _eval_sub(st, slice(0, bkv_c), kvb * bkv)
          lax.cond(
              is_write,
              lambda s=st, b_i=bl: _write_final(b_i, s),
              lambda s=st, b_i=bl: _store_scr(b_i, s),
          )
        else:
          lax.cond(
              is_init,
              lambda b_i=bl: _store_scr(b_i, _zero_state()),
              lambda: None,
          )
          for sub_idx in range(num_sub_kv):
            sub_off = sub_idx * bkv_c
            sl_k = slice(sub_off, sub_off + bkv_c)
            k_off = kvb * bkv + sub_off
            if can_diag_subtile_slice and not skip_bounds:
              r0, bq_rem, sq = sub_off, bq - sub_off, bkv_c // 2
              q_rows = lambda x, a, b=None: x[a:b, :] if q_hm else x[:, a:b]
              q_rem = _load_q(q_ref, q_sc_ref, bl, slice(r0, bq))
              acc_rem = acc_ref[bl, r0:, :]
              m_rem = m_ref[bl, r0:, :]
              l_rem = l_ref[bl, r0:, :]
              k_t = _load_kv(k_ref, k_sc_ref, k_prep, qk_dot_spec, bl, sl_k)
              v_t = _load_kv(v_ref, v_sc_ref, v_prep, pv_dot_spec, bl, sl_k)
              k0 = k_t[:sq, :] if k_hm else k_t[:, :sq]
              qk_p = (qk_dot_spec.lax_precision,) * 2
              s00 = lax.dot_general(
                  q_rows(q_rem, 0, sq),
                  k0,
                  (((q_contract,), (k_contract,)), ((), ())),
                  precision=qk_p,
                  preferred_element_type=jnp.float32,
              )
              s0 = jnp.concatenate(
                  [s00, jnp.zeros((sq, bkv_c - sq), jnp.float32)], axis=1
              )
              s1 = lax.dot_general(
                  q_rows(q_rem, sq),
                  k_t,
                  (((q_contract,), (k_contract,)), ((), ())),
                  precision=qk_p,
                  preferred_element_type=jnp.float32,
              )
              s_m, valid, _ = common.eval_tile_logits_and_mask(
                  q_rem,
                  k_t,
                  q_layout=q_prep.layout,
                  k_layout=k_prep.layout,
                  qk_dot_spec=qk_dot_spec,
                  logits_scale=logits_scale,
                  logits_soft_cap=logits_soft_cap,
                  qb=jnp.int32(0),
                  k_offset=jnp.int32(0),
                  bq=bq_rem,
                  bkv_c=bkv_c,
                  slice_k=sl_k,
                  b_local=bl,
                  folded_q_len=bq_rem,
                  orig_kv_len=orig_kv_len,
                  group_size=1,
                  skip_causal_bounds_mask=False,
                  mask_preps=mask_preps,
                  mask_refs=mask_refs,
                  fuse_log2e=fuse_log2e,
                  precomputed_qk=jnp.concatenate([s0, s1], axis=0),
                  q_prescaled=q_prescaled,
              )
              m_next, l_next, alpha, p_c = _softmax_step(
                  s_m, valid, m_rem, l_rem, bq_rem, False
              )
              v_s = _zero_inactive_v(v_t, valid)
              v0 = v_s[:sq, :] if v_hm else v_s[:, :sq]
              pv_p = (pv_dot_spec.lax_precision,) * 2
              pv0 = lax.dot_general(
                  p_c[:sq, :sq],
                  v0,
                  (((1,), (v_contract,)), ((), ())),
                  precision=pv_p,
                  preferred_element_type=jnp.float32,
              )
              pv1 = lax.dot_general(
                  p_c[sq:, :],
                  v_s,
                  (((1,), (v_contract,)), ((), ())),
                  precision=pv_p,
                  preferred_element_type=jnp.float32,
              )
              acc_ref[bl, r0:, :] = _scale_acc(
                  acc_rem, alpha
              ) + jnp.concatenate([pv0, pv1], axis=0)
              m_ref[bl, r0:, :] = m_next
              l_ref[bl, r0:, :] = l_next
              continue

            def _do_sub(b_i=bl, sk=sl_k, ko=k_off):
              _store_scr(b_i, _eval_sub(_load_scr(b_i), sk, ko))

            if can_skip_subtile and not skip_bounds:
              q_end_r = jnp.minimum(qb * bq + bq, folded_q_len) - 1
              q_max_t = (
                  q_end_r
                  if eff_group_size == 1
                  else lax.shift_right_arithmetic(
                      q_end_r, jnp.int32(eff_group_size.bit_length() - 1)
                  )
              )
              sub_act = k_off <= q_max_t + jnp.int32(mask_preps.static_c_off)
              lax.cond(sub_act, _do_sub, lambda: None)
            else:
              _do_sub()
          lax.cond(
              is_write,
              lambda b_i=bl: _write_final(b_i, _load_scr(b_i)),
              lambda: None,
          )

    if not mask_preps.has_any_bounds_or_causal:
      _run_pass(True)
    elif sched_mode == "S":
      lax.cond(is_full, lambda: _run_pass(True), lambda: _run_pass(False))
    else:
      _run_pass(False)

  def _kernel(*all_refs) -> None:
    n_smem = len(smem_args)
    smem_refs = all_refs[:n_smem]
    rem = all_refs[n_smem:]
    in_refs = rem[:16]
    out_end = 18 if return_residuals else 17
    out_refs = rem[16:18] if return_residuals else rem[16]
    scratch_refs = rem[out_end:]

    if sched_mode == "S":
      assert static_sched is not None
      s_ref = smem_refs[0]
      p_idx = lax.rem(pl.program_id(0), static_sched.num_parts)
      step = pl.program_id(1)
      qb = s_ref[0, p_idx, step]
      kvb = s_ref[1, p_idx, step]
      fl = s_ref[2, p_idx, step]
      lax.cond(
          (fl & common.FLAG_NOOP) != 0,
          lambda: None,
          lambda: lax.cond(
              (fl & common.FLAG_EMPTY) != 0,
              lambda: _write_empty(out_refs),
              lambda: _compute_step(
                  qb, kvb, fl, in_refs, out_refs, scratch_refs
              ),
          ),
      )
    elif sched_mode == "D":
      b_ref = smem_refs[0]
      bhq, step = pl.program_id(0), pl.program_id(1)
      qb = lax.rem(bhq, num_q_blocks)
      bh = lax.div(bhq, num_q_blocks)
      bg, h_idx = lax.div(bh, eff_num_kv_heads), lax.rem(bh, eff_num_kv_heads)
      lo, hi = b_ref[0, bg, h_idx, qb], b_ref[1, bg, h_idx, qb]
      n_act = hi - lo
      fl = jnp.where(
          step == 0, jnp.int32(common.FLAG_INIT), jnp.int32(0)
      ) | jnp.where(
          step == n_act - 1, jnp.int32(common.FLAG_WRITE), jnp.int32(0)
      )
      lax.cond(
          jnp.where(n_act <= 0, step > 0, step >= n_act),
          lambda: None,
          lambda: lax.cond(
              (n_act <= 0) & (step == 0),
              lambda: _write_empty(out_refs),
              lambda: _compute_step(
                  qb, lo + step, fl, in_refs, out_refs, scratch_refs
              ),
          ),
      )
    else:
      qb = lax.rem(pl.program_id(0), num_q_blocks)
      step = pl.program_id(1)
      fl = jnp.where(
          step == 0, jnp.int32(common.FLAG_INIT), jnp.int32(0)
      ) | jnp.where(
          step == num_kv_blocks - 1, jnp.int32(common.FLAG_WRITE), jnp.int32(0)
      )
      _compute_step(qb, step, fl, in_refs, out_refs, scratch_refs)

  in_arrays = (
      q_prep.values,
      None if q_prep.scale is None else q_prep.scale.array,
      k_prep.values,
      None if k_prep.scale is None else k_prep.scale.array,
      v_prep.values,
      None if v_prep.scale is None else v_prep.scale.array,
      *mask_preps.arrays(),
  )
  vmem_est = estimate_fwd_vmem_bytes(
      bq=bq,
      bkv=bkv,
      bkv_c=bkv_c,
      block_b=bb,
      num_stages=eff_stages,
      d_qk_pad=d_qk_pad,
      d_out_pad=d_out_pad,
      q_bytes=q_bytes,
      k_bytes=k_bytes,
      v_bytes=v_bytes,
      out_bytes=out_bytes,
      has_2d_bias=has_2d_bias,
      has_2d_mask=has_2d_mask,
      bias_bytes=bias_bytes,
      has_q_scale=q_is_quant,
      has_k_scale=k_is_quant,
      has_v_scale=v_is_quant,
      return_residuals=return_residuals,
      has_scratch=has_scratch,
  )
  vmem_limit = min(
      int(tpu_spec.vmem_bytes * 0.9), max(32 * 1024 * 1024, 2 * vmem_est)
  )
  active_pairs = max(
      1,
      (orig_q_len * orig_kv_len + orig_q_len) // 2
      if mask_preps.has_causal
      else orig_q_len * orig_kv_len,
  )
  out_est_bytes = (
      b_total * eff_num_kv_heads * q_pad * v_prep.padded_head_dim * out_bytes
  )
  cost_estimate = pl.CostEstimate(
      flops=int(
          2 * b_total * num_q_heads * active_pairs * (orig_d_qk + orig_d_out)
      ),
      transcendentals=int(b_total * num_q_heads * active_pairs),
      bytes_accessed=int(
          q_prep.values.nbytes
          + k_prep.values.nbytes
          + v_prep.values.nbytes
          + out_est_bytes
          + (0 if mask_preps.bias is None else mask_preps.bias.array.nbytes)
      ),
  )
  pallas_out = pl.pallas_call(
      _kernel,
      out_shape=out_shapes,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=len(smem_args),
          grid=grid,
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
          vmem_limit_bytes=vmem_limit,
          flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": use_experimental_scheduler},
      ),
      cost_estimate=cost_estimate,
      name="tokamax_pallas_mosaic_tpu_fa_fwd",
  )(*smem_args, *in_arrays)

  return _unpad_fwd_outputs(
      pallas_out,
      return_residuals=return_residuals,
      out_seq_minor=out_seq_minor,
      batch_dims=batch_dims,
      b_total=b_total,
      eff_num_kv_heads=eff_num_kv_heads,
      eff_group_size=eff_group_size,
      num_q_heads=num_q_heads,
      orig_q_len=orig_q_len,
      folded_q_len=folded_q_len,
      orig_d_out=orig_d_out,
      out_dtype=out_dtype,
  )
