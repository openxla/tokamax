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
"""Tests for native Pallas Mosaic TPU FlashAttention."""

import dataclasses
import enum
import functools
import gc
import math
import typing
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
from tokamax._src import config as config_lib
from tokamax._src import numerics
from tokamax._src import precision as precision_utils
from tokamax._src.ops.attention import base as fa_base
from tokamax._src.ops.attention import pallas_mosaic_tpu as fa
from tokamax._src.ops.attention import pallas_mosaic_tpu_vjp as fa_vjp
from tokamax._src.ops.attention import test_base

np = fa.common.np
qwix = test_base.qwix
test_utils = test_base.test_utils

_MOCK_TPU_SPECS = {
    "tpu7x": fa.common.TpuSpec(
        generation=7,
        num_cores=1,
        mxu_column_size=256,
        vmem_capacity_bytes=64 << 20,
        sublane_tiling_16bit=16,
        hbm_capacity_bytes=96 << 30,
    ),
    "tpu_v6e": fa.common.TpuSpec(
        generation=6,
        num_cores=1,
        mxu_column_size=256,
        vmem_capacity_bytes=128 << 20,
        sublane_tiling_16bit=8,
        hbm_capacity_bytes=32 << 30,
    ),
    "tpu_v5p": fa.common.TpuSpec(
        generation=5,
        num_cores=2,
        mxu_column_size=128,
        vmem_capacity_bytes=64 << 20,
        sublane_tiling_16bit=8,
        hbm_capacity_bytes=48 << 30,
    ),
    "tpu_v5e": fa.common.TpuSpec(
        generation=5,
        num_cores=1,
        mxu_column_size=128,
        vmem_capacity_bytes=128 << 20,
        sublane_tiling_16bit=8,
        hbm_capacity_bytes=16 << 30,
    ),
}


def _maybe_reclaim_tpu_hbm(force_clear_caches: bool = False) -> None:
  gc.collect()
  if force_clear_caches:
    jax.clear_caches()
    gc.collect()
    return
  try:
    stats = jax.devices()[0].memory_stats()
    if stats is not None:
      limit = stats.get("bytes_limit", 0)
      in_use = stats.get("bytes_in_use", 0)
      if limit > 0 and (limit - in_use) < 4 * 1024**3:
        jax.clear_caches()
        gc.collect()
  except Exception:  # pylint: disable=broad-exception-caught
    pass


def _assert_close_low_host_mem(actual, expected, *, atol: float, rtol: float):
  def _check_leaf(act, exp):
    if act is None and exp is None:
      return
    assert act is not None and exp is not None
    chex.assert_equal_shape((act, exp))
    max_elems = 16 * 1024 * 1024
    if act.ndim == 0 or act.size <= max_elems:
      test_utils.assert_trees_all_close(act, exp, atol=atol, rtol=rtol)
      return
    elems_per_slice = max(1, act.size // act.shape[0])
    step = max(1, max_elems // elems_per_slice)
    for i0 in range(0, act.shape[0], step):
      test_utils.assert_trees_all_close(
          act[i0 : i0 + step], exp[i0 : i0 + step], atol=atol, rtol=rtol
      )

  jax.tree.map(_check_leaf, actual, expected)


def _choose_chunk(n: int, target: int) -> int:
  if n <= target:
    return n
  for c in (target, target // 2, 256, 128, 64):
    if c <= target and n % c == 0:
      return c
  return target


def _pad_axis(x: jax.Array, axis: int, target_len: int, pad_val=0) -> jax.Array:
  axis = axis % x.ndim
  pad_len = target_len - x.shape[axis]
  if pad_len == 0:
    return x
  pads = [(0, 0)] * x.ndim
  pads[axis] = (0, pad_len)
  return jnp.pad(x, pads, constant_values=pad_val)


def _pad_qarray_or_array(x, seq_pad: int):
  if isinstance(x, qwix.QArray):
    qv = x.qvalue
    sc = x.scale
    s_orig = qv.shape[-3]
    if s_orig == seq_pad:
      return x
    qv_p = _pad_axis(qv, -3, seq_pad, 0)
    if sc.shape[-3] == 1:
      sc_p = sc
    else:
      ratio = s_orig // sc.shape[-3]
      sc_p = _pad_axis(sc, -3, seq_pad // ratio, 1)
    return qwix.QArray(qv_p, sc_p, x.zero_point, qtype=x.qtype)
  return _pad_axis(x, -3, seq_pad, 0)


def _collapse_b_qkv(x, b_total: int):
  if isinstance(x, qwix.QArray):
    qv = x.qvalue
    sc = x.scale
    b_q = 1 if math.prod(qv.shape[:-3]) == 1 else b_total
    b_s = 1 if math.prod(sc.shape[:-3]) == 1 else b_total
    qv4 = qv.reshape(b_q, *qv.shape[-3:])
    sc4 = sc.reshape(b_s, *sc.shape[-3:])
    return qwix.QArray(qv4, sc4, None, qtype=x.qtype)
  b_x = 1 if math.prod(x.shape[:-3]) == 1 else b_total
  return x.reshape(b_x, *x.shape[-3:])


def _slice_b_seq_f32(
    x, b_start, b_chunk: int, s_start, s_chunk: int
) -> jax.Array:
  if isinstance(x, qwix.QArray):
    qv, sc = x.qvalue, x.scale
    bq = jax.lax.dynamic_slice_in_dim(
        qv,
        jnp.where(qv.shape[0] == 1, 0, b_start),
        1 if qv.shape[0] == 1 else b_chunk,
        axis=0,
    )
    bq = jax.lax.dynamic_slice_in_dim(
        bq,
        jnp.where(qv.shape[1] == 1, 0, s_start),
        1 if qv.shape[1] == 1 else s_chunk,
        axis=1,
    )
    b_div = max(1, qv.shape[0] // sc.shape[0])
    s_div = max(1, qv.shape[1] // sc.shape[1])
    bs = jax.lax.dynamic_slice_in_dim(
        sc,
        jnp.where(sc.shape[0] == 1, 0, b_start // b_div),
        1 if sc.shape[0] == 1 else b_chunk // b_div,
        axis=0,
    )
    bs = jax.lax.dynamic_slice_in_dim(
        bs,
        jnp.where(sc.shape[1] == 1, 0, s_start // s_div),
        1 if sc.shape[1] == 1 else s_chunk // s_div,
        axis=1,
    )
    return qwix.dequantize(qwix.QArray(bq, bs, None, qtype=x.qtype)).astype(
        jnp.float32
    )
  out = jax.lax.dynamic_slice_in_dim(
      x,
      jnp.where(x.shape[0] == 1, 0, b_start),
      1 if x.shape[0] == 1 else b_chunk,
      axis=0,
  )
  out = jax.lax.dynamic_slice_in_dim(
      out,
      jnp.where(x.shape[1] == 1, 0, s_start),
      1 if x.shape[1] == 1 else s_chunk,
      axis=1,
  )
  return out.astype(jnp.float32)


def _canon_4d_aux(
    x: jax.Array | None, b_total: int, q_pad: int, k_pad: int, pad_val=0
):
  if x is None:
    return None
  arr = jnp.asarray(x)
  while arr.ndim < 4:
    arr = arr[None, ...]
  b_x = 1 if math.prod(arr.shape[:-3]) == 1 else b_total
  arr = arr.reshape(b_x, *arr.shape[-3:])
  if arr.shape[2] > 1 and arr.shape[2] < q_pad:
    arr = _pad_axis(arr, 2, q_pad, pad_val)
  if arr.shape[3] > 1 and arr.shape[3] < k_pad:
    arr = _pad_axis(arr, 3, k_pad, pad_val)
  return arr


def _canon_3d_bound(x, b_total: int, seq_pad: int, pad_val: int):
  if x is None:
    return None
  arr = jnp.asarray(x, dtype=jnp.int32)
  while arr.ndim < 3:
    arr = arr[None, ...]
  b_x = 1 if math.prod(arr.shape[:-2]) == 1 else b_total
  arr = arr.reshape(b_x, *arr.shape[-2:])
  if arr.shape[2] > 1 and arr.shape[2] < seq_pad:
    arr = _pad_axis(arr, 2, seq_pad, pad_val)
  return arr


def _slice_4d_aux(
    x, b_start, b_chunk: int, q_start, q_chunk: int, k_start, k_chunk: int, dt
):
  if x is None:
    return None
  s = jax.lax.dynamic_slice_in_dim(
      x,
      jnp.where(x.shape[0] == 1, 0, b_start),
      1 if x.shape[0] == 1 else b_chunk,
      axis=0,
  )
  s = jax.lax.dynamic_slice_in_dim(
      s,
      jnp.where(s.shape[2] == 1, 0, q_start),
      1 if s.shape[2] == 1 else q_chunk,
      axis=2,
  )
  s = jax.lax.dynamic_slice_in_dim(
      s,
      jnp.where(s.shape[3] == 1, 0, k_start),
      1 if s.shape[3] == 1 else k_chunk,
      axis=3,
  )
  return s.astype(dt)


def _chunked_ref_fwd(
    q,
    k,
    v,
    *,
    bias=None,
    mask=None,
    is_causal: bool = False,
    logits_scale=fa_base.AUTO,
    logits_soft_cap: float | None = None,
    logits_dtype=fa_base.AUTO,
    normalize_output: bool = True,
    return_residuals: bool = False,
):
  """Memory-safe Q/B/KV-chunked float32 online-softmax reference."""
  q_sh = q.shape
  batch_dims = q_sh[:-3]
  b_total = max(1, math.prod(batch_dims))
  orig_t, h_q, d_qk = q_sh[-3], q_sh[-2], q_sh[-1]
  orig_s, h_kv, d_v = k.shape[-3], k.shape[-2], v.shape[-1]
  out_dtype = q.dtype

  b_chunk = 1
  for cand in (4, 2, 1):
    if b_total % cand == 0:
      b_chunk = cand
      break
  q_chunk = _choose_chunk(orig_t, 256)
  kv_chunk = _choose_chunk(orig_s, 1024)
  t_pad = ((orig_t + q_chunk - 1) // q_chunk) * q_chunk
  s_pad = ((orig_s + kv_chunk - 1) // kv_chunk) * kv_chunk
  num_b = b_total // b_chunk
  num_q = t_pad // q_chunk
  num_kv = s_pad // kv_chunk

  scale_val = (
      (1.0 / math.sqrt(d_qk))
      if logits_scale is fa_base.AUTO
      else float(typing.cast(typing.Any, logits_scale))
  )
  q4 = _pad_qarray_or_array(_collapse_b_qkv(q, b_total), t_pad)
  k4 = _pad_qarray_or_array(_collapse_b_qkv(k, b_total), s_pad)
  v4 = _pad_qarray_or_array(_collapse_b_qkv(v, b_total), s_pad)
  bias4 = _canon_4d_aux(bias, b_total, t_pad, s_pad, 0)

  mask_obj = mask if isinstance(mask, fa_base.Mask) else fa_base.Mask(mask)
  if is_causal:
    mask_obj = mask_obj & fa_base.Mask(is_causal=True)
  bool4 = _canon_4d_aux(mask_obj.bool_mask, b_total, t_pad, s_pad, False)
  qs3 = _canon_3d_bound(mask_obj.q_start, b_total, s_pad, 0)
  qe3 = _canon_3d_bound(mask_obj.q_end, b_total, s_pad, orig_t)
  ks3 = _canon_3d_bound(mask_obj.k_start, b_total, t_pad, 0)
  ke3 = _canon_3d_bound(mask_obj.k_end, b_total, t_pad, orig_s)
  c_mask = mask_obj.causal_mask

  def _eval_tile(q_f32, k_f32, b_st, q_st, k_st):
    if h_kv != h_q:
      k_f32 = jnp.repeat(k_f32, h_q // h_kv, axis=2)
    if k_f32.shape[0] == 1 and b_chunk > 1:
      k_f32 = jnp.broadcast_to(k_f32, (b_chunk, *k_f32.shape[1:]))
    s = jnp.einsum(
        "bqhd,bkhd->bhqk",
        q_f32,
        k_f32,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    if (
        logits_dtype is not fa_base.AUTO
        and jnp.dtype(logits_dtype) != jnp.float32
    ):
      s = s.astype(logits_dtype).astype(jnp.float32)
    s = s * scale_val
    if bias4 is not None:
      s = s + _slice_4d_aux(
          bias4, b_st, b_chunk, q_st, q_chunk, k_st, kv_chunk, jnp.float32
      )
      if (
          logits_dtype is not fa_base.AUTO
          and jnp.dtype(logits_dtype) != jnp.float32
      ):
        s = s.astype(logits_dtype).astype(jnp.float32)
    if logits_soft_cap is not None:
      s = float(logits_soft_cap) * jnp.tanh(s / float(logits_soft_cap))

    qp = q_st + jnp.arange(q_chunk, dtype=jnp.int32)
    kp = k_st + jnp.arange(kv_chunk, dtype=jnp.int32)
    valid = (qp[None, None, :, None] < orig_t) & (
        kp[None, None, None, :] < orig_s
    )
    if bool4 is not None:
      valid = valid & _slice_4d_aux(
          bool4, b_st, b_chunk, q_st, q_chunk, k_st, kv_chunk, jnp.bool_
      )
    if c_mask is not None:
      off = c_mask.offset
      if isinstance(off, jax.Array) and off.ndim > 0:
        off_r = off.reshape(-1)
        off_b = jax.lax.dynamic_slice_in_dim(
            off_r,
            jnp.where(off_r.shape[0] == 1, 0, b_st),
            1 if off_r.shape[0] == 1 else b_chunk,
            axis=0,
        )[:, None, None, None]
      else:
        off_b = off
      valid = valid & (
          qp[None, None, :, None] + off_b >= kp[None, None, None, :]
      )
      if c_mask.window_size is not None:
        valid = valid & (
            qp[None, None, :, None] + off_b
            < kp[None, None, None, :] + c_mask.window_size
        )

    def _sb(arr, st, ch):
      bs = jax.lax.dynamic_slice_in_dim(
          arr,
          jnp.where(arr.shape[0] == 1, 0, b_st),
          1 if arr.shape[0] == 1 else b_chunk,
          axis=0,
      )
      return jax.lax.dynamic_slice_in_dim(
          bs,
          jnp.where(bs.shape[2] == 1, 0, st),
          1 if bs.shape[2] == 1 else ch,
          axis=2,
      )

    if qs3 is not None:
      valid = valid & (
          qp[None, None, :, None] >= _sb(qs3, k_st, kv_chunk)[:, :, None, :]
      )
    if qe3 is not None:
      valid = valid & (
          qp[None, None, :, None] < _sb(qe3, k_st, kv_chunk)[:, :, None, :]
      )
    if ks3 is not None:
      valid = valid & (
          kp[None, None, None, :] >= _sb(ks3, q_st, q_chunk)[:, :, :, None]
      )
    if ke3 is not None:
      valid = valid & (
          kp[None, None, None, :] < _sb(ke3, q_st, q_chunk)[:, :, :, None]
      )
    valid = jnp.broadcast_to(valid, s.shape)
    return jnp.where(valid, s, -jnp.inf)

  def _outer_step(_, idx):
    b_idx = idx // num_q
    q_idx = idx % num_q
    b_st = b_idx * b_chunk
    q_st = q_idx * q_chunk
    q_f32 = _slice_b_seq_f32(q4, b_st, b_chunk, q_st, q_chunk)
    m0 = jnp.full((b_chunk, h_q, q_chunk, 1), -jnp.inf, dtype=jnp.float32)
    l0 = jnp.zeros((b_chunk, h_q, q_chunk, 1), dtype=jnp.float32)
    acc0 = jnp.zeros((b_chunk, q_chunk, h_q, d_v), dtype=jnp.float32)

    def _kv_step(carry, kv_idx):
      m_prev, l_prev, acc_prev = carry
      k_st = kv_idx * kv_chunk
      k_f32 = _slice_b_seq_f32(k4, b_st, b_chunk, k_st, kv_chunk)
      v_f32 = _slice_b_seq_f32(v4, b_st, b_chunk, k_st, kv_chunk)
      if h_kv != h_q:
        v_f32 = jnp.repeat(v_f32, h_q // h_kv, axis=2)
      if v_f32.shape[0] == 1 and b_chunk > 1:
        v_f32 = jnp.broadcast_to(v_f32, (b_chunk, *v_f32.shape[1:]))
      s_masked = _eval_tile(q_f32, k_f32, b_st, q_st, k_st)
      m_next = jnp.maximum(m_prev, jnp.max(s_masked, axis=-1, keepdims=True))
      m_safe = jnp.where(jnp.isneginf(m_next), 0.0, m_next)
      alpha = jnp.where(jnp.isneginf(m_prev), 0.0, jnp.exp(m_prev - m_safe))
      p = jnp.exp(s_masked - m_safe)
      l_next = l_prev * alpha + jnp.sum(p, axis=-1, keepdims=True)
      acc_next = acc_prev * jnp.swapaxes(alpha, 1, 2) + jnp.einsum(
          "bhqk,bkhd->bqhd",
          p,
          v_f32,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )
      return (m_next, l_next, acc_next), None

    (m_fin, l_fin, acc_fin), _ = jax.lax.scan(
        _kv_step, (m0, l0, acc0), jnp.arange(num_kv)
    )
    if normalize_output:
      denom = jnp.swapaxes(l_fin, 1, 2)
      out_f32 = jnp.where(
          denom == 0.0, 0.0, acc_fin / jnp.where(denom == 0.0, 1.0, denom)
      )
    else:
      out_f32 = acc_fin
    return None, (out_f32.astype(out_dtype), m_fin[..., 0], l_fin[..., 0])

  _, (outs, ms, ls) = jax.lax.scan(_outer_step, None, jnp.arange(num_b * num_q))
  out_4d = (
      outs.reshape(num_b, num_q, b_chunk, q_chunk, h_q, d_v)
      .swapaxes(1, 2)
      .reshape(b_total, t_pad, h_q, d_v)[:, :orig_t]
      .reshape(*batch_dims, orig_t, h_q, d_v)
  )
  if not return_residuals:
    return out_4d
  m_3d = (
      ms.reshape(num_b, num_q, b_chunk, h_q, q_chunk)
      .transpose(0, 2, 3, 1, 4)
      .reshape(b_total, h_q, t_pad)[:, :, :orig_t]
      .reshape(*batch_dims, h_q, orig_t)
  )
  l_3d = (
      ls.reshape(num_b, num_q, b_chunk, h_q, q_chunk)
      .transpose(0, 2, 3, 1, 4)
      .reshape(b_total, h_q, t_pad)[:, :, :orig_t]
      .reshape(*batch_dims, h_q, orig_t)
  )
  return out_4d, (m_3d, l_3d)


def _chunked_ref_vjp(
    q,
    k,
    v,
    bias,
    out,
    m_res,
    l_res,
    dout,
    *,
    mask=None,
    is_causal: bool = False,
    logits_scale=fa_base.AUTO,
    logits_soft_cap: float | None = None,
    logits_dtype=fa_base.AUTO,
):
  """Memory-safe 2-pass analytical f32 VJP reference (`dq, dk, dv, dbias`)."""
  batch_dims = q.shape[:-3]
  b_total = max(1, math.prod(batch_dims))
  orig_t, h_q, d_qk = q.shape[-3], q.shape[-2], q.shape[-1]
  orig_s, h_kv, d_v = k.shape[-3], k.shape[-2], v.shape[-1]
  g = h_q // h_kv

  b_chunk = next(c for c in (4, 2, 1) if b_total % c == 0)
  q_chunk = _choose_chunk(orig_t, 256)
  kv_chunk = _choose_chunk(orig_s, 1024)
  t_pad = ((orig_t + q_chunk - 1) // q_chunk) * q_chunk
  s_pad = ((orig_s + kv_chunk - 1) // kv_chunk) * kv_chunk
  num_b, num_q, num_kv = b_total // b_chunk, t_pad // q_chunk, s_pad // kv_chunk
  scale_val = (
      (1.0 / math.sqrt(d_qk))
      if logits_scale is fa_base.AUTO
      else float(typing.cast(typing.Any, logits_scale))
  )

  q4 = _pad_axis(_collapse_b_qkv(q, b_total), 1, t_pad, 0)
  k4 = _pad_axis(_collapse_b_qkv(k, b_total), 1, s_pad, 0)
  v4 = _pad_axis(_collapse_b_qkv(v, b_total), 1, s_pad, 0)
  do4 = _pad_axis(_collapse_b_qkv(dout, b_total), 1, t_pad, 0)
  out4 = _pad_axis(_collapse_b_qkv(out, b_total), 1, t_pad, 0)
  m3 = _pad_axis(m_res.reshape(b_total, h_q, orig_t), 2, t_pad, -jnp.inf)
  l3 = _pad_axis(l_res.reshape(b_total, h_q, orig_t), 2, t_pad, 0.0)
  di3 = jnp.swapaxes(
      jnp.sum(out4.astype(jnp.float32) * do4.astype(jnp.float32), axis=-1), 1, 2
  )
  bias4 = _canon_4d_aux(bias, b_total, t_pad, s_pad, 0)
  mask_obj = mask if isinstance(mask, fa_base.Mask) else fa_base.Mask(mask)
  if is_causal:
    mask_obj = mask_obj & fa_base.Mask(is_causal=True)
  bool4 = _canon_4d_aux(mask_obj.bool_mask, b_total, t_pad, s_pad, False)
  qs3 = _canon_3d_bound(mask_obj.q_start, b_total, s_pad, 0)
  qe3 = _canon_3d_bound(mask_obj.q_end, b_total, s_pad, orig_t)
  ks3 = _canon_3d_bound(mask_obj.k_start, b_total, t_pad, 0)
  ke3 = _canon_3d_bound(mask_obj.k_end, b_total, t_pad, orig_s)
  c_mask = mask_obj.causal_mask

  def _ds_tile(q_f32, k_f32, v_f32, do_f32, m_t, l_t, di_t, b_st, q_st, k_st):
    k_rep = jnp.repeat(k_f32, g, axis=2) if g > 1 else k_f32
    v_rep = jnp.repeat(v_f32, g, axis=2) if g > 1 else v_f32
    if k_rep.shape[0] == 1 and b_chunk > 1:
      k_rep = jnp.broadcast_to(k_rep, (b_chunk, *k_rep.shape[1:]))
      v_rep = jnp.broadcast_to(v_rep, (b_chunk, *v_rep.shape[1:]))
    s = jnp.einsum(
        "bqhd,bkhd->bhqk",
        q_f32,
        k_rep,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    if (
        logits_dtype is not fa_base.AUTO
        and jnp.dtype(logits_dtype) != jnp.float32
    ):
      s = s.astype(logits_dtype).astype(jnp.float32)
    s = s * scale_val
    if bias4 is not None:
      s = s + _slice_4d_aux(
          bias4, b_st, b_chunk, q_st, q_chunk, k_st, kv_chunk, jnp.float32
      )
      if (
          logits_dtype is not fa_base.AUTO
          and jnp.dtype(logits_dtype) != jnp.float32
      ):
        s = s.astype(logits_dtype).astype(jnp.float32)
    t_val = None
    if logits_soft_cap is not None:
      t_val = jnp.tanh(s / float(logits_soft_cap))
      s = float(logits_soft_cap) * t_val

    qp = q_st + jnp.arange(q_chunk, dtype=jnp.int32)
    kp = k_st + jnp.arange(kv_chunk, dtype=jnp.int32)
    valid = (qp[None, None, :, None] < orig_t) & (
        kp[None, None, None, :] < orig_s
    )
    if bool4 is not None:
      valid = valid & _slice_4d_aux(
          bool4, b_st, b_chunk, q_st, q_chunk, k_st, kv_chunk, jnp.bool_
      )
    if c_mask is not None:
      off = c_mask.offset
      if isinstance(off, jax.Array) and off.ndim > 0:
        off_r = off.reshape(-1)
        off_b = jax.lax.dynamic_slice_in_dim(
            off_r,
            jnp.where(off_r.shape[0] == 1, 0, b_st),
            1 if off_r.shape[0] == 1 else b_chunk,
            axis=0,
        )[:, None, None, None]
      else:
        off_b = off
      valid = valid & (
          qp[None, None, :, None] + off_b >= kp[None, None, None, :]
      )
      if c_mask.window_size is not None:
        valid = valid & (
            qp[None, None, :, None] + off_b
            < kp[None, None, None, :] + c_mask.window_size
        )

    def _sb(arr, st, ch):
      bs = jax.lax.dynamic_slice_in_dim(
          arr,
          jnp.where(arr.shape[0] == 1, 0, b_st),
          1 if arr.shape[0] == 1 else b_chunk,
          axis=0,
      )
      return jax.lax.dynamic_slice_in_dim(
          bs,
          jnp.where(bs.shape[2] == 1, 0, st),
          1 if bs.shape[2] == 1 else ch,
          axis=2,
      )

    if qs3 is not None:
      valid = valid & (
          qp[None, None, :, None] >= _sb(qs3, k_st, kv_chunk)[:, :, None, :]
      )
    if qe3 is not None:
      valid = valid & (
          qp[None, None, :, None] < _sb(qe3, k_st, kv_chunk)[:, :, None, :]
      )
    if ks3 is not None:
      valid = valid & (
          kp[None, None, None, :] >= _sb(ks3, q_st, q_chunk)[:, :, :, None]
      )
    if ke3 is not None:
      valid = valid & (
          kp[None, None, None, :] < _sb(ke3, q_st, q_chunk)[:, :, :, None]
      )
    valid = jnp.broadcast_to(valid, s.shape)
    s_m = jnp.where(valid, s, -jnp.inf)
    m_safe = jnp.where(jnp.isneginf(m_t), 0.0, m_t)
    p = jnp.where(
        l_t == 0.0, 0.0, jnp.exp(s_m - m_safe) / jnp.where(l_t == 0.0, 1.0, l_t)
    )
    dp = jnp.einsum(
        "bqhd,bkhd->bhqk",
        do_f32,
        v_rep,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    ds = p * (dp - di_t)
    if t_val is not None:
      ds = ds * (1.0 - t_val * t_val)
    return jnp.where(valid, ds, 0.0), p, k_rep

  use_carry_db = bias4 is not None and bias4.shape[0] < b_total
  db_init = jnp.zeros(bias4.shape, jnp.float32) if use_carry_db else None

  def _dq_outer(db_carry, idx):
    b_idx, q_idx = idx // num_q, idx % num_q
    b_st, q_st = b_idx * b_chunk, q_idx * q_chunk
    q_f32 = _slice_b_seq_f32(q4, b_st, b_chunk, q_st, q_chunk)
    do_f32 = _slice_b_seq_f32(do4, b_st, b_chunk, q_st, q_chunk)
    m_t = jax.lax.dynamic_slice(m3, (b_st, 0, q_st), (b_chunk, h_q, q_chunk))[
        ..., None
    ]
    l_t = jax.lax.dynamic_slice(l3, (b_st, 0, q_st), (b_chunk, h_q, q_chunk))[
        ..., None
    ]
    di_t = jax.lax.dynamic_slice(di3, (b_st, 0, q_st), (b_chunk, h_q, q_chunk))[
        ..., None
    ]
    dq0 = jnp.zeros((b_chunk, q_chunk, h_q, d_qk), jnp.float32)

    def _dq_kv(carry, kv_idx):
      dq_acc, db_c = carry
      k_st = kv_idx * kv_chunk
      k_f32 = _slice_b_seq_f32(k4, b_st, b_chunk, k_st, kv_chunk)
      v_f32 = _slice_b_seq_f32(v4, b_st, b_chunk, k_st, kv_chunk)
      ds, _, k_rep = _ds_tile(
          q_f32, k_f32, v_f32, do_f32, m_t, l_t, di_t, b_st, q_st, k_st
      )
      dq_acc = dq_acc + jnp.einsum(
          "bhqk,bkhd->bqhd",
          ds * scale_val,
          k_rep,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )
      db_tile = None
      if bias4 is not None and bias is not None:
        r_axes = tuple(
            ax
            for ax, sz in enumerate(bias4.shape)
            if sz == 1 and ds.shape[ax] > 1
        )
        ds_r = jnp.sum(ds, axis=r_axes, keepdims=True) if r_axes else ds
        if db_c is not None:
          sl = (
              0 if bias4.shape[0] == 1 else b_st,
              0,
              0 if bias4.shape[2] == 1 else q_st,
              0 if bias4.shape[3] == 1 else k_st,
          )
          prev = jax.lax.dynamic_slice(db_c, sl, ds_r.shape)
          db_c = jax.lax.dynamic_update_slice(db_c, prev + ds_r, sl)
        else:
          db_tile = ds_r.astype(bias.dtype)
      return (dq_acc, db_c), db_tile

    (dq_fin, db_c_out), db_tiles = jax.lax.scan(
        _dq_kv, (dq0, db_carry), jnp.arange(num_kv)
    )
    return db_c_out, (dq_fin.astype(q.dtype), db_tiles)

  db_carry_fin, (dqs, db_tiles_all) = jax.lax.scan(
      _dq_outer, db_init, jnp.arange(num_b * num_q)
  )
  dq_out = (
      dqs.reshape(num_b, num_q, b_chunk, q_chunk, h_q, d_qk)
      .swapaxes(1, 2)
      .reshape(b_total, t_pad, h_q, d_qk)[:, :orig_t]
      .reshape(*batch_dims, orig_t, h_q, d_qk)
  )

  def _dkv_outer(_, idx):
    b_idx, kv_idx = idx // num_kv, idx % num_kv
    b_st, k_st = b_idx * b_chunk, kv_idx * kv_chunk
    k_f32 = _slice_b_seq_f32(k4, b_st, b_chunk, k_st, kv_chunk)
    v_f32 = _slice_b_seq_f32(v4, b_st, b_chunk, k_st, kv_chunk)
    dk0 = jnp.zeros((b_chunk, kv_chunk, h_kv, d_qk), jnp.float32)
    dv0 = jnp.zeros((b_chunk, kv_chunk, h_kv, d_v), jnp.float32)

    def _dkv_q(carry, q_idx):
      dk_acc, dv_acc = carry
      q_st = q_idx * q_chunk
      q_f32 = _slice_b_seq_f32(q4, b_st, b_chunk, q_st, q_chunk)
      do_f32 = _slice_b_seq_f32(do4, b_st, b_chunk, q_st, q_chunk)
      m_t = jax.lax.dynamic_slice(m3, (b_st, 0, q_st), (b_chunk, h_q, q_chunk))[
          ..., None
      ]
      l_t = jax.lax.dynamic_slice(l3, (b_st, 0, q_st), (b_chunk, h_q, q_chunk))[
          ..., None
      ]
      di_t = jax.lax.dynamic_slice(
          di3, (b_st, 0, q_st), (b_chunk, h_q, q_chunk)
      )[..., None]
      ds, p, _ = _ds_tile(
          q_f32, k_f32, v_f32, do_f32, m_t, l_t, di_t, b_st, q_st, k_st
      )
      dk_step = jnp.einsum(
          "bhqk,bqhd->bkhd",
          ds * scale_val,
          q_f32,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )
      dv_step = jnp.einsum(
          "bhqk,bqhd->bkhd",
          p,
          do_f32,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )
      if g > 1:
        dk_step = jnp.sum(
            dk_step.reshape(b_chunk, kv_chunk, h_kv, g, d_qk), axis=3
        )
        dv_step = jnp.sum(
            dv_step.reshape(b_chunk, kv_chunk, h_kv, g, d_v), axis=3
        )
      return (dk_acc + dk_step, dv_acc + dv_step), None

    (dk_fin, dv_fin), _ = jax.lax.scan(_dkv_q, (dk0, dv0), jnp.arange(num_q))
    return None, (dk_fin.astype(k.dtype), dv_fin.astype(v.dtype))

  _, (dks, dvs) = jax.lax.scan(_dkv_outer, None, jnp.arange(num_b * num_kv))
  dk_out = (
      dks.reshape(num_b, num_kv, b_chunk, kv_chunk, h_kv, d_qk)
      .swapaxes(1, 2)
      .reshape(b_total, s_pad, h_kv, d_qk)[:, :orig_s]
      .reshape(*k.shape[:-3], orig_s, h_kv, d_qk)
  )
  dv_out = (
      dvs.reshape(num_b, num_kv, b_chunk, kv_chunk, h_kv, d_v)
      .swapaxes(1, 2)
      .reshape(b_total, s_pad, h_kv, d_v)[:, :orig_s]
      .reshape(*v.shape[:-3], orig_s, h_kv, d_v)
  )

  dbias_out = None
  if bias4 is not None and bias is not None:
    if db_carry_fin is not None:
      t_sl = 1 if bias4.shape[2] == 1 else orig_t
      s_sl = 1 if bias4.shape[3] == 1 else orig_s
      dbias_out = (
          db_carry_fin[:, :, :t_sl, :s_sl]
          .astype(bias.dtype)
          .reshape(bias.shape)
      )
    elif db_tiles_all is not None:
      # db_tiles_all: (num_b * num_q, num_kv, b_chunk, h_b, q_b, kv_b)
      h_b = bias4.shape[1]
      q_b = bias4.shape[2] // (1 if bias4.shape[2] == 1 else num_q)
      kv_b = bias4.shape[3] // (1 if bias4.shape[3] == 1 else num_kv)
      t_full = db_tiles_all.reshape(
          num_b, num_q, num_kv, b_chunk, h_b, q_b, kv_b
      )
      if bias4.shape[2] == 1:
        t_full = jnp.sum(
            t_full.astype(jnp.float32), axis=1, keepdims=True
        ).astype(bias.dtype)
      if bias4.shape[3] == 1:
        t_full = jnp.sum(
            t_full.astype(jnp.float32), axis=2, keepdims=True
        ).astype(bias.dtype)
      db4 = t_full.transpose(0, 3, 4, 1, 5, 2, 6).reshape(
          b_total, h_b, bias4.shape[2], bias4.shape[3]
      )
      t_sl = 1 if bias4.shape[2] == 1 else orig_t
      s_sl = 1 if bias4.shape[3] == 1 else orig_s
      dbias_out = db4[:, :, :t_sl, :s_sl].reshape(bias.shape)
  return dq_out, dk_out, dv_out, dbias_out


class PallasMosaicTpuFlashAttentionTest(test_base.AttentionTestBase):

  def __init__(self, *args):
    super().__init__(
        *args,
        attention_fn=fa.PallasMosaicTpuFlashAttention(),
        supports_bias=True,
        supports_mask=True,
        supports_indices=True,
        supports_tanh_clipping=True,
        supports_dropout=False,
        supports_vjp=True,
        supports_cross_attention=True,
        supports_precisions=True,
        supports_logits_dtype=False,
        supports_vmap=True,
        supports_is_causal=True,
    )

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  def tearDown(self):
    super().tearDown()
    _maybe_reclaim_tpu_hbm()

  def _run_test_with_inputs(self, q, k, v, *, bias=None, **kwargs):
    impl_kwargs = kwargs.setdefault("impl_kwargs", {})
    if not impl_kwargs.get("normalize_output", True):
      kwargs["test_vjp"] = False
    super()._run_test_with_inputs(q, k, v, bias=bias, **kwargs)

  def _test_bench(self, spec):
    q_s, k_s = spec["q"], spec["k"]
    q_sh = q_s.qvalue.shape if isinstance(q_s, qwix.QArray) else q_s.shape
    k_sh = k_s.qvalue.shape if isinstance(k_s, qwix.QArray) else k_s.shape
    b_tot = max(1, math.prod(q_sh[:-3]))
    dense_logits_bytes = b_tot * q_sh[-2] * q_sh[-3] * k_sh[-3] * 4
    if (
        k_sh[-3] <= 32 * 1024
        and dense_logits_bytes <= 512 * 1024 * 1024
        and q_sh[-2] == k_sh[-2]
    ):
      try:
        super()._test_bench(spec)
      except unittest.SkipTest as e:
        self.fail(f"Unexpected skipTest in _test_bench: {e}")
      return

    q_elems = b_tot * q_sh[-3] * q_sh[-2] * q_sh[-1]
    _maybe_reclaim_tpu_hbm(force_clear_caches=(q_elems >= 16 * 1024 * 1024))
    try:
      spec_copy = dict(spec)
      raw_items = (
          spec_copy.pop("q"),
          spec_copy.pop("k"),
          spec_copy.pop("v"),
          spec_copy.pop("bias", None),
          spec_copy.pop("mask", None),
      )
      init_items = []
      for idx, item in enumerate(raw_items):
        init_items.append(numerics.random_initialize(item, seed=idx))
        gc.collect()
      q, k, v, bias, mask = (
          init_items[0],
          init_items[1],
          init_items[2],
          init_items[3],
          init_items[4],
      )
      del init_items, raw_items

      is_causal = spec_copy.pop("is_causal", False)
      logits_soft_cap = spec_copy.get("logits_soft_cap")
      logits_scale = spec_copy.get("logits_scale", fa_base.AUTO)
      logits_dtype = spec_copy.get("logits_dtype", fa_base.AUTO)
      normalize_output = spec_copy.get("normalize_output", True)
      unnormalized = not normalize_output
      want_residuals = (
          bool(spec_copy.get("return_residuals", False)) or unnormalized
      )

      if logits_scale != fa_base.AUTO and isinstance(q, qwix.QArray):
        d_scale = float(typing.cast(typing.Any, logits_scale)) * math.sqrt(
            q.qvalue.shape[-1]
        )
        q = qwix.QArray(
            q.qvalue,
            (q.scale / d_scale).astype(q.scale.dtype),
            q.zero_point,
            qtype=q.qtype,
        )

      def _scale_q(q_):
        if logits_scale != fa_base.AUTO and not isinstance(q_, qwix.QArray):
          return ((q_ / logits_scale) / jnp.sqrt(q_.shape[-1])).astype(q_.dtype)
        return q_

      spec_fwd = dict(spec_copy)
      if want_residuals:
        spec_fwd["return_residuals"] = True
      default_prec = (
          jax.lax.Precision.HIGHEST
          if q.dtype == jnp.float32
          else jax.lax.Precision.DEFAULT
      )
      spec_fwd.setdefault("precision", default_prec)

      fwd_fn = jax.jit(
          lambda q_, k_, v_, b_, m_: self._attention_fn(
              _scale_q(q_),
              k_,
              v_,
              bias=b_,
              mask=m_,
              is_causal=is_causal,
              **spec_fwd,
          )
      )
      ref_fwd_fn = jax.jit(
          lambda q_, k_, v_, b_, m_: _chunked_ref_fwd(
              _scale_q(q_),
              k_,
              v_,
              bias=b_,
              mask=m_,
              is_causal=is_causal,
              logits_scale=logits_scale,
              logits_soft_cap=logits_soft_cap,
              logits_dtype=logits_dtype,
              normalize_output=True,
              return_residuals=want_residuals,
          )
      )

      is_quantized = any(isinstance(x, qwix.QArray) for x in (q, k, v))
      out_raw = fwd_fn(q, k, v, bias, mask)
      if (
          not is_quantized
          and q.nbytes + k.nbytes + v.nbytes >= 2 * 1024**3
          and not want_residuals
          and q.ndim == 4
          and bias is None
          and mask is None
      ):
        attn_act = np.asarray(jax.device_get(out_raw))
        out_raw = fwd_fn = None
        gc.collect()
        ref_parts = [
            np.asarray(
                jax.device_get(
                    ref_fwd_fn(
                        q[b0 : b0 + 64],
                        k[b0 : b0 + 64],
                        v[b0 : b0 + 64],
                        None,
                        None,
                    )
                )
            )
            for b0 in range(0, q.shape[0], 64)
        ]
        attn_ref = np.concatenate(ref_parts, axis=0)
        del ref_parts
        ref_raw = m_act = l_act = m_ref = l_ref = None
      else:
        ref_raw = ref_fwd_fn(q, k, v, bias, mask)
        if want_residuals:
          attn_act, (m_act, l_act) = out_raw
          attn_ref, (m_ref, l_ref) = ref_raw
          if unnormalized:
            lt = jnp.swapaxes(l_act, -1, -2)[..., None]
            attn_act = jnp.where(
                lt == 0.0, 0.0, attn_act / jnp.where(lt == 0.0, 1.0, lt)
            )
        else:
          attn_act, attn_ref = out_raw, ref_raw
          m_act = l_act = m_ref = l_ref = None

      atol = {jnp.float32: 5e-5, jnp.bfloat16: 2e-2, jnp.float16: 1.5e-2}[
          q.dtype.type
      ]
      rtol = {jnp.float32: 5e-5, jnp.bfloat16: 1e-2, jnp.float16: 1e-2}[
          q.dtype.type
      ]
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(attn_act)))))
      _assert_close_low_host_mem(attn_act, attn_ref, atol=atol, rtol=rtol)
      if want_residuals and not unnormalized:
        assert (
            m_act is not None
            and l_act is not None
            and m_ref is not None
            and l_ref is not None
        )
        valid_row = l_ref > 0.0
        _assert_close_low_host_mem(
            jnp.where(valid_row, m_act, 0.0),
            jnp.where(valid_row, m_ref, 0.0),
            atol=5e-2,
            rtol=2e-2,
        )
        r_err_l = jnp.abs(l_act - l_ref) / jnp.maximum(jnp.abs(l_ref), 1.0)
        self.assertLess(float(jnp.max(r_err_l)), 5e-2)
      del out_raw, ref_raw, attn_act, attn_ref, m_act, l_act, m_ref, l_ref
      del fwd_fn, ref_fwd_fn
      gc.collect()

      if not self._supports_vjp or is_quantized or want_residuals:
        return

      in_bytes = q.nbytes + k.nbytes + v.nbytes
      if in_bytes >= 2 * 1024**3:
        jax.clear_caches()
        gc.collect()

      spec_bwd = dict(spec_copy)
      spec_bwd.setdefault("precision", default_prec)
      atol_g = {jnp.float32: 1e-4, jnp.bfloat16: 5e-2, jnp.float16: 3e-2}[
          q.dtype.type
      ]
      if bias is not None and q.dtype == jnp.bfloat16:
        atol_g = 8e-2
      rtol_g = max(atol_g / 4.0, 1e-5)

      @jax.jit
      def _act_vjp(q_, k_, v_, b_, m_, do_):
        p, f_vjp = jax.vjp(
            lambda qq, kk, vv, bb: self._attention_fn(
                _scale_q(qq),
                kk,
                vv,
                bias=bb,
                mask=m_,
                is_causal=is_causal,
                **spec_bwd,
            ),
            q_,
            k_,
            v_,
            b_,
        )
        return p, f_vjp(do_)

      @jax.jit
      def _ref_vjp(q_, k_, v_, b_, m_, do_):
        q_sc, q_vjp = jax.vjp(_scale_q, q_)
        o_ref, (mr, lr) = _chunked_ref_fwd(
            q_sc,
            k_,
            v_,
            bias=b_,
            mask=m_,
            is_causal=is_causal,
            logits_scale=logits_scale,
            logits_soft_cap=logits_soft_cap,
            logits_dtype=logits_dtype,
            normalize_output=True,
            return_residuals=True,
        )
        grads = _chunked_ref_vjp(
            q_sc,
            k_,
            v_,
            b_,
            o_ref,
            mr,
            lr,
            do_,
            mask=m_,
            is_causal=is_causal,
            logits_scale=logits_scale,
            logits_soft_cap=logits_soft_cap,
            logits_dtype=logits_dtype,
        )
        (dq_r,) = q_vjp(grads[0])
        return o_ref, (dq_r, *grads[1:])

      @functools.partial(jax.jit, static_argnums=(1,))
      def _mk_dout(key, shape):
        return jax.random.normal(key, shape, dtype=jnp.float32).astype(q.dtype)

      def _check_vjp_slice(qs, ks, vs, bs, ms, seed_offset: int = 0):
        dout_s = _mk_dout(
            jax.random.PRNGKey(100 + seed_offset),
            (*qs.shape[:-1], vs.shape[-1]),
        )
        o_a, g_a = _act_vjp(qs, ks, vs, bs, ms, dout_s)
        o_r, g_r = _ref_vjp(qs, ks, vs, bs, ms, dout_s)
        _assert_close_low_host_mem(o_a, o_r, atol=atol, rtol=rtol)
        for leaf in jax.tree.leaves(g_a):
          self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
        _assert_close_low_host_mem(g_a, g_r, atol=atol_g, rtol=rtol_g)
        del dout_s, o_a, g_a, o_r, g_r
        gc.collect()

      if (
          in_bytes >= 2 * 1024**3
          and q.ndim == 4
          and bias is None
          and mask is None
      ):
        step = 32
        if fa.common.get_tpu_spec().hbm_bytes >= 24 * 1024**3:
          dout_full = _mk_dout(
              jax.random.PRNGKey(100), (*q.shape[:-1], v.shape[-1])
          )
          o_a, g_a = _act_vjp(q, k, v, None, None, dout_full)
          for leaf in jax.tree.leaves((o_a, g_a)):
            self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
          for b0 in range(0, q.shape[0], step):
            o_r, g_r = _ref_vjp(
                q[b0 : b0 + step],
                k[b0 : b0 + step],
                v[b0 : b0 + step],
                None,
                None,
                dout_full[b0 : b0 + step],
            )
            _assert_close_low_host_mem(
                o_a[b0 : b0 + step], o_r, atol=atol, rtol=rtol
            )
            g_a_s = jax.tree.map(lambda x, i=b0: x[i : i + step], g_a)
            _assert_close_low_host_mem(g_a_s, g_r, atol=atol_g, rtol=rtol_g)
            del o_r, g_r, g_a_s
          del dout_full, o_a, g_a
          gc.collect()
        else:
          for s_idx, b0 in enumerate(range(0, q.shape[0], step)):
            _check_vjp_slice(
                q[b0 : b0 + step],
                k[b0 : b0 + step],
                v[b0 : b0 + step],
                None,
                None,
                seed_offset=s_idx,
            )
      else:
        _check_vjp_slice(q, k, v, bias, mask)
    finally:
      if q_elems >= 16 * 1024 * 1024:
        _maybe_reclaim_tpu_hbm(force_clear_caches=True)

  def test_unaligned_seq_kv_bias_and_mask_vjp(self):
    self._run_test(
        q_shape=(2, 129, 4, 64),
        kv_shape=(2, 129, 4, 64),
        bias_shape=(2, 4, 129, 129),
        mask_shape=(2, 4, 129, 129),
        dtype=jnp.bfloat16,
        atol=0.02,
        atol_grads=0.04,
    )

  def _test_attention(
      self,
      q,
      k,
      v,
      do,
      mask,
      is_causal,
      logits_soft_cap,
      config=None,
      vjp_config=None,
  ):
    kwargs = dict(
        mask=mask,
        is_causal=is_causal,
        logits_soft_cap=logits_soft_cap,
        logits_scale=0.1,
    )
    vjp = fa_vjp.PallasMosaicTpuFlashAttentionVjp(config=vjp_config)
    attention_impl = fa.PallasMosaicTpuFlashAttention(config=config, vjp=vjp)

    @jax.jit
    def f_base(query, key, value, dout):
      primals, f_vjp = jax.vjp(
          functools.partial(fa_base.DotProductAttention(), **kwargs),
          query,
          key,
          value,
      )
      return primals, f_vjp(dout)

    @jax.jit
    def f(query, key, value, dout):
      primals, f_vjp = jax.vjp(
          functools.partial(attention_impl, **kwargs),
          query,
          key,
          value,
      )
      return primals, f_vjp(dout)

    out_base, (dq_base, dk_base, dv_base) = f_base(q, k, v, do)
    out, (dq, dk, dv) = f(q, k, v, do)

    atol = 0.035 if logits_soft_cap else 0.15
    with self.subTest("output"):
      chex.assert_trees_all_close(out, out_base, atol=atol)
    atol = 0.15 if logits_soft_cap else 1.5
    with self.subTest("dq"):
      chex.assert_trees_all_close(dq, dq_base, atol=atol)
    atol = 0.13 if logits_soft_cap else 1.2
    with self.subTest("dk"):
      chex.assert_trees_all_close(dk, dk_base, atol=atol)
    atol = 0.03 if logits_soft_cap else 0.15
    with self.subTest("dv"):
      chex.assert_trees_all_close(dv, dv_base, atol=atol)

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      num_kv_heads=[1, 2, 4],
      masking=[None, "causal", "bool"],
      logits_soft_cap=[None, 3.4],
  )
  def test_simple(self, dtype, num_kv_heads, masking, logits_soft_cap):
    head_dim = 32
    q_seq_len = 128
    kv_seq_len = 128
    num_q_heads = 4
    batch_size = 2

    q = jax.ShapeDtypeStruct(
        (batch_size, q_seq_len, num_q_heads, head_dim), dtype
    )
    k = jax.ShapeDtypeStruct(
        (batch_size, kv_seq_len, num_kv_heads, head_dim), dtype
    )
    v = jax.ShapeDtypeStruct(
        (batch_size, kv_seq_len, num_kv_heads, head_dim), dtype
    )
    is_causal = masking == "causal"
    mask = (
        jax.ShapeDtypeStruct((1, 1, q_seq_len, kv_seq_len), dtype=jnp.bool_)
        if masking == "bool"
        else None
    )
    do = jax.ShapeDtypeStruct(
        (batch_size, q_seq_len, num_q_heads, head_dim), dtype=dtype
    )
    q, k, v, mask, do = numerics.random_initialize((q, k, v, mask, do))
    self._test_attention(q, k, v, do, mask, is_causal, logits_soft_cap)

  @parameterized.parameters(*precision_utils.SUPPORTED_PRECISIONS)
  def test_precision(self, precision):
    supported = precision in {
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9,
        jax.lax.DotAlgorithmPreset.F16_F16_F32,
        jax.lax.DotAlgorithmPreset.F32_F32_F32,
    }
    dtype = precision_utils.precision_input_dtype(precision)
    atol = {
        jax.lax.DotAlgorithmPreset.F32_F32_F32: 5e-6,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9: 5e-6,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6: 5e-6,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3: 5e-4,
        jax.lax.DotAlgorithmPreset.F16_F16_F32: 1e-3,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32: 2e-2,
    }.get(precision, 1e-2)
    self._run_test(
        (2, 256, 4, 64),
        dtype=dtype,
        impl_kwargs=dict(precision=precision),
        bias_shape=(2, 4, 256, 256),
        atol=atol,
        expect_supported=supported,
    )

  def test_autotune_configs(self):
    q_shape = (2, 256, 4, 32)
    q, k, v, do = numerics.random_initialize((
        jax.ShapeDtypeStruct(q_shape, jnp.float32),
        jax.ShapeDtypeStruct(q_shape, jnp.float32),
        jax.ShapeDtypeStruct(q_shape, jnp.float32),
        jax.ShapeDtypeStruct(q_shape, jnp.float32),
    ))
    attention_fn = fa.PallasMosaicTpuFlashAttention()
    bound_args = attention_fn.bind(q, k, v)
    configs = attention_fn._get_autotuning_configs(bound_args)
    self.assertNotEmpty(configs)
    for config in configs:
      with self.subTest(f"{config=}"):
        self._test_attention(
            q,
            k,
            v,
            do,
            mask=None,
            is_causal=False,
            logits_soft_cap=None,
            config=config,
        )

  def test_autotune_vjp(self):
    q_shape = (2, 512, 4, 128)
    q, k, v, do = numerics.random_initialize((
        jax.ShapeDtypeStruct(q_shape, jnp.float32),
        jax.ShapeDtypeStruct(q_shape, jnp.float32),
        jax.ShapeDtypeStruct(q_shape, jnp.float32),
        jax.ShapeDtypeStruct(q_shape, jnp.float32),
    ))
    residuals = (
        jnp.zeros((2, 4, 512), dtype=jnp.float32),
        jnp.zeros((2, 4, 512), dtype=jnp.float32),
    )
    out = jnp.zeros(q_shape, dtype=jnp.float32)
    attention_fn = fa.PallasMosaicTpuFlashAttention()
    vjp_op = typing.cast(
        fa_vjp.PallasMosaicTpuFlashAttentionVjp, attention_fn.vjp
    )
    bound_args = vjp_op.bind(
        residuals,
        out,
        do,
        q,
        k,
        v,
        bias=None,
        logits_scale=0.1,
        mask=fa_base.Mask(),
        precision=(
            jax.lax.DotAlgorithmPreset.DEFAULT,
            jax.lax.DotAlgorithmPreset.DEFAULT,
        ),
        logits_dtype=jnp.float32,
        logits_soft_cap=None,
        dropout_mask=None,
        dropout_rate=0.0,
        paging_info=None,
        q_indices=None,
        k_indices=None,
        normalize_output=True,
        return_residuals=False,
    )
    configs = vjp_op._get_autotuning_configs(bound_args)
    self.assertNotEmpty(configs)
    for config in configs:
      with self.subTest(f"{config=}"):
        self._test_attention(
            q,
            k,
            v,
            do,
            mask=None,
            is_causal=False,
            logits_soft_cap=None,
            vjp_config=config,
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="hm_sm_sm_d64_causal",
          q_shape=(1, 2048, 4, 64),
          d_out=None,
          is_causal=True,
          tiles=(1024, 1024, 256),
          layouts=(1, 2, 2),
      ),
      dict(
          testcase_name="sm_sm_sm_d192_dout128",
          q_shape=(2, 1024, 4, 192),
          d_out=128,
          is_causal=True,
          tiles=(1024, 1024, 512),
          layouts=(2, 2, 2),
      ),
      dict(
          testcase_name="sm_hm_hm_d128",
          q_shape=(1, 2048, 4, 128),
          d_out=None,
          is_causal=False,
          tiles=(2048, 2048, 256),
          layouts=(2, 1, 1),
      ),
      dict(
          testcase_name="hm_tile_4096_d128",
          q_shape=(1, 4096, 2, 128),
          d_out=None,
          is_causal=False,
          tiles=(4096, 4096, 256),
          layouts=(1, 1, 1),
      ),
      dict(
          testcase_name="diag_split_d64_causal",
          q_shape=(2, 512, 4, 64),
          d_out=None,
          is_causal=True,
          tiles=(512, 512, 256),
          layouts=(2, 2, 2),
      ),
  )
  def test_new_autotuning_candidate_numerics(
      self, q_shape, d_out, is_causal, tiles, layouts
  ):
    v_shape = q_shape if d_out is None else (*q_shape[:-1], d_out)
    q, k, v, do = numerics.random_initialize((
        jax.ShapeDtypeStruct(q_shape, jnp.bfloat16),
        jax.ShapeDtypeStruct(q_shape, jnp.bfloat16),
        jax.ShapeDtypeStruct(v_shape, jnp.bfloat16),
        jax.ShapeDtypeStruct(v_shape, jnp.bfloat16),
    ))
    bq, bkv, bkv_c = tiles
    q_lay, k_lay, v_lay = (fa.QKVLayout(x) for x in layouts)
    config = fa.Config(
        block_q=bq,
        block_kv=bkv,
        block_kv_compute=bkv_c,
        q_layout=q_lay,
        k_layout=k_lay,
        v_layout=v_lay,
    )
    hm = fa.QKVLayout.HEAD_DIM_MINOR
    vjp_config = fa_vjp.Config(
        block_q_dkv=min(bq, 1024),
        block_kv_dkv=min(bkv, 2048),
        block_kv_dkv_compute=bkv_c,
        q_layout=hm,
        k_layout=hm,
        v_layout=hm,
    )
    self._test_attention(
        q,
        k,
        v,
        do,
        mask=None,
        is_causal=is_causal,
        logits_soft_cap=None,
        config=config,
        vjp_config=vjp_config,
    )

  @parameterized.named_parameters(
      ("bf16_gqa_1024", 1024, 2, jnp.bfloat16, True),
      ("bf16_non_pow2_768", 768, 8, jnp.bfloat16, True),
      ("fp32_mha_1024", 1024, 8, jnp.float32, False),
  )
  def test_long_seq_numerics(self, seq_len, num_kv_heads, dtype, is_causal):
    q = jax.ShapeDtypeStruct((2, seq_len, 8, 128), dtype)
    kv = jax.ShapeDtypeStruct((2, seq_len, num_kv_heads, 128), dtype)
    q, k, v, do = numerics.random_initialize((q, kv, kv, q))
    self._test_attention(
        q, k, v, do, mask=None, is_causal=is_causal, logits_soft_cap=None
    )

  @parameterized.product(
      q_layout=[fa.QKVLayout.HEAD_DIM_MINOR, fa.QKVLayout.SEQ_MINOR],
      k_layout=[fa.QKVLayout.HEAD_DIM_MINOR, fa.QKVLayout.SEQ_MINOR],
      v_layout=[fa.QKVLayout.HEAD_DIM_MINOR, fa.QKVLayout.SEQ_MINOR],
  )
  def test_qkv_layouts(self, q_layout, k_layout, v_layout):
    cfg = fa.Config(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        q_layout=q_layout,
        k_layout=k_layout,
        v_layout=v_layout,
    )
    impl = fa.PallasMosaicTpuFlashAttention(config=cfg)
    self._run_test(
        (2, 256, 4, 128),
        kv_shape=(2, 256, 2, 128),
        is_causal=True,
        impl=impl,
        ref_impl=fa_base.DotProductAttention(),
        atol=1e-5,
        atol_grads=5e-5,
    )

  def test_qwix_qarray_combinations(self):
    q, k, v, bias = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 193, 8, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 384, 2, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 384, 2, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8, 193, 384), jnp.bfloat16),
    ))
    mask = fa_base.Mask(
        causal_mask=fa_base.CausalMask(offset=64, window_size=128)
    )
    for qtype, tiled in [
        (jnp.int8, None),
        (jnp.int8, {0: 1, 1: 1, 2: 1, 3: 64}),
        (jnp.int4, {0: 1, 1: 1, 2: 1, 3: 64}),
    ]:
      if tiled is None:
        q_fn = functools.partial(
            qwix.quantize, qtype=qtype, channelwise_axes=(0, 1, 2)
        )
      else:
        q_fn = functools.partial(qwix.quantize, qtype=qtype, tiled_axes=tiled)
      kq, vq = q_fn(k), q_fn(v)
      act = jax.jit(
          lambda qq, kk, vv, bb: self._attention_fn(
              qq, kk, vv, bias=bb, mask=mask
          )
      )(q, kq, vq, bias)
      ref = jax.jit(
          lambda qq, kk, vv, bb: fa_base.DotProductAttention()(
              qq.astype(jnp.float32),
              qwix.dequantize(kk).astype(jnp.float32),
              qwix.dequantize(vv).astype(jnp.float32),
              bias=bb.astype(jnp.float32),
              mask=mask,
              precision=jax.lax.Precision.HIGHEST,
          ).astype(jnp.bfloat16)
      )(q, kq, vq, bias)
      test_utils.assert_trees_all_close(act, ref, atol=2.5e-2, rtol=2e-2)

    qq_i4 = qwix.quantize(q, jnp.int4, tiled_axes={0: 1, 1: 1, 2: 1, 3: 64})
    kq_i4 = qwix.quantize(k, jnp.int4, tiled_axes={0: 1, 1: 1, 2: 1, 3: 64})
    vq_i4 = qwix.quantize(v, jnp.int4, tiled_axes={0: 1, 1: 1, 2: 1, 3: 64})
    act_q4 = jax.jit(
        lambda qq, kk, vv, bb: self._attention_fn(
            qq, kk, vv, bias=bb, mask=mask
        )
    )(qq_i4, kq_i4, vq_i4, bias)
    ref_q4 = jax.jit(
        lambda qq, kk, vv, bb: fa_base.DotProductAttention()(
            qwix.dequantize(qq).astype(jnp.float32),
            qwix.dequantize(kk).astype(jnp.float32),
            qwix.dequantize(vv).astype(jnp.float32),
            bias=bb.astype(jnp.float32),
            mask=mask,
            precision=jax.lax.Precision.HIGHEST,
        ).astype(jnp.bfloat16)
    )(qq_i4, kq_i4, vq_i4, bias)
    test_utils.assert_trees_all_close(act_q4, ref_q4, atol=3e-2, rtol=2.5e-2)

    bad_k = qwix.QArray(
        jnp.zeros((2, 128, 2, 128), jnp.int8),
        jnp.ones((2, 128, 2, 1), jnp.float32),
        jnp.zeros((2, 128, 2, 1), jnp.int8),
        qtype=jnp.int8,
    )
    with self.assertRaises(NotImplementedError):
      self._attention_fn(q[:, :128], bad_k, bad_k)

    paging = fa_base.PagingInfo(
        num_active_pages=jnp.array([1, 1], dtype=jnp.int32),
        active_page_indices=jnp.zeros((2, 2), dtype=jnp.int32),
        lengths=jnp.array([16, 16], dtype=jnp.int32),
    )
    with self.assertRaises(NotImplementedError):
      self._attention_fn(q[:, :16], k[:, :16], v[:, :16], paging_info=paging)

  @parameterized.parameters(
      ((4, 8, 192, 256),),
      ((1, 8, 192, 256),),
      ((4, 1, 192, 256),),
      ((1, 1, 192, 256),),
      ((4, 8, 1, 256),),
      ((4, 8, 192, 1),),
      ((1, 1, 1, 1),),
      ((1, 192, 256),),
      ((8, 192, 256),),
  )
  def test_bias_broadcast_and_dbias_vjp_matrix(self, bias_shape):
    self._run_test(
        q_shape=(4, 192, 8, 64),
        kv_shape=(4, 256, 2, 64),
        bias_shape=bias_shape,
        dtype=jnp.float32,
        ref_impl=fa_base.DotProductAttention(),
        atol=2e-5,
        atol_grads=1e-4,
    )

  @parameterized.parameters(
      (-64, None),
      (-7, 128),
      (0, 31),
      (13, 128),
      (128, None),
      ("scalar_arr", 128),
      ("batch_arr", 128),
  )
  def test_causal_mask_offsets_and_sliding_windows_vjp(self, off_kind, win):
    if off_kind == "batch_arr":
      q, k, v, dout = numerics.random_initialize((
          jax.ShapeDtypeStruct((2, 192, 4, 64), jnp.float32),
          jax.ShapeDtypeStruct((2, 320, 2, 64), jnp.float32),
          jax.ShapeDtypeStruct((2, 320, 2, 64), jnp.float32),
          jax.ShapeDtypeStruct((2, 192, 4, 64), jnp.float32),
      ))
      off_vec = jnp.array([0, 32], dtype=jnp.int32)
      fn_act = jax.vmap(
          lambda qb, kb, vb, ob: self._attention_fn(
              qb,
              kb,
              vb,
              mask=fa_base.Mask(
                  causal_mask=fa_base.CausalMask(offset=ob, window_size=win)
              ),
              precision=jax.lax.Precision.HIGHEST,
          ),
          in_axes=(0, 0, 0, 0),
      )
      fn_ref = jax.vmap(
          lambda qb, kb, vb, ob: fa_base.DotProductAttention()(
              qb,
              kb,
              vb,
              mask=fa_base.Mask(
                  causal_mask=fa_base.CausalMask(offset=ob, window_size=win)
              ),
              precision=jax.lax.Precision.HIGHEST,
          ),
          in_axes=(0, 0, 0, 0),
      )
      o_a, vjp_a = jax.jit(
          lambda qq, kk, vv: jax.vjp(
              lambda a, b, c: fn_act(a, b, c, off_vec), qq, kk, vv
          )
      )(q, k, v)
      o_r, vjp_r = jax.jit(
          lambda qq, kk, vv: jax.vjp(
              lambda a, b, c: fn_ref(a, b, c, off_vec), qq, kk, vv
          )
      )(q, k, v)
      test_utils.assert_trees_all_close(o_a, o_r, atol=2e-5, rtol=2e-5)
      test_utils.assert_trees_all_close(
          vjp_a(dout), vjp_r(dout), atol=8e-5, rtol=8e-5
      )
      return
    off = (
        jnp.array(16, dtype=jnp.int32) if off_kind == "scalar_arr" else off_kind
    )
    mask = fa_base.Mask(
        causal_mask=fa_base.CausalMask(offset=off, window_size=win)
    )
    self._run_test(
        q_shape=(2, 192, 4, 64),
        kv_shape=(2, 320, 2, 64),
        impl_kwargs=dict(mask=mask),
        ref_impl=fa_base.DotProductAttention(),
        ref_kwargs=dict(mask=mask),
        atol=2e-5,
        atol_grads=8e-5,
    )

  def test_q_k_start_end_indices_and_all_masked_rows_vjp(self):
    # Include empty rows (`k_start >= k_end` for first 40 rows of batch 0).
    k_start = jnp.array([[200] * 40 + [16] * 216, [0] * 256], dtype=jnp.int32)[
        :, None, :
    ]
    k_end = jnp.array([[100] * 40 + [180] * 216, [200] * 256], dtype=jnp.int32)[
        :, None, :
    ]
    q_start = jnp.array([[[0]], [[8]]], dtype=jnp.int32)
    q_end = jnp.array([[[240]], [[256]]], dtype=jnp.int32)
    mask = fa_base.Mask(
        q_start=q_start, q_end=q_end, k_start=k_start, k_end=k_end
    )
    q, k, v, bias, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 256, 4, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 256, 2, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 256, 2, 64), jnp.float32),
        jax.ShapeDtypeStruct((1, 4, 256, 256), jnp.float32),
        jax.ShapeDtypeStruct((2, 256, 4, 64), jnp.float32),
    ))
    mask_arr = mask.as_array(256, 256)
    assert mask_arr is not None
    valid_row = jnp.swapaxes(jnp.any(mask_arr, axis=-1), -1, -2)[..., None]
    fn_act = lambda qq, kk, vv, bb: self._attention_fn(
        qq, kk, vv, bias=bb, mask=mask, precision=jax.lax.Precision.HIGHEST
    )
    fn_ref = lambda qq, kk, vv, bb: jnp.where(
        valid_row,
        fa_base.DotProductAttention()(
            qq, kk, vv, bias=bb, mask=mask, precision=jax.lax.Precision.HIGHEST
        ),
        0.0,
    )
    o_a, vjp_a = jax.jit(lambda *a: jax.vjp(fn_act, *a))(q, k, v, bias)
    o_r, vjp_r = jax.jit(lambda *a: jax.vjp(fn_ref, *a))(q, k, v, bias)
    g_a = vjp_a(dout)
    g_r = vjp_r(dout)
    chex.assert_trees_all_equal(o_a[0, :40], jnp.zeros_like(o_a[0, :40]))
    chex.assert_trees_all_equal(o_a[0, 240:], jnp.zeros_like(o_a[0, 240:]))
    chex.assert_trees_all_equal(o_a[1, :8], jnp.zeros_like(o_a[1, :8]))
    for leaf in jax.tree.leaves((o_a, g_a)):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
    test_utils.assert_trees_all_close(o_a, o_r, atol=2e-5, rtol=2e-5)
    test_utils.assert_trees_all_close(g_a, g_r, atol=1e-4, rtol=1e-4)

    q_idx = ((jnp.arange(192, dtype=jnp.int32) * 2) % 256)[None, :]
    k_idx = ((jnp.arange(256, dtype=jnp.int32) * 3) % 256)[None, :]
    c_m = fa_base.Mask(causal_mask=fa_base.CausalMask(window_size=96))
    self._run_test(
        q_shape=(2, 192, 4, 64),
        kv_shape=(2, 256, 2, 64),
        impl_kwargs=dict(mask=c_m, q_indices=q_idx, k_indices=k_idx),
        ref_impl=fa_base.DotProductAttention(),
        ref_kwargs=dict(mask=c_m, q_indices=q_idx, k_indices=k_idx),
        atol=2e-5,
        atol_grads=8e-5,
    )

  def test_asymmetric_head_dim_192_128_and_non_pow2_gqa_vjp(self):
    q, k, v, bias = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 256, 8, 192), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 256, 2, 192), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 256, 2, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8, 256, 256), jnp.bfloat16),
    ))
    self._run_test_with_inputs(
        q,
        k,
        v,
        bias=bias,
        impl_kwargs=dict(is_causal=True, logits_soft_cap=30.0),
        ref_impl=fa_base.DotProductAttention(),
        ref_kwargs=dict(is_causal=True, logits_soft_cap=30.0),
        atol=2e-2,
        atol_grads=5e-2,
    )
    # Non-power-of-2 GQA (`H_q=6, H_kv=2, G=3`) + high head count
    # (`H_q=36, H_kv=4`).
    for h_q, h_kv in [(6, 2), (36, 4)]:
      self._run_test(
          q_shape=(2, 192, h_q, 64),
          kv_shape=(2, 256, h_kv, 64),
          impl_kwargs=dict(is_causal=True),
          ref_impl=fa_base.DotProductAttention(),
          ref_kwargs=dict(is_causal=True),
          atol=2e-5,
          atol_grads=8e-5,
      )

  def test_normalize_output_fwd_and_residuals(self):
    # `normalize_output=False` forward with tied row maxima; VJP unsupported.
    q_t, _, v_t = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.float32),
    ))
    k_ties = jnp.zeros_like(q_t)
    self._run_test_with_inputs(
        q_t,
        k_ties,
        v_t,
        impl_kwargs=dict(normalize_output=False, is_causal=True),
        ref_impl=fa_base.DotProductAttention(),
        ref_kwargs=dict(normalize_output=False, is_causal=True),
        atol=2e-5,
    )
    with self.assertRaisesRegex(NotImplementedError, "normalize_output"):
      _, vjp_fn = jax.vjp(
          lambda qq, kk, vv: self._attention_fn(
              qq, kk, vv, normalize_output=False
          ),
          q_t,
          k_ties,
          v_t,
      )
      vjp_fn(v_t)
    # `return_residuals=True` + `combine_partial_results`.
    q_r, k_r, v_r = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 192, 4, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 512, 2, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 512, 2, 64), jnp.float32),
    ))
    full_o, (full_m, full_l) = self._attention_fn(
        q_r,
        k_r,
        v_r,
        return_residuals=True,
        precision=jax.lax.Precision.HIGHEST,
    )
    o1, (m1, l1) = self._attention_fn(
        q_r,
        k_r[:, :256],
        v_r[:, :256],
        normalize_output=False,
        return_residuals=True,
        precision=jax.lax.Precision.HIGHEST,
    )
    o2, (m2, l2) = self._attention_fn(
        q_r,
        k_r[:, 256:],
        v_r[:, 256:],
        normalize_output=False,
        return_residuals=True,
        precision=jax.lax.Precision.HIGHEST,
    )
    comb_o, (comb_m, comb_l) = fa_base.combine_partial_results(
        jnp.stack([o1, o2]),
        (jnp.stack([m1, m2]), jnp.stack([l1, l2])),
        normalize_output=True,
    )
    test_utils.assert_trees_all_close(comb_o, full_o, atol=1e-5, rtol=1e-5)
    test_utils.assert_trees_all_close(
        (comb_m, comb_l), (full_m, full_l), atol=1e-5, rtol=1e-5
    )

  def test_shard_map_seq_q_with_autotuning_cache_enabled(self):
    num_shards = math.gcd(2048, jax.device_count())
    mesh = jax.sharding.Mesh(jax.devices()[:num_shards], ("seq",))
    pspec = jax.sharding.PartitionSpec
    q_sharding = jax.sharding.NamedSharding(
        mesh, pspec(None, "seq", None, None)
    )
    rep_sharding = jax.sharding.NamedSharding(mesh, pspec())

    q, k, v, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 2048, 8, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 2048, 2, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 2048, 2, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 2048, 8, 128), jnp.bfloat16),
    ))
    ref_op = fa_base.DotProductAttention()

    @jax.jit
    def run_ref(qq, kk, vv, do):
      o_r, f_vjp = jax.vjp(
          lambda a, b, c: ref_op(a, b, c, is_causal=True), qq, kk, vv
      )
      return o_r, f_vjp(do)

    out_ref, grads_ref = run_ref(q, k, v, dout)

    with config_lib.ignore_autotuning_cache(False):
      op = fa.PallasMosaicTpuFlashAttention()
      for cache_dict, cfg_cls in (
          (op.get_autotuning_cache(), fa.Config),
          (
              typing.cast(
                  fa_vjp.PallasMosaicTpuFlashAttentionVjp, op.vjp
              ).get_autotuning_cache(),
              fa_vjp.Config,
          ),
      ):
        for data in cache_dict.values():
          for cfg in data:
            self.assertIsInstance(cfg, cfg_cls)

      q_sh = jax.device_put(q, q_sharding)
      k_sh = jax.device_put(k, rep_sharding)
      v_sh = jax.device_put(v, rep_sharding)
      do_sh = jax.device_put(dout, q_sharding)

      out_qs = jax.jit(
          lambda qq, kk, vv: op(
              qq, kk, vv, is_causal=True, q_sharding=q_sharding
          ),
          in_shardings=(q_sharding, rep_sharding, rep_sharding),
          out_shardings=q_sharding,
      )(q_sh, k_sh, v_sh)
      test_utils.assert_trees_all_close(out_qs, out_ref, atol=2.5e-2, rtol=2e-2)

      @jax.jit
      @functools.partial(
          jax.shard_map,
          mesh=mesh,
          in_specs=(
              pspec(None, "seq", None, None),
              pspec(None, None, None, None),
              pspec(None, None, None, None),
              pspec(None, "seq", None, None),
          ),
          out_specs=(
              pspec(None, "seq", None, None),
              pspec(None, "seq", None, None),
              pspec(None, None, None, None),
              pspec(None, None, None, None),
          ),
          check_vma=False,
      )
      def run_sm(q_loc, k_rep, v_rep, do_loc):
        idx = jax.lax.axis_index("seq")
        loc_t = q_loc.shape[1]
        q_idx = (idx * loc_t + jnp.arange(loc_t, dtype=jnp.int32))[None, :]
        k_idx = jnp.arange(k_rep.shape[1], dtype=jnp.int32)[None, :]
        o_loc, f_vjp = jax.vjp(
            lambda a, b, c: op(
                a, b, c, is_causal=True, q_indices=q_idx, k_indices=k_idx
            ),
            q_loc,
            k_rep,
            v_rep,
        )
        dq_loc, dk_p, dv_p = f_vjp(do_loc)
        return (
            o_loc,
            dq_loc,
            jax.lax.psum(dk_p, "seq"),
            jax.lax.psum(dv_p, "seq"),
        )

      out_sm, dq_sm, dk_sm, dv_sm = run_sm(q_sh, k_sh, v_sh, do_sh)
      test_utils.assert_trees_all_close(out_sm, out_ref, atol=2.5e-2, rtol=2e-2)
      test_utils.assert_trees_all_close(
          (dq_sm, dk_sm, dv_sm), grads_ref, atol=6e-2, rtol=3e-2
      )

  def test_vmap_broadcast_2d_dbias_block_b(self):
    ref_op = fa_base.DotProductAttention()
    vjp_b4 = fa_vjp.PallasMosaicTpuFlashAttentionVjp(
        config=fa_vjp.Config(
            block_q_dkv=256,
            block_kv_dkv=256,
            block_kv_dkv_compute=256,
            block_b=4,
        )
    )
    op_b4 = fa.PallasMosaicTpuFlashAttention(vjp=vjp_b4)

    q_s, k_s, v_s, do_s, bias_s = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 8, 256, 4, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 8, 256, 4, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 8, 256, 4, 64), jnp.float32),
        jax.ShapeDtypeStruct((2, 8, 256, 4, 64), jnp.float32),
        jax.ShapeDtypeStruct((1, 4, 256, 256), jnp.float32),
    ))
    prec_hi = jax.lax.Precision.HIGHEST

    def loss_fn(impl, qq, kk, vv, do, bb):
      return jnp.sum(impl(qq, kk, vv, bias=bb, precision=prec_hi) * do)

    vg_act = jax.jit(
        jax.vmap(
            jax.value_and_grad(
                functools.partial(loss_fn, op_b4), argnums=(0, 1, 2, 4)
            ),
            in_axes=(0, 0, 0, 0, None),
        )
    )
    vg_ref = jax.jit(
        jax.vmap(
            jax.value_and_grad(
                functools.partial(loss_fn, ref_op), argnums=(0, 1, 2, 4)
            ),
            in_axes=(0, 0, 0, 0, None),
        )
    )
    val_a, grads_a = vg_act(q_s, k_s, v_s, do_s, bias_s)
    val_r, grads_r = vg_ref(q_s, k_s, v_s, do_s, bias_s)
    test_utils.assert_trees_all_close(val_a, val_r, atol=2e-4, rtol=2e-4)
    test_utils.assert_trees_all_close(grads_a, grads_r, atol=2e-4, rtol=2e-4)

    grad_outer_act = jax.jit(
        jax.grad(
            lambda qq, kk, vv, bb: jnp.sum(
                jax.vmap(
                    lambda a, b, c, d: op_b4(
                        a, b, c, bias=d, precision=prec_hi
                    ),
                    in_axes=(0, 0, 0, None),
                )(qq, kk, vv, bb)
                * do_s
            ),
            argnums=(0, 1, 2, 3),
        )
    )
    grad_outer_ref = jax.jit(
        jax.grad(
            lambda qq, kk, vv, bb: jnp.sum(
                jax.vmap(
                    lambda a, b, c, d: ref_op(
                        a, b, c, bias=d, precision=prec_hi
                    ),
                    in_axes=(0, 0, 0, None),
                )(qq, kk, vv, bb)
                * do_s
            ),
            argnums=(0, 1, 2, 3),
        )
    )
    test_utils.assert_trees_all_close(
        grad_outer_act(q_s, k_s, v_s, bias_s),
        grad_outer_ref(q_s, k_s, v_s, bias_s),
        atol=2e-4,
        rtol=2e-4,
    )

    q_l, k_l, v_l, do_l, bias_l = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 128, 512, 4, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 128, 512, 4, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 128, 512, 4, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 128, 512, 4, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 4, 512, 512), jnp.bfloat16),
    ))
    vjp_b1 = fa_vjp.PallasMosaicTpuFlashAttentionVjp(
        config=fa_vjp.Config(
            block_q_dkv=256,
            block_kv_dkv=256,
            block_kv_dkv_compute=256,
            block_b=1,
        )
    )
    op_b1 = fa.PallasMosaicTpuFlashAttention(vjp=vjp_b1)
    vg_ref_l = jax.jit(
        jax.vmap(
            jax.value_and_grad(
                lambda qq, kk, vv, do, bb: jnp.sum(
                    ref_op(qq, kk, vv, bias=bb).astype(jnp.float32)
                    * do.astype(jnp.float32)
                ),
                argnums=(0, 1, 2, 4),
            ),
            in_axes=(0, 0, 0, 0, None),
        )
    )
    val_rl, grads_rl = vg_ref_l(q_l, k_l, v_l, do_l, bias_l)

    for sub_name, impl_op in (("block_b_4", op_b4), ("chunked_b_1", op_b1)):
      with self.subTest(sub_name):
        vg_act_l = jax.jit(
            jax.vmap(
                jax.value_and_grad(
                    lambda qq, kk, vv, do, bb, fn=impl_op: jnp.sum(
                        fn(qq, kk, vv, bias=bb).astype(jnp.float32)
                        * do.astype(jnp.float32)
                    ),
                    argnums=(0, 1, 2, 4),
                ),
                in_axes=(0, 0, 0, 0, None),
            )
        )
        compiled = vg_act_l.lower(q_l, k_l, v_l, do_l, bias_l).compile()
        mem = compiled.memory_analysis()
        self.assertIsNotNone(mem)
        self.assertLess(mem.temp_size_in_bytes, 2560 * 1024 * 1024)
        val_al, grads_al = compiled(q_l, k_l, v_l, do_l, bias_l)
        test_utils.assert_trees_all_close(val_al, val_rl, atol=2e-1, rtol=2e-2)
        test_utils.assert_trees_all_close(
            grads_al, grads_rl, atol=1.5e-1, rtol=5e-2
        )

  def test_normalize_output_false_fwd_memory_scaling(self):
    op = fa.PallasMosaicTpuFlashAttention()

    def stats(s: int) -> tuple[int, int]:
      qs = jax.ShapeDtypeStruct((1, s, 16, 128), jnp.bfloat16)
      f = lambda q, k, v: op(q, k, v, is_causal=True, normalize_output=False)
      comp = jax.jit(f).lower(qs, qs, qs).compile()
      info = comp.memory_analysis()
      assert info is not None
      return int(info.peak_memory_in_bytes), int(info.temp_size_in_bytes)

    (pk1, _), (pk4, _) = stats(1024), stats(4096)
    self.assertBetween(pk4 / max(pk1, 1), 1.0, 6.0)
    self.assertLess(stats(8192)[1], 192 * 1024 * 1024)
    pk16, tp16 = stats(16384)
    self.assertLess(tp16, 320 * 1024 * 1024)
    self.assertBetween(pk16 / max(pk4, 1), 1.0, 6.0)

  @parameterized.named_parameters(
      ("single_g3", "single_g3"),
      ("fused_g3", "fused_g3"),
      ("split_u_g3", "split_u_g3"),
      ("split_dq_g4", "split_dq_g4"),
      ("split_dkv_g4", "split_dkv_g4"),
      ("fold_gqa_hkv_ks_g4", "fold_gqa_hkv_ks_g4"),
      ("static_1d_np_g4", "static_1d_np_g4"),
  )
  def test_unfolded_gqa_bounds_all_vjp_regimes(self, case_id):
    b, d = 2, 64
    dt = jnp.bfloat16
    prec = jax.lax.Precision.DEFAULT
    if case_id == "single_g3":
      t, s, hq, hkv = 128, 128, 6, 2
    elif case_id == "fused_g3":
      t, s, hq, hkv = 256, 256, 6, 2
    elif case_id in ("fold_gqa_hkv_ks_g4", "static_1d_np_g4"):
      t, s, hq, hkv = 256, 512, 8, 2
    elif case_id in ("split_dq_g4", "split_dkv_g4"):
      t, s, hq, hkv = 128, 1280, 8, 2
    else:
      t, s, hq, hkv = 128, 1280, 6, 2

    seed = 5150 + sum(ord(c) for c in case_id)
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    q = jax.random.normal(keys[0], (b, t, hq, d)).astype(dt)
    k = jax.random.normal(keys[1], (b, s, hkv, d)).astype(dt)
    v = jax.random.normal(keys[2], (b, s, hkv, d)).astype(dt)
    dout = jax.random.normal(keys[3], (b, t, hq, d)).astype(dt)

    def _mk_q_bnd(h_dim: int, s_len: int, q_lim: int):
      bb = jnp.arange(b, dtype=jnp.int32)[:, None, None]
      hh = jnp.arange(h_dim, dtype=jnp.int32)[None, :, None]
      jj = jnp.arange(s_len, dtype=jnp.int32)[None, None, :]
      keep = (jj % 4) == 0
      qs_v = ((hh + 1) * q_lim) // (3 * h_dim) + bb * 3 + (jj % 3)
      qe_v = q_lim - ((hh + 1) * q_lim) // (3 * h_dim) - bb * 3 - (jj % 3)
      qs = jnp.where(keep, 0, qs_v)
      qe = jnp.where(keep, q_lim + 64, qe_v)
      return qs.astype(jnp.int32), qe.astype(jnp.int32)

    def _mk_k_bnd(h_dim: int):
      bb = jnp.arange(b, dtype=jnp.int32)[:, None, None]
      hh = jnp.arange(h_dim, dtype=jnp.int32)[None, :, None]
      ii = jnp.arange(t, dtype=jnp.int32)[None, None, :]
      ks = 4 + (hh * 5 + bb * 3 + ii) % 16
      ke = s - 4 - (hh * 7 + bb * 5 + ii) % 24
      return ks.astype(jnp.int32), ke.astype(jnp.int32)

    q_indices = None
    k_indices = None
    if case_id == "static_1d_np_g4":
      ii = jnp.arange(t, dtype=jnp.int32)
      ks_np = jax.device_get(4 + (ii * 7) % 24)
      ke_np = jax.device_get(s - 4 - (ii * 11) % 32)
      mask = fa_base.Mask(k_start=ks_np, k_end=ke_np)
    elif case_id == "fold_gqa_hkv_ks_g4":
      qs, qe = _mk_q_bnd(hkv, s, t)
      ks, ke = _mk_k_bnd(hkv)
      k_indices = (
          jnp.arange(s, dtype=jnp.int32)[None, None, :]
          + jnp.arange(hkv, dtype=jnp.int32)[None, :, None] * 2
      )
      k_indices = jnp.broadcast_to(k_indices, (b, hkv, s))
      mask = fa_base.Mask(q_start=qs, q_end=qe, k_start=ks, k_end=ke)
    elif case_id == "split_dq_g4":
      q_indices = jnp.broadcast_to(
          jnp.arange(t, dtype=jnp.int32)[None, None, :]
          + jnp.arange(hq, dtype=jnp.int32)[None, :, None],
          (b, hq, t),
      )
      qs, _ = _mk_q_bnd(hq, s, t)
      _, qe = _mk_q_bnd(hkv, s, t)
      ks, _ = _mk_k_bnd(hkv)
      _, ke = _mk_k_bnd(hq)
      causal = fa_base.CausalMask(
          offset=jnp.array(48, dtype=jnp.int32),
          window_size=jnp.array(96, dtype=jnp.int32),
      )
      mask = fa_base.Mask(
          causal_mask=causal, q_start=qs, q_end=qe, k_start=ks, k_end=ke
      )
    elif case_id == "split_dkv_g4":
      k_indices = jnp.broadcast_to(
          jnp.arange(s, dtype=jnp.int32)[None, None, :]
          + jnp.arange(hkv, dtype=jnp.int32)[None, :, None] * 2,
          (b, hkv, s),
      )
      qs, _ = _mk_q_bnd(hq, s, t)
      _, qe = _mk_q_bnd(hkv, s, t)
      ks, _ = _mk_k_bnd(hkv)
      _, ke = _mk_k_bnd(hq)
      mask = fa_base.Mask(q_start=qs, q_end=qe, k_start=ks, k_end=ke)
    else:
      q_indices = jnp.broadcast_to(
          jnp.arange(t, dtype=jnp.int32)[None, None, :]
          + jnp.arange(hq, dtype=jnp.int32)[None, :, None],
          (b, hq, t),
      )
      k_indices = jnp.broadcast_to(
          jnp.arange(s, dtype=jnp.int32)[None, None, :]
          + jnp.arange(hkv, dtype=jnp.int32)[None, :, None] * 2,
          (b, hkv, s),
      )
      qs, qe = _mk_q_bnd(hkv, s, t)
      ks, _ = _mk_k_bnd(hkv)
      _, ke = _mk_k_bnd(hq)
      mask = fa_base.Mask(q_start=qs, q_end=qe, k_start=ks, k_end=ke)

    if case_id == "fused_g3":
      vjp_op = fa_vjp.PallasMosaicTpuFlashAttentionVjp(
          config=fa_vjp.Config(block_q_dkv=128, block_kv_dkv=128)
      )
      op = fa.PallasMosaicTpuFlashAttention(vjp=vjp_op)
    elif case_id in ("fold_gqa_hkv_ks_g4", "static_1d_np_g4"):
      vjp_op = fa_vjp.PallasMosaicTpuFlashAttentionVjp(
          config=fa_vjp.Config(block_q_dkv=128, block_kv_dkv=128)
      )
      op = fa.PallasMosaicTpuFlashAttention(
          config=fa.Config(block_q=128, block_kv=128), vjp=vjp_op
      )
    elif hq == 8:
      op = fa.PallasMosaicTpuFlashAttention(
          config=fa.Config(fold_q_seq_len=False)
      )
    else:
      op = self._attention_fn

    fn = lambda qq, kk, vv: op(
        qq,
        kk,
        vv,
        mask=mask,
        q_indices=q_indices,
        k_indices=k_indices,
        precision=prec,
    )
    out_act, vjp_fn = jax.jit(lambda *a: jax.vjp(fn, *a))(q, k, v)
    dq_act, dk_act, dv_act = jax.jit(vjp_fn)(dout)

    g = hq // hkv

    def _rep_h(x):
      if x is None or getattr(x, "ndim", 0) < 2 or x.shape[-2] != hkv:
        return x
      return jnp.repeat(x, g, axis=-2)

    m_r = fa_base.Mask(
        causal_mask=mask.causal_mask,
        q_start=_rep_h(mask.q_start),
        q_end=_rep_h(mask.q_end),
        k_start=_rep_h(mask.k_start),
        k_end=_rep_h(mask.k_end),
    )
    ref_op = fa_base.DotProductAttention()

    def ref_fn(qq, kk, vv):
      kk_r = jnp.repeat(kk.astype(jnp.float32), g, axis=2)
      vv_r = jnp.repeat(vv.astype(jnp.float32), g, axis=2)
      return ref_op(
          qq.astype(jnp.float32),
          kk_r,
          vv_r,
          mask=m_r,
          q_indices=q_indices,
          k_indices=_rep_h(k_indices),
          precision=jax.lax.Precision.HIGHEST,
          normalize_output=True,
      ).astype(dt)

    out_ref, ref_vjp = jax.jit(lambda *a: jax.vjp(ref_fn, *a))(q, k, v)
    dq_ref, dk_ref, dv_ref = jax.jit(ref_vjp)(dout)

    tol = 3.5e-2
    test_utils.assert_trees_all_close(out_act, out_ref, atol=tol, rtol=tol)
    test_utils.assert_trees_all_close(dq_act, dq_ref, atol=tol, rtol=tol)
    test_utils.assert_trees_all_close(dk_act, dk_ref, atol=tol, rtol=tol)
    test_utils.assert_trees_all_close(dv_act, dv_ref, atol=tol, rtol=tol)

    if case_id == "static_1d_np_g4":
      _, res = jax.jit(
          lambda qq, kk, vv: op(qq, kk, vv, mask=mask, return_residuals=True)
      )(q, k, v)
      grads_k = jax.jit(
          lambda r, o, do, qq, kk, vv: fa_vjp.kernel.flash_attention_vjp(
              residuals=r,
              out=o,
              dout=do,
              q=qq,
              k=kk,
              v=vv,
              precision=(
                  jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
                  jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
              ),
              logits_scale=1.0 / math.sqrt(d),
              bias=None,
              logits_soft_cap=None,
              mask=mask,
              q_indices=None,
              k_indices=None,
              block_q=128,
              block_kv=128,
              block_kv_compute=128,
              block_b=1,
          )
      )(res, out_act, dout, q, k, v)
      test_utils.assert_trees_all_close(
          grads_k["q"], dq_ref, atol=tol, rtol=tol
      )
      test_utils.assert_trees_all_close(
          grads_k["k"], dk_ref, atol=tol, rtol=tol
      )
      test_utils.assert_trees_all_close(
          grads_k["v"], dv_ref, atol=tol, rtol=tol
      )

  @parameterized.named_parameters(
      ("subch_g3", "sub", 6, True),
      ("statd_g4", "stat", 8, True),
      ("full_int4_unnorm_g3", "full", 6, False),
  )
  def test_unfolded_gqa_qarray_scales(self, mode, hq, norm):
    b, t, s, hkv, d = 2, 128, 256, 2, 128
    g = hq // hkv
    keys = jax.random.split(jax.random.PRNGKey(6160 + hq + int(norm)), 3)
    in_scale = 0.5 if not norm else 1.0
    q = (jax.random.normal(keys[0], (b, t, hq, d)) * in_scale).astype(
        jnp.bfloat16
    )
    k = (jax.random.normal(keys[1], (b, s, hkv, d)) * in_scale).astype(
        jnp.bfloat16
    )
    v = (jax.random.normal(keys[2], (b, s, hkv, d)) * in_scale).astype(
        jnp.bfloat16
    )

    if mode == "sub":
      q_fn = lambda x: qwix.quantize(x, jnp.int8, channelwise_axes=(0, 1, 2))
    elif mode == "stat":
      q_fn = lambda x: qwix.quantize(x, jnp.int8, channelwise_axes=(0, 2, 3))
    else:
      q_fn = lambda x: qwix.quantize(
          x, jnp.int4, tiled_axes={0: 1, 1: 1, 2: 1, 3: 64}
      )
    kq, vq = q_fn(k), q_fn(v)

    bb = jnp.arange(b, dtype=jnp.int32)[:, None, None]
    hh = jnp.arange(hq, dtype=jnp.int32)[None, :, None]
    jj = jnp.arange(s, dtype=jnp.int32)[None, None, :]
    q_start = jnp.where(
        (jj % 4) == 0, 0, ((hh + 1) * t) // (3 * hq) + bb * 3 + (jj % 3)
    ).astype(jnp.int32)
    k_indices = jnp.broadcast_to(
        jnp.arange(s, dtype=jnp.int32)[None, None, :]
        + jnp.arange(hkv, dtype=jnp.int32)[None, :, None] * 3,
        (b, hkv, s),
    )
    mask = fa_base.Mask(q_start=q_start)
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=128, block_kv=128, fold_q_seq_len=False)
    )

    act_ret = jax.jit(
        lambda qq, kk, vv: op(
            qq,
            kk,
            vv,
            mask=mask,
            k_indices=k_indices,
            normalize_output=norm,
            return_residuals=norm,
        )
    )(q, kq, vq)
    out_act = act_ret[0] if norm else act_ret

    ref_op = fa_base.DotProductAttention()
    ref_ret = jax.jit(
        lambda qq, kk, vv: ref_op(
            qq.astype(jnp.float32),
            jnp.repeat(qwix.dequantize(kk).astype(jnp.float32), g, axis=2),
            jnp.repeat(qwix.dequantize(vv).astype(jnp.float32), g, axis=2),
            mask=mask,
            k_indices=jnp.repeat(k_indices, g, axis=-2),
            precision=jax.lax.Precision.HIGHEST,
            normalize_output=norm,
            return_residuals=norm,
        )
    )(q, kq, vq)
    out_ref = (ref_ret[0] if norm else ref_ret).astype(jnp.bfloat16)

    diff = (out_act.astype(jnp.float32) - out_ref.astype(jnp.float32)).ravel()
    denom = max(
        float(jnp.linalg.norm(out_ref.astype(jnp.float32).ravel())), 1e-6
    )
    rel_l2 = float(jnp.linalg.norm(diff) / denom)
    self.assertLess(rel_l2, 1.5e-2)
    if norm:
      test_utils.assert_trees_all_close(
          act_ret[1], ref_ret[1], atol=5e-2, rtol=3e-2
      )
    if mode == "sub":
      vjp_op = fa_vjp.PallasMosaicTpuFlashAttentionVjp()
      res_any: typing.Any = act_ret[1]
      kq_any: typing.Any = kq
      vq_any: typing.Any = vq
      prec_pair = (
          jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
          jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
      )
      with fa_vjp.jaxtyping.disable_jaxtyping():
        with self.assertRaisesRegex(NotImplementedError, "QArray"):
          vjp_op._fwd(  # pylint: disable=protected-access
              residuals=res_any,
              out=out_act,
              dout=out_act,
              q=q,
              k=kq_any,
              v=vq_any,
              precision=prec_pair,
              logits_dtype=jnp.dtype(jnp.float32),
              logits_scale=1.0 / math.sqrt(d),
              bias=None,
              logits_soft_cap=None,
              mask=mask,
              dropout_mask=None,
              dropout_rate=0.0,
              paging_info=None,
              q_indices=None,
              k_indices=k_indices,
              normalize_output=True,
              return_residuals=False,
              config=fa_vjp.Config(block_q_dkv=128, block_kv_dkv=128),
          )

  def test_multiblock_matrix_dbias_dq_ring_vjp(self):
    # Multi-block bf16 matrix dbias + soft-cap + asymmetric d_out via dq_ring.
    q, k, v, bias, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((1, 2048, 4, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 2048, 1, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 2048, 1, 192), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 4, 2048, 2048), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 2048, 4, 192), jnp.bfloat16),
    ))
    op = fa.PallasMosaicTpuFlashAttention(
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=512, block_kv_dkv=256, block_kv_dkv_compute=256
            )
        )
    )
    ref_op = fa_base.DotProductAttention()

    def _run(fn, qq, kk, vv, bb, dd):
      o, f = jax.vjp(
          lambda a, b, c, bi: fn(a, b, c, bias=bi, logits_soft_cap=10.0),
          qq,
          kk,
          vv,
          bb,
      )
      return o, f(dd)

    def _ref(qq, kk, vv, *, bias, **kw):
      return ref_op(
          qq.astype(jnp.float32),
          jnp.repeat(kk.astype(jnp.float32), 4, axis=2),
          jnp.repeat(vv.astype(jnp.float32), 4, axis=2),
          bias=bias.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
          **kw,
      ).astype(jnp.bfloat16)

    o_a, g_a = jax.jit(functools.partial(_run, op))(q, k, v, bias, dout)
    o_r, g_r = jax.jit(functools.partial(_run, _ref))(q, k, v, bias, dout)
    test_utils.assert_trees_all_close(o_a, o_r, atol=3e-2, rtol=3e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=8e-2, rtol=5e-2)
    _maybe_reclaim_tpu_hbm()

  def test_vjp_col_bias_gqa_heuristics_block_b(self):
    fwd_op = fa.PallasMosaicTpuFlashAttention()
    vjp_op = fa_vjp.PallasMosaicTpuFlashAttentionVjp()
    q_s = jax.ShapeDtypeStruct((8, 2048, 32, 128), jnp.bfloat16)
    res_s = (
        jax.ShapeDtypeStruct((8, 32, 2048), jnp.float32),
        jax.ShapeDtypeStruct((8, 32, 2048), jnp.float32),
    )
    for hkv in (8, 1):
      kv_s = jax.ShapeDtypeStruct((8, 2048, hkv, 128), jnp.bfloat16)
      for b_shape in ((1, 1, 1, 2048), (1, 1, 2048, 1)):
        b_s = jax.ShapeDtypeStruct(b_shape, jnp.bfloat16)
        ba_f = fwd_op.bind(q_s, kv_s, kv_s, bias=b_s)
        self.assertEqual(fwd_op._get_heuristics_config(ba_f).block_b, 1)
        ba_v = vjp_op.bind(
            res_s,
            q_s,
            q_s,
            q_s,
            kv_s,
            kv_s,
            precision=(
                jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
                jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
            ),
            logits_dtype=jnp.dtype(jnp.float32),
            logits_scale=1.0 / math.sqrt(128),
            bias=b_s,
            logits_soft_cap=None,
            mask=fa_base.Mask(),
            dropout_mask=None,
            dropout_rate=0.0,
            paging_info=None,
            q_indices=None,
            k_indices=None,
            normalize_output=True,
        )
        self.assertEqual(vjp_op._get_heuristics_config(ba_v).block_b, 1)

  def test_vjp_col_bias_and_block_b_dma_clamp(self):
    op = fa.PallasMosaicTpuFlashAttention()
    q_a = jax.ShapeDtypeStruct((4, 16384, 64, 129), jnp.float32)
    k_a = jax.ShapeDtypeStruct((4, 1024, 8, 129), jnp.float32)
    v_a = jax.ShapeDtypeStruct((4, 1024, 8, 16), jnp.float32)
    b_a = jax.ShapeDtypeStruct((1, 1, 1, 1024), jnp.float32)
    comp_a = (
        jax.jit(
            jax.grad(
                lambda qq, kk, vv, bb: jnp.sum(op(qq, kk, vv, bias=bb)),
                argnums=(0, 1, 2, 3),
            )
        )
        .lower(q_a, k_a, v_a, b_a)
        .compile()
    )
    ma_a = comp_a.memory_analysis()
    self.assertIsNotNone(ma_a)
    self.assertLess(ma_a.temp_size_in_bytes, 5200 * 1024**2)
    del comp_a
    _maybe_reclaim_tpu_hbm(force_clear_caches=True)

    op_bb8 = fa.PallasMosaicTpuFlashAttention(
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=512,
                block_kv_dkv=512,
                block_kv_dkv_compute=256,
                block_b=8,
            )
        )
    )
    q_b = jax.ShapeDtypeStruct((2, 8, 2048, 32, 129), jnp.float32)
    k_b = jax.ShapeDtypeStruct((2, 8, 1024, 8, 129), jnp.float32)
    v_b = jax.ShapeDtypeStruct((2, 8, 1024, 8, 16), jnp.float32)
    b_b = jax.ShapeDtypeStruct((1, 32, 2048, 1024), jnp.bfloat16)

    def _vmapped_loss(qq, kk, vv, bb):
      out = jax.vmap(
          lambda q_i, k_i, v_i, b_i: op_bb8(q_i, k_i, v_i, bias=b_i),
          in_axes=(0, 0, 0, None),
      )(qq, kk, vv, bb)
      return jnp.sum(out)

    comp_b = (
        jax.jit(jax.grad(_vmapped_loss, argnums=(0, 1, 2, 3)))
        .lower(q_b, k_b, v_b, b_b)
        .compile()
    )
    ma_b = comp_b.memory_analysis()
    self.assertIsNotNone(ma_b)
    cap_b = min(7200 * 1024**2, int(fa.common.get_tpu_spec().hbm_bytes * 0.3))
    self.assertLess(ma_b.temp_size_in_bytes, cap_b)
    del comp_b
    _maybe_reclaim_tpu_hbm(force_clear_caches=True)

  @parameterized.named_parameters(
      ("col_1h_gqa", 8, (1, 1, 1, 512), False),
      ("col_32h_gqa_vmap", 8, (1, 32, 1, 512), True),
      ("row_1h_mqa", 1, (1, 1, 512, 1), False),
      ("scalar_1h_mqa_vmap", 1, (1, 1, 1, 1), True),
  )
  def test_vjp_col_row_scalar_bias_gqa_accuracy(self, hkv, b_shape, use_vmap):
    b, t, hq, d = 4, 512, 32, 64
    g = hq // hkv
    op = fa.PallasMosaicTpuFlashAttention()
    ref_op = fa_base.DotProductAttention()
    lead = (2,) if use_vmap else ()
    q, k, v, bias, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((*lead, b, t, hq, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((*lead, b, t, hkv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((*lead, b, t, hkv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct(b_shape, jnp.bfloat16),
        jax.ShapeDtypeStruct((*lead, b, t, hq, d), jnp.bfloat16),
    ))

    def _single_act(qq, kk, vv, bb):
      return op(qq, kk, vv, bias=bb)

    def _single_ref(qq, kk, vv, bb):
      return ref_op(
          qq.astype(jnp.float32),
          jnp.repeat(kk.astype(jnp.float32), g, axis=2),
          jnp.repeat(vv.astype(jnp.float32), g, axis=2),
          bias=bb.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      ).astype(jnp.bfloat16)

    if use_vmap:
      fn_a = jax.vmap(_single_act, in_axes=(0, 0, 0, None))
      fn_r = jax.vmap(_single_ref, in_axes=(0, 0, 0, None))
    else:
      fn_a = _single_act
      fn_r = _single_ref

    def _fb(fn):
      def _run(qq, kk, vv, bb, dd):
        o, f = jax.vjp(fn, qq, kk, vv, bb)
        return o, f(dd)

      return jax.jit(_run)(q, k, v, bias, dout)

    o_a, g_a = _fb(fn_a)
    o_r, g_r = _fb(fn_r)
    self.assertEqual(g_a[3].shape, b_shape)
    test_utils.assert_trees_all_close(o_a, o_r, atol=3e-2, rtol=3e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=6e-2, rtol=6e-2)
    _maybe_reclaim_tpu_hbm()

  @parameterized.named_parameters(
      ("scalar_single_bf16", 128, 128, 2, "scalar", jnp.bfloat16, 128),
      ("col_bwd_fused_bf16", 512, 256, 2, "col", jnp.bfloat16, 256),
      ("row_bwd_fused_bf16", 512, 256, 1, "row", jnp.bfloat16, 256),
      ("mat_bwd_fused_bf16", 512, 256, 2, "matrix", jnp.bfloat16, 256),
      ("mat_split_bf16", 1024, 1024, 2, "matrix", jnp.bfloat16, 256),
  )
  def test_folded_gqa_aux_modes_and_bwd_fused(
      self, t, s, hkv, mode, dt, bkv_dkv
  ):
    b, hq, d = 1, 8, 64
    g = hq // hkv
    shapes_map = {
        "scalar": (1, 1, 1, 1),
        "col": (1, 1, 1, s),
        "row": (1, 1, t, 1),
        "matrix": (1, 1, t, s),
    }
    aux_shape = shapes_map[mode]
    q, k, v, bias, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((b, t, hq, d), dt),
        jax.ShapeDtypeStruct((b, s, hkv, d), dt),
        jax.ShapeDtypeStruct((b, s, hkv, d), dt),
        jax.ShapeDtypeStruct(aux_shape, dt),
        jax.ShapeDtypeStruct((b, t, hq, d), dt),
    ))
    bmask = jax.random.bernoulli(
        jax.random.PRNGKey(9100 + t + s + hkv), 0.85, aux_shape
    )
    bmask = bmask.at[..., 0].set(True)
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(
            block_q=min(512, t * g),
            block_kv=min(bkv_dkv, s),
            fold_q_seq_len=True,
        ),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=min(512, t * g),
                block_kv_dkv=bkv_dkv,
            )
        ),
    )
    ref_op = fa_base.DotProductAttention()
    mask_obj = fa_base.Mask(bmask)

    def _act(qq, kk, vv, bb):
      return op(qq, kk, vv, bias=bb, mask=mask_obj)

    def _ref(qq, kk, vv, bb):
      return ref_op(
          qq.astype(jnp.float32),
          jnp.repeat(kk.astype(jnp.float32), g, axis=2),
          jnp.repeat(vv.astype(jnp.float32), g, axis=2),
          bias=bb.astype(jnp.float32),
          mask=mask_obj,
          precision=jax.lax.Precision.HIGHEST,
      ).astype(dt)

    def _fb(fn):
      def _run(qq, kk, vv, bb, dd):
        o, f = jax.vjp(fn, qq, kk, vv, bb)
        return o, f(dd)

      return jax.jit(_run)(q, k, v, bias, dout)

    o_a, g_a = _fb(_act)
    o_r, g_r = _fb(_ref)
    test_utils.assert_trees_all_close(o_a, o_r, atol=5e-2, rtol=5e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=7e-2, rtol=7e-2)
    _maybe_reclaim_tpu_hbm()

  @parameterized.named_parameters(
      ("causal_static", "causal", 1, 2, 2, False),
      ("window_static_gqa", "window", 1, 4, 2, False),
      ("full_unmasked", "none", 2, 2, 2, False),
      ("k_end_dynamic", "k_end", 2, 2, 1, False),
      ("causal_vmap", "causal", 2, 2, 2, True),
  )
  def test_bwd_fused_dq_ring(self, masking, b, hq, hkv, use_vmap):
    s, d, bkv = 2048, 128, 256
    q, k, v, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((b, s, hq, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, hkv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, hkv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, hq, d), jnp.bfloat16),
    ))
    if masking == "causal":
      mask = fa_base.Mask(causal_mask=fa_base.CausalMask())
    elif masking == "window":
      mask = fa_base.Mask(causal_mask=fa_base.CausalMask(window_size=600))
    elif masking == "k_end":
      k_end = jnp.array([[1500] * s, [s] * (s // 2) + [700] * (s // 2)])
      mask = fa_base.Mask(k_end=k_end.astype(jnp.int32)[:, None, :])
    else:
      mask = fa_base.Mask()
    op = fa.PallasMosaicTpuFlashAttention(
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(block_q_dkv=512, block_kv_dkv=bkv)
        ),
    )
    g = hq // hkv
    ref_op = fa_base.DotProductAttention()

    def _act(qq, kk, vv):
      return op(qq, kk, vv, mask=mask)

    def _ref(qq, kk, vv):
      return ref_op(
          qq.astype(jnp.float32),
          jnp.repeat(kk.astype(jnp.float32), g, axis=2),
          jnp.repeat(vv.astype(jnp.float32), g, axis=2),
          mask=mask,
          precision=jax.lax.Precision.HIGHEST,
      ).astype(jnp.bfloat16)

    def _fb(fn):
      def _run(qq, kk, vv, dd):
        o, f = jax.vjp(fn, qq, kk, vv)
        return o, f(dd)

      if use_vmap:
        _run = jax.vmap(_run)
        return jax.jit(_run)(q[:, None], k[:, None], v[:, None], dout[:, None])
      return jax.jit(_run)(q, k, v, dout)

    real_fused = fa_vjp.kernel._run_bwd_fused
    ring_flags = []

    def _spy(plan):
      ring_flags.append(plan.dq_ring)
      return real_fused(plan)

    with mock.patch.object(fa_vjp.kernel, "_run_bwd_fused", side_effect=_spy):
      o_a, g_a = _fb(_act)
    if not use_vmap:
      self.assertIn(True, ring_flags)
    else:
      self.assertTrue(ring_flags)
      self.assertFalse(ring_flags[-1])
    o_r, g_r = _fb(_ref)
    test_utils.assert_trees_all_close(o_a, o_r, atol=3e-2, rtol=3e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=6e-2, rtol=6e-2)
    _maybe_reclaim_tpu_hbm()

  def test_validation_and_unsupported_errors(self):
    op = fa.PallasMosaicTpuFlashAttention()
    q, k, v = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 128, 2, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 128, 2, 64), jnp.bfloat16),
    ))

    with self.assertRaises(ValueError):
      fa_vjp.Config(block_kv_dkv=512, block_kv_dkv_compute=384)

    # Unsupported dtypes / features raise NotImplementedError.
    q_fp8: typing.Any = q.astype(jnp.float8_e4m3fn)
    k_fp8: typing.Any = k.astype(jnp.float8_e4m3fn)
    v_fp8: typing.Any = v.astype(jnp.float8_e4m3fn)
    with fa.jaxtyping.disable_jaxtyping():
      with self.assertRaises(NotImplementedError):
        op(
            q_fp8,
            k_fp8,
            v_fp8,
            precision=jax.lax.DotAlgorithmPreset.F32_F32_F32,
        )
    with self.assertRaises(NotImplementedError):
      op(q, k, v, logits_dtype=jnp.bfloat16)
    with self.assertRaises(NotImplementedError):
      op(
          q,
          k,
          v,
          dropout_mask=jnp.ones((2, 4, 128, 128), dtype=jnp.bool_),
          dropout_rate=0.1,
      )
    bad_bias: typing.Any = jnp.ones((2, 4, 128, 128), dtype=jnp.int32)
    with fa.jaxtyping.disable_jaxtyping():
      with self.assertRaises(ValueError):
        op(q, k, v, bias=bad_bias)
    fp8_bias: typing.Any = jnp.ones((2, 4, 128, 128), dtype=jnp.float8_e4m3fn)
    with fa.jaxtyping.disable_jaxtyping():
      with self.assertRaises(NotImplementedError):
        op(q, k, v, bias=fp8_bias)

    custom_alg = jax.lax.DotAlgorithm(
        lhs_precision_type=jnp.float8_e4m3fn,
        rhs_precision_type=jnp.float8_e4m3fn,
        accumulation_type=jnp.float32,
    )
    with self.assertRaises((ValueError, NotImplementedError)):
      op(q, k, v, precision=custom_alg)
    with self.assertRaises((ValueError, NotImplementedError)):
      op(
          q,
          k,
          v,
          precision=(custom_alg, custom_alg),
          logits_dtype=jnp.float32,
      )

    # Invalid subchannel QArray scale (s_d=3 not dividing D=64).
    bad_q = qwix.QArray(
        qvalue=jnp.ones((2, 128, 4, 64), dtype=jnp.int8),
        scale=jnp.ones((2, 128, 4, 3), dtype=jnp.float32),
    )
    with self.assertRaisesRegex(ValueError, "scale"):
      op(bad_q, k, v)

    # Matrix dbias exceeding 4 GiB DMA limit raises NotImplementedError.
    q_big = jax.ShapeDtypeStruct((1, 4096, 64, 64), jnp.bfloat16)
    k_big = jax.ShapeDtypeStruct((1, 4096, 8, 64), jnp.bfloat16)
    b_big = jax.ShapeDtypeStruct((1, 1, 4096, 4096), jnp.bfloat16)
    with self.assertRaisesRegex(NotImplementedError, "dbias"):
      jax.jit(
          jax.grad(
              lambda qq, kk, vv, bb: jnp.sum(
                  op(qq, kk, vv, bias=bb).astype(jnp.float32)
              ),
              argnums=(0, 1, 2, 3),
          )
      ).lower(q_big, k_big, k_big, b_big)

  def test_vmap_unbatched_kv_and_mqa_vjp(self):
    op = fa.PallasMosaicTpuFlashAttention()
    ref_op = fa_base.DotProductAttention()
    q_u, k_u, v_u, b_u, do_u = numerics.random_initialize((
        jax.ShapeDtypeStruct((4, 4, 1024, 16, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 1024, 4, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 1024, 4, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 1, 1024, 1024), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 4, 1024, 16, 128), jnp.bfloat16),
    ))
    o_res, res = jax.jit(
        jax.vmap(
            lambda qq, kk, vv, bb: op(
                qq, kk, vv, bias=bb, return_residuals=True
            ),
            in_axes=(0, None, None, None),
        )
    )(q_u, k_u, v_u, b_u)
    self.assertEqual(res[0].shape, (4, 4, 16, 1024))

    def _vmap_unb(qq, kk, vv, bb):
      return jax.vmap(
          lambda q_i, k_i, v_i, b_i: op(q_i, k_i, v_i, bias=b_i),
          in_axes=(0, None, None, None),
      )(qq, kk, vv, bb)

    @jax.jit
    def _fb_unb_act(qq, kk, vv, bb, dd):
      o, f = jax.vjp(_vmap_unb, qq, kk, vv, bb)
      return o, f(dd)

    @jax.jit
    def _fb_unb_ref(qq, kk, vv, bb, dd):
      kk_f = kk.astype(jnp.float32)
      vv_f = vv.astype(jnp.float32)
      bb_f = bb.astype(jnp.float32)

      def _one(q_i, k_f, v_f, b_f):
        return ref_op(
            q_i.astype(jnp.float32),
            jnp.repeat(k_f, 4, axis=2),
            jnp.repeat(v_f, 4, axis=2),
            bias=b_f,
            precision=jax.lax.Precision.HIGHEST,
        ).astype(jnp.bfloat16)

      def _step(carry, xs):
        dk_a, dv_a, db_a = carry
        q_i, do_i = xs
        o_i, f_i = jax.vjp(_one, q_i, kk_f, vv_f, bb_f)
        dq_i, dk_i, dv_i, db_i = f_i(do_i)
        return (dk_a + dk_i, dv_a + dv_i, db_a + db_i), (o_i, dq_i)

      init = (
          jnp.zeros_like(kk_f),
          jnp.zeros_like(vv_f),
          jnp.zeros_like(bb_f),
      )
      (dk_f, dv_f, db_f), (o_s, dq_s) = jax.lax.scan(_step, init, (qq, dd))
      return o_s, (
          dq_s,
          dk_f.astype(kk.dtype),
          dv_f.astype(vv.dtype),
          db_f.astype(bb.dtype),
      )

    o_a, g_a = _fb_unb_act(q_u, k_u, v_u, b_u, do_u)
    o_r, g_r = _fb_unb_ref(q_u, k_u, v_u, b_u, do_u)
    test_utils.assert_trees_all_close(o_res, o_r, atol=3e-2, rtol=3e-2)
    test_utils.assert_trees_all_close(o_a, o_r, atol=3e-2, rtol=3e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=7e-2, rtol=7e-2)
    del q_u, k_u, v_u, do_u, o_res, res, o_a, g_a, o_r, g_r
    _maybe_reclaim_tpu_hbm(force_clear_caches=True)

    q_m, k_m, v_m, do_m = numerics.random_initialize((
        jax.ShapeDtypeStruct((4, 4, 1024, 16, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 4, 1024, 1, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 4, 1024, 1, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 4, 1024, 16, 128), jnp.bfloat16),
    ))

    def _vmap_mqa(qq, kk, vv, bb):
      return jax.vmap(
          lambda q_i, k_i, v_i, b_i: op(q_i, k_i, v_i, bias=b_i),
          in_axes=(0, 0, 0, None),
      )(qq, kk, vv, bb)

    @jax.jit
    def _fb_mqa(qq, kk, vv, bb, dd):
      o, f = jax.vjp(_vmap_mqa, qq, kk, vv, bb)
      return o, f(dd)

    o_m, g_m = _fb_mqa(q_m, k_m, v_m, b_u, do_m)
    self.assertEqual(o_m.shape, (4, 4, 1024, 16, 128))
    self.assertEqual(g_m[1].shape, (4, 4, 1024, 1, 128))
    self.assertEqual(g_m[2].shape, (4, 4, 1024, 1, 128))
    self.assertFalse(bool(jnp.any(jnp.isnan(g_m[1]))))
    kq_m = qwix.quantize(k_m, jnp.int8, channelwise_axes=(0, 1, 2, 3))
    vq_m = qwix.quantize(v_m, jnp.int8, channelwise_axes=(0, 1, 2, 3))
    oq_m = jax.jit(
        jax.vmap(
            lambda q_i, k_i, v_i, b_i: op(q_i, k_i, v_i, bias=b_i),
            in_axes=(0, 0, 0, None),
        )
    )(q_m, kq_m, vq_m, b_u)
    self.assertEqual(oq_m.shape, (4, 4, 1024, 16, 128))
    self.assertFalse(bool(jnp.any(jnp.isnan(oq_m))))
    del q_m, k_m, v_m, do_m, b_u, o_m, g_m, kq_m, vq_m, oq_m
    _maybe_reclaim_tpu_hbm(force_clear_caches=True)

  def test_sharded_gqa_kv_tile_invariance(self):
    op = fa.PallasMosaicTpuFlashAttention()
    ba_full = op.bind(
        jax.ShapeDtypeStruct((2, 1024, 32, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 1024, 8, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 1024, 8, 128), jnp.bfloat16),
        is_causal=True,
    )
    ba_shard = op.bind(
        jax.ShapeDtypeStruct((2, 256, 32, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 1024, 8, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 1024, 8, 128), jnp.bfloat16),
        is_causal=True,
        q_indices=jax.ShapeDtypeStruct((256,), jnp.int32),
    )
    self.assertEqual(
        op._get_heuristics_config(ba_full).block_kv,
        op._get_heuristics_config(ba_shard).block_kv,
    )
    if jax.device_count() >= 2:
      n_dev = min(4, jax.device_count())
      while 1024 % n_dev != 0:
        n_dev -= 1
      mesh = jax.sharding.Mesh(jax.devices()[:n_dev], ("seq",))
      q_sh = jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec(None, "seq", None, None)
      )
      qs, ks, vs = numerics.random_initialize((
          jax.ShapeDtypeStruct((2, 1024, 32, 128), jnp.bfloat16),
          jax.ShapeDtypeStruct((2, 1024, 8, 128), jnp.bfloat16),
          jax.ShapeDtypeStruct((2, 1024, 8, 128), jnp.bfloat16),
      ))
      o_sh = jax.jit(
          lambda a, b, c: op(a, b, c, is_causal=True, q_sharding=q_sh)
      )(qs, ks, vs)
      o_unsh = jax.jit(lambda a, b, c: op(a, b, c, is_causal=True))(qs, ks, vs)
      test_utils.assert_trees_all_close(o_sh, o_unsh, atol=2e-2, rtol=2e-2)

  def test_e2e_unique_boundary_and_ring_combine_edges(self):
    op, ref = fa.PallasMosaicTpuFlashAttention(), fa_base.DotProductAttention()
    sds = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
    q, k, v, dout = numerics.random_initialize([sds(2, 128, 4, 64)] * 4)
    k_end = jnp.array([96, 0], dtype=jnp.int32)[:, None, None]
    valid_kv = jnp.arange(128)[None, :, None, None] < k_end[:, :, :, None]
    v_ext = jnp.where(valid_kv, v, jnp.finfo(jnp.bfloat16).max)
    m_ke = fa_base.Mask(k_end=k_end)
    o_a = jax.jit(
        lambda a, b, c: op(a, b, c, mask=m_ke, logits_soft_cap=60.01)
    )(q, k, v_ext)
    o_r = jax.jit(
        lambda a, b, c: ref(a, b, c, mask=m_ke, logits_soft_cap=60.01)
    )(q, k, jnp.where(valid_kv, v, 0))
    self.assertTrue(bool(jnp.all(jnp.isfinite(o_a))))
    chex.assert_trees_all_equal(o_a[1], jnp.zeros_like(o_a[1]))
    test_utils.assert_trees_all_close(o_a[0], o_r[0], atol=2e-2, rtol=2e-2)

    dout_t40 = jnp.zeros_like(dout).at[:, 40, :, :].set(dout[:, 40, :, :])
    _, vjp_fn = jax.vjp(lambda a, b, c: op(a, b, c, is_causal=True), q, k, v)
    _, dk_c, dv_c = vjp_fn(dout_t40)
    chex.assert_trees_all_equal(dk_c[:, 41:], jnp.zeros_like(dk_c[:, 41:]))
    chex.assert_trees_all_equal(dv_c[:, 41:], jnp.zeros_like(dv_c[:, 41:]))

    qf, kf, vf = (
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
    )
    for norm in (True, False):
      parts = [
          op(
              qf,
              kc,
              vc,
              normalize_output=False,
              return_residuals=True,
              precision=jax.lax.Precision.HIGHEST,
          )
          for kc, vc in zip(jnp.split(kf, 4, axis=1), jnp.split(vf, 4, axis=1))
      ]
      outs = jnp.stack([p[0] for p in parts], axis=0)
      res_m = jnp.stack([p[1][0] for p in parts], axis=0)
      res_l = jnp.stack([p[1][1] for p in parts], axis=0)
      comb, _ = fa_base.combine_partial_results(
          outs, (res_m, res_l), normalize_output=norm
      )
      ref_f32 = ref(
          qf, kf, vf, normalize_output=norm, precision=jax.lax.Precision.HIGHEST
      )
      test_utils.assert_trees_all_close(comb, ref_f32, atol=2e-4, rtol=2e-4)

  def test_b1_b2_vmem_estimator_and_wide_head_dim_out_vmap_scan(self):
    v0 = fa.fwd_kernel.estimate_fwd_vmem_bytes(
        bq=512,
        bkv=512,
        bkv_c=512,
        block_b=2,
        num_stages=2,
        d_qk_pad=128,
        d_out_pad=128,
        q_bytes=2,
        k_bytes=2,
        v_bytes=2,
        out_bytes=2,
        has_2d_bias=False,
        has_2d_mask=False,
        return_residuals=False,
    )
    v1 = fa.fwd_kernel.estimate_fwd_vmem_bytes(
        bq=512,
        bkv=512,
        bkv_c=512,
        block_b=2,
        num_stages=2,
        d_qk_pad=128,
        d_out_pad=128,
        q_bytes=2,
        k_bytes=2,
        v_bytes=2,
        out_bytes=2,
        has_2d_bias=False,
        has_2d_mask=False,
        return_residuals=True,
    )
    # Single packed `(NUM_SUBLANES, bq)` residual buffer (m in sublane 0, l in
    # sublanes 1..7), double-buffered (`num_stages=2`) across `block_b=2`.
    self.assertEqual(v1 - v0, 2 * 2 * fa.common.NUM_SUBLANES * 512 * 4)

    vjp_kw = dict(
        bq=512,
        bkv=512,
        block_b=2,
        d_qk_pad=128,
        d_out_pad=128,
        q_bytes=2,
        k_bytes=2,
        v_bytes=2,
        do_bytes=2,
        has_2d_bias=False,
        has_2d_mask=False,
    )
    v_single = fa_vjp.kernel.estimate_vjp_vmem_bytes(**vjp_kw, single_tile=True)
    v_multi = fa_vjp.kernel.estimate_vjp_vmem_bytes(**vjp_kw, single_tile=False)
    self.assertGreater(v_multi, v_single)

    op, ref = fa.PallasMosaicTpuFlashAttention(), fa_base.DotProductAttention()
    vjp_op = fa_vjp.PallasMosaicTpuFlashAttentionVjp()
    sds_bf16 = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
    sds_f32 = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
    ba_fwd = op.bind(
        sds_bf16(2, 512, 4, 64),
        sds_bf16(2, 512, 4, 64),
        sds_bf16(2, 512, 4, 64),
    )
    vjp_bind_kw = {
        k: v for k, v in ba_fwd.kwargs.items() if k != "return_residuals"
    }
    ba_vjp = vjp_op.bind(
        (sds_f32(2, 4, 512), sds_f32(2, 4, 512)),
        sds_bf16(2, 512, 4, 64),
        sds_bf16(2, 512, 4, 64),
        *ba_fwd.args,
        **vjp_bind_kw,
    )
    if fa.common.get_tpu_spec().generation >= 6:
      sched_vals = {
          c.use_experimental_scheduler
          for c in vjp_op._get_autotuning_configs(ba_vjp)
      }
      self.assertEqual(sched_vals, {True, False})
    qf, kb, vb, dob = numerics.random_initialize((
        sds_f32(2, 128, 4, 64),
        sds_bf16(2, 128, 4, 64),
        sds_bf16(2, 128, 4, 64),
        sds_f32(2, 128, 4, 64),
    ))
    bf16_preset = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
    o_mix, f_mix = jax.vjp(
        lambda a, b, c: op(a, b, c, precision=bf16_preset), qf, kb, vb
    )
    o_mix_r, f_mix_r = jax.vjp(
        lambda a, b, c: ref(a, b, c, precision=bf16_preset), qf, kb, vb
    )
    test_utils.assert_trees_all_close(o_mix, o_mix_r, atol=2e-2, rtol=2e-2)
    test_utils.assert_trees_all_close(
        f_mix(dob), f_mix_r(dob), atol=3e-2, rtol=3e-2
    )

    for d_qk, d_out in ((128, 160), (192, 192), (256, 256)):
      q, k, v, do = numerics.random_initialize((
          sds_bf16(4, 2, 128, 4, d_qk),
          sds_bf16(4, 2, 128, 4, d_qk),
          sds_bf16(4, 2, 128, 4, d_out),
          sds_bf16(4, 2, 128, 4, d_out),
      ))

      def _run(impl, qq, kk, vv, dd):
        o, f = jax.vjp(
            jax.vmap(lambda a, b, c: impl(a, b, c, is_causal=True)),
            qq,
            kk,
            vv,
        )
        return o, f(dd)

      o_a, g_a = jax.jit(functools.partial(_run, op))(q, k, v, do)
      o_r, g_r = jax.jit(functools.partial(_run, ref))(q, k, v, do)
      test_utils.assert_trees_all_close(o_a, o_r, atol=2e-2, rtol=2e-2)
      test_utils.assert_trees_all_close(g_a, g_r, atol=3e-2, rtol=3e-2)

  def test_opt1_vmap_axis1_nested_and_bcast_dbias(self):
    op, ref = fa.PallasMosaicTpuFlashAttention(), fa_base.DotProductAttention()
    sds = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
    q, k, v, bias, do = numerics.random_initialize((
        sds(1, 2, 256, 4, 64),
        sds(2, 1, 256, 4, 64),
        sds(1, 2, 256, 4, 64),
        sds(1, 4, 256, 256),
        sds(2, 256, 4, 64, 1),
    ))

    def _eval(impl):
      fn = jax.vmap(
          lambda a, b, c, bi: impl(a, b, c, bias=bi),
          in_axes=(0, 1, 0, None),
          out_axes=-1,
      )
      o, f = jax.vjp(fn, q, k, v, bias)
      return o, f(do)

    o_a, g_a = jax.jit(functools.partial(_eval, op))()
    o_r, g_r = jax.jit(functools.partial(_eval, ref))()
    test_utils.assert_trees_all_close(o_a, o_r, atol=2e-2, rtol=2e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=4e-2, rtol=4e-2)

    q_nb = q[:, 0]
    k_nb = k[0]
    v_nb = v[:, 0]
    o_unbatched = jax.jit(
        jax.vmap(
            lambda a, b, c: op(a, b, c, is_causal=True),
            in_axes=(None, None, None),
            axis_size=3,
        )
    )(q_nb, k_nb, v_nb)
    o_unbatched_r = jax.jit(
        jax.vmap(
            lambda a, b, c: ref(a, b, c, is_causal=True),
            in_axes=(None, None, None),
            axis_size=3,
        )
    )(q_nb, k_nb, v_nb)
    test_utils.assert_trees_all_close(
        o_unbatched, o_unbatched_r, atol=2e-2, rtol=2e-2
    )

    q0 = jnp.zeros((0, 2, 128, 4, 64), dtype=jnp.bfloat16)
    o_empty = jax.jit(jax.vmap(op))(q0, q0, q0)
    self.assertEqual(o_empty.shape, (0, 2, 128, 4, 64))

    qn, kn, vn = numerics.random_initialize((
        sds(1, 3, 1, 128, 4, 64),
        sds(1, 3, 1, 128, 2, 64),
        sds(1, 3, 1, 128, 2, 64),
    ))
    o_na = jax.jit(
        jax.vmap(jax.vmap(lambda a, b, c: op(a, b, c, is_causal=True)))
    )(qn, kn, vn)
    o_nr = jax.jit(
        jax.vmap(jax.vmap(lambda a, b, c: ref(a, b, c, is_causal=True)))
    )(qn, kn, vn)
    test_utils.assert_trees_all_close(o_na, o_nr, atol=2e-2, rtol=2e-2)

  def test_opt2_small_head_dim_unpadded_seq_minor_fwd_vjp(self):
    ref = fa_base.DotProductAttention()

    def _run_fb(fn, qq, kk, vv, bi, mm, dd):
      o, f = jax.vjp(
          lambda x, y, z, b: fn(x, y, z, bias=b, mask=mm), qq, kk, vv, bi
      )
      return o, f(dd)

    for d in (16, 24, 32, 64):
      sds = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
      op_def = fa.PallasMosaicTpuFlashAttention()
      op_sm = fa.PallasMosaicTpuFlashAttention(
          config=fa.Config(
              block_q=256,
              block_kv=256,
              block_kv_compute=256,
              block_b=8,
              q_layout=fa.QKVLayout.SEQ_MINOR,
              k_layout=fa.QKVLayout.SEQ_MINOR,
              v_layout=fa.QKVLayout.SEQ_MINOR,
          )
      )
      q, k, v, bias, m1d, do = numerics.random_initialize((
          sds(8, 256, 4, d),
          sds(8, 256, 4, d),
          sds(8, 256, 4, d),
          sds(1, 4, 256, 256),
          jax.ShapeDtypeStruct((8, 1, 1, 256), jnp.bool_),
          sds(8, 256, 4, d),
      ))
      m1d = m1d.at[:, :, :, 0].set(True)
      m1d = m1d.at[:, :, :, -1].set(False)
      valid_k = jnp.swapaxes(m1d, -1, -3)
      k_nan = jnp.where(valid_k, k, jnp.nan)
      v_nan = jnp.where(valid_k, v, jnp.nan)
      k_zero = jnp.where(valid_k, k, 0)
      v_zero = jnp.where(valid_k, v, 0)
      o_r, g_r = jax.jit(functools.partial(_run_fb, ref))(
          q, k_zero, v_zero, bias, m1d, do
      )
      for impl in (op_def, op_sm):
        o_a, g_a = jax.jit(functools.partial(_run_fb, impl))(
            q, k_nan, v_nan, bias, m1d, do
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(o_a))))
        test_utils.assert_trees_all_close(o_a, o_r, atol=2.5e-2, rtol=2.5e-2)
        test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)

  def test_opt3_tpu7x_2048_causal_fused_vjp_and_af3_odd256_tiling(self):
    ref, tpu_spec = fa_base.DotProductAttention(), fa.common.get_tpu_spec()
    sds = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
    if tpu_spec.vmem_bytes >= 60 * 1024 * 1024:
      op_r2 = fa.PallasMosaicTpuFlashAttention(
          config=fa.Config(
              block_q=2048,
              block_kv=2048,
              block_kv_compute=512,
              q_layout=fa.QKVLayout.HEAD_DIM_MINOR,
              k_layout=fa.QKVLayout.SEQ_MINOR,
              v_layout=fa.QKVLayout.HEAD_DIM_MINOR,
          ),
          vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
              config=fa_vjp.Config(
                  block_q_dkv=2048, block_kv_dkv=2048, block_kv_dkv_compute=512
              )
          ),
      )
      q, k, v, do = numerics.random_initialize([sds(1, 4096, 2, 256)] * 4)

      def _r2_fb(impl, qq, kk, vv, dd):
        o, f = jax.vjp(
            lambda a, b, c: impl(a, b, c, is_causal=True), qq, kk, vv
        )
        return o, f(dd)

      o_a, g_a = jax.jit(functools.partial(_r2_fb, op_r2))(q, k, v, do)
      o_r, g_r = jax.jit(functools.partial(_r2_fb, ref))(q, k, v, do)
      test_utils.assert_trees_all_close(o_a, o_r, atol=2e-2, rtol=2e-2)
      test_utils.assert_trees_all_close(g_a, g_r, atol=3e-2, rtol=3e-2)

      op_h = fa.PallasMosaicTpuFlashAttention()
      ba_8k = op_h.bind(*([sds(2, 8192, 8, 256)] * 3), is_causal=True)
      h_fwd = op_h._get_heuristics_config(ba_8k)
      self.assertEqual(
          (h_fwd.block_q, h_fwd.block_kv, h_fwd.block_kv_compute),
          (512, 1024, 512),
      )
      self.assertFalse(h_fwd.use_experimental_scheduler)
      self.assertIn(
          (2048, 2048, 512),
          {
              (c.block_q, c.block_kv, c.block_kv_compute)
              for c in op_h._get_autotuning_configs(ba_8k)
          },
      )

    op_af3 = fa.PallasMosaicTpuFlashAttention()
    qa, ka, va, ba_bias, ma = numerics.random_initialize((
        sds(4, 1792, 4, 16),
        sds(4, 1792, 4, 16),
        sds(4, 1792, 4, 16),
        sds(1, 4, 1792, 1792),
        jax.ShapeDtypeStruct((4, 1, 1, 1792), jnp.bool_),
    ))
    ma = ma.at[:, :, :, 0].set(True)
    o_af3 = jax.jit(lambda a, b, c, bi: op_af3(a, b, c, bias=bi, mask=ma))(
        qa, ka, va, ba_bias
    )
    o_ref = jax.jit(lambda a, b, c, bi: ref(a, b, c, bias=bi, mask=ma))(
        qa, ka, va, ba_bias
    )
    test_utils.assert_trees_all_close(o_af3, o_ref, atol=2.5e-2, rtol=2.5e-2)
    if tpu_spec.vmem_bytes >= 60 * 1024 * 1024:
      tiles = lambda ba: {
          (c.block_q, c.block_kv, c.block_kv_compute)
          for c in op_af3._get_autotuning_configs(ba)
      }
      self.assertIn(
          (896, 1792, 256),
          tiles(op_af3.bind(qa, ka, va, bias=ba_bias, mask=ma)),
      )
      ba_1536 = op_af3.bind(
          *([sds(32, 1536, 4, 32)] * 3), bias=sds(1, 4, 1536, 1536)
      )
      self.assertIn((768, 1536, 512), tiles(ba_1536))
      ba_2048 = op_af3.bind(
          *([sds(128, 2048, 4, 32)] * 3), bias=sds(1, 4, 2048, 2048)
      )
      self.assertTrue(
          any(
              c.block_q == 2048 for c in op_af3._get_autotuning_configs(ba_2048)
          )
      )

    ref_chk = test_base.xla_chunked.XlaChunkedDotProductAttention(
        chunk_size=512
    )
    q_15, k_15, v_15, b_15, m_15 = numerics.random_initialize((
        sds(2, 1536, 4, 32),
        sds(2, 1536, 4, 32),
        sds(2, 1536, 4, 32),
        sds(1, 4, 1536, 1536),
        jax.ShapeDtypeStruct((2, 1, 1, 1536), jnp.bool_),
    ))
    m_15 = m_15.at[:, :, :, 0].set(True)
    o_15 = jax.jit(lambda a, b, c, bi: op_af3(a, b, c, bias=bi, mask=m_15))(
        q_15, k_15, v_15, b_15
    )
    o_15_ref = jax.jit(
        lambda a, b, c, bi: ref_chk(a, b, c, bias=bi, mask=m_15)
    )(q_15, k_15, v_15, b_15)
    self.assertTrue(bool(jnp.all(jnp.isfinite(o_15))))
    diff_15 = numerics.array_diff_summary(
        o_15_ref, o_15, rtol=2.5e-2, atol=2.5e-2
    )
    self.assertTrue(diff_15.allclose, msg=f"S=1536 diff: {diff_15}")

    sds_f32 = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
    vmem_budget = int(tpu_spec.vmem_bytes * 0.78)
    for d_mix in (768, 1152):
      ba_mix = op_af3.bind(
          sds(2, 4096, 4, d_mix),
          sds_f32(2, 4096, 4, d_mix),
          sds_f32(2, 4096, 4, d_mix),
          bias=sds_f32(2, 4, 4096, 4096),
          precision=jax.lax.Precision.HIGHEST,
      )
      for cfg in op_af3._get_autotuning_configs(ba_mix):
        vmem_est = fa.fwd_kernel.estimate_fwd_vmem_bytes(
            bq=cfg.block_q,
            bkv=cfg.block_kv,
            bkv_c=cfg.effective_block_kv_compute,
            block_b=cfg.block_b,
            d_qk_pad=d_mix,
            d_out_pad=d_mix,
            q_bytes=2,
            k_bytes=4,
            v_bytes=4,
            out_bytes=2,
            has_2d_bias=True,
            has_2d_mask=False,
            has_scratch=(4096 > cfg.block_kv),
        )
        self.assertLessEqual(vmem_est, vmem_budget)

    op_vjp = fa_vjp.PallasMosaicTpuFlashAttentionVjp()
    vjp_budget = int(tpu_spec.vmem_bytes * 0.68)
    for d_vjp in (512, 640):
      ba_fv = op_af3.bind(
          sds(2, 4096, 4, d_vjp),
          sds_f32(2, 4096, 4, d_vjp),
          sds_f32(2, 4096, 4, d_vjp),
          precision=jax.lax.Precision.HIGHEST,
      )
      vjp_kw = dict(ba_fv.arguments)
      vjp_kw.pop("return_residuals", None)
      res_v = (sds_f32(2, 4, 4096), sds_f32(2, 4, 4096))
      ba_vjp_mix = op_vjp.bind(
          res_v,
          sds(2, 4096, 4, d_vjp),
          sds_f32(2, 4096, 4, d_vjp),
          **vjp_kw,
      )
      for vcfg in op_vjp._get_autotuning_configs(ba_vjp_mix):
        vjp_est = fa_vjp.kernel.estimate_vjp_vmem_bytes(
            bq=vcfg.block_q_dkv,
            bkv=vcfg.block_kv_dkv,
            bkv_c=vcfg.effective_block_kv_compute,
            block_b=vcfg.block_b,
            d_qk_pad=d_vjp,
            d_out_pad=d_vjp,
            q_bytes=2,
            k_bytes=4,
            v_bytes=4,
            do_bytes=4,
            has_2d_bias=False,
            has_2d_mask=False,
        )
        self.assertLessEqual(vjp_est, vjp_budget)

  def test_hbm_batch_chunking_and_vmap_accuracy(self):
    real_spec = fa.common.get_tpu_spec()
    mock_hbm = lambda h: dataclasses.replace(
        real_spec, hbm_capacity_bytes=h // real_spec.num_cores
    )
    v5e_spec = mock_hbm(17_200_000_000)
    self.assertEqual(v5e_spec.hbm_bytes, 17_200_000_000)

    op = fa.PallasMosaicTpuFlashAttention()
    ref_chk = test_base.xla_chunked.XlaChunkedDotProductAttention(
        chunk_size=512
    )
    sds_bf16 = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)

    with mock.patch.object(fa.common, "get_tpu_spec", return_value=v5e_spec):
      qv, kv, vv, bv, dov = numerics.random_initialize((
          sds_bf16(2, 2, 1024, 16, 32),
          sds_bf16(2, 2, 1024, 2, 32),
          sds_bf16(2, 2, 1024, 2, 32),
          jax.ShapeDtypeStruct((2, 16, 1024, 1024), jnp.float32),
          sds_bf16(2, 2, 1024, 16, 32),
      ))

      def _vmap1_fb(impl, q_in, k_in, v_in, b_in, do_in):
        def _step(qq, kk, vv, dd):
          o, f = jax.vjp(
              lambda a, b, c, bi: impl(a, b, c, bias=bi), qq, kk, vv, b_in
          )
          return o, f(dd)

        return jax.vmap(_step)(q_in, k_in, v_in, do_in)

      o_v1, g_v1 = jax.jit(functools.partial(_vmap1_fb, op))(
          qv, kv, vv, bv, dov
      )
      o_v1_r, g_v1_r = jax.jit(functools.partial(_vmap1_fb, ref_chk))(
          qv, kv, vv, bv, dov
      )
      test_utils.assert_trees_all_close(o_v1, o_v1_r, atol=2.5e-2, rtol=2.5e-2)
      test_utils.assert_trees_all_close(g_v1, g_v1_r, atol=4e-2, rtol=4e-2)

      ref_128 = test_base.xla_chunked.XlaChunkedDotProductAttention(
          chunk_size=128
      )
      qn, kn, vn, don = numerics.random_initialize((
          sds_bf16(2, 2, 2, 128, 4, 32),
          sds_bf16(2, 2, 2, 128, 2, 32),
          sds_bf16(2, 2, 2, 128, 2, 32),
          sds_bf16(2, 2, 2, 128, 4, 32),
      ))

      def _vmap2_fb(impl, q_in, k_in, v_in, do_in):
        def _step(qq, kk, vv, dd):
          o, f = jax.vjp(
              lambda a, b, c: impl(a, b, c, is_causal=True), qq, kk, vv
          )
          return o, f(dd)

        return jax.vmap(jax.vmap(_step))(q_in, k_in, v_in, do_in)

      o_v2, g_v2 = jax.jit(functools.partial(_vmap2_fb, op))(qn, kn, vn, don)
      o_v2_r, g_v2_r = jax.jit(functools.partial(_vmap2_fb, ref_128))(
          qn, kn, vn, don
      )
      test_utils.assert_trees_all_close(o_v2, o_v2_r, atol=2.5e-2, rtol=2.5e-2)
      test_utils.assert_trees_all_close(g_v2, g_v2_r, atol=4e-2, rtol=4e-2)

    orig_fwd = fa.fwd_kernel.flash_attention_fwd

    def _trace_res_batches(target_hbm: int, batch_size: int) -> list[int]:
      seen_b: list[int] = []

      def _spy(q_s, *args, **kwargs):
        seen_b.append(int(math.prod(q_s.shape[:-3])))
        return orig_fwd(q_s, *args, **kwargs)

      s = sds_bf16(batch_size, 4096, 32, 128)
      with (
          mock.patch.object(
              fa.common, "get_tpu_spec", return_value=mock_hbm(target_hbm)
          ),
          mock.patch.object(
              fa.fwd_kernel,
              "flash_attention_fwd",
              autospec=True,
              side_effect=_spy,
          ),
      ):
        jax.eval_shape(
            lambda a, b, c: op(a, b, c, return_residuals=True), s, s, s
        )
      return seen_b

    # Smaller HBM triggers batch chunking; 103 GB fits in one launch.
    small_seen = _trace_res_batches(17_200_000_000, 64)
    self.assertEqual(len(small_seen), 2)
    self.assertEqual(small_seen[0], 64)
    self.assertLess(small_seen[1], 64)
    self.assertEqual(_trace_res_batches(103_000_000_000, 32), [32])

  def test_gen5_v6e_causal_heuristics_autotuner_and_megacore_guard(self):
    op = fa.PallasMosaicTpuFlashAttention()
    op_vjp = fa_vjp.PallasMosaicTpuFlashAttentionVjp()
    sds = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
    sds_f32 = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)

    specs = _MOCK_TPU_SPECS
    ba_r2 = op.bind(*([sds(2, 8192, 8, 256)] * 3), is_causal=True)
    vjp_kw = {
        k: v for k, v in ba_r2.arguments.items() if k != "return_residuals"
    }
    ba_r2_vjp = op_vjp.bind(
        (sds_f32(2, 8, 8192), sds_f32(2, 8, 8192)),
        sds(2, 8192, 8, 256),
        sds(2, 8192, 8, 256),
        **vjp_kw,
    )

    for name in ("tpu7x", "tpu_v6e"):
      with mock.patch.object(
          fa.common, "get_tpu_spec", return_value=specs[name]
      ):
        hf = op._get_heuristics_config(ba_r2)
        af = op._get_autotuning_configs(ba_r2)
        hv = op_vjp._get_heuristics_config(ba_r2_vjp)
        av = op_vjp._get_autotuning_configs(ba_r2_vjp)
        self.assertEqual(
            (hf.block_q, hf.block_kv, hf.block_kv_compute), (512, 1024, 512)
        )
        self.assertEqual(hf.k_layout, fa.QKVLayout.HEAD_DIM_MINOR)
        self.assertFalse(hf.use_experimental_scheduler)
        self.assertEqual(
            (hv.block_q_dkv, hv.block_kv_dkv, hv.block_kv_dkv_compute),
            (512, 1024, 512),
        )
        self.assertFalse(hv.use_experimental_scheduler)
        self.assertTrue(
            any(
                (c.block_q, c.block_kv, c.block_kv_compute) == (2048, 2048, 512)
                and c.k_layout == fa.QKVLayout.SEQ_MINOR
                and c.use_experimental_scheduler
                for c in af
            )
        )
        self.assertTrue(
            any(
                (c.block_q_dkv, c.block_kv_dkv, c.block_kv_dkv_compute)
                == (2048, 2048, 512)
                and c.use_experimental_scheduler
                for c in av
            )
        )

    for name in ("tpu_v5p", "tpu_v5e"):
      with mock.patch.object(
          fa.common, "get_tpu_spec", return_value=specs[name]
      ):
        hf = op._get_heuristics_config(ba_r2)
        af = op._get_autotuning_configs(ba_r2)
        hv = op_vjp._get_heuristics_config(ba_r2_vjp)
        av = op_vjp._get_autotuning_configs(ba_r2_vjp)
        self.assertEqual(
            (hf.block_q, hf.block_kv, hf.block_kv_compute), (512, 1024, 512)
        )
        self.assertEqual(hf.k_layout, fa.QKVLayout.HEAD_DIM_MINOR)
        self.assertFalse(hf.use_experimental_scheduler)
        self.assertTrue(
            any(
                (
                    c.block_q,
                    c.block_kv,
                    c.block_kv_compute,
                    c.use_experimental_scheduler,
                )
                == (1024, 1024, 256, False)
                for c in af
            )
        )
        self.assertEqual(
            (hv.block_q_dkv, hv.block_kv_dkv, hv.block_kv_dkv_compute),
            (512, 1024, 512),
        )
        self.assertFalse(hv.use_experimental_scheduler)
        self.assertTrue(
            any(
                (c.block_q_dkv, c.block_kv_dkv, c.block_kv_dkv_compute)
                == (1024, 2048, 256)
                for c in av
            )
        )

    # Megacore (`num_cores == 2`) block_b parallelism guard when B=2, H=1:
    with mock.patch.object(
        fa.common, "get_tpu_spec", return_value=specs["tpu_v5p"]
    ):
      ba_mc = op.bind(*([sds(2, 384, 1, 32)] * 3), bias=sds(1, 1, 384, 384))
      self.assertEqual(op._get_heuristics_config(ba_mc).block_b, 1)

  def test_autotuning_configs_include_splash_winning_tilings(self):
    op = fa.PallasMosaicTpuFlashAttention()
    op_vjp = fa_vjp.PallasMosaicTpuFlashAttentionVjp()
    bf16 = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
    f32 = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
    sm = fa.QKVLayout.SEQ_MINOR
    hm = fa.QKVLayout.HEAD_DIM_MINOR

    def fwd_tiles(cfgs):
      return {(c.block_q, c.block_kv, c.block_kv_compute) for c in cfgs}

    def vjp_tiles(cfgs):
      return {
          (c.block_q_dkv, c.block_kv_dkv, c.block_kv_dkv_compute) for c in cfgs
      }

    def bind_vjp(ba_fwd, num_heads, seq_len, head_dim):
      kw = dict(ba_fwd.arguments)
      kw.pop("return_residuals", None)
      res = (f32(1, num_heads, seq_len), f32(1, num_heads, seq_len))
      out = bf16(1, seq_len, num_heads, head_dim)
      return op_vjp.bind(res, out, out, **kw)

    # Causal GQA with long q (mixtral_8x7b).
    ba_gqa = op.bind(
        bf16(32, 4096, 32, 128),
        bf16(32, 4096, 8, 128),
        bf16(32, 4096, 8, 128),
        is_causal=True,
    )
    # d_qk=192, d_out=128 (deepseek2_16b).
    ba_mla = op.bind(
        bf16(512, 1024, 16, 192),
        bf16(512, 1024, 16, 192),
        bf16(512, 1024, 16, 128),
        is_causal=True,
    )
    ba_long = op.bind(*([bf16(1, 16384, 16, 128)] * 3))
    ba_diag = op.bind(*([bf16(32, 512, 32, 64)] * 3), is_causal=True)
    ba_long_vjp = bind_vjp(ba_long, 16, 16384, 128)
    ba_sm = op.bind(*([bf16(1, 16384, 32, 64)] * 3), is_causal=True)
    ba_sm_vjp = bind_vjp(ba_sm, 32, 16384, 64)

    for name, spec in _MOCK_TPU_SPECS.items():
      with self.subTest(name), mock.patch.object(
          fa.common, "get_tpu_spec", return_value=spec
      ):
        gqa = op._get_autotuning_configs(ba_gqa)
        self.assertLessEqual(len(gqa), fa._MAX_AUTOTUNING_CONFIGS)
        self.assertTrue(
            any(
                not c.fold_q_seq_len and (c.block_q, c.block_kv) == (1024, 1024)
                for c in gqa
            )
        )
        mla = op._get_autotuning_configs(ba_mla)
        self.assertIn(
            (sm, sm, sm), {(c.q_layout, c.k_layout, c.v_layout) for c in mla}
        )
        long_tiles = fwd_tiles(op._get_autotuning_configs(ba_long))
        self.assertContainsSubset(
            {(4096, 4096, 256), (2048, 2048, 256)}, long_tiles
        )
        self.assertIn(
            (512, 512, 256), fwd_tiles(op._get_autotuning_configs(ba_diag))
        )
        long_vjp = op_vjp._get_autotuning_configs(ba_long_vjp)
        self.assertLessEqual(len(long_vjp), fa_vjp._MAX_AUTOTUNING_CONFIGS)
        self.assertIn((1024, 4096, 512), vjp_tiles(long_vjp))
        sm_vjp = op_vjp._get_autotuning_configs(ba_sm_vjp)
        sm_vjp_layouts = {(c.q_layout, c.k_layout, c.v_layout) for c in sm_vjp}
        self.assertContainsSubset({(sm, sm, sm), (hm, hm, hm)}, sm_vjp_layouts)

  def test_standard_autotuning_cache_loading(self):
    self.assertIs(
        fa.PallasMosaicTpuFlashAttention.get_autotuning_cache,
        fa_base.DotProductAttention.get_autotuning_cache,
    )
    self.assertIs(
        fa_vjp.PallasMosaicTpuFlashAttentionVjp.get_autotuning_cache,
        fa_base.DotProductAttentionVjp.get_autotuning_cache,
    )
    self.assertNotIn(
        "native_mosaic",
        {f.name for f in dataclasses.fields(fa.Config)},
    )
    self.assertNotIn(
        "native_mosaic",
        {f.name for f in dataclasses.fields(fa_vjp.Config)},
    )
    with config_lib.ignore_autotuning_cache(False):
      op = fa.PallasMosaicTpuFlashAttention()
      op_vjp = fa_vjp.PallasMosaicTpuFlashAttentionVjp()
      self.assertIsInstance(op.get_autotuning_cache(), dict)
      self.assertIsInstance(op_vjp.get_autotuning_cache(), dict)

  def test_contiguous_gqa_and_dynamic_vmap_bounds(self):
    op = fa.PallasMosaicTpuFlashAttention()
    ref_op = fa_base.DotProductAttention()
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(123), 3)

    # Contiguous GQA VJP (G=4, orig_q_len=192, bq=128) with scalar k_end bound:
    qg = jax.random.normal(k1, (1, 192, 4, 128), dtype=jnp.bfloat16)
    kg = jax.random.normal(k2, (1, 256, 1, 128), dtype=jnp.bfloat16)
    vg = jax.random.normal(k3, (1, 256, 1, 128), dtype=jnp.bfloat16)
    mask_g = fa_base.Mask(k_end=jnp.array([[[160]]], dtype=jnp.int32))
    out_g, vjp_g = jax.vjp(
        lambda q_, k_, v_: op(q_, k_, v_, mask=mask_g), qg, kg, vg
    )
    out_g_ref, vjp_g_ref = jax.vjp(
        lambda q_, k_, v_: ref_op(q_, k_, v_, mask=mask_g), qg, kg, vg
    )
    grads_g = vjp_g(jnp.ones_like(out_g))
    grads_g_ref = vjp_g_ref(jnp.ones_like(out_g_ref))
    chex.assert_trees_all_close(out_g, out_g_ref, atol=3e-2, rtol=2e-2)
    chex.assert_trees_all_close(grads_g, grads_g_ref, atol=5e-2, rtol=3e-2)

    # Single-token Q (orig_q_len=1) with k_end (s_dim=1) and 0D scalar bounds:
    q1 = qg[:, :1, :, :]
    mask_1 = fa_base.Mask(
        q_start=jnp.array(0, dtype=jnp.int32),
        k_end=jnp.array(128, dtype=jnp.int32),
    )
    mask_1_ref = fa_base.Mask(
        q_start=jnp.array([[[0]]], dtype=jnp.int32),
        k_end=jnp.array([[[128]]], dtype=jnp.int32),
    )
    out_1, vjp_1 = jax.vjp(
        lambda q_, k_, v_: op(q_, k_, v_, mask=mask_1), q1, kg, vg
    )
    out_1_ref, vjp_1_ref = jax.vjp(
        lambda q_, k_, v_: ref_op(q_, k_, v_, mask=mask_1_ref), q1, kg, vg
    )
    chex.assert_trees_all_close(out_1, out_1_ref, atol=3e-2, rtol=2e-2)
    chex.assert_trees_all_close(
        vjp_1(jnp.ones_like(out_1)),
        vjp_1_ref(jnp.ones_like(out_1_ref)),
        atol=5e-2,
        rtol=3e-2,
    )

    # jax.vmap over (q, k, v) with unmapped dynamic k_end and causal mask:
    qv = jax.random.normal(k1, (2, 1, 256, 2, 128), dtype=jnp.bfloat16)
    kv = jax.random.normal(k2, (2, 1, 256, 2, 128), dtype=jnp.bfloat16)
    vv = jax.random.normal(k3, (2, 1, 256, 2, 128), dtype=jnp.bfloat16)
    mask_dyn = fa_base.Mask(
        is_causal=True, k_end=jnp.array([[[160]]], dtype=jnp.int32)
    )

    def vmap_loss(fn, q_s, k_s, v_s):
      return jnp.sum(fn(q_s, k_s, v_s, mask=mask_dyn).astype(jnp.float32) ** 2)

    yv_got, gv_got = jax.vmap(
        jax.value_and_grad(functools.partial(vmap_loss, op), argnums=(0, 1, 2))
    )(qv, kv, vv)
    yv_ref, gv_ref = jax.vmap(
        jax.value_and_grad(
            functools.partial(vmap_loss, ref_op), argnums=(0, 1, 2)
        )
    )(qv, kv, vv)
    chex.assert_trees_all_close(yv_got, yv_ref, atol=5e-2, rtol=2e-2)
    chex.assert_trees_all_close(gv_got, gv_ref, atol=5e-2, rtol=3e-2)

  def test_float16_fwd_and_vjp(self):
    op, ref = fa.PallasMosaicTpuFlashAttention(), fa_base.DotProductAttention()
    sds = lambda *s: jax.ShapeDtypeStruct(s, jnp.float16)
    q, k, v, bias, do = numerics.random_initialize((
        sds(2, 256, 8, 64),
        sds(2, 256, 2, 64),
        sds(2, 256, 2, 64),
        sds(1, 8, 256, 256),
        sds(2, 256, 8, 64),
    ))

    def _run(impl, qq, kk, vv, bi, dd, **kw):
      o, f = jax.vjp(
          lambda a, b, c, bi_: impl(a, b, c, bias=bi_, is_causal=True, **kw),
          qq,
          kk,
          vv,
          bi,
      )
      return o, f(dd)

    o_def, g_def = jax.jit(functools.partial(_run, op))(q, k, v, bias, do)
    o_ref_def, g_ref_def = jax.jit(functools.partial(_run, ref))(
        q, k, v, bias, do
    )
    self.assertEqual(o_def.dtype, jnp.float16)
    for g in g_def:
      self.assertEqual(g.dtype, jnp.float16)
    test_utils.assert_trees_all_close(o_def, o_ref_def, atol=1e-2, rtol=1e-2)
    test_utils.assert_trees_all_close(g_def, g_ref_def, atol=2e-2, rtol=2e-2)

    o_hi, g_hi = jax.jit(
        functools.partial(_run, op, precision=jax.lax.Precision.HIGH)
    )(q, k, v, bias, do)
    o_ref_hi, g_ref_hi = jax.jit(
        functools.partial(_run, ref, precision=jax.lax.Precision.HIGHEST)
    )(q, k, v, bias, do)
    self.assertEqual(o_hi.dtype, jnp.float16)
    for g in g_hi:
      self.assertEqual(g.dtype, jnp.float16)
    test_utils.assert_trees_all_close(o_hi, o_ref_hi, atol=2e-3, rtol=2e-3)
    test_utils.assert_trees_all_close(g_hi, g_ref_hi, atol=1e-2, rtol=1e-2)

  @parameterized.named_parameters(
      dict(
          testcase_name="shorter_q_single_tile_bf16",
          q_len=96,
          kv_len=128,
          offset=0,
          bq=128,
          bkv=128,
          dtype=jnp.bfloat16,
          layout=fa.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="shorter_q_multi_tile_f32_seq_minor",
          q_len=192,
          kv_len=320,
          offset=0,
          bq=128,
          bkv=128,
          dtype=jnp.float32,
          layout=fa.QKVLayout.SEQ_MINOR,
      ),
      dict(
          testcase_name="neg_offset_single_tile_bf16",
          q_len=128,
          kv_len=128,
          offset=-32,
          bq=128,
          bkv=128,
          dtype=jnp.bfloat16,
          layout=fa.QKVLayout.HEAD_DIM_MINOR,
      ),
      dict(
          testcase_name="neg_offset_multi_tile_f32_gqa",
          q_len=256,
          kv_len=256,
          offset=-40,
          bq=128,
          bkv=128,
          dtype=jnp.float32,
          layout=fa.QKVLayout.HEAD_DIM_MINOR,
      ),
  )
  def test_causal_masked_nan_inf_inputs_vjp(
      self, q_len, kv_len, offset, bq, bkv, dtype, layout
  ):
    h_q, h_kv = (4, 2) if q_len == 256 else (2, 2)
    q, k, v, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, q_len, h_q, 64), dtype),
        jax.ShapeDtypeStruct((2, kv_len, h_kv, 64), dtype),
        jax.ShapeDtypeStruct((2, kv_len, h_kv, 64), dtype),
        jax.ShapeDtypeStruct((2, q_len, h_q, 64), dtype),
    ))
    q_masked_end = max(0, -offset)
    k_masked_start = min(kv_len, q_len + offset)

    q_bad, k_bad, v_bad, do_bad = q, k, v, dout
    q_clean, k_clean, v_clean, do_clean = q, k, v, dout
    if q_masked_end > 0:
      q_bad = q_bad.at[:, :q_masked_end].set(jnp.nan)
      do_bad = do_bad.at[:, :q_masked_end].set(jnp.inf)
      q_clean = q_clean.at[:, :q_masked_end].set(0.0)
      do_clean = do_clean.at[:, :q_masked_end].set(0.0)
    if k_masked_start < kv_len:
      k_bad = k_bad.at[:, k_masked_start:].set(jnp.nan)
      v_bad = v_bad.at[:, k_masked_start:].set(jnp.inf)
      k_clean = k_clean.at[:, k_masked_start:].set(0.0)
      v_clean = v_clean.at[:, k_masked_start:].set(0.0)

    vjp_cfg = fa_vjp.Config(
        block_q_dkv=bq,
        block_kv_dkv=bkv,
        block_kv_dkv_compute=bkv,
        q_layout=layout,
        k_layout=layout,
        v_layout=layout,
    )
    op = fa.PallasMosaicTpuFlashAttention(
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(config=vjp_cfg)
    )
    mask = fa_base.Mask(causal_mask=fa_base.CausalMask(offset=offset))

    def _run(qq, kk, vv, dd):
      o, vjp_fn = jax.vjp(lambda a, b, c: op(a, b, c, mask=mask), qq, kk, vv)
      return o, vjp_fn(dd)

    run_jit = jax.jit(_run)
    o_bad, g_bad = run_jit(q_bad, k_bad, v_bad, do_bad)
    o_clean, g_clean = run_jit(q_clean, k_clean, v_clean, do_clean)

    for leaf in jax.tree.leaves((o_bad, g_bad)):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
    if q_masked_end > 0:
      chex.assert_trees_all_equal(
          o_bad[:, :q_masked_end], jnp.zeros_like(o_bad[:, :q_masked_end])
      )
      chex.assert_trees_all_equal(
          g_bad[0][:, :q_masked_end],
          jnp.zeros_like(g_bad[0][:, :q_masked_end]),
      )
    if k_masked_start < kv_len:
      chex.assert_trees_all_equal(
          g_bad[1][:, k_masked_start:],
          jnp.zeros_like(g_bad[1][:, k_masked_start:]),
      )
      chex.assert_trees_all_equal(
          g_bad[2][:, k_masked_start:],
          jnp.zeros_like(g_bad[2][:, k_masked_start:]),
      )
    chex.assert_trees_all_equal((o_bad, g_bad), (o_clean, g_clean))

  def test_can_fold_vjp_gqa_guards_col_aux_and_dma(self):
    # Large q_len with 1D head-specific column bias must not fold into a 2D
    # matrix even when q_len * num_q_heads * d_pad * 4 >= dma_cap.
    col_bias = jax.ShapeDtypeStruct((1, 128, 1, 2048), jnp.float32)
    self.assertFalse(
        fa_vjp.kernel.can_fold_vjp_gqa(
            (1, 32768, 128, 256), (1, 2048, 16, 256), bias=col_bias
        )
    )
    col_mask = fa_base.Mask(
        bool_mask=jax.ShapeDtypeStruct((1, 128, 1, 2048), jnp.bool_)
    )
    self.assertFalse(
        fa_vjp.kernel.can_fold_vjp_gqa(
            (1, 32768, 128, 256), (1, 2048, 16, 256), mask=col_mask
        )
    )
    # Large q_len with 2D bias and small kv_len must not force-fold.
    mat_bias = jax.ShapeDtypeStruct((1, 1, 32768, 2048), jnp.float32)
    self.assertFalse(
        fa_vjp.kernel.can_fold_vjp_gqa(
            (1, 32768, 128, 256), (1, 2048, 16, 256), bias=mat_bias
        )
    )
    # Large kv_len where unfolded dK/dV exceeds 4 GiB should still fold when
    # folded 2D bool_mask fits within DMA.
    large_kv_mask = fa_base.Mask(
        bool_mask=jax.ShapeDtypeStruct((1, 1, 2048, 32768), jnp.bool_)
    )
    self.assertTrue(
        fa_vjp.kernel.can_fold_vjp_gqa(
            (1, 2048, 128, 256), (1, 32768, 16, 256), mask=large_kv_mask
        )
    )
    # End-to-end VJP check for 1D head-specific col bias under GQA.
    q, k, v, bias, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((1, 256, 8, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8, 1, 256), jnp.float32),
        jax.ShapeDtypeStruct((1, 256, 8, 64), jnp.bfloat16),
    ))
    op, ref = fa.PallasMosaicTpuFlashAttention(), fa_base.DotProductAttention()

    def _run(impl, qq, kk, vv, bi, dd):
      o, fn = jax.vjp(
          lambda a, b, c, bi_: impl(a, b, c, bias=bi_), qq, kk, vv, bi
      )
      return o, fn(dd)

    o_got, g_got = jax.jit(functools.partial(_run, op))(q, k, v, bias, dout)
    o_ref, g_ref = jax.jit(functools.partial(_run, ref))(q, k, v, bias, dout)
    test_utils.assert_trees_all_close(o_got, o_ref, atol=2e-2, rtol=2e-2)
    test_utils.assert_trees_all_close(g_got, g_ref, atol=5e-2, rtol=5e-2)

  def test_can_fold_gqa_guards_aux_above_dma_cap(self):
    col_bias = jax.ShapeDtypeStruct((1, 128, 1, 2048), jnp.float32)
    self.assertFalse(
        fa.common.can_fold_gqa(
            8,
            num_kv_heads=16,
            mask=fa_base.Mask(),
            k_indices=None,
            orig_q_len=32768,
            bias=col_bias,
        )
    )
    bcast_mask = fa_base.Mask(
        bool_mask=jax.ShapeDtypeStruct((1, 1, 32768, 2048), jnp.bool_)
    )
    self.assertFalse(
        fa.common.can_fold_gqa(
            8,
            num_kv_heads=16,
            mask=bcast_mask,
            k_indices=None,
            orig_q_len=32768,
        )
    )

  def test_vjp_non_divisible_long_seq_tiling(self):
    self.assertEqual(fa.common.pick_tile(5504, 512), 512)
    self.assertEqual(fa.common.pick_tile(5504, 1024), 1024)
    self.assertEqual(fa.common.pick_tile(8576, 512), 512)
    self.assertEqual(fa.common.pick_tile(1408, 1024), 512)
    self.assertEqual(fa.common.pick_tile(1536, 1024), 512)
    self.assertEqual(fa.common.pick_tile(640, 512), 128)

    op = fa.PallasMosaicTpuFlashAttention()
    op_vjp = fa_vjp.PallasMosaicTpuFlashAttentionVjp()

    def _bf16(*shape):
      return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    def _f32(*shape):
      return jax.ShapeDtypeStruct(shape, jnp.float32)

    ba_f = op.bind(*([_bf16(1, 5424, 16, 64)] * 3))
    vjp_kw = {
        k: v for k, v in ba_f.arguments.items() if k != "return_residuals"
    }
    ba_v = op_vjp.bind(
        (_f32(1, 16, 5424), _f32(1, 16, 5424)),
        _bf16(1, 5424, 16, 64),
        _bf16(1, 5424, 16, 64),
        **vjp_kw,
    )
    with mock.patch.object(
        fa.common,
        "get_tpu_spec",
        autospec=True,
        return_value=_MOCK_TPU_SPECS["tpu7x"],
    ):
      hv = op_vjp._get_heuristics_config(ba_v)
      av = op_vjp._get_autotuning_configs(ba_v)
      self.assertGreaterEqual(hv.block_q_dkv, 512)
      self.assertGreaterEqual(hv.block_kv_dkv, 512)
      self.assertTrue(
          any(c.block_q_dkv >= 512 and c.block_kv_dkv >= 512 for c in av)
      )

    q, k, v, dout = numerics.random_initialize([_bf16(1, 1408, 2, 64)] * 4)
    op_nd = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=512, block_kv=512, block_kv_compute=256),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=512, block_kv_dkv=512, block_kv_dkv_compute=256
            )
        ),
    )
    ref = fa_base.DotProductAttention()

    def _run(impl, qq, kk, vv, dd):
      o, fn = jax.vjp(impl, qq, kk, vv)
      return o, fn(dd)

    o_a, g_a = jax.jit(functools.partial(_run, op_nd))(q, k, v, dout)
    o_r, g_r = jax.jit(functools.partial(_run, ref))(q, k, v, dout)
    test_utils.assert_trees_all_close(o_a, o_r, atol=2e-2, rtol=2e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)

  def test_fwd_return_residuals_parity_and_f32_scaling(self):
    op, ref = fa.PallasMosaicTpuFlashAttention(), fa_base.DotProductAttention()
    q, k, v = numerics.random_initialize(
        [jax.ShapeDtypeStruct((2, 512, 4, 128), jnp.bfloat16)] * 3
    )
    o_no_res = jax.jit(
        lambda a, b, c: op(a, b, c, is_causal=True, return_residuals=False)
    )(q, k, v)
    o_res, _ = jax.jit(
        lambda a, b, c: op(a, b, c, is_causal=True, return_residuals=True)
    )(q, k, v)
    o_ref = jax.jit(lambda a, b, c: ref(a, b, c, is_causal=True))(q, k, v)
    chex.assert_trees_all_equal(o_no_res, o_res)
    test_utils.assert_trees_all_close(o_no_res, o_ref, atol=1e-2, rtol=1e-2)

  def test_vjp_dq_ring_vmap_of_jit(self):
    # num_kv_blocks=4 with f32 dq_part triggers use_dq_ring=True inside jit.
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=128, block_kv=256, block_kv_compute=128),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=128, block_kv_dkv=256, block_kv_dkv_compute=128
            )
        ),
    )
    ref = fa_base.DotProductAttention()
    q, k, v, dout = numerics.random_initialize(
        [jax.ShapeDtypeStruct((2, 1, 1024, 2, 64), jnp.bfloat16)] * 4
    )

    def _fb(impl):
      @jax.jit
      def _inner(qq, kk, vv, dd):
        o, fn = jax.vjp(
            lambda a, b, c: impl(a, b, c, is_causal=True), qq, kk, vv
        )
        return o, fn(dd)

      return jax.vmap(_inner)

    o_a, g_a = _fb(op)(q, k, v, dout)
    o_r, g_r = _fb(ref)(q, k, v, dout)
    test_utils.assert_trees_all_close(o_a, o_r, atol=2e-2, rtol=2e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)

  def test_vjp_causal_asym_tile_nan_safety(self):
    # bq=128, bkv=256 leaves KV cols [128..255] fully masked in tile qb=0.
    q, k, v, dout = numerics.random_initialize(
        [jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16)] * 4
    )
    k_bad = k.at[:, 128:, :, :].set(jnp.nan)
    v_bad = v.at[:, 128:, :, :].set(jnp.inf)
    op_asym = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=128, block_kv=256, block_kv_compute=256),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=128, block_kv_dkv=256, block_kv_dkv_compute=256
            )
        ),
    )

    @jax.jit
    def _run_asym(qq, kk, vv, dd):
      o, fn = jax.vjp(
          lambda a, b, c: op_asym(a, b, c, is_causal=True), qq, kk, vv
      )
      return o, fn(dd)

    o_clean, g_clean = _run_asym(q, k, v, dout)
    o_bad, g_bad = _run_asym(q, k_bad, v_bad, dout)
    self.assertTrue(bool(jnp.all(jnp.isfinite(o_bad[:, :128]))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(g_bad[0][:, :128]))))
    chex.assert_trees_all_equal(o_bad[:, :128], o_clean[:, :128])
    chex.assert_trees_all_equal(g_bad[0][:, :128], g_clean[0][:, :128])

    # bq=256, bkv=256, bkv_c=128 with SEQ_MINOR disables diag slicing so
    # subtile 1 has Q rows [0..127] fully masked.
    sm = fa.QKVLayout.SEQ_MINOR
    op_sub = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(
            block_q=256,
            block_kv=256,
            block_kv_compute=128,
            q_layout=sm,
            k_layout=sm,
            v_layout=sm,
        ),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=256,
                block_kv_dkv=256,
                block_kv_dkv_compute=128,
                q_layout=sm,
                k_layout=sm,
                v_layout=sm,
            )
        ),
    )
    q_bad = q.at[:, :128, :, :].set(jnp.nan)
    do_bad = dout.at[:, :128, :, :].set(jnp.inf)

    @jax.jit
    def _run_sub(qq, kk, vv, dd):
      o, fn = jax.vjp(
          lambda a, b, c: op_sub(a, b, c, is_causal=True), qq, kk, vv
      )
      return o, fn(dd)

    _, g_sub_clean = _run_sub(q, k, v, dout)
    _, g_sub_bad = _run_sub(q_bad, k, v, do_bad)
    self.assertTrue(bool(jnp.all(jnp.isfinite(g_sub_bad[1][:, 128:]))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(g_sub_bad[2][:, 128:]))))
    chex.assert_trees_all_equal(g_sub_bad[1][:, 128:], g_sub_clean[1][:, 128:])
    chex.assert_trees_all_equal(g_sub_bad[2][:, 128:], g_sub_clean[2][:, 128:])

  def test_vjp_kvq_respects_use_base2_exp_f32(self):
    op, ref = fa.PallasMosaicTpuFlashAttention(), fa_base.DotProductAttention()
    q, k, v, dout = numerics.random_initialize(
        [jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.float32)] * 4
    )

    def _fb(impl, qq, kk, vv, dd):
      o, fn = jax.vjp(
          lambda a, b, c: impl(
              a, b, c, is_causal=True, precision=jax.lax.Precision.HIGHEST
          ),
          qq,
          kk,
          vv,
      )
      return o, fn(dd)

    o_a, g_a = jax.jit(functools.partial(_fb, op))(q, k, v, dout)
    o_r, g_r = jax.jit(functools.partial(_fb, ref))(q, k, v, dout)
    test_utils.assert_trees_all_close(o_a, o_r, atol=5e-5, rtol=5e-5)
    test_utils.assert_trees_all_close(g_a, g_r, atol=1e-4, rtol=1e-4)

  def test_vjp_batch_scan_f32_reduction_and_large_bcast_bias_pad(self):
    # Force batch-chunked VJP scan with pad_b=2 (b_total=6, b_chunk=4) and
    # large batch-broadcast bias (>= 89) plus partially broadcast bias.
    op, ref = fa.PallasMosaicTpuFlashAttention(), fa_base.DotProductAttention()

    def _bf16(*shape):
      return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    q, k, v, dout = numerics.random_initialize([_bf16(3, 2, 128, 2, 64)] * 4)
    bias_full_bc = jnp.full((1, 1, 2, 128, 128), 100.0, dtype=jnp.bfloat16)
    bias_part_bc = numerics.random_initialize(_bf16(1, 2, 2, 128, 128))

    def _fb(impl, qq, kk, vv, bi, dd):
      o, fn = jax.vjp(
          lambda a, b, c, bi_: impl(a, b, c, bias=bi_), qq, kk, vv, bi
      )
      return o, fn(dd)

    with mock.patch.object(
        fa.common,
        "choose_batch_chunk",
        autospec=True,
        return_value=(4, 2, 2, 1),
    ):
      for name, bi in (
          ("full_bcast", bias_full_bc),
          ("partial_bcast", bias_part_bc),
      ):
        with self.subTest(name=name):
          o_a, g_a = jax.jit(functools.partial(_fb, op))(q, k, v, bi, dout)
          o_r, g_r = jax.jit(functools.partial(_fb, ref))(q, k, v, bi, dout)
          for leaf in jax.tree.leaves((o_a, g_a)):
            self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
          test_utils.assert_trees_all_close(o_a, o_r, atol=2e-2, rtol=2e-2)
          test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)

  def test_vjp_dq_part_uses_f32_for_multi_kv_blocks(self):
    seen_dtypes = []
    orig_run = fa_vjp.kernel._run_bwd_fused

    def _spy(plan):
      seen_dtypes.append(plan.dq_part_hbm_dtype)
      return orig_run(plan)

    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=128, block_kv=128, block_kv_compute=128),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=128, block_kv_dkv=128, block_kv_dkv_compute=128
            )
        ),
    )
    ref = fa_base.DotProductAttention()
    q, k, v, dout = numerics.random_initialize(
        [jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16)] * 4
    )

    def _fb(impl, qq, kk, vv, dd):
      o, fn = jax.vjp(impl, qq, kk, vv)
      return o, fn(dd)

    with mock.patch.object(
        fa_vjp.kernel, "_run_bwd_fused", autospec=True, side_effect=_spy
    ):
      o_a, g_a = jax.jit(functools.partial(_fb, op))(q, k, v, dout)
    o_r, g_r = jax.jit(functools.partial(_fb, ref))(q, k, v, dout)
    self.assertEqual(seen_dtypes, [jnp.dtype(jnp.float32)])
    test_utils.assert_trees_all_close(o_a, o_r, atol=2e-2, rtol=2e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)

  def test_config_use_base2_exp_and_layout_coercion(self):
    class _ExternalQKVLayout(enum.IntEnum):
      HEAD_DIM_MINOR = 1
      SEQ_MINOR = 2

    cfg = fa.Config(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        q_layout=_ExternalQKVLayout.HEAD_DIM_MINOR,
        k_layout=_ExternalQKVLayout.SEQ_MINOR,
        v_layout=_ExternalQKVLayout.HEAD_DIM_MINOR,
        use_experimental_scheduler=True,
        use_base2_exp=False,
    )
    vjp_cfg = fa_vjp.Config(
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        q_layout=_ExternalQKVLayout.HEAD_DIM_MINOR,
        k_layout=_ExternalQKVLayout.SEQ_MINOR,
        v_layout=_ExternalQKVLayout.HEAD_DIM_MINOR,
        use_base2_exp=False,
    )
    self.assertTrue(fa.Config().use_base2_exp)
    self.assertTrue(fa_vjp.Config().use_base2_exp)
    self.assertFalse(cfg.use_base2_exp)
    self.assertFalse(vjp_cfg.use_base2_exp)
    self.assertIs(cfg.q_layout, fa.QKVLayout.HEAD_DIM_MINOR)
    self.assertIs(cfg.k_layout, fa.QKVLayout.SEQ_MINOR)
    self.assertIs(cfg.v_layout, fa.QKVLayout.HEAD_DIM_MINOR)
    self.assertIs(vjp_cfg.q_layout, fa_vjp.QKVLayout.HEAD_DIM_MINOR)
    self.assertIs(vjp_cfg.k_layout, fa_vjp.QKVLayout.SEQ_MINOR)
    self.assertIs(vjp_cfg.v_layout, fa_vjp.QKVLayout.HEAD_DIM_MINOR)
    with self.assertRaisesRegex(ValueError, "99 is not a valid QKVLayout"):
      fa.Config(q_layout=99)
    with self.assertRaisesRegex(ValueError, "got bool"):
      fa.Config(q_layout=True)
    with self.assertRaisesRegex(ValueError, "99 is not a valid QKVLayout"):
      fa_vjp.Config(q_layout=99)
    with self.assertRaisesRegex(ValueError, "got bool"):
      fa_vjp.Config(q_layout=True)

  @parameterized.named_parameters(
      ("causal_kvq", False, None, True),
      ("bias_non_kvq", True, None, False),
      ("batch_scan", False, (1, 2, 0, 1), True),
  )
  def test_use_base2_exp_false_bf16_fwd_vjp(
      self, use_bias, scan_plan, expected_use_kvq
  ):
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(
            block_q=128,
            block_kv=128,
            block_kv_compute=128,
            use_base2_exp=False,
        ),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=128,
                block_kv_dkv=128,
                block_kv_dkv_compute=128,
                use_base2_exp=False,
            )
        ),
    )
    ref = fa_base.DotProductAttention()
    q, k, v, dout = numerics.random_initialize(
        [jax.ShapeDtypeStruct((2, 256, 2, 64), jnp.bfloat16)] * 4
    )
    bias = (
        numerics.random_initialize(
            jax.ShapeDtypeStruct((2, 2, 256, 256), jnp.bfloat16)
        )
        if use_bias
        else None
    )

    seen_fuse_log2e = []
    seen_vjp_base2 = []
    orig_eval = fa.common.eval_tile_logits_and_mask
    orig_bwd = fa_vjp.kernel._run_bwd_fused

    def _spy_eval(*args, **kwargs):
      seen_fuse_log2e.append(kwargs.get("fuse_log2e"))
      return orig_eval(*args, **kwargs)

    def _spy_bwd(plan):
      seen_vjp_base2.append((plan.use_kvq, plan.use_base2_exp))
      return orig_bwd(plan)

    def _fb(impl, qq, kk, vv, bi, dd):
      o, fn = jax.vjp(
          lambda a, b, c: impl(a, b, c, bias=bi, is_causal=bi is None),
          qq,
          kk,
          vv,
      )
      return o, fn(dd)

    run_op = jax.jit(functools.partial(_fb, op))
    run_ref = jax.jit(functools.partial(_fb, ref))
    with (
        mock.patch.object(
            fa.common,
            "eval_tile_logits_and_mask",
            autospec=True,
            side_effect=_spy_eval,
        ),
        mock.patch.object(
            fa_vjp.kernel, "_run_bwd_fused", autospec=True, side_effect=_spy_bwd
        ),
    ):
      if scan_plan is None:
        o_a, g_a = run_op(q, k, v, bias, dout)
      else:
        with mock.patch.object(
            fa.common,
            "choose_batch_chunk",
            autospec=True,
            return_value=scan_plan,
        ):
          o_a, g_a = run_op(q, k, v, bias, dout)

    o_r, g_r = run_ref(q, k, v, bias, dout)
    test_utils.assert_trees_all_close(o_a, o_r, atol=2e-2, rtol=2e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)
    self.assertNotEmpty(seen_fuse_log2e)
    self.assertEqual(seen_fuse_log2e, [False] * len(seen_fuse_log2e))
    self.assertEqual(seen_vjp_base2, [(expected_use_kvq, False)])

  @parameterized.named_parameters(
      ("base2_norm", True, True),
      ("nat_norm", False, True),
      ("base2_unnorm", True, False),
      ("nat_unnorm", False, False),
  )
  def test_fwd_packed_sublane_residuals(
      self, use_base2_exp, normalize_output
  ):
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(
            block_q=128,
            block_kv=128,
            block_kv_compute=128,
            use_base2_exp=use_base2_exp,
        )
    )
    ref = fa_base.DotProductAttention()
    q, k, v = numerics.random_initialize(
        [jax.ShapeDtypeStruct((2, 256, 4, 64), jnp.float32)] * 3
    )
    mask = jnp.ones((2, 4, 256, 256), dtype=jnp.bool_)
    mask = mask.at[:, :, :16, :].set(False)
    mask = mask.at[:, :, 140:148, :].set(False)

    def _run(impl, qq, kk, vv, m):
      return impl(
          qq,
          kk,
          vv,
          mask=m,
          precision=jax.lax.Precision.HIGHEST,
          normalize_output=normalize_output,
          return_residuals=True,
      )

    o_a, (m_a, l_a) = jax.jit(functools.partial(_run, op))(q, k, v, mask)
    o_r, (m_r, l_r) = jax.jit(functools.partial(_run, ref))(q, k, v, mask)
    test_utils.assert_trees_all_close(o_a, o_r, atol=5e-5, rtol=5e-5)
    self.assertTrue(bool(jnp.all(jnp.isneginf(m_a[:, :, :16]))))
    self.assertTrue(bool(jnp.all(jnp.isneginf(m_a[:, :, 140:148]))))
    self.assertTrue(bool(jnp.all(l_a[:, :, :16] == 0.0)))
    self.assertTrue(bool(jnp.all(l_a[:, :, 140:148] == 0.0)))
    active_m_a = m_a[:, :, 16:140]
    active_m_r = m_r[:, :, 16:140]
    active_l_a = l_a[:, :, 16:140]
    active_l_r = l_r[:, :, 16:140]
    test_utils.assert_trees_all_close(
        active_m_a, active_m_r, atol=5e-5, rtol=5e-5
    )
    test_utils.assert_trees_all_close(
        active_l_a, active_l_r, atol=5e-5, rtol=5e-5
    )

  def test_fwd_return_residuals_batch_chunk_thresholds(self):
    op = fa.PallasMosaicTpuFlashAttention()
    orig_fwd = fa.fwd_kernel.flash_attention_fwd
    bf16 = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
    f32 = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)

    def _trace(spec_name: str, dtype_fn, use_bias: bool = False) -> list[int]:
      seen_b: list[int] = []

      def _spy(q_s, *args, **kwargs):
        seen_b.append(int(math.prod(q_s.shape[:-3])))
        return orig_fwd(q_s, *args, **kwargs)

      q_s = dtype_fn(512, 1024, 16, 192)
      k_s = dtype_fn(512, 1024, 16, 192)
      v_s = dtype_fn(512, 1024, 16, 128)
      b_s = dtype_fn(512, 16, 1024, 1) if use_bias else None
      with (
          mock.patch.object(
              fa.common,
              "get_tpu_spec",
              return_value=_MOCK_TPU_SPECS[spec_name],
          ),
          mock.patch.object(
              fa.fwd_kernel,
              "flash_attention_fwd",
              autospec=True,
              side_effect=_spy,
          ),
      ):
        jax.eval_shape(
            lambda a, b, c, bi: op(
                a, b, c, bias=bi, is_causal=True, return_residuals=True
            ),
            q_s,
            k_s,
            v_s,
            b_s,
        )
      return seen_b

    # 16 GiB HBM chunks; 32 GiB and 96 GiB fit bf16 without bias in 1 launch.
    v5e_seen = _trace("tpu_v5e", bf16)
    self.assertLen(v5e_seen, 2)
    self.assertLess(v5e_seen[1], 512)
    self.assertEqual(_trace("tpu_v6e", bf16), [512])
    self.assertEqual(_trace("tpu7x", bf16), [512])
    # Bias or float32 output still keeps the conservative 3 GiB cap on 32 GiB.
    self.assertLen(_trace("tpu_v6e", bf16, use_bias=True), 2)
    self.assertLen(_trace("tpu_v6e", f32), 2)

  @parameterized.named_parameters(
      ("d64_hm_kvq_bf16", 64, fa.QKVLayout.HEAD_DIM_MINOR, False, jnp.bfloat16),
      (
          "d128_hm_kvq_bf16",
          128,
          fa.QKVLayout.HEAD_DIM_MINOR,
          False,
          jnp.bfloat16,
      ),
      (
          "d256_hm_kvq_bf16",
          256,
          fa.QKVLayout.HEAD_DIM_MINOR,
          False,
          jnp.bfloat16,
      ),
      ("d128_ksm_kvq_bf16", 128, fa.QKVLayout.SEQ_MINOR, False, jnp.bfloat16),
      ("d64_hm_bias_bf16", 64, fa.QKVLayout.HEAD_DIM_MINOR, True, jnp.bfloat16),
      ("d128_hm_kvq_f32", 128, fa.QKVLayout.HEAD_DIM_MINOR, False, jnp.float32),
  )
  def test_vjp_transposed_score_dot_accuracy(
      self, head_dim, k_layout, use_bias, dtype
  ):
    hm = fa.QKVLayout.HEAD_DIM_MINOR
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=1024, block_kv=512, block_kv_compute=512),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=1024,
                block_kv_dkv=512,
                block_kv_dkv_compute=512,
                q_layout=hm,
                k_layout=k_layout,
                v_layout=hm,
            )
        ),
    )
    ref = fa_base.DotProductAttention()
    q, k, v, dout = numerics.random_initialize(
        [jax.ShapeDtypeStruct((1, 1024, 2, head_dim), dtype)] * 4
    )
    bias = None
    if use_bias:
      bias = numerics.random_initialize(
          jax.ShapeDtypeStruct((1, 2, 1024, 1024), dtype)
      )
    prec = (
        jax.lax.Precision.HIGHEST
        if dtype == jnp.float32
        else jax.lax.Precision.DEFAULT
    )

    def _fb(impl, qq, kk, vv, bi, dd):
      o, fn = jax.vjp(
          lambda a, b, c, b_: impl(
              a, b, c, bias=b_, is_causal=not use_bias, precision=prec
          ),
          qq,
          kk,
          vv,
          bi,
      )
      return o, fn(dd)

    o_a, g_a = jax.jit(functools.partial(_fb, op))(q, k, v, bias, dout)
    o_r, g_r = jax.jit(functools.partial(_fb, ref))(q, k, v, bias, dout)
    tol_o = 5e-5 if dtype == jnp.float32 else 2.5e-2
    tol_g = 2e-4 if dtype == jnp.float32 else 5e-2
    test_utils.assert_trees_all_close(o_a, o_r, atol=tol_o, rtol=tol_o)
    test_utils.assert_trees_all_close(g_a, g_r, atol=tol_g, rtol=tol_g)

  def test_vjp_folded_gqa_causal_all_rc_active_and_nan_safety(self):
    # Folded GQA (group_size=4) with bq == bkv_c * 4 hits all_rc_active=True.
    q, k, v, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((2, 512, 8, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 512, 2, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 512, 2, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 512, 8, 64), jnp.bfloat16),
    ))
    op_matched = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=512, block_kv=512, block_kv_compute=128),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=512, block_kv_dkv=512, block_kv_dkv_compute=128
            )
        ),
    )
    ref = fa_base.DotProductAttention()

    def _fb(impl, qq, kk, vv, dd):
      o, fn = jax.vjp(
          lambda a, b, c: impl(a, b, c, is_causal=True), qq, kk, vv
      )
      return o, fn(dd)

    o_a, g_a = jax.jit(functools.partial(_fb, op_matched))(q, k, v, dout)
    o_r, g_r = jax.jit(functools.partial(_fb, ref))(q, k, v, dout)
    test_utils.assert_trees_all_close(o_a, o_r, atol=2.5e-2, rtol=2.5e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)

    # Asymmetric folded GQA (bq=512 != bkv_c*4=1024) must keep NaN/Inf safety.
    op_asym = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=512, block_kv=512, block_kv_compute=256),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=512, block_kv_dkv=512, block_kv_dkv_compute=256
            )
        ),
    )
    k_bad = k.at[:, 128:, :, :].set(jnp.nan)
    v_bad = v.at[:, 128:, :, :].set(jnp.inf)
    run_asym = jax.jit(functools.partial(_fb, op_asym))
    o_clean, g_clean = run_asym(q, k, v, dout)
    o_bad, g_bad = run_asym(q, k_bad, v_bad, dout)
    self.assertTrue(bool(jnp.all(jnp.isfinite(o_bad[:, :128]))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(g_bad[0][:, :128]))))
    chex.assert_trees_all_equal(o_bad[:, :128], o_clean[:, :128])
    chex.assert_trees_all_equal(g_bad[0][:, :128], g_clean[0][:, :128])

  @parameterized.named_parameters(
      ("static_ring1_4d", 1, 512, 512, 2, 128, 128, 1, None, False, False),
      ("static_ring2_causal", 1, 512, 512, 2, 128, 128, 1, 0, False, False),
      ("static_eff_parts2_noop", 1, 640, 640, 1, 128, 128, 1, 0, False, False),
      ("static_flag_empty", 1, 512, 512, 2, 128, 128, 1, -256, False, False),
      ("static_bb2_qsm", 2, 512, 512, 2, 128, 128, 2, 0, False, True),
      ("uniform_nq1_slots3", 1, 128, 512, 2, 128, 128, 1, None, True, False),
      ("uniform_nq2_slots2", 1, 256, 512, 2, 128, 128, 1, None, True, False),
      ("uniform_nq3_slots1", 1, 384, 512, 2, 128, 128, 1, None, True, False),
  )
  def test_vjp_native_buffered_dq_ring(
      self,
      batch,
      q_len,
      kv_len,
      num_heads,
      bq,
      bkv,
      block_b,
      causal_offset,
      use_q_indices,
      q_seq_minor,
  ):
    q_lay = (
        fa.QKVLayout.SEQ_MINOR
        if q_seq_minor
        else fa.QKVLayout.HEAD_DIM_MINOR
    )
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=bq, block_kv=bkv, block_kv_compute=bkv),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=bq,
                block_kv_dkv=bkv,
                block_kv_dkv_compute=bkv,
                block_b=block_b,
                q_layout=q_lay,
            )
        ),
    )
    ref = fa_base.DotProductAttention()
    q, k, v, dout = numerics.random_initialize((
        jax.ShapeDtypeStruct((batch, q_len, num_heads, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch, kv_len, num_heads, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch, kv_len, num_heads, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch, q_len, num_heads, 64), jnp.bfloat16),
    ))
    mask = (
        fa_base.Mask(causal_mask=fa_base.CausalMask(offset=causal_offset))
        if causal_offset is not None
        else fa_base.Mask()
    )
    q_indices = (
        jnp.zeros((batch, num_heads, q_len), dtype=jnp.int32)
        if use_q_indices
        else None
    )
    k_indices = (
        jnp.zeros((batch, num_heads, kv_len), dtype=jnp.int32)
        if use_q_indices
        else None
    )

    seen_ring = []
    orig_run = fa_vjp.kernel._run_bwd_fused

    def _spy(plan):
      seen_ring.append(plan.dq_ring)
      return orig_run(plan)

    def _fb(impl, qq, kk, vv, dd):
      o, fn = jax.vjp(
          lambda a, b, c: impl(
              a, b, c, mask=mask, q_indices=q_indices, k_indices=k_indices
          ),
          qq,
          kk,
          vv,
      )
      return o, fn(dd)

    with mock.patch.object(
        fa_vjp.kernel, "_run_bwd_fused", autospec=True, side_effect=_spy
    ):
      o_a, g_a = jax.jit(functools.partial(_fb, op))(q, k, v, dout)
    with mock.patch.object(
        fa_vjp.kernel,
        "_run_bwd_fused",
        autospec=True,
        side_effect=lambda plan: orig_run(
            dataclasses.replace(plan, dq_ring=False)
        ),
    ):
      _, g_no_ring = jax.jit(functools.partial(_fb, op))(q, k, v, dout)
    o_r, g_r = jax.jit(functools.partial(_fb, ref))(q, k, v, dout)
    self.assertEqual(seen_ring, [True])
    test_utils.assert_trees_all_close(g_a, g_no_ring, atol=1e-2, rtol=2e-2)
    test_utils.assert_trees_all_close(o_a, o_r, atol=2.5e-2, rtol=2.5e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)

  def test_vjp_transposed_score_dot_square_guard(self):
    bf16 = lambda *s: jnp.zeros(s, jnp.bfloat16)
    self.assertFalse(
        fa_vjp.kernel._use_transposed_score_dot(
            bf16(512, 512), bf16(512, 128), 0
        )
    )
    self.assertFalse(
        fa_vjp.kernel._use_transposed_score_dot(
            bf16(1024, 1024), bf16(1024, 128), 0
        )
    )
    self.assertTrue(
        fa_vjp.kernel._use_transposed_score_dot(
            bf16(512, 1024), bf16(512, 128), 0
        )
    )
    self.assertTrue(
        fa_vjp.kernel._use_transposed_score_dot(
            bf16(512, 2048), bf16(512, 128), 0
        )
    )

  @parameterized.named_parameters(
      ("bf16_base2_std", jnp.bfloat16, True, 0.125, False, 256, 128),
      ("bf16_base2_unit", jnp.bfloat16, True, 1.0, False, 256, 128),
      ("bf16_base2_neg", jnp.bfloat16, True, -0.125, False, 256, 128),
      ("bf16_nat_std", jnp.bfloat16, False, 0.125, False, 256, 128),
      ("bf16_base2_tiny", jnp.bfloat16, True, 1e-6, False, 256, 128),
      ("f32_huge", jnp.float32, True, 1e5, False, 256, 128),
      ("bf16_base2_bias", jnp.bfloat16, True, 0.125, True, 256, 128),
      ("bf16_single_tile", jnp.bfloat16, True, 0.125, False, 256, 256),
      ("bf16_base2_2k_prescale", jnp.bfloat16, True, 0.125, False, 2048, 1024),
      ("f32_std", jnp.float32, True, 0.125, False, 256, 128),
  )
  def test_fwd_and_vjp_q_prescale_and_fused_lse(
      self, dtype, use_base2_exp, logits_scale, use_bias, seq_len, blk
  ):
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(
            block_q=blk,
            block_kv=blk,
            block_kv_compute=blk,
            use_base2_exp=use_base2_exp,
        ),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=blk,
                block_kv_dkv=blk,
                block_kv_dkv_compute=blk,
                use_base2_exp=use_base2_exp,
            )
        ),
    )
    ref = fa_base.DotProductAttention()
    q, k, v, dout = numerics.random_initialize(
        [jax.ShapeDtypeStruct((1, seq_len, 2, 64), dtype)] * 4
    )
    if abs(logits_scale) > 1e3:
      q = (q * 1e-5).astype(dtype)
    if use_bias:
      bias = numerics.random_initialize(
          jax.ShapeDtypeStruct((1, 2, seq_len, seq_len), dtype)
      )
    else:
      bias = None
    prec = (
        jax.lax.Precision.HIGHEST
        if dtype == jnp.float32
        else jax.lax.Precision.DEFAULT
    )
    seen_stats: list[tuple[bool, bool, bool, bool]] = []
    orig_run = fa_vjp.kernel._run_bwd_fused

    def _spy(plan):
      seen_stats.append((
          plan.use_kvq,
          plan.l_4d is None,
          plan.d_4d is None,
          plan.q_prescaled_hbm,
      ))
      return orig_run(plan)

    def _fb(impl, qq, kk, vv, bi, dd):
      o, fn = jax.vjp(
          lambda a, b, c, b_: impl(
              a,
              b,
              c,
              bias=b_,
              is_causal=not use_bias,
              logits_scale=logits_scale,
              precision=prec,
          ),
          qq,
          kk,
          vv,
          bi,
      )
      return o, fn(dd)

    with mock.patch.object(
        fa_vjp.kernel, "_run_bwd_fused", autospec=True, side_effect=_spy
    ):
      o_a, g_a = jax.jit(functools.partial(_fb, op))(q, k, v, bias, dout)
    o_r, g_r = jax.jit(functools.partial(_fb, ref))(q, k, v, bias, dout)
    tol_o = 5e-5 if dtype == jnp.float32 else 2.5e-2
    if dtype == jnp.float32:
      tol_g = max(2e-4, 5e-5 * abs(logits_scale))
    else:
      tol_g = 1.5e-1 if abs(logits_scale) > 0.5 else 5e-2
    test_utils.assert_trees_all_close(o_a, o_r, atol=tol_o, rtol=tol_o)
    test_utils.assert_trees_all_close(g_a, g_r, atol=tol_g, rtol=tol_g)
    gen = fa.common.get_tpu_spec().generation
    expect_fused_lse = (not use_bias) and (dtype == jnp.bfloat16 or gen >= 6)
    expect_prescale_hbm = (
        gen >= 6
        and seq_len >= 2048
        and not use_bias
        and dtype == jnp.bfloat16
        and abs(logits_scale) <= 0.5
    )
    self.assertEqual(
        seen_stats,
        [(not use_bias, expect_fused_lse, seq_len == blk, expect_prescale_hbm)],
    )

  def test_vjp_fused_lse_all_masked_rows(self):
    # Negative causal offset leaves leading query rows completely masked.
    op = fa.PallasMosaicTpuFlashAttention(
        config=fa.Config(block_q=128, block_kv=128, block_kv_compute=128),
        vjp=fa_vjp.PallasMosaicTpuFlashAttentionVjp(
            config=fa_vjp.Config(
                block_q_dkv=128, block_kv_dkv=128, block_kv_dkv_compute=128
            )
        ),
    )
    ref = fa_base.DotProductAttention()
    q, k, v, dout = numerics.random_initialize(
        [jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16)] * 4
    )
    mask = fa_base.Mask(causal_mask=fa_base.CausalMask(offset=-64))

    def _fb(impl, qq, kk, vv, dd):
      o, fn = jax.vjp(lambda a, b, c: impl(a, b, c, mask=mask), qq, kk, vv)
      return o, fn(dd)

    o_a, g_a = jax.jit(functools.partial(_fb, op))(q, k, v, dout)
    o_r, g_r = jax.jit(functools.partial(_fb, ref))(q, k, v, dout)
    for arr in (o_a, *g_a):
      self.assertTrue(bool(jnp.all(jnp.isfinite(arr))))
    test_utils.assert_trees_all_close(o_a, o_r, atol=2.5e-2, rtol=2.5e-2)
    test_utils.assert_trees_all_close(g_a, g_r, atol=5e-2, rtol=5e-2)


class PallasMosaicTpuFlashAttentionManualPartitioningTest(
    test_base.AttentionManualPartitioningTestBase
):

  def __init__(self, *args):
    super().__init__(
        *args,
        attention_fn=fa.PallasMosaicTpuFlashAttention(),
        supports_bias=True,
        supports_mask=True,
        supports_vjp=False,  # TODO: Add vjp support and test.
        supports_precisions=True,
        supports_causal_sequence_sharding=True,
        supports_num_heads_sharding=True,
    )

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  def tearDown(self):
    super().tearDown()
    _maybe_reclaim_tpu_hbm()


if __name__ == "__main__":
  absltest.main()
