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
"""Pallas Mosaic TPU backward, deterministic dKV scatter, and KD kernels."""

# Dimensions.
#   T       queries per sequence
#   S       keys per sequence
#   S_pad   S rounded up to a multiple of (key_tile * ncores)
#   H       attention heads
#   D_nope  latent KV / value head dimension (multiple of 256 on TPU)
#   D_rope  RoPE key head dimension (0 or multiple of 64 on TPU)
#   D_tot   D_nope + D_rope
#   DLW     D_tot rounded up to a 128-lane multiple for partial dL rows
#   W_pad   (D_nope + D_rope) // 2 rounded up to a 128-lane multiple
#   QB      queries per block (<= 32)
#   NB      query blocks: T // QB
#   M       rows per query block: QB * H
#   SEG     union slots per segment (multiple of 128)
#   cap     static segment capacity per query chunk
#   E       SparseCore key sub-tiles: S_pad // (key_tile // nsub)

from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Any, Literal

import jax
from jax.experimental import checkify
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
from tokamax._src.ops.sparse_mla import training_meta
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_kernel as fwd_kernel

NEG_INF = fwd_kernel.NEG_INF
M_FLOOR = fwd_kernel.M_FLOOR
LANES = fwd_kernel.LANES
_NUM_SCALAR_PREFETCH = 2
_KD_EPS = 1e-8
_LOG_KD_EPS = math.log(_KD_EPS)
# Cap on exp(lse - lse_ns) for in-backward KD teacher ratio to prevent float32
# overflow (0 * inf = NaN) when a sink dominates every selected logit by > 80.
_MAX_KD_RATIO_LOG = 80.0
DEFAULT_BWD_US_PER_SEG = 55.0
DEFAULT_KD_TEACHER_US_PER_SEG = 10.0


def _require(cond: bool, msg: str) -> None:
  if not cond:
    raise ValueError(msg)


def dl_row_width(d_nope: int, d_rope: int = 0) -> int:
  """Returns 128-lane-aligned float32 partial-dL width for `(D_nope, D_rope)`."""
  _require(
      d_nope > 0 and d_rope >= 0,
      f"Expected positive d_nope and non-negative d_rope, got"
      f" {(d_nope, d_rope)}.",
  )
  return fwd_kernel.align_up(d_nope + d_rope, LANES)


def safe_lse(lse: jax.Array) -> jax.Array:
  """Replaces non-finite LSE values (empty rows) with finite `M_FLOOR`."""
  return jnp.where(jnp.isfinite(lse), lse, jnp.float32(M_FLOOR))


def sink_grad(
    attention_sinks: jax.Array, lse: jax.Array, delta: jax.Array
) -> jax.Array:
  """Computes float32 gradient `[H]` for `attention_sinks` (NaN-safe)."""
  sinks_f32 = attention_sinks[None, :].astype(jnp.float32)
  lse_f32 = lse.astype(jnp.float32)
  valid = jnp.isfinite(sinks_f32) & jnp.isfinite(lse_f32)
  diff = jnp.where(valid, sinks_f32 - lse_f32, NEG_INF)
  return -jnp.sum(
      jnp.where(valid, jnp.exp(diff) * delta.astype(jnp.float32), 0.0),
      axis=0,
  )


def _dot_tn(a: jax.Array, b: jax.Array) -> jax.Array:
  return jax.lax.dot_general(
      a, b, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
  )


# -----------------------------------------------------------------------------
# Dependency barrier for aliased rotating gather/scatter buffers.
# -----------------------------------------------------------------------------

after = fwd_kernel.after


# -----------------------------------------------------------------------------
# Backward scatter metadata helpers (x_keys, fine_ranges, touched_subtiles).
# -----------------------------------------------------------------------------


def _sc_geometry(num_sc_cores: int | None = None) -> tuple[int, int, int]:
  """Returns `(lanes, ncores, nsub)` from TPU info or TPU7x defaults off-TPU."""
  sc_info = None
  if pltpu.is_tpu_device():
    try:
      sc_info = pltpu.get_tpu_info().sparse_core
    except ValueError:
      sc_info = None
  lanes = sc_info.num_lanes if sc_info is not None else 16
  total_cores = sc_info.num_cores if sc_info is not None else 2
  nsub = sc_info.num_subcores if sc_info is not None else 16
  if num_sc_cores is not None:
    _require(
        num_sc_cores > 0,
        f"num_sc_cores must be positive, got {num_sc_cores}.",
    )
    ncores = min(total_cores, num_sc_cores)
  else:
    ncores = total_cores
  return lanes, ncores, nsub


def _sc_scatter_alignment() -> tuple[int, int]:
  """Returns `(row_align, fence_rows)` derived from the active TPU."""
  tpu_info = pltpu.get_tpu_info()
  sc = tpu_info.sparse_core
  if sc is None:
    raise NotImplementedError("SparseCore scatter requires a SparseCore TPU.")
  num_sublanes = int(tpu_info.num_sublanes)
  dma_elems = max(1, int(sc.dma_granule_size_bytes) // 4)
  row_align = max(num_sublanes, dma_elems)
  return row_align, num_sublanes


def default_scatter_load_slots(
    dlw: int,
    *,
    key_tile: int = 2048,
    rows_per_desc: int = 16,
) -> int:
  """Returns default fenced scatter load slots (`4` or `2`) fitting SPMEM."""
  tpu_info = None
  if pltpu.is_tpu_device():
    try:
      tpu_info = pltpu.get_tpu_info()
    except ValueError:
      tpu_info = None
  sc_info = None if tpu_info is None else tpu_info.sparse_core
  if tpu_info is None or sc_info is None:
    return 4 if dlw <= 640 else 2
  spmem_bytes = sc_info.num_subcores * sc_info.vmem_capacity_bytes
  shared_bytes = (
      fwd_kernel.align_up(key_tile + sc_info.num_lanes, tpu_info.num_sublanes)
      * dlw
      * 4
  )
  buf4_bytes = sc_info.num_subcores * 4 * rows_per_desc * dlw * 4
  return 4 if shared_bytes + buf4_bytes <= spmem_bytes - 256 * 1024 else 2


def scatter_rows(meta: training_meta.UnionMeta, num_keys: int) -> jax.Array:
  """Returns `[cap * SEG]` int32 keys per staged slot (`BIG` for pad slots)."""
  if meta.x_keys is not None:
    return meta.x_keys
  seg, nb = meta.seg, meta.nb
  nc = meta.ukey.shape[1]
  rows = jnp.take(
      meta.ukey.reshape(nb * nc, seg),
      meta.seg_group * nc + meta.seg_start // seg,
      axis=0,
  )
  live = (jnp.arange(meta.num_seg_cap, dtype=jnp.int32) < meta.num_seg)[:, None]
  valid = live & (rows >= 0) & (rows < num_keys)
  return jnp.where(valid, rows, training_meta.BIG).reshape(-1)


def fine_ranges(
    ukey: jax.Array,
    first_b: jax.Array,
    lo_seg: jax.Array,
    nseg_b: jax.Array,
    n_c: jax.Array,
    cap: int,
    seg: int,
    num_keys: int,
    *,
    key_tile: int = 2048,
    num_sc_cores: int | None = None,
) -> jax.Array:
  """Returns `[E + 1, NB_c]` staged-row bounds per block at sub-tile edges."""
  _, ncores, nsub = _sc_geometry(num_sc_cores)
  _require(
      key_tile > 0 and key_tile % nsub == 0,
      f"key_tile ({key_tile}) must be a positive multiple of nsub ({nsub}).",
  )
  sub = key_tile // nsub
  s_pad = fwd_kernel.align_up(num_keys, key_tile * ncores)
  edges = jnp.arange(s_pad // sub + 1, dtype=jnp.int32) * sub
  flat_ukey = ukey.reshape(ukey.shape[0], -1)
  pos = jax.vmap(
      lambda rr: jnp.searchsorted(
          rr, edges, side="left", method="scan_unrolled"
      )
  )(flat_ukey).astype(jnp.int32)
  # Clamp each block's positions to its staged segment count so capacity
  # overflow never bleeds a block's range into the next block's rows.
  pos = jnp.minimum(pos, (nseg_b * seg)[:, None])
  fb = first_b - lo_seg
  rng = (fb * seg)[:, None] + pos
  cap_rows = jnp.minimum(n_c, cap) * seg
  return jnp.where((fb < cap)[:, None], jnp.minimum(rng, cap_rows), 0).T


def attach_bwd_meta(
    metas: Sequence[training_meta.UnionMeta],
    num_keys: int,
    *,
    key_tile: int = 2048,
    num_sc_cores: int | None = None,
) -> tuple[training_meta.UnionMeta, ...]:
  """Populates `x_keys` and `x_ranges_fine` on each chunk `UnionMeta`."""
  out = []
  for meta in metas:
    nb_c = meta.nb
    cap = meta.num_seg_cap
    seg = meta.seg
    live = jnp.arange(cap, dtype=jnp.int32) < meta.num_seg
    # Reconstruct per-block staged segment counts and first-segment offsets.
    nseg_b = jnp.zeros((nb_c,), dtype=jnp.int32).at[meta.seg_group].add(
        live.astype(jnp.int32)
    )
    cum_b = jnp.cumsum(nseg_b)
    first_b = (cum_b - nseg_b).astype(jnp.int32)
    x_keys = scatter_rows(meta, num_keys)
    x_ranges_fine = fine_ranges(
        meta.ukey,
        first_b,
        jnp.int32(0),
        nseg_b,
        meta.num_seg,
        cap,
        seg,
        num_keys,
        key_tile=key_tile,
        num_sc_cores=num_sc_cores,
    )
    out.append(
        dataclasses.replace(
            meta,
            x_keys=x_keys,
            x_ranges_fine=x_ranges_fine,
            x_key_tile=key_tile,
        )
    )
  return tuple(out)


def touched_subtiles(
    rngs: Sequence[jax.Array], lanes: int
) -> jax.Array:
  """Returns `[E, lanes]` int32 mask of key sub-tiles receiving >= 1 row."""
  _require(bool(rngs), "touched_subtiles requires at least one range table.")
  hit_any: jax.Array | None = None
  for r in rngs:
    hit = jnp.any(r[1:] > r[:-1], axis=1)
    hit_any = hit if hit_any is None else (hit_any | hit)
  assert hit_any is not None
  return jnp.broadcast_to(
      hit_any.astype(jnp.int32)[:, None], (hit_any.shape[0], lanes)
  )


# -----------------------------------------------------------------------------
# TensorCore streaming backward kernel (+ optional in-bwd KD teacher / KL).
# -----------------------------------------------------------------------------


def _bwd_staged_kernel(
    # Scalar-prefetched SMEM inputs.
    ns_smem_ref,     # [1] i32              SMEM active segment count
    grp_smem_ref,    # [cap] i32            SMEM segment -> block index
    # VMEM inputs.
    rows_vmem_ref,   # [SEG, W_pad] u32     VMEM staged latent tile
    mem_vmem_ref,    # [1, SEG] i32         VMEM membership bits
    qc_vmem_ref,     # [1, M, D_q] bf16/f32 VMEM unified q or split q_nope
    qpe_vmem_ref,    # [1, M, D_rope] or dummy [1, 8, 128] VMEM
    do_vmem_ref,     # [1, M, D_nope] bf16  VMEM output cotangent
    lse_vmem_ref,    # [1, M, 1] f32        VMEM saved LSE (with sink)
    delta_vmem_ref,  # [1, M, 1] f32        VMEM rowsum(dO * O)
    # VMEM outputs.
    dq_vmem_ref,     # [1, M, D_q] q.dtype VMEM unified dQ or split dQ_nope
    dl_vmem_ref,     # [SEG, DLW] f32       VMEM partial dL rows
    # Scratch.
    dqc_scratch,     # [M, D_tot] f32       VMEM running dQ accumulator
    *,
    seg: int,
    heads: int,
    d_nope: int,
    d_rope: int,
    cap: int,
    sm_scale: float,
    subt: int,
    qsplit: bool,
    dqpe_vmem_ref: Any = None,
    r_vmem_ref: Any = None,
    t_vmem_ref: Any = None,
    lq_vmem_ref: Any = None,
    g_vmem_ref: Any = None,
    dlq_vmem_ref: Any = None,
    kl_vmem_ref: Any = None,
) -> None:
  """Computes streaming SparseMLA backward `dQ` and partial `dL` rows."""
  s_i = pl.program_id(0)
  ns = ns_smem_ref[0]
  block_id = grp_smem_ref[s_i]
  first = jnp.logical_or(
      s_i == 0, grp_smem_ref[jnp.maximum(s_i - 1, 0)] != block_id
  )
  last = jnp.logical_or(
      s_i == ns - 1, grp_smem_ref[jnp.minimum(s_i + 1, cap - 1)] != block_id
  )
  m_rows = qc_vmem_ref.shape[1]
  qb = m_rows // heads
  d_tot = d_nope + d_rope
  dlw = dl_vmem_ref.shape[1]
  sub = seg // subt

  @pl.when(first)
  def _():
    dqc_scratch[...] = jnp.zeros_like(dqc_scratch)

  qf = fwd_kernel.q_tile(qc_vmem_ref, qpe_vmem_ref, qsplit)
  do = do_vmem_ref[0]
  lse = safe_lse(lse_vmem_ref[0])
  delta = delta_vmem_ref[0]
  bits_all = mem_vmem_ref[...]
  dq_acc = dqc_scratch[...]
  kl_acc = jnp.zeros((), jnp.float32)

  for j in range(subt):
    if subt == 1:
      rows_tile = rows_vmem_ref[...]
      bits_sub = bits_all
    else:
      rows_tile = rows_vmem_ref[j * sub : (j + 1) * sub, :]
      bits_sub = bits_all[:, j * sub : (j + 1) * sub]
    lat = fwd_kernel.unpack_latent_tile(rows_tile, d_nope, d_rope)
    z = fwd_kernel.dot_nt(qf, lat)
    if sm_scale != 1.0:
      z = z * jnp.float32(sm_scale)
    bias = fwd_kernel.mask_bias(bits_sub, qb, sub)
    p = jnp.exp(fwd_kernel.add_bias(z, bias, heads) - lse)

    if t_vmem_ref is not None or lq_vmem_ref is not None:
      teacher_sub = jnp.sum(
          (p * r_vmem_ref[0]).reshape(qb, heads, sub), axis=1
      ) * (1.0 / (heads + _KD_EPS))
      if t_vmem_ref is not None:
        if subt == 1:
          t_vmem_ref[0] = teacher_sub
        else:
          t_vmem_ref[0, :, j * sub : (j + 1) * sub] = teacher_sub
      if lq_vmem_ref is not None:
        rr = jax.lax.broadcasted_iota(jnp.int32, (qb, sub), 0)
        shifted = jnp.right_shift(jnp.broadcast_to(bits_sub, (qb, sub)), rr)
        sel = jnp.bitwise_and(shifted, 1) == 1
        tv = jnp.where(sel, teacher_sub, 0.0)
        if subt == 1:
          lq_tile = lq_vmem_ref[0]
        else:
          lq_tile = lq_vmem_ref[0, :, j * sub : (j + 1) * sub]
        lqv = jnp.where(sel, lq_tile, 0.0)
        mq = jnp.minimum(lqv, 0.0)
        amax = jnp.maximum(mq, _LOG_KD_EPS)
        lse_q = amax + jnp.log1p(jnp.exp(-jnp.abs(mq - _LOG_KD_EPS)))
        kl_acc = kl_acc + jnp.sum(
            jnp.where(sel, tv * (jnp.log(tv + _KD_EPS) - lse_q), 0.0)
        )
        bal = jnp.where(lqv < 0.0, 1.0, jnp.where(lqv == 0.0, 0.5, 0.0))
        logi = jax.nn.sigmoid(mq - _LOG_KD_EPS)
        dlq_tile = jnp.where(
            sel, -(g_vmem_ref[0:1, 0:1] * tv) * logi * bal, 0.0
        )
        if subt == 1:
          dlq_vmem_ref[0] = dlq_tile
        else:
          dlq_vmem_ref[0, :, j * sub : (j + 1) * sub] = dlq_tile

    lat_nope = lat if d_rope == 0 else lat[:, :d_nope]
    dp = fwd_kernel.dot_nt(do, lat_nope)
    ds = p * (dp - delta)
    if sm_scale != 1.0:
      ds = ds * jnp.float32(sm_scale)
    dsb = ds.astype(jnp.bfloat16)
    pb = p.astype(jnp.bfloat16)
    dq_acc = dq_acc + fwd_kernel.dot_nn(dsb, lat)
    dlq = _dot_tn(dsb, qf)
    dlq_nope = dlq if d_rope == 0 else dlq[:, :d_nope]
    dl_nope = dlq_nope + _dot_tn(pb, do)
    parts = [dl_nope, dlq[:, d_nope:]] if d_rope > 0 else [dl_nope]
    if dlw > d_tot:
      parts.append(jnp.zeros((sub, dlw - d_tot), jnp.float32))
    dl_full = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
    if subt == 1:
      dl_vmem_ref[...] = dl_full
    else:
      dl_vmem_ref[j * sub : (j + 1) * sub, :] = dl_full

  dqc_scratch[...] = dq_acc
  if kl_vmem_ref is not None:
    kl_vmem_ref[0] = jnp.full((1, LANES), kl_acc, jnp.float32)

  @pl.when(last)
  def _():
    if dqpe_vmem_ref is None:
      dq_vmem_ref[0] = dqc_scratch[...].astype(dq_vmem_ref.dtype)
    else:
      dq_vmem_ref[0] = dqc_scratch[:, :d_nope].astype(dq_vmem_ref.dtype)
      dqpe_vmem_ref[0] = dqc_scratch[:, d_nope:].astype(dqpe_vmem_ref.dtype)


def bwd_staged(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    lse: jax.Array,
    delta: jax.Array,
    do: jax.Array,
    *,
    d_nope: int,
    d_rope: int = 0,
    q_rope: jax.Array | None = None,
    sm_scale: float = 1.0,
    subt: int = 2,
    blocked: bool = False,
    blk_off: int = 0,
    prev: jax.Array | tuple[jax.Array, jax.Array] | None = None,
    dep: jax.Array | None = None,
    kd_ratio: jax.Array | None = None,
    kd_lq: jax.Array | None = None,
    kd_g: jax.Array | float | None = None,
    pass_staged: bool = False,
    vmem_limit_bytes: int | None = None,
    cost_estimate: pl.CostEstimate | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[Any, ...]:
  """Runs TensorCore streaming SparseMLA backward on staged latent rows.

  Args:
    q: `[T, H, D_tot]` (unified) or `[T, H, D_nope]` (with `q_rope` or
      `d_rope=0`), or blocked `[NB, QB * H, ...]` when `blocked=True`.
    staged: `[cap * SEG, W_pad]` uint32 packed latent rows in segment order.
    meta: `UnionMeta` for this query chunk.
    lse: Saved log-sum-exp `[T, H]` or blocked `[NB, QB * H, 1]`.
    delta: `rowsum(dO * O) - dLSE` `[T, H]` or blocked `[NB, QB * H, 1]`.
    do: Output cotangent `[T, H, D_nope]` or blocked `[NB, QB * H, D_nope]`.
    d_nope: Latent KV / output head dimension.
    d_rope: RoPE key head dimension (`0` when `k_rope` is omitted).
    q_rope: Optional split RoPE query `[T, H, D_rope]` or blocked.
    sm_scale: Logit scale factor.
    subt: Sub-tiles per segment (`1` or divisor of `seg // 128`).
    blocked: Inputs/outputs use block layout `[NB, QB * H, ...]`.
    blk_off: Block index offset inside `prev` when accumulating chunks.
    prev: Optional whole-layer `dQ` buffer aliased in place across chunks.
    dep: Optional unread HBM dependency token ordering in-place updates.
    kd_ratio: Optional `[NB, QB * H, 1]` `exp(lse - lse_ns)` for in-bwd KD.
    kd_lq: Optional `[cap, QB, SEG]` student `logq` for fused in-bwd KL.
    kd_g: Optional scalar KL loss cotangent (required with `kd_lq`).
    pass_staged: If True (`blocked=True`), aliases `staged` back last.
    vmem_limit_bytes: Optional VMEM limit override.
    cost_estimate: Optional scheduling `CostEstimate` (defaults to `>= 3 ms`).
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs `pallas_call` in HLO interpret mode off-TPU.

  Returns:
    `(dq, dl)` plus optional trailing `(teacher,)` or `(dlogq, kl_seg)` and
    optional final aliased `staged`. When `q_rope` is provided, `dq` is a
    `(dq_nope, dq_rope)` tuple. Trailing slices past `meta.num_seg` in `dl`,
    `teacher`, `dlogq`, and `kl_seg` are uninitialized. `kl_seg` has shape
    `[cap, 1, 128]` with each segment's scalar KL contribution replicated
    across the 128 lanes.
  """
  _require(
      d_rope > 0 or q_rope is None,
      "bwd_staged: q_rope requires d_rope > 0.",
  )
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  d_tot = d_nope + d_rope
  dlw = dl_row_width(d_nope, d_rope)
  _, w_pad = fwd_kernel.packed_row_width(d_nope, d_rope)
  _require(
      staged.shape == (cap * seg, w_pad),
      f"Expected staged shape ({cap * seg}, {w_pad}), got {staged.shape}.",
  )
  # Shrink subt when seg // subt would not be 128-lane aligned.
  eff_subt = subt if (subt >= 1 and seg % (subt * LANES) == 0) else 1
  split = q_rope is not None
  if blocked:
    nb, m_rows, _ = q.shape
    h = m_rows // qb
    t = nb * qb
    qa = q
    if split:
      qb_in = q_rope
    else:
      qb_in = jnp.zeros((1, 8, LANES), q.dtype)
  else:
    t, h, _ = q.shape
    _require(t % qb == 0, f"T ({t}) must be divisible by qb ({qb}).")
    nb, m_rows = t // qb, qb * h
    qa = q.reshape(nb, m_rows, q.shape[-1])
    if split:
      assert q_rope is not None
      qb_in = q_rope.reshape(nb, m_rows, d_rope)
    else:
      qb_in = jnp.zeros((1, 8, LANES), q.dtype)
  _require(
      0 <= blk_off and blk_off + meta.nb <= nb,
      f"blk_off ({blk_off}) + meta.nb ({meta.nb}) out of bounds for nb ({nb}).",
  )
  _require(
      m_rows % 8 == 0,
      f"qb * heads ({m_rows}) must be a multiple of 8.",
  )

  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)
  seg3 = lambda s, ns, g: (s, 0, 0)
  stage_spec = pl.BlockSpec((seg, w_pad), lambda s, ns, g: (s, 0))
  q_width = d_nope if split else d_tot
  if split:
    qpe_spec = pl.BlockSpec((1, m_rows, d_rope), blk)
  else:
    qpe_spec = pl.BlockSpec((1, 8, LANES), lambda *_: (0, 0, 0))

  in_specs: list[Any] = [
      stage_spec,
      pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
      pl.BlockSpec((1, m_rows, q_width), blk),
      qpe_spec,
      pl.BlockSpec((1, m_rows, d_nope), blk),
      pl.BlockSpec((1, m_rows, 1), blk),
      pl.BlockSpec((1, m_rows, 1), blk),
  ]
  out_specs: list[Any] = [
      pl.BlockSpec((1, m_rows, q_width), blk),
      pl.BlockSpec((seg, dlw), lambda s, ns, g: (s, 0)),
  ]
  out_shape: list[jax.ShapeDtypeStruct] = [
      jax.ShapeDtypeStruct((nb, m_rows, q_width), q.dtype),
      jax.ShapeDtypeStruct((cap * seg, dlw), jnp.float32),
  ]

  n_in = _NUM_SCALAR_PREFETCH + 7
  with_t = kd_ratio is not None
  with_kl = kd_lq is not None
  _require(not with_kl or with_t, "bwd_staged: kd_lq requires kd_ratio.")
  extra: list[jax.Array] = []
  aliases: dict[int, int] = {}

  if with_t:
    _require(blocked, "bwd_staged: kd_ratio requires blocked=True.")
    assert kd_ratio is not None
    in_specs.append(pl.BlockSpec((1, m_rows, 1), blk))
    extra.append(kd_ratio.astype(jnp.float32))
    if with_kl:
      assert kd_lq is not None
      _require(kd_g is not None, "bwd_staged: kd_lq requires kd_g.")
      assert kd_g is not None
      in_specs.append(pl.BlockSpec((1, qb, seg), seg3))
      in_specs.append(pl.BlockSpec((8, LANES), lambda *_: (0, 0)))
      extra.append(kd_lq.astype(jnp.float32))
      extra.append(jnp.full((8, LANES), kd_g, jnp.float32))
      out_specs.append(pl.BlockSpec((1, qb, seg), seg3))
      out_specs.append(pl.BlockSpec((1, 1, LANES), seg3))
      out_shape.append(jax.ShapeDtypeStruct((cap, qb, seg), jnp.float32))
      out_shape.append(jax.ShapeDtypeStruct((cap, 1, LANES), jnp.float32))
    else:
      out_specs.append(pl.BlockSpec((1, qb, seg), seg3))
      out_shape.append(jax.ShapeDtypeStruct((cap, qb, seg), jnp.float32))

  if split:
    out_specs.append(pl.BlockSpec((1, m_rows, d_rope), blk))
    out_shape.append(jax.ShapeDtypeStruct((nb, m_rows, d_rope), q.dtype))
  n_out = len(out_specs)

  if prev is not None:
    if split:
      assert isinstance(prev, tuple)
      in_specs.extend([pl.BlockSpec(memory_space=pl.ANY)] * 2)
      aliases[n_in + len(extra)] = 0
      aliases[n_in + len(extra) + 1] = n_out - 1
      if blocked:
        extra.extend([prev[0], prev[1]])
      else:
        extra.extend([
            prev[0].reshape(nb, m_rows, d_nope),
            prev[1].reshape(nb, m_rows, d_rope),
        ])
    else:
      assert not isinstance(prev, tuple)
      in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
      aliases[n_in + len(extra)] = 0
      extra.append(prev if blocked else prev.reshape(nb, m_rows, d_tot))

  if dep is not None:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    extra.append(dep)

  if pass_staged:
    _require(blocked, "bwd_staged: pass_staged requires blocked=True.")
    out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    out_shape.append(jax.ShapeDtypeStruct(staged.shape, staged.dtype))
    aliases[_NUM_SCALAR_PREFETCH] = len(out_specs) - 1

  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NUM_SCALAR_PREFETCH,
      grid=(meta.num_seg,),
      in_specs=in_specs,
      out_specs=out_specs,
      scratch_shapes=[pltpu.VMEM((m_rows, d_tot), jnp.float32)],
  )
  kern0: Any = functools.partial(
      _bwd_staged_kernel,
      seg=seg,
      heads=h,
      d_nope=d_nope,
      d_rope=d_rope,
      cap=cap,
      sm_scale=sm_scale,
      subt=eff_subt,
      qsplit=split,
  )
  n_x = len(extra)
  n_p = 1 if pass_staged else 0

  def kern(*refs: Any) -> None:
    outs_ = refs[n_in + n_x : n_in + n_x + n_out]
    scratch = refs[n_in + n_x + n_out + n_p :]
    kw: dict[str, Any] = {}
    if with_kl:
      kw["r_vmem_ref"] = refs[n_in]
      kw["lq_vmem_ref"] = refs[n_in + 1]
      kw["g_vmem_ref"] = refs[n_in + 2]
      kw["dlq_vmem_ref"] = outs_[2]
      kw["kl_vmem_ref"] = outs_[3]
    elif with_t:
      kw["r_vmem_ref"] = refs[n_in]
      kw["t_vmem_ref"] = outs_[2]
    if split:
      kw["dqpe_vmem_ref"] = outs_[-1]
    kern0(*refs[:n_in], outs_[0], outs_[1], *scratch, **kw)

  vmem_limit = (
      fwd_kernel.default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  eff_cost = (
      fwd_kernel.estimate_tc_cost(cap, us_per_seg=DEFAULT_BWD_US_PER_SEG)
      if cost_estimate is None
      else cost_estimate
  )
  outs = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=out_shape,
      input_output_aliases=aliases,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=not debug_checks,
      ),
      interpret=interpret,
      name="sparse_mla_bwd_staged",
      cost_estimate=eff_cost,
  )(
      meta.num_seg.reshape(1),
      meta.seg_group,
      staged,
      meta.x_mem,
      qa,
      qb_in,
      do.reshape(nb, m_rows, d_nope).astype(jnp.bfloat16),
      lse.reshape(nb, m_rows, 1).astype(jnp.float32),
      delta.reshape(nb, m_rows, 1).astype(jnp.float32),
      *extra,
  )
  passed: tuple[jax.Array, ...] = ()
  if pass_staged:
    outs, passed = list(outs[:-1]), (outs[-1],)
  else:
    outs = list(outs)
  if split:
    outs = [(outs[0], outs[-1])] + outs[1:-1]
  if passed:
    return tuple(outs) + passed
  if with_kl:
    return outs[0], outs[1], outs[2], outs[3]
  if with_t:
    return outs[0], outs[1], outs[2]
  dq_out, dl_out = outs[0], outs[1]
  if blocked:
    return dq_out, dl_out
  if split:
    return (
        dq_out[0].reshape(t, h, d_nope),
        dq_out[1].reshape(t, h, d_rope),
    ), dl_out
  assert isinstance(dq_out, jax.Array)
  return dq_out.reshape(t, h, d_tot), dl_out


# -----------------------------------------------------------------------------
# Standalone sparse KD teacher kernel over staged latent rows.
# -----------------------------------------------------------------------------


def _kd_teacher_kernel(
    # Scalar-prefetched SMEM inputs.
    ns_smem_ref,    # [1] i32               SMEM active segment count
    grp_smem_ref,   # [cap] i32             SMEM segment -> block index
    # VMEM inputs.
    rows_vmem_ref,  # [SEG, W_pad] u32      VMEM staged latent tile
    mem_vmem_ref,   # [1, SEG] i32          VMEM membership bits
    qc_vmem_ref,    # [1, M, D_q] bf16/f32  VMEM unified q or split q_nope
    qpe_vmem_ref,   # [1, M, D_rope] or dummy [1, 8, 128] VMEM
    lns_vmem_ref,   # [1, M, NL] f32        VMEM sink-free LSE in last lane
    # VMEM outputs.
    t_vmem_ref,     # [1, QB, SEG] f32      VMEM sparse KD teacher probs
    *,
    seg: int,
    heads: int,
    d_nope: int,
    d_rope: int,
    sm_scale: float,
    qsplit: bool,
) -> None:
  """Computes head-averaged sink-free softmax teacher `[1, QB, SEG]`."""
  del ns_smem_ref, grp_smem_ref
  m_rows = qc_vmem_ref.shape[1]
  qb = m_rows // heads
  qf = fwd_kernel.q_tile(qc_vmem_ref, qpe_vmem_ref, qsplit)
  lat = fwd_kernel.unpack_latent_tile(rows_vmem_ref[...], d_nope, d_rope)
  z = fwd_kernel.dot_nt(qf, lat)
  if sm_scale != 1.0:
    z = z * jnp.float32(sm_scale)
  bias = fwd_kernel.mask_bias(mem_vmem_ref[...], qb, seg)
  z = fwd_kernel.add_bias(z, bias, heads)
  lns = lns_vmem_ref[0][:, -1:]
  lns = jnp.where(lns > NEG_INF, lns, jnp.inf)
  p = jnp.exp(z - lns)
  t_vmem_ref[0] = jnp.sum(p.reshape(qb, heads, seg), axis=1) * (
      1.0 / (heads + _KD_EPS)
  )


def kd_ratio_from_stats(lse: jax.Array, lse_ns: jax.Array) -> jax.Array:
  """Computes capped `exp(lse - lse_ns)` ratio for in-backward KD teacher."""
  lns_ok = lse_ns > NEG_INF
  safe_lns = jnp.where(lns_ok, lse_ns, 0.0)
  return jnp.where(
      lns_ok,
      jnp.exp(jnp.minimum(lse - safe_lns, jnp.float32(_MAX_KD_RATIO_LOG))),
      0.0,
  )


def kd_teacher_staged(
    q_blk: jax.Array,
    staged: jax.Array,
    lns_blk: jax.Array,
    meta: training_meta.UnionMeta,
    *,
    heads: int,
    d_nope: int,
    d_rope: int = 0,
    q_rope_blk: jax.Array | None = None,
    sm_scale: float = 1.0,
    blk_off: int = 0,
    vmem_limit_bytes: int | None = None,
    cost_estimate: pl.CostEstimate | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> jax.Array:
  """Computes sparse KD teacher `[cap, QB, SEG]` f32; slices >= num_seg unset.

  Args:
    q_blk: Blocked query `[NB, QB * H, D_q]` (`D_nope + D_rope` or `D_nope`).
    staged: `[cap * SEG, W_pad]` uint32 packed latent rows in segment order.
    lns_blk: Blocked sink-free LSE `[NB, QB * H, NL]` (uses last lane).
    meta: `UnionMeta` for this query chunk.
    heads: Number of attention heads `H`.
    d_nope: Latent KV / output head dimension.
    d_rope: RoPE key head dimension (`0` when `k_rope` is omitted).
    q_rope_blk: Optional split RoPE query `[NB, QB * H, D_rope]`; `None` uses
      unified `q_blk`.
    sm_scale: Logit scale factor.
    blk_off: Block index offset inside `q_blk` / `lns_blk`.
    vmem_limit_bytes: Optional VMEM limit override (`None` uses device info).
    cost_estimate: Optional scheduling `CostEstimate` (`None` uses default).
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs `pallas_call` in HLO interpret mode off-TPU.

  Returns:
    `[cap, QB, SEG]` float32 head-averaged sink-free softmax teacher
    probabilities.
  """
  _require(
      d_rope > 0 or q_rope_blk is None,
      "kd_teacher_staged: q_rope_blk requires d_rope > 0.",
  )
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  _, w_pad = fwd_kernel.packed_row_width(d_nope, d_rope)
  _require(
      staged.shape == (cap * seg, w_pad),
      f"Expected staged shape ({cap * seg}, {w_pad}), got {staged.shape}.",
  )
  m_rows = qb * heads
  _require(
      m_rows % 8 == 0,
      f"qb * heads ({m_rows}) must be a multiple of 8.",
  )
  split = q_rope_blk is not None
  q_width = d_nope if split else d_nope + d_rope
  _require(
      q_blk.ndim == 3,
      f"Expected 3D q_blk, got shape {q_blk.shape}.",
  )
  nb = q_blk.shape[0]
  _require(
      0 <= blk_off and blk_off + meta.nb <= nb,
      f"blk_off ({blk_off}) + meta.nb ({meta.nb}) out of bounds for nb ({nb}).",
  )
  _require(
      q_blk.shape == (nb, m_rows, q_width),
      f"Expected q_blk shape ({nb}, {m_rows}, {q_width}), got {q_blk.shape}.",
  )
  _require(
      lns_blk.ndim == 3 and lns_blk.shape[-1] >= 1,
      f"Expected 3D lns_blk with non-empty last dim, got {lns_blk.shape}.",
  )
  nl = lns_blk.shape[-1]
  _require(
      lns_blk.shape == (nb, m_rows, nl),
      f"Expected lns_blk shape ({nb}, {m_rows}, {nl}), got {lns_blk.shape}.",
  )
  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)
  if split:
    assert q_rope_blk is not None
    _require(
        q_rope_blk.shape == (nb, m_rows, d_rope),
        f"Expected q_rope_blk shape ({nb}, {m_rows}, {d_rope}), got"
        f" {q_rope_blk.shape}.",
    )
    qpe_in = q_rope_blk
    qpe_spec = pl.BlockSpec((1, m_rows, d_rope), blk)
  else:
    qpe_in = jnp.zeros((1, 8, LANES), q_blk.dtype)
    qpe_spec = pl.BlockSpec((1, 8, LANES), lambda *_: (0, 0, 0))
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NUM_SCALAR_PREFETCH,
      grid=(meta.num_seg,),
      in_specs=[
          pl.BlockSpec((seg, w_pad), lambda s, ns, g: (s, 0)),
          pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
          pl.BlockSpec((1, m_rows, q_width), blk),
          qpe_spec,
          pl.BlockSpec((1, m_rows, nl), blk),
      ],
      out_specs=pl.BlockSpec((1, qb, seg), lambda s, ns, g: (s, 0, 0)),
  )
  vmem_limit = (
      fwd_kernel.default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  if cost_estimate is None:
    eff_cost = fwd_kernel.estimate_tc_cost(
        cap, us_per_seg=DEFAULT_KD_TEACHER_US_PER_SEG
    )
  else:
    eff_cost = cost_estimate
  return pl.pallas_call(
      functools.partial(
          _kd_teacher_kernel,
          seg=seg,
          heads=heads,
          d_nope=d_nope,
          d_rope=d_rope,
          sm_scale=sm_scale,
          qsplit=split,
      ),
      grid_spec=grid_spec,
      out_shape=jax.ShapeDtypeStruct((cap, qb, seg), jnp.float32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=not debug_checks,
      ),
      interpret=interpret,
      name="sparse_mla_kd_teacher_staged",
      cost_estimate=eff_cost,
  )(
      meta.num_seg.reshape(1),
      meta.seg_group,
      staged,
      meta.x_mem,
      q_blk,
      qpe_in,
      lns_blk.astype(jnp.float32),
  )


# -----------------------------------------------------------------------------
# Deterministic dKV scatter-add (XLA fallback + SparseCore fenced / vec).
# -----------------------------------------------------------------------------


def reduce_dl_xla(
    dl: jax.Array,
    rows_idx: jax.Array,
    meta: training_meta.UnionMeta,
    num_keys: int,
    d_tot: int,
) -> jax.Array:
  """Deterministic float32 XLA `segment_sum` fallback for partial `dL` rows."""
  n_live = meta.num_seg * meta.seg
  valid = (jnp.arange(dl.shape[0], dtype=jnp.int32) < n_live) & (
      rows_idx < num_keys
  )
  safe_idx = jnp.where(valid, rows_idx, 0)
  vals = jnp.where(valid[:, None], dl[:, :d_tot], 0.0)
  return jax.ops.segment_sum(vals, safe_idx, num_segments=num_keys)


@dataclasses.dataclass(frozen=True)
class _ScScatterSetup:
  """Validated geometry and host-prepared buffers for SparseCore scatter."""

  row_align: int
  fence_rows: int
  n_in: int
  d: int
  lanes: int
  ncores: int
  nsub: int
  sub_keys: int
  num_tiles: int
  r_pad: int
  r_buf: int
  bnd: jax.Array
  flags: jax.Array
  mesh: Any
  inp_rows: tuple[int, ...]


def _prepare_sc_scatter(
    name: str,
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rngs: Sequence[jax.Array],
    acc: jax.Array,
    *,
    key_tile: int,
    rows_per_desc: int,
    num_sc_cores: int | None,
    extra_lanes: int = 1,
) -> _ScScatterSetup:
  """Validates inputs and prepares shared metadata for SparseCore scatter."""
  sc = pltpu.get_tpu_info().sparse_core
  if sc is None:
    raise NotImplementedError(f"{name} requires a TPU with SparseCore.")
  row_align, fence_rows = _sc_scatter_alignment()
  _require(bool(dls), f"{name}: dls must be non-empty.")
  fwd_kernel.require_scatter_rows(
      name, dls, keyss, rows_per_desc, align=row_align
  )
  n_in = len(dls)
  _require(
      len(rngs) == n_in,
      f"{name}: len(rngs) ({len(rngs)}) != len(dls) ({n_in}).",
  )
  d = dls[0].shape[1]
  _require(
      d > 0 and d % LANES == 0,
      f"{name}: width ({d}) must be a positive multiple of {LANES}.",
  )
  lanes, ncores, nsub = _sc_geometry(num_sc_cores)
  _require(
      key_tile > 0 and key_tile % nsub == 0,
      f"{name}: key_tile ({key_tile}) must be a positive multiple of nsub"
      f" ({nsub}).",
  )
  _require(
      rows_per_desc % lanes == 0,
      f"{name}: rows_per_desc ({rows_per_desc}) must be a multiple of"
      f" {lanes}.",
  )
  sub_keys = key_tile // nsub
  s_pad = acc.shape[0]
  _require(
      s_pad % (key_tile * ncores) == 0
      and acc.shape[1] == d
      and acc.dtype == jnp.float32,
      f"{name}: acc {acc.shape} {acc.dtype} must be f32"
      f" [k * {key_tile * ncores}, {d}].",
  )
  expected_edges = s_pad // sub_keys + 1
  _require(
      all(
          r.ndim == 2 and r.shape[0] == expected_edges and r.shape[1] > 0
          for r in rngs
      ),
      f"{name}: expected 2D rngs with shape ({expected_edges}, NB_c > 0).",
  )
  num_tiles = s_pad // key_tile
  r_pad = fwd_kernel.align_up(max(r.shape[1] for r in rngs), lanes)
  r_buf = r_pad + extra_lanes * lanes
  bnd = jnp.stack(
      [jnp.pad(r, ((0, 0), (0, r_buf - r.shape[1]))) for r in rngs]
  ).reshape(n_in, rngs[0].shape[0], 1, r_buf)
  flags = touched_subtiles(rngs, lanes)
  mesh = plsc.VectorSubcoreMesh(
      num_cores=ncores,
      num_subcores=nsub,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  return _ScScatterSetup(
      row_align=row_align,
      fence_rows=fence_rows,
      n_in=n_in,
      d=d,
      lanes=lanes,
      ncores=ncores,
      nsub=nsub,
      sub_keys=sub_keys,
      num_tiles=num_tiles,
      r_pad=r_pad,
      r_buf=r_buf,
      bnd=bnd,
      flags=flags,
      mesh=mesh,
      inp_rows=tuple(dl.shape[0] for dl in dls),
  )


def sc_scatter_add_det_inplace(
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rngs: Sequence[jax.Array],
    acc: jax.Array,
    *,
    key_tile: int = 2048,
    rows_per_desc: int = 16,
    load_slots: int = 4,
    deps: Sequence[jax.Array] = (),
    fence: bool = True,
    num_sc_cores: int | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Updates `acc [S_pad, DLW]` in place via deterministic SparseCore add-DMAs.

  With `fence=True` (default), issues a synchronous push-stream fence copy into
  discard rows after each non-empty query block's add-DMA drain so each key's
  partial rows land in exact `(input, block)` order across runs. Pipelines
  partial-row loads up to `load_slots - 1` descriptors ahead across block drains
  and fences while preserving bitwise-identical add order.

  Args:
    dls: Sequence of `[cap * SEG, DLW]` float32 partial `dL` buffers.
    keyss: Sequence of `[cap * SEG]` int32 key indices per partial row.
    rngs: Sequence of `[E + 1, NB_c]` int32 sub-tile range tables.
    acc: `[S_pad, DLW]` float32 accumulator updated in place.
    key_tile: Keys per SparseCore tile (multiple of subcores).
    rows_per_desc: Partial rows loaded per DMA descriptor (multiple of lanes).
    load_slots: Number of partial-row load slots (`>= 2`).
    deps: Optional unread HBM dependency tokens ordering aliased phases.
    fence: Enables per-block push-stream fence for strict determinism.
    num_sc_cores: Optional cap on SparseCores used (`None` uses all cores).
    debug_checks: Enables Mosaic bounds checks when True.

  Returns:
    Updated `acc [S_pad, DLW]` float32 array.
  """
  nbuf = int(load_slots)
  _require(
      nbuf >= 2,
      f"sc_scatter_add_det_inplace: load_slots ({nbuf}) must be >= 2.",
  )
  setup = _prepare_sc_scatter(
      "sc_scatter_add_det_inplace",
      dls,
      keyss,
      rngs,
      acc,
      key_tile=key_tile,
      rows_per_desc=rows_per_desc,
      num_sc_cores=num_sc_cores,
      extra_lanes=1,
  )
  rpd = rows_per_desc
  ahead = nbuf - 1
  n_in = setup.n_in
  n_dep = len(deps)
  lanes = setup.lanes
  ncores = setup.ncores
  nsub = setup.nsub
  sub_keys = setup.sub_keys
  row_align = setup.row_align
  fence_rows = setup.fence_rows
  r_pad = setup.r_pad
  inp_rows = setup.inp_rows

  def kernel(
      # Inputs.
      bnd_hbm_ref,   # [n_in, E+1, 1, r_buf] i32  HBM sub-tile block ranges
      flag_hbm_ref,  # [E, lanes] i32             HBM active sub-tile flags
      *rest,         # keyss, dls, deps, acc_hbm_ref, scratch...
  ) -> None:
    idx_refs = rest[:n_in]
    x_refs = rest[n_in : 2 * n_in]
    tail = rest[2 * n_in + n_dep :]
    acc_hbm, bnd_s, fl_v, buf, iv, lv, shared, lsem, ssem, *fz = tail
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    def sc_add(slot_b: Any) -> Any:
      return pltpu.make_async_copy(
          buf.at[slot_b], shared.at[lv.at[slot_b]], ssem.at[slot_b]
      )

    # Stream state: (lb, lk, lloa, lnch, nl, na, nw) tracking the next load
    # descriptor (block, index, aligned start, block desc count) and cumulative
    # loads issued, adds issued, and adds waited.
    def wait_add(st):
      sc_add(st[6] % nbuf).wait()
      return st[:6] + (st[6] + 1,)

    def bounds(b: jax.Array) -> tuple[jax.Array, jax.Array]:
      return (
          bnd_s[0, 0, pl.ds(b, lanes)][0],
          bnd_s[1, 0, pl.ds(b, lanes)][0],
      )

    def blk(b: jax.Array) -> tuple[jax.Array, jax.Array]:
      lo, hi = bounds(b)
      loa = (lo // row_align) * row_align
      return loa, jnp.where(
          hi > lo, (hi - loa + rpd - 1) // rpd, jnp.int32(0)
      )

    def next_nonempty(b: jax.Array) -> jax.Array:
      return jax.lax.while_loop(
          lambda bb: (bb < r_pad) & (blk(jnp.minimum(bb, r_pad - 1))[1] == 0),
          lambda bb: bb + 1,
          b,
      )

    @pl.loop(0, setup.num_tiles // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile
      my0 = sub * sub_keys
      e = tile * nsub + sub
      pltpu.sync_copy(flag_hbm_ref.at[e], fl_v)

      @pl.when(fl_v[...][0] != 0)
      def _():
        pltpu.sync_copy(
            acc_hbm.at[pl.ds(k0 + my0, sub_keys)],
            shared.at[pl.ds(my0, sub_keys)],
        )
        for inp in range(n_in):
          x_cur, i_cur = x_refs[inp], idx_refs[inp]
          n_rows_i = inp_rows[inp]

          def ld(r0, slot_b, x_cur=x_cur, i_cur=i_cur):
            return (
                pltpu.make_async_copy(
                    x_cur.at[pl.ds(r0, rpd)], buf.at[slot_b], lsem.at[slot_b]
                ),
                pltpu.make_async_copy(
                    i_cur.at[pl.ds(r0, rpd)], iv.at[slot_b], lsem.at[slot_b]
                ),
            )

          pltpu.sync_copy(bnd_hbm_ref.at[inp, e], bnd_s.at[0])
          pltpu.sync_copy(bnd_hbm_ref.at[inp, e + 1], bnd_s.at[1])

          def issue_load(st, ld=ld, n_rows_i=n_rows_i):
            st = jax.lax.while_loop(
                lambda s_: s_[6] <= s_[4] - nbuf, wait_add, st
            )
            lb, lk, lloa, lnch, nl, na, nw = st
            r0_ld, _ = fwd_kernel.desc_rows(
                lloa, lk, rpd, n_rows_i, align=row_align
            )
            for c_ in ld(r0_ld, nl % nbuf):
              c_.start()
            lk = lk + 1
            done_blk = lk >= lnch

            def _advance(_):
              lb_n = next_nonempty(lb + 1)
              loa_n, nch_n = blk(jnp.minimum(lb_n, r_pad - 1))
              return lb_n, jnp.int32(0), loa_n, nch_n

            lb2, lk2, loa2, nch2 = jax.lax.cond(
                done_blk, _advance, lambda _: (lb, lk, lloa, lnch), None
            )
            return (lb2, lk2, loa2, nch2, nl + 1, na, nw)

          def topup(st, issue_load=issue_load):
            return jax.lax.while_loop(
                lambda s_: (s_[4] < s_[5] + ahead) & (s_[0] < r_pad),
                issue_load,
                st,
            )

          lb0 = next_nonempty(jnp.int32(0))
          loa0, nch0 = blk(jnp.minimum(lb0, r_pad - 1))
          z = jnp.int32(0)

          def blk_body(b, st, ld=ld, topup=topup, n_rows_i=n_rows_i):
            lo, hi = bounds(b)
            loa = (lo // row_align) * row_align
            nch = jnp.where(
                hi > lo, (hi - loa + rpd - 1) // rpd, jnp.int32(0)
            )

            def k_body(k, st):
              st = topup(st)
              slot_b = st[5] % nbuf
              r0, logical_start = fwd_kernel.desc_rows(
                  loa, k, rpd, n_rows_i, align=row_align
              )
              for c_ in ld(r0, slot_b):
                c_.wait()
              win_lo = jnp.maximum(lo, logical_start)
              win_hi = jnp.minimum(hi, logical_start + rpd)
              sub_k0 = k0 + my0
              for q_i in range(rpd // lanes):
                rid = r0 + q_i * lanes + jax.lax.iota(jnp.int32, lanes)
                live_r = (rid >= win_lo) & (rid < win_hi)
                key = iv[slot_b, q_i * lanes : (q_i + 1) * lanes]
                in_tile = live_r & (key >= sub_k0) & (key < sub_k0 + sub_keys)
                lv[slot_b, q_i * lanes : (q_i + 1) * lanes] = jnp.where(
                    in_tile,
                    key - k0,
                    key_tile + jax.lax.iota(jnp.int32, lanes),
                )
              sc_add(slot_b).start(add=True)
              return st[:5] + (st[5] + 1, st[6])

            st = jax.lax.fori_loop(0, nch, k_body, st)
            st = topup(st)
            st = jax.lax.while_loop(lambda s_: s_[6] < s_[5], wait_add, st)
            if fence:

              @pl.when(nch > 0)
              def _():
                pltpu.sync_copy(
                    fz[0],
                    shared.at[key_tile : key_tile + fence_rows, :LANES],
                )

            return st

          jax.lax.fori_loop(
              0, r_pad, blk_body, (lb0, z, loa0, nch0, z, z, z)
          )

        pltpu.sync_copy(
            shared.at[pl.ds(my0, sub_keys)],
            acc_hbm.at[pl.ds(k0 + my0, sub_keys)],
        )

  acc_ref = jax.new_ref(acc)
  scratch: list[Any] = [
      pltpu.VMEM((2, 1, setup.r_buf), jnp.int32),
      pltpu.VMEM((lanes,), jnp.int32),
      pltpu.VMEM((nbuf, rpd, setup.d), jnp.float32),
      pltpu.VMEM((nbuf, rpd), jnp.int32),
      pltpu.VMEM((nbuf, rpd), jnp.int32),
      pltpu.VMEM_SHARED((key_tile + lanes, setup.d), jnp.float32),
      pltpu.SemaphoreType.DMA((nbuf,)),
      pltpu.SemaphoreType.DMA((nbuf,)),
  ]
  if fence:
    scratch.append(pltpu.VMEM((fence_rows, LANES), jnp.float32))
  pl.kernel(
      kernel,
      out_type=(),
      mesh=setup.mesh,
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=not debug_checks,
      ),
      scratch_types=scratch,
      name="sparse_mla_sc_scatter_add_det_inplace",
  )(setup.bnd, setup.flags, *keyss, *dls, *deps, acc_ref)
  return jax.freeze(acc_ref)


def sc_scatter_add_det_vec(
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rngs: Sequence[jax.Array],
    acc: jax.Array,
    *,
    key_tile: int = 2048,
    rows_per_desc: int = 16,
    deps: Sequence[jax.Array] = (),
    num_sc_cores: int | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Updates `acc [S_pad, DLW]` in place via deterministic vector adds."""
  setup = _prepare_sc_scatter(
      "sc_scatter_add_det_vec",
      dls,
      keyss,
      rngs,
      acc,
      key_tile=key_tile,
      rows_per_desc=rows_per_desc,
      num_sc_cores=num_sc_cores,
      extra_lanes=2,
  )
  band = LANES
  rpd = rows_per_desc
  n_in = setup.n_in
  n_dep = len(deps)
  lanes = setup.lanes
  ncores = setup.ncores
  nsub = setup.nsub
  sub_keys = setup.sub_keys
  row_align = setup.row_align
  r_pad = setup.r_pad
  inp_rows = setup.inp_rows
  n_pass = setup.d // band

  def kernel(
      # Inputs.
      bnd_hbm_ref,   # [n_in, E+1, 1, r_buf] i32  HBM sub-tile block ranges
      flag_hbm_ref,  # [E, lanes] i32             HBM active sub-tile flags
      *rest,         # keyss, dls, deps, acc_hbm_ref, scratch...
  ) -> None:
    idx_refs = rest[:n_in]
    x_refs = rest[n_in : 2 * n_in]
    acc_hbm, bnd_s, fl_v, accv, buf, iv, lsem = rest[2 * n_in + n_dep :]
    core = jax.lax.axis_index("core")
    sub = jax.lax.axis_index("subcore")

    @pl.loop(0, setup.num_tiles // ncores)
    def _(ti):
      tile = ti * ncores + core
      k0 = tile * key_tile
      my0 = sub * sub_keys
      e = tile * nsub + sub
      pltpu.sync_copy(flag_hbm_ref.at[e], fl_v)

      @pl.when(fl_v[...][0] != 0)
      def _():
        @pl.loop(0, n_pass)
        def _(ps):
          c0 = pl.multiple_of(ps * band, band)
          pltpu.sync_copy(
              acc_hbm.at[pl.ds(k0 + my0, sub_keys), pl.ds(c0, band)], accv
          )
          for inp in range(n_in):
            x_cur, i_cur = x_refs[inp], idx_refs[inp]
            n_rows_i = inp_rows[inp]

            def ld(r0, slot_b, x_cur=x_cur, i_cur=i_cur, c0=c0):
              return (
                  pltpu.make_async_copy(
                      x_cur.at[pl.ds(r0, rpd), pl.ds(c0, band)],
                      buf.at[slot_b],
                      lsem.at[slot_b, 0],
                  ),
                  pltpu.make_async_copy(
                      i_cur.at[pl.ds(r0, rpd)],
                      iv.at[slot_b, :rpd],
                      lsem.at[slot_b, 1],
                  ),
              )

            pltpu.sync_copy(bnd_hbm_ref.at[inp, e], bnd_s.at[0])
            pltpu.sync_copy(bnd_hbm_ref.at[inp, e + 1], bnd_s.at[1])

            def add_desc(slot_b, r0, logical_start, lo, hi):
              win_lo = jnp.maximum(lo, logical_start)
              win_hi = jnp.minimum(hi, logical_start + rpd)
              q0 = jnp.maximum(win_lo - r0, 0)
              q1 = jnp.minimum(win_hi - r0, rpd)

              def row_body(row, carry):
                sub_k0 = k0 + my0
                key = iv[slot_b, pl.ds(row, lanes)][0]

                @pl.when((key >= sub_k0) & (key < sub_k0 + sub_keys))
                def _():
                  kk = key - sub_k0
                  for c_off in range(0, band, lanes):
                    accv[kk, c_off : c_off + lanes] = (
                        accv[kk, c_off : c_off + lanes]
                        + buf[slot_b, row, c_off : c_off + lanes]
                    )

                return carry

              jax.lax.fori_loop(q0, q1, row_body, 0)

            def range_body(
                lo, hi, lo_n, hi_n, g, pend, ld=ld, add_desc=add_desc,
                n_rows_i=n_rows_i,
            ):
              loa = (lo // row_align) * row_align
              nch = jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)
              loa_n = (lo_n // row_align) * row_align
              nxt = hi_n > lo_n

              @pl.when((nch > 0) & (pend == 0))
              def _():
                r0_0, _ = fwd_kernel.desc_rows(
                    loa, 0, rpd, n_rows_i, align=row_align
                )
                for c_ in ld(r0_0, g % 2):
                  c_.start()

              def ch_body(k, carry):
                slot_b = (g + k) % 2
                r0, logical_start = fwd_kernel.desc_rows(
                    loa, k, rpd, n_rows_i, align=row_align
                )
                for c_ in ld(r0, slot_b):
                  c_.wait()

                @pl.when(k + 1 < nch)
                def _():
                  r0_n, _ = fwd_kernel.desc_rows(
                      loa, k + 1, rpd, n_rows_i, align=row_align
                  )
                  for c_ in ld(r0_n, (g + k + 1) % 2):
                    c_.start()

                @pl.when((k + 1 == nch) & nxt)
                def _():
                  r0_nxt, _ = fwd_kernel.desc_rows(
                      loa_n, 0, rpd, n_rows_i, align=row_align
                  )
                  for c_ in ld(r0_nxt, (g + k + 1) % 2):
                    c_.start()

                add_desc(slot_b, r0, logical_start, lo, hi)
                return carry

              jax.lax.fori_loop(0, nch, ch_body, 0)
              return g + nch, (nxt & (nch > 0)).astype(jnp.int32)

            def blk_body(bb, carry, range_body=range_body):
              g, pend = carry
              lo = bnd_s[0, 0, pl.ds(bb, lanes)][0]
              hi = bnd_s[1, 0, pl.ds(bb, lanes)][0]
              lo_n = bnd_s[0, 0, pl.ds(bb + 1, lanes)][0]
              hi_n = bnd_s[1, 0, pl.ds(bb + 1, lanes)][0]
              return range_body(lo, hi, lo_n, hi_n, g, pend)

            jax.lax.fori_loop(
                0, r_pad, blk_body, (jnp.int32(0), jnp.int32(0))
            )
          pltpu.sync_copy(
              accv, acc_hbm.at[pl.ds(k0 + my0, sub_keys), pl.ds(c0, band)]
          )

  acc_ref = jax.new_ref(acc)
  pl.kernel(
      kernel,
      out_type=(),
      mesh=setup.mesh,
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=not debug_checks,
      ),
      scratch_types=[
          pltpu.VMEM((2, 1, setup.r_buf), jnp.int32),
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((sub_keys, band), jnp.float32),
          pltpu.VMEM((2, rpd, band), jnp.float32),
          pltpu.VMEM((2, rpd + lanes), jnp.int32),
          pltpu.SemaphoreType.DMA((2, 2)),
      ],
      name="sparse_mla_sc_scatter_add_det_vec",
  )(setup.bnd, setup.flags, *keyss, *dls, *deps, acc_ref)
  return jax.freeze(acc_ref)


# -----------------------------------------------------------------------------
# End-to-end single-sequence backward orchestrator.
# -----------------------------------------------------------------------------


def sparse_mla_bwd_single(
    q: jax.Array,
    k_nope: jax.Array,
    k_rope: jax.Array | None,
    topk_indices: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    *,
    q_rope: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    dlse: jax.Array | None = None,
    sm_scale: float = 1.0,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    subt_bwd: int = 2,
    gather_chunk: int = 2048,
    gather_streams: int = 4,
    scatter_mode: Literal["fence", "vec"] = "fence",
    scatter_key_tile: int = 2048,
    scatter_rows_per_desc: int = 16,
    scatter_load_slots: int | None = None,
    inflight: int = 2,
    use_gather_slots: bool = True,
    use_bitonic_meta: bool = False,
    use_sparse_core: bool | None = None,
    vmem_limit_bytes: int | None = None,
    meta: fwd_kernel.TrainingMeta | None = None,
    check_overflow: bool = True,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[
    jax.Array,
    jax.Array | None,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
]:
  """Computes SparseMLA backward gradients (float32 dsinks) for one sequence.

  Args:
    q: `[T, H, D_tot]` unified query or `[T, H, D_nope]` with split `q_rope` or
      `k_rope=None`.
    k_nope: `[S, D_nope]` latent KV (also values).
    k_rope: Optional `[S, D_rope]` RoPE keys (`None` sets `D_rope = 0`).
    topk_indices: `[T, K]` int32 selected key indices.
    out: Forward attention output `[T, H, D_nope]`.
    lse: Saved forward log-sum-exp `[T, H]`.
    do: Output cotangent `[T, H, D_nope]`.
    q_rope: Optional `[T, H, D_rope]` split RoPE query.
    attention_sinks: Optional `[H]` per-head sink logits.
    dlse: Optional `[T, H]` cotangent on `lse` (folded into
      `delta = rowsum(dO * O) - dLSE` for SWA / online-softmax merging).
    sm_scale: Logit scale factor.
    qb: Queries per block (`<= 32`).
    seg: Union slots per segment (multiple of 128).
    num_chunks: Number of query chunks dividing `T // qb`.
    cap: Optional static segment capacity per chunk (`None` uses worst-case).
    subt_bwd: Backward sub-tiles per segment (`1` or divisor of `seg // 128`).
    gather_chunk: Rows gathered per SparseCore subcore chunk.
    gather_streams: Number of concurrent indirect gather streams (`1..4`).
    scatter_mode: Deterministic SparseCore scatter kernel (`"fence"` or
      `"vec"`).
    scatter_key_tile: Keys per SparseCore scatter tile.
    scatter_rows_per_desc: Partial rows per scatter DMA descriptor.
    scatter_load_slots: Partial-row load slots for `"fence"` scatter (`>= 2`;
      `None` selects `4` when it fits SparseCore tile memory, else `2`).
    inflight: Maximum in-flight gather buffers (`0` disables gating).
    use_gather_slots: Aliases rotating gather buffers when
      `num_chunks > inflight > 0`.
    use_bitonic_meta: Uses Pallas bitonic merge when eligible (requires
      pre-sorted ascending rows with invalid tail).
    use_sparse_core: Optional SparseCore override (`None` auto-detects).
    vmem_limit_bytes: Optional VMEM cap override.
    meta: Optional precomputed `TrainingMeta` to reuse across forward/backward
      or inspect overflow without `checkify`.
    check_overflow: Emits `checkify.debug_check` when `meta.cap is not None`.
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs Pallas kernels in HLO interpret mode off-TPU.

  Returns:
    `(dq, dq_rope, dk_nope, dk_rope, dsinks)` where `dsinks` is kept in float32
    (or `None`) for batched float32 accumulation and `dk_rope` is `None` when
    `k_rope` is `None`.
  """
  _require(
      scatter_mode in ("fence", "vec"),
      f"Unsupported scatter_mode: {scatter_mode!r}. Expected 'fence' or 'vec'.",
  )
  t, h, _ = q.shape
  s, d_nope = k_nope.shape
  d_rope = 0 if k_rope is None else k_rope.shape[1]
  _require(
      d_rope > 0 or q_rope is None,
      "sparse_mla_bwd_single: q_rope requires k_rope.",
  )
  d_tot = d_nope + d_rope
  dlw = dl_row_width(d_nope, d_rope)
  if scatter_load_slots is None:
    eff_load_slots = default_scatter_load_slots(
        dlw,
        key_tile=scatter_key_tile,
        rows_per_desc=scatter_rows_per_desc,
    )
  else:
    eff_load_slots = scatter_load_slots
  _require(
      eff_load_slots >= 2,
      f"scatter_load_slots ({eff_load_slots}) must be >= 2.",
  )
  use_sc = (
      fwd_kernel.has_sparse_core()
      if use_sparse_core is None
      else use_sparse_core
  )
  if meta is None:
    meta = fwd_kernel.build_training_meta(
        topk_indices,
        s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        cap=cap,
        use_bitonic=use_bitonic_meta,
        interpret=interpret,
    )
  else:
    fwd_kernel.validate_training_meta(
        meta, t=t, num_keys=s, qb=qb, seg=seg, num_chunks=num_chunks, cap=cap
    )
  if check_overflow and meta.cap is not None:
    checkify.debug_check(
        ~jnp.any(meta.overflow),
        f"sparse_mla_bwd_single segment capacity overflow: cap={meta.cap},"
        " max_needed={}",
        meta.max_needed,
    )
  metas = meta.metas
  dkv_acc: jax.Array | None = None
  if use_sc:
    _, ncores, nsub = _sc_geometry()
    _require(
        scatter_key_tile > 0 and scatter_key_tile % nsub == 0,
        f"scatter_key_tile ({scatter_key_tile}) must be a positive multiple"
        f" of nsub ({nsub}).",
    )
    sub_keys = scatter_key_tile // nsub
    s_pad = fwd_kernel.align_up(s, scatter_key_tile * ncores)
    expected_edges = s_pad // sub_keys + 1
    if any(
        m.x_keys is None
        or m.x_ranges_fine is None
        or m.x_key_tile != scatter_key_tile
        or m.x_ranges_fine.shape != (expected_edges, m.nb)
        for m in metas
    ):
      metas = attach_bwd_meta(metas, s, key_tile=scatter_key_tile)
    dkv_acc = jnp.zeros((s_pad, dlw), dtype=jnp.float32)

  packed_lat = fwd_kernel.pack_latent_padded(k_nope, k_rope)
  nb = t // qb
  nb_c = nb // len(metas)
  m_rows = qb * h
  split = q_rope is not None
  q_blk = q.reshape(nb, m_rows, q.shape[-1])
  q_rope_blk = (
      q_rope.reshape(nb, m_rows, d_rope) if q_rope is not None else None
  )
  do_blk = do.reshape(nb, m_rows, d_nope).astype(jnp.bfloat16)
  lse_blk = lse.reshape(nb, m_rows, 1).astype(jnp.float32)
  delta = jnp.sum(
      do.astype(jnp.float32) * out.astype(jnp.float32), axis=-1
  )
  if dlse is not None:
    _require(
        dlse.shape == (t, h),
        f"Expected dlse shape ({t}, {h}), got {dlse.shape}.",
    )
    delta = delta - dlse.astype(jnp.float32)
  delta_blk = delta.reshape(nb, m_rows, 1)

  # Rotating gather slots are valid when inflight > 0 and chunks reuse slots.
  stage_slots = bool(
      use_gather_slots and inflight > 0 and len(metas) > inflight
  )
  free_stage: dict[int, jax.Array] = {}

  dq_full: jax.Array | tuple[jax.Array, jax.Array] | None = None
  dq_tok: jax.Array | None = None
  dq_hist: list[jax.Array] = []
  dkv_tok: jax.Array | None = None
  dkv_hist: list[jax.Array] = []

  for ci, chunk_meta in enumerate(metas):
    rows_idx = chunk_meta.x_rows
    if not stage_slots and inflight > 0 and ci >= inflight:
      rows_idx = after(rows_idx, dq_hist[ci - inflight])
    if inflight > 0 and ci >= inflight + 1:
      rows_idx = after(rows_idx, dkv_hist[ci - inflight - 1])
    slot = (
        free_stage.pop(ci - inflight)
        if stage_slots and ci >= inflight
        else None
    )
    staged = fwd_kernel.stage_latent_rows(
        packed_lat,
        rows_idx,
        chunk_meta.num_seg * seg,
        gather_chunk=gather_chunk,
        gather_streams=gather_streams,
        out=slot,
        use_sparse_core=use_sparse_core,
        debug_checks=debug_checks,
    )
    bwd_res = bwd_staged(
        q_blk,
        staged,
        chunk_meta,
        lse_blk,
        delta_blk,
        do_blk,
        d_nope=d_nope,
        d_rope=d_rope,
        q_rope=q_rope_blk,
        sm_scale=sm_scale,
        subt=subt_bwd,
        blocked=True,
        blk_off=ci * nb_c,
        prev=dq_full,
        dep=dq_tok,
        pass_staged=stage_slots,
        vmem_limit_bytes=vmem_limit_bytes,
        debug_checks=debug_checks,
        interpret=interpret,
    )
    if stage_slots:
      dq_full, dl_i, free_stage[ci] = bwd_res[0], bwd_res[1], bwd_res[2]
    else:
      dq_full, dl_i = bwd_res[0], bwd_res[1]
    dq_lead = dq_full[0] if isinstance(dq_full, tuple) else dq_full
    blk0 = ci * nb_c
    dq_tok_i = dq_lead[blk0 : blk0 + 1, :1, :1]
    dq_tok = dq_tok_i
    if not stage_slots and inflight > 0:
      dq_hist.append(dq_tok_i)

    keys_i = scatter_rows(chunk_meta, s)
    if use_sc:
      assert dkv_acc is not None and chunk_meta.x_ranges_fine is not None
      deps = () if dkv_tok is None else (dkv_tok,)
      if scatter_mode == "vec":
        dkv_acc = sc_scatter_add_det_vec(
            [dl_i],
            [keys_i],
            [chunk_meta.x_ranges_fine],
            dkv_acc,
            key_tile=scatter_key_tile,
            rows_per_desc=scatter_rows_per_desc,
            deps=deps,
            debug_checks=debug_checks,
        )
      else:
        dkv_acc = sc_scatter_add_det_inplace(
            [dl_i],
            [keys_i],
            [chunk_meta.x_ranges_fine],
            dkv_acc,
            key_tile=scatter_key_tile,
            rows_per_desc=scatter_rows_per_desc,
            load_slots=eff_load_slots,
            deps=deps,
            fence=True,
            debug_checks=debug_checks,
        )
      dkv_tok = dkv_acc[:1, :1]
      if inflight > 0:
        dkv_hist.append(dkv_tok)
    else:
      dkv_chunk = reduce_dl_xla(dl_i, keys_i, chunk_meta, s, d_tot)
      dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
      if inflight > 0:
        dkv_hist.append(dkv_acc[:1, :1])

  assert dq_full is not None and dkv_acc is not None
  if split:
    assert isinstance(dq_full, tuple)
    dq_out = dq_full[0].reshape(t, h, d_nope)
    dq_rope_out = dq_full[1].reshape(t, h, d_rope)
  else:
    assert not isinstance(dq_full, tuple)
    dq_out = dq_full.reshape(t, h, d_tot)
    dq_rope_out = None
  dk_nope = dkv_acc[:s, :d_nope].astype(k_nope.dtype)
  dk_rope = (
      None
      if k_rope is None
      else dkv_acc[:s, d_nope:d_tot].astype(k_rope.dtype)
  )
  dsinks = (
      sink_grad(attention_sinks, lse, delta)
      if attention_sinks is not None
      else None
  )
  return dq_out, dq_rope_out, dk_nope, dk_rope, dsinks
