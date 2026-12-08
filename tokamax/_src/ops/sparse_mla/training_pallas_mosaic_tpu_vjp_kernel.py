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
#   D_rope  RoPE key head dimension (multiple of 64 on TPU)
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


def _require(cond: bool, msg: str) -> None:
  if not cond:
    raise ValueError(msg)


def dl_row_width(d_nope: int, d_rope: int) -> int:
  """Returns 128-lane-aligned float32 partial-dL width for `(D_nope, D_rope)`."""
  _require(
      d_nope > 0 and d_rope > 0,
      f"Expected positive (d_nope, d_rope), got {(d_nope, d_rope)}.",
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


def _tie_kernel(
    # Inputs.
    idx_ref,  # [*] any  HBM aliased passthrough buffer
    dep_ref,  # [1] any  HBM 1-element dependency token
    # Outputs.
    out_ref,  # [*] any  HBM aliased to idx_ref
) -> None:
  del idx_ref, dep_ref, out_ref


def after(idx: jax.Array, dep: jax.Array) -> jax.Array:
  """Returns `idx` unchanged with a scheduling dependency on `dep`."""
  # On TPU, an empty aliased Mosaic custom call taking one statically indexed
  # element of `dep` prevents XLA from hoisting rotating gathers ahead of the
  # preceding consumer; off-TPU, falls back to `optimization_barrier`.
  token = dep[(0,) * dep.ndim].reshape(1)

  def _tie_tpu(i_arr: jax.Array, d_arr: jax.Array) -> jax.Array:
    return pl.pallas_call(
        _tie_kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct(i_arr.shape, i_arr.dtype),
        input_output_aliases={0: 0},
        name="sparse_mla_after_tie",
    )(i_arr, d_arr)

  def _tie_plain(i_arr: jax.Array, d_arr: jax.Array) -> jax.Array:
    return jax.lax.optimization_barrier((i_arr, d_arr))[0]

  return jax.lax.platform_dependent(
      idx, token, tpu=_tie_tpu, default=_tie_plain
  )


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
  pos = jax.vmap(lambda rr: jnp.searchsorted(rr, edges, side="left"))(
      flat_ukey
  ).astype(jnp.int32)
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
        dataclasses.replace(meta, x_keys=x_keys, x_ranges_fine=x_ranges_fine)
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
    dq_vmem_ref,     # [1, M, D_q] dq_dtype VMEM unified dQ or split dQ_nope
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
      rows_tile = rows_vmem_ref[pl.ds(j * sub, sub), :]
      bits_sub = bits_all[:, j * sub : (j + 1) * sub]
    lat = fwd_kernel.unpack_latent_tile(rows_tile, d_nope, d_rope)
    z = fwd_kernel.dot_nt(qf, lat)
    if sm_scale != 1.0:
      z = z * jnp.float32(sm_scale)
    bias = fwd_kernel.mask_bias(bits_sub, qb, sub)
    p = jnp.exp(fwd_kernel.add_bias(z, bias, heads) - lse)

    if t_vmem_ref is not None:
      teacher_sub = jnp.sum(
          (p * r_vmem_ref[0]).reshape(qb, heads, sub), axis=1
      ) * (1.0 / (heads + _KD_EPS))
      if subt == 1:
        t_vmem_ref[0] = teacher_sub
      else:
        t_vmem_ref[0, :, j * sub : (j + 1) * sub] = teacher_sub

    if lq_vmem_ref is not None:
      teacher_sub = jnp.sum(
          (p * r_vmem_ref[0]).reshape(qb, heads, sub), axis=1
      ) * (1.0 / (heads + _KD_EPS))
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
      logi = 1.0 / (1.0 + jnp.exp(-(mq - _LOG_KD_EPS)))
      dlq_tile = jnp.where(
          sel, -(g_vmem_ref[0:1, 0:1] * tv) * logi * bal, 0.0
      )
      if subt == 1:
        dlq_vmem_ref[0] = dlq_tile
      else:
        dlq_vmem_ref[0, :, j * sub : (j + 1) * sub] = dlq_tile

    dp = fwd_kernel.dot_nt(do, lat[:, :d_nope])
    ds = p * (dp - delta)
    if sm_scale != 1.0:
      ds = ds * jnp.float32(sm_scale)
    dsb = ds.astype(jnp.bfloat16)
    pb = p.astype(jnp.bfloat16)
    dq_acc = dq_acc + fwd_kernel.dot_nn(dsb, lat)
    dlq = _dot_tn(dsb, qf)
    dl_nope = dlq[:, :d_nope] + _dot_tn(pb, do)
    dl_rope = dlq[:, d_nope:]
    if dlw > d_tot:
      dl_tail = jnp.concatenate(
          [dl_rope, jnp.zeros((sub, dlw - d_tot), jnp.float32)], axis=1
      )
    else:
      dl_tail = dl_rope
    dl_full = jnp.concatenate([dl_nope, dl_tail], axis=1)
    if subt == 1:
      dl_vmem_ref[...] = dl_full
    else:
      dl_vmem_ref[pl.ds(j * sub, sub), :] = dl_full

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
    d_rope: int,
    q_rope: jax.Array | None = None,
    sm_scale: float = 1.0,
    subt: int = 2,
    dq_f32: bool = False,
    blocked: bool = False,
    blk_off: int = 0,
    prev: jax.Array | tuple[jax.Array, jax.Array] | None = None,
    dep: jax.Array | None = None,
    kd_ratio: jax.Array | None = None,
    kd_lq: jax.Array | None = None,
    kd_g: jax.Array | float | None = None,
    pass_staged: bool = False,
    stage_buffers: int = 2,
    vmem_limit_bytes: int | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[Any, ...]:
  """Runs TensorCore streaming SparseMLA backward on staged latent rows.

  Args:
    q: `[T, H, D_tot]` (unified) or `[T, H, D_nope]` (with `q_rope`), or
      blocked `[NB, QB * H, ...]` when `blocked=True`.
    staged: `[cap * SEG, W_pad]` uint32 packed latent rows in segment order.
    meta: `UnionMeta` for this query chunk.
    lse: Saved log-sum-exp `[T, H]` or blocked `[NB, QB * H, 1]`.
    delta: `rowsum(dO * O)` `[T, H]` or blocked `[NB, QB * H, 1]`.
    do: Output cotangent `[T, H, D_nope]` or blocked `[NB, QB * H, D_nope]`.
    d_nope: Latent KV / output head dimension.
    d_rope: RoPE key head dimension.
    q_rope: Optional split RoPE query `[T, H, D_rope]` or blocked.
    sm_scale: Logit scale factor.
    subt: Sub-tiles per segment (`1` or divisor of `seg // 128`).
    dq_f32: Emits float32 `dQ` instead of `q.dtype`.
    blocked: Inputs/outputs use block layout `[NB, QB * H, ...]`.
    blk_off: Block index offset inside `prev` when accumulating chunks.
    prev: Optional whole-layer `dQ` buffer aliased in place across chunks.
    dep: Optional unread HBM dependency token ordering in-place updates.
    kd_ratio: Optional `[NB, QB * H, 1]` `exp(lse - lse_ns)` for in-bwd KD.
    kd_lq: Optional `[cap, QB, SEG]` student `logq` for fused in-bwd KL.
    kd_g: Optional scalar KL loss cotangent (required with `kd_lq`).
    pass_staged: If True (`blocked=True`), aliases `staged` back last.
    stage_buffers: Pipeline buffer depth for staged latent blocks (`>= 2`).
    vmem_limit_bytes: Optional VMEM limit override.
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
      meta.num_parts == 1,
      f"bwd_staged requires meta.num_parts == 1, got {meta.num_parts}.",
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

  dq_dtype = jnp.float32 if dq_f32 else q.dtype
  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)
  seg3 = lambda s, ns, g: (s, 0, 0)
  mem = fwd_kernel.segment_mem(meta)
  if stage_buffers == 2:
    stage_spec = pl.BlockSpec((seg, w_pad), lambda s, ns, g: (s, 0))
  else:
    stage_spec = pl.BlockSpec(
        (seg, w_pad),
        lambda s, ns, g: (s, 0),
        pipeline_mode=pl.Buffered(stage_buffers),
    )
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
      jax.ShapeDtypeStruct((nb, m_rows, q_width), dq_dtype),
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
    out_shape.append(jax.ShapeDtypeStruct((nb, m_rows, d_rope), dq_dtype))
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
  )(
      meta.num_seg.reshape(1),
      meta.seg_group,
      staged,
      mem,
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
    d_rope: int,
    q_rope_blk: jax.Array | None = None,
    sm_scale: float = 1.0,
    blk_off: int = 0,
    vmem_limit_bytes: int | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> jax.Array:
  """Computes sparse KD teacher `[cap, QB, SEG]` f32; slices >= num_seg unset."""
  _require(
      meta.num_parts == 1,
      f"kd_teacher_staged requires meta.num_parts == 1, got {meta.num_parts}.",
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
  )(
      meta.num_seg.reshape(1),
      meta.seg_group,
      staged,
      fwd_kernel.segment_mem(meta),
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


def sc_scatter_add_det_inplace(
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rngs: Sequence[jax.Array],
    acc: jax.Array,
    *,
    key_tile: int = 2048,
    rows_per_desc: int = 16,
    nbuf: int = 2,
    deps: Sequence[jax.Array] = (),
    prefetch: bool = True,
    fence: bool = True,
    num_sc_cores: int | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Updates `acc [S_pad, DLW]` in place via deterministic SparseCore add-DMAs."""
  # With fence=True (default), issues a synchronous push-stream fence copy into
  # discard rows after each non-empty query block's add-DMA drain so each key's
  # partial rows land in exact (input, block) order across runs. Uses desc_rows
  # tail clamping so DMAs never read past n_rows.
  from jax.experimental.pallas import tpu_sc as plsc  # pylint: disable=g-import-not-at-top

  sc = pltpu.get_tpu_info().sparse_core
  if sc is None:
    raise NotImplementedError(
        "sc_scatter_add_det_inplace requires a TPU with SparseCore."
    )
  row_align, fence_rows = _sc_scatter_alignment()
  _require(bool(dls), "sc_scatter_add_det_inplace: dls must be non-empty.")
  _require(
      nbuf >= 1,
      f"sc_scatter_add_det_inplace: nbuf ({nbuf}) must be >= 1.",
  )
  _require(
      nbuf == 2 or not prefetch,
      "sc_scatter_add_det_inplace: prefetch requires nbuf == 2.",
  )
  fwd_kernel.require_scatter_rows(
      "sc_scatter_add_det_inplace", dls, keyss, rows_per_desc, align=row_align
  )
  n_in = len(dls)
  _require(
      len(rngs) == n_in,
      f"sc_scatter_add_det_inplace: len(rngs) ({len(rngs)}) != len(dls)"
      f" ({n_in}).",
  )
  d = dls[0].shape[1]
  _require(
      d > 0 and d % LANES == 0,
      f"sc_scatter_add_det_inplace: width ({d}) must be a positive multiple of"
      f" {LANES}.",
  )
  lanes, ncores, nsub = _sc_geometry(num_sc_cores)
  _require(
      key_tile > 0 and key_tile % nsub == 0,
      f"sc_scatter_add_det_inplace: key_tile ({key_tile}) must be a positive"
      f" multiple of nsub ({nsub}).",
  )
  sub_keys = key_tile // nsub
  s_pad = acc.shape[0]
  _require(
      s_pad % (key_tile * ncores) == 0
      and acc.shape[1] == d
      and acc.dtype == jnp.float32,
      f"sc_scatter_add_det_inplace: acc {acc.shape} {acc.dtype} must be f32"
      f" [k * {key_tile * ncores}, {d}].",
  )
  _require(
      all(r.shape[0] == s_pad // sub_keys + 1 for r in rngs),
      f"sc_scatter_add_det_inplace: expected {s_pad // sub_keys + 1} edges.",
  )
  num_tiles = s_pad // key_tile
  rpd = rows_per_desc
  _require(
      rpd % lanes == 0,
      f"sc_scatter_add_det_inplace: rows_per_desc ({rpd}) must be a multiple"
      f" of {lanes}.",
  )
  r_pad = fwd_kernel.align_up(max(r.shape[1] for r in rngs), lanes)
  r_buf = r_pad + lanes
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
  n_dep = len(deps)
  inp_rows = tuple(dl.shape[0] for dl in dls)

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

    def wfence(nch: jax.Array) -> None:
      if fence:

        @pl.when(nch > 0)
        def _():
          pltpu.sync_copy(
              fz[0], shared.at[pl.ds(key_tile, fence_rows), pl.ds(0, LANES)]
          )

    def sc_add(slot_b: Any) -> Any:
      return pltpu.make_async_copy(
          buf.at[slot_b], shared.at[lv.at[slot_b]], ssem.at[slot_b]
      )

    @pl.loop(0, num_tiles // ncores)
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

          def fill_lv(slot_b, r0, logical_start, lo, hi):
            win_lo = jnp.maximum(lo, logical_start)
            win_hi = jnp.minimum(hi, logical_start + rpd)
            for q_i in range(rpd // lanes):
              rid = r0 + q_i * lanes + jax.lax.iota(jnp.int32, lanes)
              live_r = (rid >= win_lo) & (rid < win_hi)
              key = iv[slot_b, pl.ds(q_i * lanes, lanes)]
              in_tile = live_r & (key >= k0) & (key < k0 + key_tile)
              lv[slot_b, pl.ds(q_i * lanes, lanes)] = jnp.where(
                  in_tile,
                  key - k0,
                  key_tile + jax.lax.iota(jnp.int32, lanes),
              )

          def seg_body(lo, hi, ld=ld, fill_lv=fill_lv, n_rows_i=n_rows_i):
            loa = (lo // row_align) * row_align
            nch = jnp.where(hi > lo, (hi - loa + rpd - 1) // rpd, 0)

            @pl.when(nch > 0)
            def _():
              r0_0, _ = fwd_kernel.desc_rows(
                  loa, 0, rpd, n_rows_i, align=row_align
              )
              for c_ in ld(r0_0, 0):
                c_.start()

            def ch_body(k, carry):
              slot_b = k % nbuf
              r0, logical_start = fwd_kernel.desc_rows(
                  loa, k, rpd, n_rows_i, align=row_align
              )
              for c_ in ld(r0, slot_b):
                c_.wait()
              fill_lv(slot_b, r0, logical_start, lo, hi)
              sc_add(slot_b).start(add=True)

              @pl.when(k + 1 < nch)
              def _():
                @pl.when(k + 1 >= nbuf)
                def _():
                  sc_add((k + 1) % nbuf).wait()

                r0_n, _ = fwd_kernel.desc_rows(
                    loa, k + 1, rpd, n_rows_i, align=row_align
                )
                for c_ in ld(r0_n, (k + 1) % nbuf):
                  c_.start()

              return carry

            jax.lax.fori_loop(0, nch, ch_body, 0)

            def drain(k, carry):
              sc_add(k % nbuf).wait()
              return carry

            jax.lax.fori_loop(jnp.maximum(nch - nbuf, 0), nch, drain, 0)
            wfence(nch)

          def range_pf(
              lo, hi, lo_n, hi_n, g, pend, ld=ld, fill_lv=fill_lv,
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
              fill_lv(slot_b, r0, logical_start, lo, hi)
              sc_add(slot_b).start(add=True)

              @pl.when(k + 1 < nch)
              def _():
                @pl.when(k + 1 >= 2)
                def _():
                  sc_add((g + k + 1) % 2).wait()

                r0_n, _ = fwd_kernel.desc_rows(
                    loa, k + 1, rpd, n_rows_i, align=row_align
                )
                for c_ in ld(r0_n, (g + k + 1) % 2):
                  c_.start()

              return carry

            jax.lax.fori_loop(0, nch, ch_body, 0)
            early = nxt & (nch >= 2)

            @pl.when(early)
            def _():
              sc_add((g + nch) % 2).wait()

            @pl.when(nxt)
            def _():
              r0_nxt, _ = fwd_kernel.desc_rows(
                  loa_n, 0, rpd, n_rows_i, align=row_align
              )
              for c_ in ld(r0_nxt, (g + nch) % 2):
                c_.start()

            def drain(k, carry):
              sc_add((g + k) % 2).wait()
              return carry

            start_d = jnp.maximum(nch - 2, 0) + jnp.where(early, 1, 0)
            jax.lax.fori_loop(start_d, nch, drain, 0)
            wfence(nch)
            return g + nch, nxt.astype(jnp.int32)

          if prefetch:

            def jb_body(jb, carry, range_pf=range_pf):
              g, pend = carry
              lov = bnd_s[0, 0, pl.ds(jb * lanes, lanes)]
              hiv = bnd_s[1, 0, pl.ds(jb * lanes, lanes)]
              lon = bnd_s[0, 0, pl.ds((jb + 1) * lanes, lanes)]
              hin = bnd_s[1, 0, pl.ds((jb + 1) * lanes, lanes)]
              for l_i in range(lanes):
                if l_i + 1 < lanes:
                  lo_n, hi_n = lov[l_i + 1], hiv[l_i + 1]
                else:
                  lo_n, hi_n = lon[0], hin[0]
                g, pend = range_pf(lov[l_i], hiv[l_i], lo_n, hi_n, g, pend)
              return g, pend

            jax.lax.fori_loop(
                0, r_pad // lanes, jb_body, (jnp.int32(0), jnp.int32(0))
            )
          else:

            @pl.loop(0, r_pad // lanes)
            def _(jb):
              lov = bnd_s[0, 0, pl.ds(jb * lanes, lanes)]
              hiv = bnd_s[1, 0, pl.ds(jb * lanes, lanes)]
              for l_i in range(lanes):
                seg_body(lov[l_i], hiv[l_i])  # pylint: disable=cell-var-from-loop

        pltpu.sync_copy(
            shared.at[pl.ds(my0, sub_keys)],
            acc_hbm.at[pl.ds(k0 + my0, sub_keys)],
        )

  acc_ref = jax.new_ref(acc)
  scratch: list[Any] = [
      pltpu.VMEM((2, 1, r_buf), jnp.int32),
      pltpu.VMEM((lanes,), jnp.int32),
      pltpu.VMEM((nbuf, rpd, d), jnp.float32),
      pltpu.VMEM((nbuf, rpd), jnp.int32),
      pltpu.VMEM((nbuf, rpd), jnp.int32),
      pltpu.VMEM_SHARED((key_tile + lanes, d), jnp.float32),
      pltpu.SemaphoreType.DMA((nbuf,)),
      pltpu.SemaphoreType.DMA((nbuf,)),
  ]
  if fence:
    scratch.append(pltpu.VMEM((fence_rows, LANES), jnp.float32))
  pl.kernel(
      kernel,
      out_type=(),
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=not debug_checks,
      ),
      scratch_types=scratch,
      name="sparse_mla_sc_scatter_add_det_inplace",
  )(bnd, flags, *keyss, *dls, *deps, acc_ref)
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
  from jax.experimental.pallas import tpu_sc as plsc  # pylint: disable=g-import-not-at-top

  sc = pltpu.get_tpu_info().sparse_core
  if sc is None:
    raise NotImplementedError(
        "sc_scatter_add_det_vec requires a TPU with SparseCore."
    )
  row_align, _ = _sc_scatter_alignment()
  _require(bool(dls), "sc_scatter_add_det_vec: dls must be non-empty.")
  fwd_kernel.require_scatter_rows(
      "sc_scatter_add_det_vec", dls, keyss, rows_per_desc, align=row_align
  )
  n_in = len(dls)
  _require(
      len(rngs) == n_in,
      f"sc_scatter_add_det_vec: len(rngs) ({len(rngs)}) != len(dls) ({n_in}).",
  )
  d = dls[0].shape[1]
  lanes, ncores, nsub = _sc_geometry(num_sc_cores)
  _require(
      key_tile > 0 and key_tile % nsub == 0,
      f"sc_scatter_add_det_vec: key_tile ({key_tile}) must be a positive"
      f" multiple of nsub ({nsub}).",
  )
  sub_keys = key_tile // nsub
  band = LANES
  rpd = rows_per_desc
  s_pad = acc.shape[0]
  _require(
      d % band == 0,
      f"sc_scatter_add_det_vec: width {d} must be a multiple of {band}.",
  )
  _require(
      rpd % lanes == 0,
      f"sc_scatter_add_det_vec: rows_per_desc ({rpd}) must be a multiple of"
      f" {lanes}.",
  )
  _require(
      s_pad % (key_tile * ncores) == 0
      and acc.shape[1] == d
      and acc.dtype == jnp.float32,
      f"sc_scatter_add_det_vec: acc {acc.shape} {acc.dtype} must be f32"
      f" [k * {key_tile * ncores}, {d}].",
  )
  _require(
      all(r.shape[0] == s_pad // sub_keys + 1 for r in rngs),
      f"sc_scatter_add_det_vec: expected {s_pad // sub_keys + 1} edges.",
  )
  num_tiles = s_pad // key_tile
  n_pass = d // band
  r_pad = fwd_kernel.align_up(max(r.shape[1] for r in rngs), lanes)
  r_buf = r_pad + 2 * lanes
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
  n_dep = len(deps)
  inp_rows = tuple(dl.shape[0] for dl in dls)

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

    @pl.loop(0, num_tiles // ncores)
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
                      iv.at[slot_b, pl.ds(0, rpd)],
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
                    accv[kk, pl.ds(c_off, lanes)] = (
                        accv[kk, pl.ds(c_off, lanes)]
                        + buf[slot_b, row, pl.ds(c_off, lanes)]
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
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=not debug_checks,
      ),
      scratch_types=[
          pltpu.VMEM((2, 1, r_buf), jnp.int32),
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((sub_keys, band), jnp.float32),
          pltpu.VMEM((2, rpd, band), jnp.float32),
          pltpu.VMEM((2, rpd + lanes), jnp.int32),
          pltpu.SemaphoreType.DMA((2, 2)),
      ],
      name="sparse_mla_sc_scatter_add_det_vec",
  )(bnd, flags, *keyss, *dls, *deps, acc_ref)
  return jax.freeze(acc_ref)


# -----------------------------------------------------------------------------
# End-to-end single-sequence backward orchestrator.
# -----------------------------------------------------------------------------


def sparse_mla_bwd_single(
    q: jax.Array,
    k_nope: jax.Array,
    k_rope: jax.Array,
    topk_indices: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    *,
    q_rope: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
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
    inflight: int = 2,
    use_gather_slots: bool = False,
    use_bitonic_meta: bool = False,
    use_sparse_core: bool | None = None,
    vmem_limit_bytes: int | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[
    jax.Array,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array | None,
]:
  """Computes SparseMLA backward gradients (float32 dsinks) for one sequence."""
  # cap=None uses exact worst-case segment capacity (overflow-free); explicit
  # cap truncates tail segments on overflow and raises only under checkify.
  # dsinks is kept in float32 (or None) so batched callers accumulate in
  # float32 before casting. Setting use_bitonic_meta=True opts into the Pallas
  # bitonic merge kernel when qb * K >= 1024 and both qb and K are powers of 2,
  # which requires each query's topk_indices row to be pre-sorted ascending
  # with invalid tail.
  _require(
      scatter_mode in ("fence", "vec"),
      f"Unsupported scatter_mode: {scatter_mode!r}. Expected 'fence' or 'vec'.",
  )
  t, h, _ = q.shape
  s, d_nope = k_nope.shape
  d_rope = k_rope.shape[1]
  d_tot = d_nope + d_rope
  dlw = dl_row_width(d_nope, d_rope)
  use_sc = (
      fwd_kernel.has_sparse_core()
      if use_sparse_core is None
      else use_sparse_core
  )
  metas, overflow, max_needed = fwd_kernel.build_chunk_metas_fwd(
      topk_indices,
      s,
      qb=qb,
      seg=seg,
      num_chunks=num_chunks,
      cap=cap,
      keep_every_block=True,
      use_bitonic=use_bitonic_meta,
      interpret=interpret,
  )
  if cap is not None:
    checkify.debug_check(
        ~jnp.any(overflow),
        f"sparse_mla_bwd_single segment capacity overflow: cap={cap},"
        " max_needed={}",
        max_needed,
    )
  if use_sc:
    metas = attach_bwd_meta(metas, s, key_tile=scatter_key_tile)

  packed_lat = fwd_kernel.pack_latent_padded(k_nope, k_rope)
  nb = t // qb
  nb_c = nb // num_chunks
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
  delta_blk = delta.reshape(nb, m_rows, 1)

  # Rotating gather slots are valid when inflight > 0 and chunks reuse slots.
  stage_slots = bool(
      use_gather_slots and inflight > 0 and len(metas) > inflight
  )
  free_stage: dict[int, jax.Array] = {}

  dq_full: jax.Array | tuple[jax.Array, jax.Array] | None = None
  dq_tok: jax.Array | None = None
  dq_hist: list[jax.Array] = []
  dkv_acc: jax.Array | None = None
  dkv_tok: jax.Array | None = None
  dkv_hist: list[jax.Array] = []

  if use_sc:
    _, ncores, _ = _sc_geometry()
    s_pad = fwd_kernel.align_up(s, scatter_key_tile * ncores)
    dkv_acc = jnp.zeros((s_pad, dlw), dtype=jnp.float32)

  for ci, meta in enumerate(metas):
    rows_idx = fwd_kernel.staged_indices(meta, s)
    if not stage_slots and inflight > 0 and ci >= inflight:
      rows_idx = after(rows_idx, dq_hist[ci - inflight])
    if inflight > 0 and ci >= inflight + 1:
      rows_idx = after(rows_idx, dkv_hist[ci - inflight - 1])
    slot = (
        free_stage.pop(ci - inflight)
        if stage_slots and ci >= inflight
        else None
    )
    if slot is not None and not use_sc:
      rows_idx = after(rows_idx, slot)
    staged = fwd_kernel.stage_latent_rows(
        packed_lat,
        rows_idx,
        meta.num_seg * seg,
        gather_chunk=gather_chunk,
        gather_streams=gather_streams,
        out=slot,
        use_sparse_core=use_sparse_core,
        debug_checks=debug_checks,
    )
    bwd_res = bwd_staged(
        q_blk,
        staged,
        meta,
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
    dq_hist.append(dq_tok_i)

    keys_i = scatter_rows(meta, s)
    if use_sc:
      assert dkv_acc is not None and meta.x_ranges_fine is not None
      deps = () if dkv_tok is None else (dkv_tok,)
      if scatter_mode == "vec":
        dkv_acc = sc_scatter_add_det_vec(
            [dl_i],
            [keys_i],
            [meta.x_ranges_fine],
            dkv_acc,
            key_tile=scatter_key_tile,
            rows_per_desc=scatter_rows_per_desc,
            deps=deps,
            debug_checks=debug_checks,
        )
      elif scatter_mode == "fence":
        dkv_acc = sc_scatter_add_det_inplace(
            [dl_i],
            [keys_i],
            [meta.x_ranges_fine],
            dkv_acc,
            key_tile=scatter_key_tile,
            rows_per_desc=scatter_rows_per_desc,
            deps=deps,
            prefetch=True,
            fence=True,
            debug_checks=debug_checks,
        )
      else:
        raise ValueError(
            f"Unsupported scatter_mode: {scatter_mode!r}. Expected 'fence' or"
            " 'vec'."
        )
      dkv_tok = dkv_acc[:1, :1]
      dkv_hist.append(dkv_tok)
    else:
      dkv_chunk = reduce_dl_xla(dl_i, keys_i, meta, s, d_tot)
      dkv_acc = dkv_chunk if dkv_acc is None else (dkv_acc + dkv_chunk)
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
  dk_rope = dkv_acc[:s, d_nope:d_tot].astype(k_rope.dtype)
  dsinks = (
      sink_grad(attention_sinks, lse, delta)
      if attention_sinks is not None
      else None
  )
  return dq_out, dq_rope_out, dk_nope, dk_rope, dsinks
