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
"""Pallas Mosaic GPU (Hopper SM90) backward kernels for RWKV-7."""

# Dimensions.
#   B      batch size
#   T      sequence length (nc * tt)
#   H      number of attention heads
#   K      key head dimension (HEAD_DIM = 64)
#   V      value head dimension (HEAD_DIM = 64)
#   tt     sequence chunk tile extent (CHUNK_LEN = 64)
#   nc     grid extent over T: nc = T // tt
#
# Architecture overview:
#   Exact analytical reverse-mode pass for pallas_mosaic_gpu_kernel_sm90.py
#   with fixed tile dimensions CHUNK_LEN = 64 and HEAD_DIM = K = V = 64.
#   Runs three stages in reverse order:
#   - K2 backward: propagates inter-chunk state cotangent ds_next backwards
#     (grid (B, H)); in bf16 mode with B*H >= 32 uses a fused kernel, else
#     split scan + chunk-parallel local contraction (grid (B, H, nc)).
#   - K1 backward (_run_k1_intra_bwd_kernel_*): backpropagates through the
#     intra-chunk WY solve and Gram matrices using saved (inv, wp_raw, u0_raw).
#   - K0 backward (_run_k0_bwd_bk_kernel + _run_k0_bwd_raw_kernel, grid
#     (B, H, nc)): recomputes prefix log-decay c and c_mid, combines cotangents
#     for (db, dk, dr, da, dv), and accumulates dgk via upper-triangular split
#     bf16 WGMMA suffix sum.

from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_gpu_kernel_sm90 as fwd_lib

# pylint: disable=invalid-name

Array = jax.Array
_F32 = jnp.float32
_BF16 = jnp.bfloat16
_CHUNK_LEN = fwd_lib.CHUNK_LEN
_HEAD_DIM = fwd_lib.HEAD_DIM
_K2_BWD_FUSED_MIN_CTAS = 32


def _wgmma_bwd_phase_a(ds_smem: Any, bt_smem: Any) -> Array:
  def _scope(dut_acc):
    plgpu.wgmma(dut_acc, ds_smem, bt_smem.transpose((1, 0)))
    return dut_acc[...]

  return pl.run_scoped(_scope, plgpu.ACC((_HEAD_DIM, _CHUNK_LEN), _F32))


def _wgmma_bwd_phase_b_f32(
    ds_next: Array,
    d_smem: Any,
    m_smem: Any,
    dut_smem: Any,
    wpt_smem: Any,
    dyt_smem: Any,
    qot_smem: Any,
) -> Array:
  """Updates the reverse state cotangent with chunk decay and WGMMA terms."""
  d = plgpu.load(d_smem, layout=plgpu.Layout.WGMMA.reduce(0))
  d_bcast = lax.broadcast_in_dim(d, (_HEAD_DIM, _HEAD_DIM), [1])
  ds_decayed = ds_next * d_bcast
  d_s_mid = fwd_lib.wgmma_nt_pair(
      dut_smem, wpt_smem, dyt_smem, qot_smem, _HEAD_DIM
  )
  m = plgpu.load(m_smem, layout=plgpu.Layout.WGMMA.reduce(0))
  m_bcast = lax.broadcast_in_dim(m, (_HEAD_DIM, _HEAD_DIM), [1])
  return ds_decayed + d_s_mid * m_bcast


def _run_k2_bwd_kernel_f32(
    wp: Array,
    qo: Array,
    b_tail: Array,
    s0_decay: Array,
    s0_mid_decay: Array,
    dy: Array,
    d_final: Array,
    *,
    approx_math: bool = False,
) -> tuple[Array, Array, Array]:
  """Pipelined fp32 TF32 K2 reverse state-cotangent scan over `grid=(B, H)`."""
  bsz, heads, num_chunks, chunk_len, head_dim = b_tail.shape
  dy_is_bf16 = jnp.dtype(dy.dtype) == jnp.dtype(_BF16)

  def _tile_smem():
    return plgpu.SMEM(
        (chunk_len, head_dim), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS
    )

  scratch_types: dict[str, Any] = dict(
      ds_smem=_tile_smem(),
      eye_smem=_tile_smem(),
      dut_smem=_tile_smem(),
      wpt_smem=_tile_smem(),
      qot_smem=_tile_smem(),
      dyt_smem=_tile_smem(),
      d_smem=plgpu.SMEM((head_dim,), _F32),
      m_smem=plgpu.SMEM((head_dim,), _F32),
      bar_init=plgpu.Barrier(num_arrivals=1),
      bar_a=plgpu.Barrier(num_arrivals=1),
      bar_b1=plgpu.Barrier(num_arrivals=4),
      bar_b2=plgpu.Barrier(num_arrivals=1),
  )
  if dy_is_bf16:
    scratch_types["dy_bf16_smem"] = fwd_lib.io_tile(_BF16)

  out_type = (
      jax.ShapeDtypeStruct((bsz, heads, num_chunks, head_dim, head_dim), _F32),
      jax.ShapeDtypeStruct((bsz, heads, num_chunks, head_dim, chunk_len), _F32),
      jax.ShapeDtypeStruct((bsz, heads, head_dim, head_dim), _F32),
  )

  def _kernel_body(
      # Inputs.
      wp_g,  # [B, H, nc, tt, K] f32
      qo_g,  # [B, H, nc, tt, K] f32
      bt_g,  # [B, H, nc, tt, K] f32
      d_g,  # [B, H, nc, K] f32
      m_g,  # [B, H, nc, K] f32
      dy_g,  # [B, T, H, V] f32/bf16
      dfinal_g,  # [B, H, V, K] f32
      # Outputs.
      ds_next_g,  # [B, H, nc, V, K] f32
      dut_g,  # [B, H, nc, V, tt] f32
      dinit_g,  # [B, H, V, K] f32
      # Scratch.
      **s,
  ):
    ds_smem = s["ds_smem"]
    eye_smem = s["eye_smem"]
    dut_smem = s["dut_smem"]
    wpt_smem = s["wpt_smem"]
    qot_smem = s["qot_smem"]
    dyt_smem = s["dyt_smem"]
    d_smem, m_smem = s["d_smem"], s["m_smem"]
    bar_init = s["bar_init"]
    bar_a, bar_b1, bar_b2 = s["bar_a"], s["bar_b1"], s["bar_b2"]
    dy_in_smem = s["dy_bf16_smem"] if dy_is_bf16 else dyt_smem
    b = lax.axis_index("b")
    h = lax.axis_index("h")

    def _issue_tma_a(c):
      plgpu.copy_gmem_to_smem(bt_g.at[b, h, c], wpt_smem, bar_a)

    def _issue_tma_b1(c):
      plgpu.copy_gmem_to_smem(qo_g.at[b, h, c], qot_smem, bar_b1)
      plgpu.copy_gmem_to_smem(
          dy_g.at[b, pl.ds(c * chunk_len, chunk_len), h], dy_in_smem, bar_b1
      )
      plgpu.copy_gmem_to_smem(d_g.at[b, h, c], d_smem, bar_b1)
      plgpu.copy_gmem_to_smem(m_g.at[b, h, c], m_smem, bar_b1)

    def _issue_tma_b2(c):
      plgpu.copy_gmem_to_smem(wp_g.at[b, h, c], wpt_smem, bar_b2)

    plgpu.copy_gmem_to_smem(dfinal_g.at[b, h], ds_smem, bar_init)
    if num_chunks > 0:
      _issue_tma_a(num_chunks - 1)
    fwd_lib.store_eye(eye_smem, chunk_len, head_dim)
    plgpu.commit_smem()
    plgpu.barrier_wait(bar_init)
    ds_init = plgpu.load(ds_smem, layout=plgpu.Layout.WGMMA)

    def _step(step, ds_next):
      c = num_chunks - 1 - step
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.store(ds_smem, ds_next)
      plgpu.commit_smem()
      _issue_tma_b1(c)
      plgpu.copy_smem_to_gmem(
          ds_smem, ds_next_g.at[b, h, c], commit_group=False
      )

      plgpu.barrier_wait(bar_a)
      dut = _wgmma_bwd_phase_a(ds_smem, wpt_smem)
      plgpu.commit_smem()
      _issue_tma_b2(c)

      plgpu.store(dut_smem, dut)
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(dut_smem, dut_g.at[b, h, c], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

      plgpu.barrier_wait(bar_b1)
      plgpu.store(qot_smem, fwd_lib.wgmma_nt(eye_smem, qot_smem, chunk_len))
      if dy_is_bf16:
        plgpu.store(dyt_smem, fwd_lib.load_f32(dy_in_smem))
        plgpu.commit_smem()
      plgpu.store(dyt_smem, fwd_lib.wgmma_nt(eye_smem, dyt_smem, chunk_len))
      plgpu.barrier_wait(bar_b2)
      plgpu.store(wpt_smem, fwd_lib.wgmma_nt(eye_smem, wpt_smem, chunk_len))
      plgpu.commit_smem()
      ds_prev = _wgmma_bwd_phase_b_f32(
          ds_next, d_smem, m_smem, dut_smem, wpt_smem, dyt_smem, qot_smem
      )
      plgpu.commit_smem()

      @pl.when(step + 1 < num_chunks)
      def _prefetch_prev_a():
        _issue_tma_a(c - 1)

      return ds_prev

    d_init = lax.fori_loop(0, num_chunks, _step, ds_init)
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.store(ds_smem, d_init)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(ds_smem, dinit_g.at[b, h])
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads),
      grid_names=("b", "h"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name="rwkv7_k2_bwd_sm90",
  )
  return compiled(wp, qo, b_tail, s0_decay, s0_mid_decay, dy, d_final)


def _run_k2_bwd_local_kernel_f32(
    wp: Array,
    u0: Array,
    kt: Array,
    v: Array,
    s: Array,
    s0_mid_decay: Array,
    dy: Array,
    ds: Array,
    dut: Array,
    *,
    approx_math: bool = False,
) -> tuple[Array, ...]:
  """Fused fp32 TF32 K2 local backward contractions over `grid=(B, H, NC)`."""
  bsz, heads, nc, ll, n = wp.shape
  dy_is_bf16 = jnp.dtype(dy.dtype) == jnp.dtype(_BF16)
  smem_tile = plgpu.SMEM((ll, n), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS)
  scratch_types: dict[str, Any] = dict(
      s0=smem_tile,
      s1=smem_tile,
      s2=smem_tile,
      s3=smem_tile,
      s4=smem_tile,
      s5=smem_tile,
      d_smem=plgpu.SMEM((n,), _F32),
      m_smem=plgpu.SMEM((n,), _F32),
      bar_a=plgpu.Barrier(num_arrivals=7),
      bar_b=plgpu.Barrier(num_arrivals=2),
  )
  if dy_is_bf16:
    scratch_types["dy_bf16_smem"] = fwd_lib.io_tile(_BF16)
  c_struct = jax.ShapeDtypeStruct((bsz, heads, nc, ll, n), _F32)
  out_type = (
      c_struct,
      c_struct,
      c_struct,
      c_struct,
      c_struct,
      c_struct,
      jax.ShapeDtypeStruct((bsz, heads, nc, n), _F32),
      c_struct,
  )

  def _kernel_body(*refs, **sc):
    (
        wp_g,
        u0_g,
        kt_g,
        v_g,
        s_g,
        m_g,
        dy_g,
        ds_g,
        dut_g,
        du_g,
        dwp_g,
        dqo_g,
        dbt_g,
        dkt_g,
        dv_g,
        ds0_g,
        dyf_g,
    ) = refs
    s0, s1, s2 = sc["s0"], sc["s1"], sc["s2"]
    s3, s4, s5 = sc["s3"], sc["s4"], sc["s5"]
    d_smem, m_smem = sc["d_smem"], sc["m_smem"]
    bar_a, bar_b = sc["bar_a"], sc["bar_b"]
    dy_in_smem = sc["dy_bf16_smem"] if dy_is_bf16 else s1

    bi = lax.axis_index("b")
    hi = lax.axis_index("h")
    ci = lax.axis_index("c")
    plgpu.copy_gmem_to_smem(s_g.at[bi, hi, ci], s0, bar_a)
    plgpu.copy_gmem_to_smem(ds_g.at[bi, hi, ci], s1, bar_a)
    plgpu.copy_gmem_to_smem(wp_g.at[bi, hi, ci], s2, bar_a)
    plgpu.copy_gmem_to_smem(u0_g.at[bi, hi, ci], s3, bar_a)
    plgpu.copy_gmem_to_smem(kt_g.at[bi, hi, ci], s4, bar_a)
    plgpu.copy_gmem_to_smem(v_g.at[bi, hi, ci], s5, bar_a)
    plgpu.copy_gmem_to_smem(m_g.at[bi, hi, ci], m_smem, bar_a)
    plgpu.barrier_wait(bar_a)

    s_reg = plgpu.load(s0, layout=plgpu.Layout.WGMMA)
    ds_reg = plgpu.load(s1, layout=plgpu.Layout.WGMMA)
    d_smem[...] = jnp.sum(s_reg * ds_reg, axis=0)
    m_vec = plgpu.load(m_smem, layout=plgpu.Layout.WGMMA.reduce(0))
    plgpu.store(s0, s_reg * lax.broadcast_in_dim(m_vec, (ll, n), [1]))
    del m_vec
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(d_smem, ds0_g.at[bi, hi, ci], commit_group=False)

    u0_reg = plgpu.load(s3, layout=plgpu.Layout.WGMMA)
    u = fwd_lib.wgmma_nt_acc(u0_reg, s2, s0)
    plgpu.commit_smem()
    plgpu.store(s3, u)
    fwd_lib.store_eye(s2, ll, n)
    dv = fwd_lib.wgmma_nt(s4, s1, ll)
    plgpu.store(s4, dv)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s4, dv_g.at[bi, hi, ci], commit_group=False)
    plgpu.commit_smem_to_gmem_group()
    st = fwd_lib.wgmma_nt(s2, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s0, st)
    dst = fwd_lib.wgmma_nt(s2, s1, ll)
    plgpu.commit_smem()
    plgpu.store(s1, dst)
    plgpu.commit_smem()

    db_tail = fwd_lib.wgmma_nt(s3, s1, ll)
    plgpu.commit_smem()
    plgpu.store(s3, db_tail)
    dk_tail = fwd_lib.wgmma_nt(s5, s1, ll)
    plgpu.commit_smem()
    plgpu.store(s5, dk_tail)
    plgpu.commit_smem()

    plgpu.copy_gmem_to_smem(
        dy_g.at[bi, pl.ds(ci * ll, ll), hi], dy_in_smem, bar_b
    )
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.copy_gmem_to_smem(dut_g.at[bi, hi, ci], s4, bar_b)
    plgpu.copy_smem_to_gmem(s3, dbt_g.at[bi, hi, ci], commit_group=False)
    plgpu.copy_smem_to_gmem(s5, dkt_g.at[bi, hi, ci], commit_group=False)

    plgpu.barrier_wait(bar_b)
    if dy_is_bf16:
      plgpu.store(s1, fwd_lib.load_f32(dy_in_smem))
    du = fwd_lib.wgmma_nt(s2, s4, ll)
    plgpu.commit_smem()
    plgpu.store(s2, du)
    plgpu.copy_smem_to_gmem(s1, dyf_g.at[bi, hi, ci], commit_group=False)
    dq_out = fwd_lib.wgmma_nt(s1, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s4, dq_out)
    dw_prime = fwd_lib.wgmma_nt(s2, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s0, dw_prime)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s2, du_g.at[bi, hi, ci], commit_group=False)
    plgpu.copy_smem_to_gmem(s4, dqo_g.at[bi, hi, ci], commit_group=False)
    plgpu.copy_smem_to_gmem(s0, dwp_g.at[bi, hi, ci], commit_group=False)
    plgpu.commit_smem_to_gmem_group()
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads, nc),
      grid_names=("b", "h", "c"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name="rwkv7_k2_bwd_local_sm90",
  )
  return compiled(wp, u0, kt, v, s, s0_mid_decay, dy, ds, dut)


def _run_k2_bwd_fused_kernel_bf16(
    wp: Array,
    u0: Array,
    qo: Array,
    bt: Array,
    kt: Array,
    v: Array,
    d: Array,
    m: Array,
    s_states: Array,
    dy: Array,
    d_final: Array,
    *,
    approx_math: bool = False,
) -> tuple[Array, ...]:
  """Native bf16 WGMMA fused K2 backward kernel over `grid=(B, H)`."""
  bsz, heads, num_chunks, chunk_len, head_dim = wp.shape
  f32_tile = plgpu.SMEM(
      (chunk_len, head_dim), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS
  )
  bf_tile = plgpu.SMEM(
      (chunk_len, head_dim), _BF16, transforms=fwd_lib.BF16_TILE_TRANSFORMS
  )
  scratch_types: dict[str, Any] = dict(
      s_f32=f32_tile,
      b0=bf_tile,
      b1=bf_tile,
      b2=bf_tile,
      b3=bf_tile,
      b4=bf_tile,
      b5=bf_tile,
      b6=bf_tile,
      d_smem=plgpu.SMEM((head_dim,), _F32),
      m_smem=plgpu.SMEM((head_dim,), _F32),
      ds0_smem=plgpu.SMEM((head_dim,), _F32),
      bar_init=plgpu.Barrier(num_arrivals=1),
      bar_w1=plgpu.Barrier(num_arrivals=8),
      bar_w2=plgpu.Barrier(num_arrivals=2),
  )
  bf_struct = jax.ShapeDtypeStruct(
      (bsz, heads, num_chunks, chunk_len, head_dim), _BF16
  )
  out_type = (
      bf_struct,
      bf_struct,
      bf_struct,
      bf_struct,
      bf_struct,
      bf_struct,
      jax.ShapeDtypeStruct((bsz, heads, num_chunks, head_dim), _F32),
      jax.ShapeDtypeStruct((bsz, heads, head_dim, head_dim), _F32),
  )

  def _kernel_body(*refs, **sc):
    (
        wp_g,
        u0_g,
        qo_g,
        bt_g,
        kt_g,
        v_g,
        d_g,
        m_g,
        s_g,
        dy_g,
        dfinal_g,
        du_g,
        dwp_g,
        dqo_g,
        dbt_g,
        dkt_g,
        dv_g,
        ds0_g,
        dinit_g,
    ) = refs
    s_f32 = sc["s_f32"]
    b0, b1, b2, b3 = sc["b0"], sc["b1"], sc["b2"], sc["b3"]
    b4, b5, b6 = sc["b4"], sc["b5"], sc["b6"]
    d_smem, m_smem, ds0_smem = sc["d_smem"], sc["m_smem"], sc["ds0_smem"]
    bar_init, bar_w1, bar_w2 = sc["bar_init"], sc["bar_w1"], sc["bar_w2"]
    b = lax.axis_index("b")
    h = lax.axis_index("h")

    plgpu.copy_gmem_to_smem(dfinal_g.at[b, h], s_f32, bar_init)
    plgpu.barrier_wait(bar_init)
    ds_init = plgpu.load(s_f32, layout=plgpu.Layout.WGMMA)

    def _step(step, ds_next):
      c = num_chunks - 1 - step
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.store(b0, ds_next.astype(_BF16))
      plgpu.commit_smem()

      plgpu.copy_gmem_to_smem(bt_g.at[b, h, c], b1, bar_w1)
      plgpu.copy_gmem_to_smem(kt_g.at[b, h, c], b2, bar_w1)
      plgpu.copy_gmem_to_smem(u0_g.at[b, h, c], b3, bar_w1)
      plgpu.copy_gmem_to_smem(wp_g.at[b, h, c], b4, bar_w1)
      plgpu.copy_gmem_to_smem(v_g.at[b, h, c], b5, bar_w1)
      plgpu.copy_gmem_to_smem(s_g.at[b, h, c], b6, bar_w1)
      plgpu.copy_gmem_to_smem(d_g.at[b, h, c], d_smem, bar_w1)
      plgpu.copy_gmem_to_smem(m_g.at[b, h, c], m_smem, bar_w1)
      plgpu.barrier_wait(bar_w1)

      s_unshifted = fwd_lib.load_f32(b6)
      ds0_smem[...] = jnp.sum(s_unshifted * ds_next, axis=0)
      m_vec = plgpu.load(m_smem, layout=plgpu.Layout.WGMMA.reduce(0))
      s_mid = s_unshifted * lax.broadcast_in_dim(
          m_vec, (head_dim, head_dim), [1]
      )
      del s_unshifted, m_vec
      plgpu.store(b6, s_mid.astype(_BF16))
      del s_mid
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(ds0_smem, ds0_g.at[b, h, c], commit_group=False)

      dv = fwd_lib.wgmma_nt(b2, b0, chunk_len)
      plgpu.store(b2, dv.astype(_BF16))
      del dv
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(b2, dv_g.at[b, h, c], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

      du = fwd_lib.wgmma_nt(b1, b0, chunk_len)
      plgpu.store(b1, du.astype(_BF16))
      del du
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(b1, du_g.at[b, h, c], commit_group=False)

      d_vec = plgpu.load(d_smem, layout=plgpu.Layout.WGMMA.reduce(0))
      ds_decayed = ds_next * lax.broadcast_in_dim(
          d_vec, (head_dim, head_dim), [1]
      )
      del d_vec, ds_next
      plgpu.store(s_f32, ds_decayed)
      del ds_decayed
      d_s_mid_1 = fwd_lib.wgmma_tn(b1, b4, chunk_len)

      u = fwd_lib.wgmma_nt_acc(fwd_lib.load_f32(b3), b4, b6)
      plgpu.store(b3, u.astype(_BF16))
      del u
      plgpu.commit_smem()

      db_tail = fwd_lib.wgmma_nn(b3, b0, chunk_len)
      plgpu.store(b3, db_tail.astype(_BF16))
      del db_tail
      dk_tail = fwd_lib.wgmma_nn(b5, b0, chunk_len)
      plgpu.store(b5, dk_tail.astype(_BF16))
      del dk_tail
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(b3, dbt_g.at[b, h, c], commit_group=False)
      plgpu.copy_smem_to_gmem(b5, dkt_g.at[b, h, c], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

      plgpu.wait_smem_to_gmem(1, wait_read_only=True)
      plgpu.copy_gmem_to_smem(qo_g.at[b, h, c], b0, bar_w2)
      plgpu.copy_gmem_to_smem(
          dy_g.at[b, pl.ds(c * chunk_len, chunk_len), h], b2, bar_w2
      )

      dw_prime = fwd_lib.wgmma_nn(b1, b6, chunk_len)
      plgpu.store(b4, dw_prime.astype(_BF16))
      del dw_prime
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(b4, dwp_g.at[b, h, c], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

      plgpu.barrier_wait(bar_w2)
      dq_out = fwd_lib.wgmma_nn(b2, b6, chunk_len)
      plgpu.wait_smem_to_gmem(1, wait_read_only=True)
      plgpu.store(b3, dq_out.astype(_BF16))
      del dq_out
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(b3, dqo_g.at[b, h, c], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

      d_s_mid = fwd_lib.wgmma_tn_acc(d_s_mid_1, b2, b0)
      del d_s_mid_1
      m_vec2 = plgpu.load(m_smem, layout=plgpu.Layout.WGMMA.reduce(0))
      ds_prev = plgpu.load(
          s_f32, layout=plgpu.Layout.WGMMA
      ) + d_s_mid * lax.broadcast_in_dim(m_vec2, (head_dim, head_dim), [1])
      del d_s_mid, m_vec2
      return ds_prev

    d_init = lax.fori_loop(0, num_chunks, _step, ds_init)
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.store(s_f32, d_init)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s_f32, dinit_g.at[b, h])
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads),
      grid_names=("b", "h"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name="rwkv7_k2_bwd_fused_bf16_sm90",
  )
  return compiled(wp, u0, qo, bt, kt, v, d, m, s_states, dy, d_final)


def _run_k2_bwd_kernel_bf16(
    wp: Array,
    qo: Array,
    b_tail: Array,
    s0_decay: Array,
    s0_mid_decay: Array,
    dy: Array,
    d_final: Array,
    *,
    approx_math: bool = False,
) -> tuple[Array, Array, Array]:
  """Native bf16 WGMMA K2 reverse scan over `grid=(B, H)`."""
  bsz, heads, num_chunks, chunk_len, head_dim = b_tail.shape
  f32_tile = plgpu.SMEM(
      (chunk_len, head_dim), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS
  )
  bf_tile = plgpu.SMEM(
      (chunk_len, head_dim), _BF16, transforms=fwd_lib.BF16_TILE_TRANSFORMS
  )
  scratch_types: dict[str, Any] = dict(
      ds_smem=f32_tile,
      ds_bf=bf_tile,
      du_bf=bf_tile,
      bt_bf=bf_tile,
      wp_bf=bf_tile,
      qo_bf=bf_tile,
      dy_bf=bf_tile,
      d_smem=plgpu.SMEM((head_dim,), _F32),
      m_smem=plgpu.SMEM((head_dim,), _F32),
      bar_init=plgpu.Barrier(num_arrivals=1),
      bar_a=plgpu.Barrier(num_arrivals=1),
      bar_b=plgpu.Barrier(num_arrivals=5),
  )
  out_type = (
      jax.ShapeDtypeStruct((bsz, heads, num_chunks, head_dim, head_dim), _F32),
      jax.ShapeDtypeStruct(
          (bsz, heads, num_chunks, chunk_len, head_dim), _BF16
      ),
      jax.ShapeDtypeStruct((bsz, heads, head_dim, head_dim), _F32),
  )

  def _kernel_body(
      # Inputs.
      wp_g,  # [B, H, nc, tt, K] bf16
      qo_g,  # [B, H, nc, tt, K] bf16
      bt_g,  # [B, H, nc, tt, K] bf16
      d_g,  # [B, H, nc, K] f32
      m_g,  # [B, H, nc, K] f32
      dy_g,  # [B, T, H, V] bf16
      dfinal_g,  # [B, H, V, K] f32
      # Outputs.
      ds_next_g,  # [B, H, nc, V, K] f32
      du_g,  # [B, H, nc, tt, V] bf16
      dinit_g,  # [B, H, V, K] f32
      # Scratch.
      **s,
  ):
    ds_smem, ds_bf, du_bf = s["ds_smem"], s["ds_bf"], s["du_bf"]
    bt_bf, wp_bf, qo_bf, dy_bf = s["bt_bf"], s["wp_bf"], s["qo_bf"], s["dy_bf"]
    d_smem, m_smem = s["d_smem"], s["m_smem"]
    bar_init, bar_a, bar_b = s["bar_init"], s["bar_a"], s["bar_b"]
    b = lax.axis_index("b")
    h = lax.axis_index("h")

    def _issue_tma_a(c):
      plgpu.copy_gmem_to_smem(bt_g.at[b, h, c], bt_bf, bar_a)

    def _issue_tma_b(c):
      plgpu.copy_gmem_to_smem(wp_g.at[b, h, c], wp_bf, bar_b)
      plgpu.copy_gmem_to_smem(qo_g.at[b, h, c], qo_bf, bar_b)
      plgpu.copy_gmem_to_smem(
          dy_g.at[b, pl.ds(c * chunk_len, chunk_len), h], dy_bf, bar_b
      )
      plgpu.copy_gmem_to_smem(d_g.at[b, h, c], d_smem, bar_b)
      plgpu.copy_gmem_to_smem(m_g.at[b, h, c], m_smem, bar_b)

    plgpu.copy_gmem_to_smem(dfinal_g.at[b, h], ds_smem, bar_init)
    if num_chunks > 0:
      _issue_tma_a(num_chunks - 1)
    plgpu.barrier_wait(bar_init)
    ds_init = plgpu.load(ds_smem, layout=plgpu.Layout.WGMMA)

    def _step(step, ds_next):
      c = num_chunks - 1 - step
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.store(ds_smem, ds_next)
      plgpu.store(ds_bf, ds_next.astype(_BF16))
      plgpu.commit_smem()
      _issue_tma_b(c)
      plgpu.copy_smem_to_gmem(
          ds_smem, ds_next_g.at[b, h, c], commit_group=False
      )

      plgpu.barrier_wait(bar_a)
      du = fwd_lib.wgmma_nt(bt_bf, ds_bf, chunk_len)
      plgpu.store(du_bf, du.astype(_BF16))
      del du
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(du_bf, du_g.at[b, h, c], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

      plgpu.barrier_wait(bar_b)
      d_vec = plgpu.load(d_smem, layout=plgpu.Layout.WGMMA.reduce(0))
      ds_decayed = ds_next * lax.broadcast_in_dim(
          d_vec, (head_dim, head_dim), [1]
      )
      del d_vec, ds_next
      d_s_mid = fwd_lib.wgmma_tn_pair(du_bf, wp_bf, dy_bf, qo_bf, chunk_len)
      m_vec = plgpu.load(m_smem, layout=plgpu.Layout.WGMMA.reduce(0))
      ds_prev = ds_decayed + d_s_mid * lax.broadcast_in_dim(
          m_vec, (head_dim, head_dim), [1]
      )
      del ds_decayed, d_s_mid, m_vec

      @pl.when(step + 1 < num_chunks)
      def _prefetch_prev_a():
        _issue_tma_a(c - 1)

      return ds_prev

    d_init = lax.fori_loop(0, num_chunks, _step, ds_init)
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.store(ds_smem, d_init)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(ds_smem, dinit_g.at[b, h])
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads),
      grid_names=("b", "h"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name="rwkv7_k2_bwd_bf16_sm90",
  )
  return compiled(wp, qo, b_tail, s0_decay, s0_mid_decay, dy, d_final)


def _run_k2_bwd_local_kernel_bf16(
    wp: Array,
    u0: Array,
    kt: Array,
    v: Array,
    s: Array,
    s0_mid_decay: Array,
    dy: Array,
    ds: Array,
    du: Array,
    *,
    approx_math: bool = False,
) -> tuple[Array, ...]:
  """Native bf16 WGMMA K2 local backward contractions over `grid=(B, H, NC)`."""
  bsz, heads, nc, ll, n = wp.shape
  f32_tile = plgpu.SMEM((ll, n), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS)
  bf_tile = plgpu.SMEM((ll, n), _BF16, transforms=fwd_lib.BF16_TILE_TRANSFORMS)
  scratch_types: dict[str, Any] = dict(
      ds_f32=f32_tile,
      b0=bf_tile,
      b1=bf_tile,
      b2=bf_tile,
      b3=bf_tile,
      b4=bf_tile,
      b5=bf_tile,
      b6=bf_tile,
      b7=bf_tile,
      d_smem=plgpu.SMEM((n,), _F32),
      m_smem=plgpu.SMEM((n,), _F32),
      bar_a=plgpu.Barrier(num_arrivals=9),
  )
  bf_struct = jax.ShapeDtypeStruct((bsz, heads, nc, ll, n), _BF16)
  out_type = (
      bf_struct,
      bf_struct,
      bf_struct,
      bf_struct,
      bf_struct,
      jax.ShapeDtypeStruct((bsz, heads, nc, n), _F32),
  )

  def _kernel_body(*refs, **sc):
    (
        wp_g,
        u0_g,
        kt_g,
        v_g,
        s_g,
        m_g,
        dy_g,
        ds_g,
        du_g,
        dwp_g,
        dqo_g,
        dbt_g,
        dkt_g,
        dv_g,
        ds0_g,
    ) = refs
    ds_f32 = sc["ds_f32"]
    b0, b1, b2, b3 = sc["b0"], sc["b1"], sc["b2"], sc["b3"]
    b4, b5, b6, b7 = sc["b4"], sc["b5"], sc["b6"], sc["b7"]
    d_smem, m_smem, bar_a = sc["d_smem"], sc["m_smem"], sc["bar_a"]
    bi = lax.axis_index("b")
    hi = lax.axis_index("h")
    ci = lax.axis_index("c")

    plgpu.copy_gmem_to_smem(s_g.at[bi, hi, ci], b6, bar_a)
    plgpu.copy_gmem_to_smem(ds_g.at[bi, hi, ci], ds_f32, bar_a)
    plgpu.copy_gmem_to_smem(wp_g.at[bi, hi, ci], b0, bar_a)
    plgpu.copy_gmem_to_smem(u0_g.at[bi, hi, ci], b1, bar_a)
    plgpu.copy_gmem_to_smem(kt_g.at[bi, hi, ci], b2, bar_a)
    plgpu.copy_gmem_to_smem(v_g.at[bi, hi, ci], b3, bar_a)
    plgpu.copy_gmem_to_smem(du_g.at[bi, hi, ci], b4, bar_a)
    plgpu.copy_gmem_to_smem(dy_g.at[bi, pl.ds(ci * ll, ll), hi], b5, bar_a)
    plgpu.copy_gmem_to_smem(m_g.at[bi, hi, ci], m_smem, bar_a)
    plgpu.barrier_wait(bar_a)

    ds_reg = fwd_lib.load_f32(ds_f32)
    s_unshifted = fwd_lib.load_f32(b6)
    d_smem[...] = jnp.sum(s_unshifted * ds_reg, axis=0)
    m_vec = plgpu.load(m_smem, layout=plgpu.Layout.WGMMA.reduce(0))
    s_mid = s_unshifted * lax.broadcast_in_dim(m_vec, (ll, n), [1])
    del s_unshifted, m_vec
    plgpu.store(b6, s_mid.astype(_BF16))
    del s_mid
    plgpu.store(b7, ds_reg.astype(_BF16))
    del ds_reg
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(d_smem, ds0_g.at[bi, hi, ci], commit_group=False)

    u = fwd_lib.wgmma_nt_acc(fwd_lib.load_f32(b1), b0, b6)
    plgpu.store(b1, u.astype(_BF16))
    del u
    dv = fwd_lib.wgmma_nt(b2, b7, ll)
    plgpu.store(b2, dv.astype(_BF16))
    del dv
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b2, dv_g.at[bi, hi, ci], commit_group=False)

    plgpu.store(b1, fwd_lib.wgmma_nn(b1, b7, ll).astype(_BF16))
    plgpu.store(b3, fwd_lib.wgmma_nn(b3, b7, ll).astype(_BF16))
    plgpu.store(b4, fwd_lib.wgmma_nn(b4, b6, ll).astype(_BF16))
    plgpu.store(b0, fwd_lib.wgmma_nn(b5, b6, ll).astype(_BF16))
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b1, dbt_g.at[bi, hi, ci], commit_group=False)
    plgpu.copy_smem_to_gmem(b3, dkt_g.at[bi, hi, ci], commit_group=False)
    plgpu.copy_smem_to_gmem(b4, dwp_g.at[bi, hi, ci], commit_group=False)
    plgpu.copy_smem_to_gmem(b0, dqo_g.at[bi, hi, ci], commit_group=False)
    plgpu.commit_smem_to_gmem_group()
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads, nc),
      grid_names=("b", "h", "c"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name="rwkv7_k2_bwd_local_bf16_sm90",
  )
  return compiled(wp, u0, kt, v, s, s0_mid_decay, dy, ds, du)


def _run_k1_intra_bwd_kernel_f32(
    a_s: Array,
    r_s: Array,
    b_s: Array,
    k_s: Array,
    v_s: Array,
    inv: Array,
    w_prime: Array,
    u0: Array,
    dw_prime: Array,
    du0: Array,
    dq_out: Array,
    dy0: Array,
    seg: Array | None = None,
    *,
    approx_math: bool = False,
) -> tuple[Array, Array, Array, Array, Array]:
  """Fused fp32 TF32 K1 intra-chunk backward kernel over `grid=(B*H*NC,)`."""
  nb, ll, n = a_s.shape
  has_seg = seg is not None

  def _tile_smem():
    return plgpu.SMEM((ll, n), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS)

  scratch_types: dict[str, Any] = dict(
      s0=_tile_smem(),
      s1=_tile_smem(),
      s2=_tile_smem(),
      s3=_tile_smem(),
      s4=_tile_smem(),
      s5=_tile_smem(),
      s6=_tile_smem(),
      bar1=plgpu.Barrier(num_arrivals=1),
      bar1_b=plgpu.Barrier(num_arrivals=1),
      bar2=plgpu.Barrier(num_arrivals=2),
      bar6=plgpu.Barrier(num_arrivals=7 if has_seg else 6),
  )
  if has_seg:
    scratch_types["seg_smem"] = plgpu.SMEM((ll,), jnp.int32)
  tile_struct = jax.ShapeDtypeStruct((nb, ll, n), _F32)
  out_type = (tile_struct,) * 5

  def _kernel_body(*gmem_refs, **sc):
    s0, s1, s2 = sc["s0"], sc["s1"], sc["s2"]
    s3, s4, s5, s6 = sc["s3"], sc["s4"], sc["s5"], sc["s6"]
    bar1, bar1_b, bar2, bar6 = sc["bar1"], sc["bar1_b"], sc["bar2"], sc["bar6"]
    idx = lax.axis_index("n")
    if has_seg:
      (
          as_g,
          rs_g,
          bs_g,
          ks_g,
          vs_g,
          inv_g,
          wp_g,
          u0_g,
          dwp_g,
          du0_g,
          dqo_g,
          dy0_g,
          seg_g,
          das_g,
          drs_g,
          dbs_g,
          dks_g,
          dvs_g,
      ) = gmem_refs
      seg_smem = sc["seg_smem"]
      plgpu.copy_gmem_to_smem(seg_g.at[idx], seg_smem, bar6)
    else:
      (
          as_g,
          rs_g,
          bs_g,
          ks_g,
          vs_g,
          inv_g,
          wp_g,
          u0_g,
          dwp_g,
          du0_g,
          dqo_g,
          dy0_g,
          das_g,
          drs_g,
          dbs_g,
          dks_g,
          dvs_g,
      ) = gmem_refs
      seg_smem = None

    plgpu.copy_gmem_to_smem(bs_g.at[idx], s0, bar6)
    plgpu.copy_gmem_to_smem(rs_g.at[idx], s1, bar6)
    plgpu.copy_gmem_to_smem(dqo_g.at[idx], s2, bar6)
    plgpu.copy_gmem_to_smem(dy0_g.at[idx], s3, bar6)
    plgpu.copy_gmem_to_smem(dwp_g.at[idx], s4, bar6)
    plgpu.copy_gmem_to_smem(du0_g.at[idx], s5, bar6)
    fwd_lib.store_eye(s6, ll, n)
    plgpu.commit_smem()
    plgpu.barrier_wait(bar6)

    mbt_raw = fwd_lib.wgmma_nt(s0, s1, ll)
    plgpu.commit_smem()
    plgpu.store(s0, fwd_lib.mask_incl_hi(mbt_raw, ll, n, seg_smem))
    dq_t = fwd_lib.wgmma_nt(s6, s2, ll)
    plgpu.commit_smem()
    plgpu.store(s2, dq_t)
    dy0_t = fwd_lib.wgmma_nt(s6, s3, ll)
    plgpu.commit_smem()
    plgpu.store(s3, dy0_t)
    plgpu.commit_smem()

    dw_tot = fwd_lib.wgmma_nt_acc(
        plgpu.load(s4, layout=plgpu.Layout.WGMMA), s0, s2
    )
    plgpu.commit_smem()
    plgpu.store(s4, dw_tot)
    du0_tot = fwd_lib.wgmma_nt_acc(
        plgpu.load(s5, layout=plgpu.Layout.WGMMA), s0, s3
    )
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(inv_g.at[idx], s0, bar2)
    plgpu.copy_gmem_to_smem(ks_g.at[idx], s2, bar2)
    plgpu.store(s5, du0_tot)
    plgpu.commit_smem()

    dwt_t = fwd_lib.wgmma_nt(s6, s4, ll)
    plgpu.commit_smem()
    plgpu.store(s4, dwt_t)
    du0t_t = fwd_lib.wgmma_nt(s6, s5, ll)
    plgpu.commit_smem()
    plgpu.store(s5, du0t_t)
    plgpu.commit_smem()

    plgpu.barrier_wait(bar2)

    inv_t = fwd_lib.wgmma_nt(s6, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s0, inv_t)
    mkt_raw = fwd_lib.wgmma_nt(s2, s1, ll)
    plgpu.commit_smem()
    plgpu.store(s1, fwd_lib.mask_incl_hi(mkt_raw, ll, n, seg_smem))
    plgpu.commit_smem()

    da_t = fwd_lib.wgmma_nt(s0, s4, ll)
    plgpu.commit_smem()
    plgpu.store(s4, da_t)
    dbk_v = fwd_lib.wgmma_nt(s0, s5, ll)
    plgpu.commit_smem()
    plgpu.store(s5, dbk_v)
    dv_part1 = fwd_lib.wgmma_nt(s1, s3, ll)
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(as_g.at[idx], s3, bar1)
    plgpu.store(s0, dv_part1)
    plgpu.commit_smem()

    dbkv_t = fwd_lib.wgmma_nt(s6, s5, ll)
    plgpu.commit_smem()
    plgpu.store(s1, dbkv_t)
    plgpu.commit_smem()

    plgpu.barrier_wait(bar1)

    bkt_raw = fwd_lib.wgmma_nt(s2, s3, ll)
    plgpu.commit_smem()
    plgpu.store(s2, fwd_lib.mask_strict_hi(bkt_raw, ll, n, seg_smem))
    plgpu.commit_smem()

    dv_s = fwd_lib.wgmma_nt_acc(
        plgpu.load(s0, layout=plgpu.Layout.WGMMA), s2, s1
    )
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(u0_g.at[idx], s1, bar2)
    plgpu.copy_gmem_to_smem(vs_g.at[idx], s2, bar2)
    plgpu.store(s0, dv_s)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s0, dvs_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()

    ast = fwd_lib.wgmma_nt(s6, s3, ll)
    plgpu.commit_smem()
    plgpu.store(s3, ast)
    plgpu.commit_smem()
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)

    plgpu.copy_gmem_to_smem(wp_g.at[idx], s0, bar1)
    plgpu.barrier_wait(bar2)
    plgpu.barrier_wait(bar1)

    da_mat_raw = fwd_lib.wgmma_nt_pair(s4, s0, s5, s1, ll)
    plgpu.commit_smem()
    plgpu.store(s0, fwd_lib.mask_strict_lo(da_mat_raw, ll, n, seg_smem))
    dbk_mat_raw = fwd_lib.wgmma_nt(s5, s2, ll)
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(bs_g.at[idx], s2, bar2)
    plgpu.copy_gmem_to_smem(ks_g.at[idx], s5, bar2)
    plgpu.store(s1, fwd_lib.mask_strict_lo(dbk_mat_raw, ll, n, seg_smem))
    plgpu.commit_smem()

    plgpu.barrier_wait(bar2)

    bst = fwd_lib.wgmma_nt(s6, s2, ll)
    plgpu.commit_smem()
    plgpu.store(s2, bst)
    kst = fwd_lib.wgmma_nt(s6, s5, ll)
    plgpu.commit_smem()
    plgpu.store(s5, kst)
    plgpu.commit_smem()

    da_s = fwd_lib.wgmma_nt_pair_acc(
        plgpu.load(s4, layout=plgpu.Layout.WGMMA), s0, s2, s1, s5
    )
    plgpu.commit_smem()
    plgpu.store(s4, da_s)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s4, das_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()

    dam_t = fwd_lib.wgmma_nt(s6, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s0, dam_t)
    dbkm_t = fwd_lib.wgmma_nt(s6, s1, ll)
    plgpu.commit_smem()
    plgpu.store(s1, dbkm_t)
    plgpu.commit_smem()

    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.copy_gmem_to_smem(wp_g.at[idx], s4, bar1)

    db_part1 = fwd_lib.wgmma_nt(s0, s3, ll)
    plgpu.commit_smem()
    plgpu.store(s0, db_part1)
    dk_part1 = fwd_lib.wgmma_nt(s1, s3, ll)
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(dqo_g.at[idx], s3, bar1_b)
    plgpu.store(s1, dk_part1)
    plgpu.commit_smem()

    plgpu.barrier_wait(bar1)
    plgpu.barrier_wait(bar1_b)

    dmb_part1 = fwd_lib.wgmma_nt(s3, s4, ll)
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(dy0_g.at[idx], s3, bar2)
    plgpu.copy_gmem_to_smem(u0_g.at[idx], s6, bar2)
    plgpu.store(s4, dmb_part1)
    plgpu.commit_smem()

    plgpu.barrier_wait(bar2)

    dmb_raw = fwd_lib.wgmma_nt_acc(
        plgpu.load(s4, layout=plgpu.Layout.WGMMA), s3, s6
    )
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(vs_g.at[idx], s6, bar1)
    plgpu.store(s4, fwd_lib.mask_incl_lo(dmb_raw, ll, n, seg_smem))
    plgpu.commit_smem()

    plgpu.barrier_wait(bar1)

    dmk_raw = fwd_lib.wgmma_nt(s3, s6, ll)
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(dqo_g.at[idx], s3, bar1)
    plgpu.store(s6, fwd_lib.mask_incl_lo(dmk_raw, ll, n, seg_smem))
    plgpu.commit_smem()

    plgpu.barrier_wait(bar1)

    dr_s = fwd_lib.wgmma_nt_pair_acc(
        plgpu.load(s3, layout=plgpu.Layout.WGMMA), s4, s2, s6, s5
    )
    plgpu.commit_smem()
    plgpu.store(s3, dr_s)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s3, drs_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()

    plgpu.copy_gmem_to_smem(rs_g.at[idx], s5, bar1)
    fwd_lib.store_eye(s2, ll, n)
    plgpu.commit_smem()

    dmb_t = fwd_lib.wgmma_nt(s2, s4, ll)
    plgpu.commit_smem()
    plgpu.store(s4, dmb_t)
    dmk_t = fwd_lib.wgmma_nt(s2, s6, ll)
    plgpu.commit_smem()
    plgpu.store(s6, dmk_t)
    plgpu.commit_smem()

    plgpu.barrier_wait(bar1)
    rst = fwd_lib.wgmma_nt(s2, s5, ll)
    plgpu.commit_smem()
    plgpu.store(s5, rst)
    plgpu.commit_smem()

    db_s = fwd_lib.wgmma_nt_acc(
        plgpu.load(s0, layout=plgpu.Layout.WGMMA), s4, s5
    )
    plgpu.commit_smem()
    plgpu.store(s0, db_s)
    dk_s = fwd_lib.wgmma_nt_acc(
        plgpu.load(s1, layout=plgpu.Layout.WGMMA), s6, s5
    )
    plgpu.commit_smem()
    plgpu.store(s1, dk_s)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s0, dbs_g.at[idx], commit_group=False)
    plgpu.copy_smem_to_gmem(s1, dks_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(nb,),
      grid_names=("n",),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name="rwkv7_k1_bwd_sm90",
  )
  args: tuple[Any, ...] = (
      a_s,
      r_s,
      b_s,
      k_s,
      v_s,
      inv,
      w_prime,
      u0,
      dw_prime,
      du0,
      dq_out,
      dy0,
  )
  if has_seg:
    args += (seg,)
  return compiled(*args)


def _run_k1_intra_bwd_kernel_bf16(
    a_s: Array,
    r_s: Array,
    b_s: Array,
    k_s: Array,
    v_s: Array,
    inv: Array,
    w_prime: Array,
    u0: Array,
    dw_prime: Array,
    du0: Array,
    dq_out: Array,
    dy_bthn: Array,
    seg: Array | None = None,
    *,
    bthn_shape: tuple[int, int, int],
    approx_math: bool = False,
) -> tuple[Array, Array, Array, Array, Array]:
  """Native bf16 WGMMA K1 intra-chunk backward kernel over `grid=(B, H, NC)`."""
  nb, ll, n = a_s.shape
  has_seg = seg is not None
  bsz_g, heads_g, nc_g = bthn_shape
  f32_tile = plgpu.SMEM((ll, n), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS)
  bf_tile = plgpu.SMEM((ll, n), _BF16, transforms=fwd_lib.BF16_TILE_TRANSFORMS)
  scratch_types: dict[str, Any] = dict(
      f0=f32_tile,
      f1=f32_tile,
      f2=f32_tile,
      b0=bf_tile,
      b1=bf_tile,
      b2=bf_tile,
      b3=bf_tile,
      b4=bf_tile,
      b5=bf_tile,
      b6=bf_tile,
      b7=bf_tile,
      bar1=plgpu.Barrier(num_arrivals=1),
      bar_a=plgpu.Barrier(num_arrivals=1),
      bar2=plgpu.Barrier(num_arrivals=2),
      bar8=plgpu.Barrier(num_arrivals=9 if has_seg else 8),
  )
  if has_seg:
    scratch_types["seg_smem"] = plgpu.SMEM((ll,), jnp.int32)
  bf_struct = jax.ShapeDtypeStruct((nb, ll, n), _BF16)
  out_type = (bf_struct,) * 5

  def _kernel_body(*gmem_refs, **sc):
    f0, f1, f2 = sc["f0"], sc["f1"], sc["f2"]
    b0, b1, b2, b3 = sc["b0"], sc["b1"], sc["b2"], sc["b3"]
    b4, b5, b6, b7 = sc["b4"], sc["b5"], sc["b6"], sc["b7"]
    bar1, bar_a, bar2, bar8 = sc["bar1"], sc["bar_a"], sc["bar2"], sc["bar8"]
    bi = lax.axis_index("b")
    hi = lax.axis_index("h")
    ci = lax.axis_index("c")
    idx = (bi * heads_g + hi) * nc_g + ci
    if has_seg:
      (
          as_g,
          rs_g,
          bs_g,
          ks_g,
          vs_g,
          inv_g,
          wp_g,
          u0_g,
          dwp_g,
          du0_g,
          dqo_g,
          dy0_g,
          seg_g,
          das_g,
          drs_g,
          dbs_g,
          dks_g,
          dvs_g,
      ) = gmem_refs
      seg_smem = sc["seg_smem"]
      plgpu.copy_gmem_to_smem(seg_g.at[idx], seg_smem, bar8)
    else:
      (
          as_g,
          rs_g,
          bs_g,
          ks_g,
          vs_g,
          inv_g,
          wp_g,
          u0_g,
          dwp_g,
          du0_g,
          dqo_g,
          dy0_g,
          das_g,
          drs_g,
          dbs_g,
          dks_g,
          dvs_g,
      ) = gmem_refs
      seg_smem = None

    plgpu.copy_gmem_to_smem(bs_g.at[idx], b6, bar8)
    plgpu.copy_gmem_to_smem(inv_g.at[idx], f1, bar8)
    plgpu.copy_gmem_to_smem(rs_g.at[idx], b0, bar8)
    plgpu.copy_gmem_to_smem(dqo_g.at[idx], b1, bar8)
    plgpu.copy_gmem_to_smem(dy0_g.at[bi, pl.ds(ci * ll, ll), hi], b2, bar8)
    plgpu.copy_gmem_to_smem(dwp_g.at[idx], b3, bar8)
    plgpu.copy_gmem_to_smem(du0_g.at[idx], b4, bar8)
    plgpu.copy_gmem_to_smem(ks_g.at[idx], b5, bar8)
    fwd_lib.store_eye(f2, ll, n)
    plgpu.commit_smem()
    plgpu.barrier_wait(bar8)

    inv_t = fwd_lib.wgmma_nt(f2, f1, ll)
    plgpu.store(f1, inv_t)
    del inv_t
    plgpu.commit_smem()

    mbt_raw = fwd_lib.wgmma_nt(b6, b0, ll)
    plgpu.store(
        b7, fwd_lib.mask_incl_hi(mbt_raw, ll, n, seg_smem).astype(_BF16)
    )
    del mbt_raw
    plgpu.commit_smem()

    du0_tot = fwd_lib.wgmma_nn_acc(fwd_lib.load_f32(b4), b7, b2)
    plgpu.store(f0, du0_tot)
    del du0_tot
    plgpu.commit_smem()
    plgpu.store(f0, fwd_lib.wgmma_nt(f2, f0, ll))
    plgpu.commit_smem()
    plgpu.store(b4, fwd_lib.wgmma_nt(f1, f0, ll).astype(_BF16))

    dw_tot = fwd_lib.wgmma_nn_acc(fwd_lib.load_f32(b3), b7, b1)
    plgpu.store(f0, dw_tot)
    del dw_tot
    plgpu.commit_smem()
    plgpu.copy_gmem_to_smem(wp_g.at[idx], b3, bar2)
    plgpu.copy_gmem_to_smem(u0_g.at[idx], b7, bar2)
    plgpu.store(f0, fwd_lib.wgmma_nt(f2, f0, ll))
    plgpu.commit_smem()
    plgpu.store(f1, fwd_lib.wgmma_nt(f1, f0, ll))
    plgpu.commit_smem()

    plgpu.barrier_wait(bar2)

    da_t_bf = fwd_lib.load_f32(f1).astype(_BF16)
    da_m1 = fwd_lib.wgmma_reg_nt(da_t_bf, b3, ll)
    del da_t_bf
    da_m_raw = fwd_lib.wgmma_nt_acc(da_m1, b4, b7)
    del da_m1
    plgpu.store(f2, fwd_lib.mask_strict_lo(da_m_raw, ll, n, seg_smem))
    del da_m_raw

    dmb_raw = fwd_lib.wgmma_nt_pair(b1, b3, b2, b7, ll)
    plgpu.store(
        b3, fwd_lib.mask_incl_lo(dmb_raw, ll, n, seg_smem).astype(_BF16)
    )
    del dmb_raw
    plgpu.commit_smem()

    plgpu.copy_gmem_to_smem(vs_g.at[idx], b7, bar1)

    da_part = fwd_lib.wgmma_reg_nn_acc(
        fwd_lib.load_f32(f1), fwd_lib.load_f32(f2).astype(_BF16), b6
    )
    plgpu.store(f1, da_part)
    del da_part

    dr_part = fwd_lib.wgmma_nn_acc(fwd_lib.load_f32(b1), b3, b6)
    plgpu.copy_gmem_to_smem(as_g.at[idx], b6, bar_a)
    plgpu.store(f0, dr_part)
    del dr_part
    plgpu.store(b1, fwd_lib.load_f32(f2).astype(_BF16))
    mkt_raw = fwd_lib.wgmma_nt(b5, b0, ll)
    plgpu.store(f2, fwd_lib.mask_incl_hi(mkt_raw, ll, n, seg_smem))
    del mkt_raw
    plgpu.commit_smem()
    plgpu.barrier_wait(bar_a)

    db_s = fwd_lib.wgmma_tn_pair(b1, b6, b3, b0, ll)
    plgpu.store(b1, db_s.astype(_BF16))
    del db_s
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b1, dbs_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()

    bkt_raw = fwd_lib.wgmma_nt(b5, b6, ll)
    plgpu.store(
        b3, fwd_lib.mask_strict_hi(bkt_raw, ll, n, seg_smem).astype(_BF16)
    )
    del bkt_raw
    plgpu.commit_smem()

    dv_1 = fwd_lib.wgmma_reg_nn(fwd_lib.load_f32(f2).astype(_BF16), b2, ll)
    dv_s = fwd_lib.wgmma_nn_acc(dv_1, b3, b4)
    del dv_1
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.store(b1, dv_s.astype(_BF16))
    del dv_s
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b1, dvs_g.at[idx], commit_group=False)

    plgpu.barrier_wait(bar1)
    dbk_raw = fwd_lib.wgmma_nt(b4, b7, ll)
    plgpu.store(
        b3, fwd_lib.mask_strict_lo(dbk_raw, ll, n, seg_smem).astype(_BF16)
    )
    del dbk_raw
    dmk_raw = fwd_lib.wgmma_nt(b2, b7, ll)
    plgpu.store(
        b4, fwd_lib.mask_incl_lo(dmk_raw, ll, n, seg_smem).astype(_BF16)
    )
    del dmk_raw
    plgpu.commit_smem()

    dr_s = fwd_lib.wgmma_nn_acc(fwd_lib.load_f32(f0), b4, b5)
    plgpu.store(b7, dr_s.astype(_BF16))
    del dr_s
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b7, drs_g.at[idx], commit_group=False)

    da_s = fwd_lib.wgmma_nn_acc(fwd_lib.load_f32(f1), b3, b5)
    plgpu.store(b5, da_s.astype(_BF16))
    del da_s
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b5, das_g.at[idx], commit_group=False)

    dk_s = fwd_lib.wgmma_tn_pair(b3, b6, b4, b0, ll)
    plgpu.store(b2, dk_s.astype(_BF16))
    del dk_s
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b2, dks_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz_g, heads_g, nc_g),
      grid_names=("b", "h", "c"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name="rwkv7_k1_bwd_bf16_sm90",
  )
  args: tuple[Any, ...] = (
      a_s,
      r_s,
      b_s,
      k_s,
      v_s,
      inv,
      w_prime,
      u0,
      dw_prime,
      du0,
      dq_out,
      dy_bthn,
  )
  if has_seg:
    args += (seg,)
  return compiled(*args)


def _run_k0_bwd_bk_kernel(
    gk: Array,
    b: Array,
    k: Array,
    dbs: Array,
    dks: Array,
    dbt: Array,
    dkt: Array,
    dd: Array,
    last_f: Array | None,
    keep_f: Array | None,
    *,
    approx_math: bool = False,
) -> tuple[Array, Array, Array, Array, Array]:
  """K0 backward stage 1: computes `(db, dk, c, g_bk, g_cl)` over `(B, H, NC)`."""
  bsz, t_len, heads, n = b.shape
  nc = t_len // _CHUNK_LEN
  dtype = b.dtype
  is_bf16 = jnp.dtype(dtype) == jnp.dtype(_BF16)
  bf16_chunks = jnp.dtype(dks.dtype) == jnp.dtype(_BF16)
  gk_is_bf16 = jnp.dtype(gk.dtype) == jnp.dtype(_BF16)
  has_seg = last_f is not None
  f32_tile = plgpu.SMEM(
      (_CHUNK_LEN, n), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS
  )
  bf_tile = plgpu.SMEM(
      (_CHUNK_LEN, n), _BF16, transforms=fwd_lib.BF16_TILE_TRANSFORMS
  )
  scratch_types: dict[str, Any] = dict(
      f0=f32_tile,
      f1=f32_tile,
      f2=f32_tile,
      f3=f32_tile,
      tri=bf_tile,
      p0=bf_tile,
      p1=bf_tile,
      p2=bf_tile,
      dd_smem=plgpu.SMEM((n,), _F32),
      bar_w=plgpu.Barrier(num_arrivals=4 if has_seg else 2),
  )
  if is_bf16:
    scratch_types["x0"] = bf_tile
    scratch_types["bar_b"] = plgpu.Barrier(num_arrivals=3)
    scratch_types["bar_k"] = plgpu.Barrier(num_arrivals=3)
  else:
    scratch_types["bar_b1"] = plgpu.Barrier(num_arrivals=2)
    scratch_types["bar_b2"] = plgpu.Barrier(num_arrivals=1)
    scratch_types["bar_k1"] = plgpu.Barrier(num_arrivals=2)
    scratch_types["bar_k2"] = plgpu.Barrier(num_arrivals=1)
  if has_seg:
    scratch_types["last_smem"] = plgpu.SMEM((_CHUNK_LEN,), _F32)
    scratch_types["keep_smem"] = plgpu.SMEM((n,), _F32)

  raw = jax.ShapeDtypeStruct((bsz, t_len, heads, n), dtype)
  chunk = jax.ShapeDtypeStruct((bsz, heads, nc, _CHUNK_LEN, n), _F32)
  out_type = (
      raw,
      raw,
      chunk,
      chunk,
      jax.ShapeDtypeStruct((bsz, heads, nc, n), _F32),
  )

  def _kernel_body(*refs, **s):
    gk_g, b_g, k_g, dbs_g, dks_g, dbt_g, dkt_g, dd_g, *rest = refs
    if has_seg:
      last_g, keep_g, *outs = rest
    else:
      last_g = keep_g = None
      outs = rest
    db_g, dk_g, c_g, g_bk_g, g_cl_g = outs
    bi = lax.axis_index("b")
    hi = lax.axis_index("h")
    ci = lax.axis_index("c")
    t0 = ci * _CHUNK_LEN

    def _raw(x_g):
      return x_g.at[bi, pl.ds(t0, _CHUNK_LEN), hi]

    def _compute_tail_pair(ds_g, dt_g, bar_pair, c_last, c_mid):
      plgpu.copy_gmem_to_smem(ds_g.at[bi, hi, ci], s["f0"], bar_pair)
      plgpu.copy_gmem_to_smem(dt_g.at[bi, hi, ci], s["f1"], bar_pair)
      plgpu.barrier_wait(bar_pair)
      c_tilde = jnp.clip(
          fwd_lib.load_f32(s["f2"]) - fwd_lib.col_bcast(c_mid),
          _F32(-fwd_lib.EXP_CLIP),
          _F32(fwd_lib.EXP_CLIP),
      )
      dxs_e = fwd_lib.load_f32(s["f0"]) * jnp.exp(-c_tilde)
      del c_tilde
      plgpu.store(s["f0"], dxs_e)
      del dxs_e
      tail = jnp.exp(fwd_lib.col_bcast(c_last) - fwd_lib.load_f32(s["f2"]))
      if has_seg:
        tail = tail * fwd_lib.row_bcast(s["last_smem"])
      dxt_t = fwd_lib.load_f32(s["f1"]) * tail
      del tail
      plgpu.store(s["f1"], dxt_t)
      plgpu.commit_smem()
      dx = fwd_lib.load_f32(s["f0"]) + dxt_t
      del dxt_t
      return dx

    def _stage_tail_pair_bf16(ds_slot, dt_slot, out_slot, out_g, c_last, c_mid):
      c_tilde = jnp.clip(
          fwd_lib.load_f32(s["f2"]) - fwd_lib.col_bcast(c_mid),
          _F32(-fwd_lib.EXP_CLIP),
          _F32(fwd_lib.EXP_CLIP),
      )
      dxs_e = fwd_lib.load_f32(ds_slot) * jnp.exp(-c_tilde)
      del c_tilde
      plgpu.store(s["f0"], dxs_e)
      del dxs_e
      tail = jnp.exp(fwd_lib.col_bcast(c_last) - fwd_lib.load_f32(s["f2"]))
      if has_seg:
        tail = tail * fwd_lib.row_bcast(s["last_smem"])
      dxt_t = fwd_lib.load_f32(dt_slot) * tail
      del tail
      plgpu.store(s["f1"], dxt_t)
      plgpu.commit_smem()
      dx = fwd_lib.load_f32(s["f0"]) + dxt_t
      del dxt_t
      plgpu.store(out_slot, dx.astype(_BF16))
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(out_slot, out_g, commit_group=False)
      plgpu.commit_smem_to_gmem_group()
      return dx

    w_slot = s["p0"] if gk_is_bf16 else s["f0"]
    plgpu.copy_gmem_to_smem(_raw(gk_g), w_slot, s["bar_w"])
    plgpu.copy_gmem_to_smem(dd_g.at[bi, hi, ci], s["dd_smem"], s["bar_w"])
    if last_g is not None and keep_g is not None:
      plgpu.copy_gmem_to_smem(last_g.at[bi, ci], s["last_smem"], s["bar_w"])
      plgpu.copy_gmem_to_smem(keep_g.at[bi, ci], s["keep_smem"], s["bar_w"])

    plgpu.barrier_wait(s["bar_w"])
    ld = jnp.minimum(fwd_lib.load_f32(w_slot), _F32(0.0))
    plgpu.store(s["f3"], ld)
    del ld
    plgpu.commit_smem()
    fwd_lib.store_split3_smem(
        s["f3"], "lower", s["tri"], s["p0"], s["p1"], s["p2"]
    )
    c = fwd_lib.ones_matmul(s["tri"], s["p0"], s["p1"], s["p2"])
    c_last = jnp.min(c, axis=0)
    c_mid = jnp.maximum(_F32(0.5) * c_last, _F32(-fwd_lib.EXP_CLIP))
    d_vec = jnp.exp(c_last)
    if has_seg:
      d_vec = d_vec * plgpu.load(
          s["keep_smem"], layout=plgpu.Layout.WGMMA.reduce(0)
      )
    g_cl = plgpu.load(s["dd_smem"], layout=plgpu.Layout.WGMMA.reduce(0)) * d_vec
    del d_vec
    plgpu.store(s["f2"], c)
    del c
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s["f2"], c_g.at[bi, hi, ci], commit_group=False)
    plgpu.commit_smem_to_gmem_group()

    if is_bf16:
      bf16_dbs = jnp.dtype(dbs.dtype) == jnp.dtype(_BF16)
      dbs_slot = s["p2"] if bf16_dbs else s["f0"]
      dbt_slot = s["p1"] if bf16_chunks else s["f1"]
      plgpu.copy_gmem_to_smem(dbs_g.at[bi, hi, ci], dbs_slot, s["bar_b"])
      plgpu.copy_gmem_to_smem(dbt_g.at[bi, hi, ci], dbt_slot, s["bar_b"])
      plgpu.copy_gmem_to_smem(_raw(b_g), s["x0"], s["bar_b"])
      plgpu.barrier_wait(s["bar_b"])
      db = _stage_tail_pair_bf16(
          dbs_slot, dbt_slot, s["tri"], _raw(db_g), c_last, c_mid
      )
      b_v = fwd_lib.load_f32(s["x0"])
      plgpu.store(s["f3"], -(db * b_v))
      del db
      g_cl = g_cl + jnp.sum(fwd_lib.load_f32(s["f1"]) * b_v, axis=0)
      del b_v
      plgpu.commit_smem()
      dks_slot = s["p1"] if bf16_chunks else s["f0"]
      dkt_slot = s["p2"] if bf16_chunks else s["f1"]
      plgpu.copy_gmem_to_smem(dks_g.at[bi, hi, ci], dks_slot, s["bar_k"])
      plgpu.copy_gmem_to_smem(dkt_g.at[bi, hi, ci], dkt_slot, s["bar_k"])
      plgpu.copy_gmem_to_smem(_raw(k_g), s["x0"], s["bar_k"])

      plgpu.barrier_wait(s["bar_k"])
      dk = _stage_tail_pair_bf16(
          dks_slot, dkt_slot, s["p0"], _raw(dk_g), c_last, c_mid
      )
      del c_last, c_mid
      k_v = fwd_lib.load_f32(s["x0"])
      g_bk = fwd_lib.load_f32(s["f3"]) - dk * k_v
      del dk
      plgpu.store(s["f3"], g_bk)
      del g_bk
      g_cl = g_cl + jnp.sum(fwd_lib.load_f32(s["f1"]) * k_v, axis=0)
      del k_v
    else:
      db = _compute_tail_pair(dbs_g, dbt_g, s["bar_b1"], c_last, c_mid)
      plgpu.store(s["f0"], db)
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["f0"], _raw(db_g))
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.copy_gmem_to_smem(_raw(b_g), s["f0"], s["bar_b2"])
      plgpu.barrier_wait(s["bar_b2"])
      b_v = fwd_lib.load_f32(s["f0"])
      plgpu.store(s["f3"], -(db * b_v))
      del db
      g_cl = g_cl + jnp.sum(fwd_lib.load_f32(s["f1"]) * b_v, axis=0)
      del b_v
      plgpu.commit_smem()

      dk = _compute_tail_pair(dks_g, dkt_g, s["bar_k1"], c_last, c_mid)
      del c_last, c_mid
      plgpu.store(s["f0"], dk)
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["f0"], _raw(dk_g))
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.copy_gmem_to_smem(_raw(k_g), s["f0"], s["bar_k2"])
      plgpu.barrier_wait(s["bar_k2"])
      k_v = fwd_lib.load_f32(s["f0"])
      g_bk = fwd_lib.load_f32(s["f3"]) - dk * k_v
      del dk
      plgpu.store(s["f3"], g_bk)
      del g_bk
      g_cl = g_cl + jnp.sum(fwd_lib.load_f32(s["f1"]) * k_v, axis=0)
      del k_v

    s["dd_smem"][...] = g_cl
    del g_cl
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s["f3"], g_bk_g.at[bi, hi, ci], commit_group=False)
    plgpu.copy_smem_to_gmem(
        s["dd_smem"], g_cl_g.at[bi, hi, ci], commit_group=False
    )
    plgpu.commit_smem_to_gmem_group()
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads, nc),
      grid_names=("b", "h", "c"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name=(
          "rwkv7_k0_bwd_bk_bf16_sm90"
          if (is_bf16 and bf16_chunks)
          else "rwkv7_k0_bwd_bk_sm90"
      ),
  )
  args: tuple[Any, ...] = (gk, b, k, dbs, dks, dbt, dkt, dd)
  if has_seg:
    args += (last_f, keep_f)
  return compiled(*args)


def _run_k0_bwd_raw_kernel(
    r: Array,
    gk: Array,
    a: Array,
    das: Array,
    drs: Array,
    dv1: Array,
    dv2: Array,
    c: Array,
    g_bk: Array,
    g_cl: Array,
    *,
    approx_math: bool = False,
) -> tuple[Array, Array, Array, Array]:
  """K0 backward stage 2: computes `(dr, da, dv, dgk)` via suffix cumsum."""
  bsz, t_len, heads, n = r.shape
  nc = t_len // _CHUNK_LEN
  dtype = r.dtype
  gk_dtype = gk.dtype
  is_bf16 = jnp.dtype(dtype) == jnp.dtype(_BF16)
  bf16_chunks = jnp.dtype(drs.dtype) == jnp.dtype(_BF16)
  gk_is_bf16 = jnp.dtype(gk_dtype) == jnp.dtype(_BF16)
  f32_tile = plgpu.SMEM(
      (_CHUNK_LEN, n), _F32, transforms=fwd_lib.F32_TILE_TRANSFORMS
  )
  bf_tile = plgpu.SMEM(
      (_CHUNK_LEN, n), _BF16, transforms=fwd_lib.BF16_TILE_TRANSFORMS
  )
  scratch_types: dict[str, Any] = dict(
      f0=f32_tile,
      f1=f32_tile,
      f2=f32_tile,
      f3=f32_tile,
      tri=bf_tile,
      p0=bf_tile,
      p1=bf_tile,
      p2=bf_tile,
      g_cl_smem=plgpu.SMEM((n,), _F32),
      bar_v=plgpu.Barrier(num_arrivals=2),
  )
  if is_bf16:
    scratch_types["x0"] = bf_tile
    scratch_types["bar_r"] = plgpu.Barrier(num_arrivals=6)
    scratch_types["bar_a"] = plgpu.Barrier(num_arrivals=2)
  else:
    scratch_types["bar_r"] = plgpu.Barrier(num_arrivals=5)
    scratch_types["bar_g"] = plgpu.Barrier(num_arrivals=1)
    scratch_types["bar_a1"] = plgpu.Barrier(num_arrivals=1)
    scratch_types["bar_a2"] = plgpu.Barrier(num_arrivals=1)

  raw = jax.ShapeDtypeStruct((bsz, t_len, heads, n), dtype)
  out_type = (
      raw,
      raw,
      raw,
      jax.ShapeDtypeStruct((bsz, t_len, heads, n), gk_dtype),
  )

  def _kernel_body(
      # Inputs.
      r_g,  # [B, T, H, K] dtype
      gk_g,  # [B, T, H, K] gk_dtype
      a_g,  # [B, T, H, K] dtype
      das_g,  # [B, H, nc, tt, K] f32
      drs_g,  # [B, H, nc, tt, K] f32
      dv1_g,  # [B, H, nc, tt, V] f32
      dv2_g,  # [B, H, nc, tt, V] f32
      c_g,  # [B, H, nc, tt, K] f32
      g_bk_g,  # [B, H, nc, tt, K] f32
      g_cl_g,  # [B, H, nc, K] f32
      # Outputs.
      dr_g,  # [B, T, H, K] dtype
      da_g,  # [B, T, H, K] dtype
      dv_g,  # [B, T, H, V] dtype
      dgk_g,  # [B, T, H, K] gk_dtype
      # Scratch.
      **s,
  ):
    bi = lax.axis_index("b")
    hi = lax.axis_index("h")
    ci = lax.axis_index("c")
    t0 = ci * _CHUNK_LEN

    def _raw(x_g):
      return x_g.at[bi, pl.ds(t0, _CHUNK_LEN), hi]

    w_slot = s["p0"] if gk_is_bf16 else s["f3"]
    dv1_slot = s["p1"] if (is_bf16 and bf16_chunks) else s["f0"]
    dv2_slot = s["p2"] if (is_bf16 and bf16_chunks) else s["f1"]
    plgpu.copy_gmem_to_smem(dv1_g.at[bi, hi, ci], dv1_slot, s["bar_v"])
    plgpu.copy_gmem_to_smem(dv2_g.at[bi, hi, ci], dv2_slot, s["bar_v"])
    plgpu.copy_gmem_to_smem(c_g.at[bi, hi, ci], s["f2"], s["bar_r"])
    plgpu.copy_gmem_to_smem(_raw(gk_g), w_slot, s["bar_r"])
    plgpu.copy_gmem_to_smem(g_cl_g.at[bi, hi, ci], s["g_cl_smem"], s["bar_r"])
    plgpu.barrier_wait(s["bar_v"])
    dv = fwd_lib.load_f32(dv1_slot) + fwd_lib.load_f32(dv2_slot)

    if is_bf16:
      dv_out_slot = s["tri"] if bf16_chunks else s["p2"]
      drs_slot = s["p1"] if bf16_chunks else s["f0"]
      dr_out_slot = s["p2"] if bf16_chunks else s["p1"]
      plgpu.store(dv_out_slot, dv.astype(_BF16))
      del dv
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(dv_out_slot, _raw(dv_g), commit_group=False)
      plgpu.commit_smem_to_gmem_group()
      plgpu.copy_gmem_to_smem(g_bk_g.at[bi, hi, ci], s["f1"], s["bar_r"])
      plgpu.copy_gmem_to_smem(drs_g.at[bi, hi, ci], drs_slot, s["bar_r"])
      plgpu.copy_gmem_to_smem(_raw(r_g), s["x0"], s["bar_r"])
      plgpu.barrier_wait(s["bar_r"])

      gk_val = fwd_lib.load_f32(w_slot)
      plgpu.store(s["f3"], gk_val)
      del gk_val
      g_cl = plgpu.load(s["g_cl_smem"], layout=plgpu.Layout.WGMMA.reduce(0))
      c_val = fwd_lib.load_f32(s["f2"])
      c_mid = jnp.maximum(
          _F32(0.5) * jnp.min(c_val, axis=0), _F32(-fwd_lib.EXP_CLIP)
      )
      c_tilde = jnp.clip(
          c_val - fwd_lib.col_bcast(c_mid),
          _F32(-fwd_lib.EXP_CLIP),
          _F32(fwd_lib.EXP_CLIP),
      )
      del c_val
      drs_e = fwd_lib.load_f32(drs_slot) * jnp.exp(c_tilde)
      del c_tilde
      plgpu.store(dr_out_slot, drs_e.astype(_BF16))
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(dr_out_slot, _raw(dr_g), commit_group=False)
      plgpu.commit_smem_to_gmem_group()
      g_r = drs_e * fwd_lib.load_f32(s["x0"])
      del drs_e
      plgpu.store(s["f1"], fwd_lib.load_f32(s["f1"]) + g_r)
      del g_r
      plgpu.commit_smem()
      bf16_das = jnp.dtype(das.dtype) == jnp.dtype(_BF16)
      das_slot = s["p1"] if bf16_das else s["f0"]
      plgpu.copy_gmem_to_smem(das_g.at[bi, hi, ci], das_slot, s["bar_a"])
      plgpu.copy_gmem_to_smem(_raw(a_g), s["x0"], s["bar_a"])

      plgpu.barrier_wait(s["bar_a"])
      ld = jnp.minimum(fwd_lib.load_f32(s["f3"]), _F32(0.0))
      c_ex_tilde = jnp.clip(
          fwd_lib.load_f32(s["f2"]) - ld - fwd_lib.col_bcast(c_mid),
          _F32(-fwd_lib.EXP_CLIP),
          _F32(fwd_lib.EXP_CLIP),
      )
      del ld, c_mid
      exp_ex = jnp.exp(c_ex_tilde)
      del c_ex_tilde
      das_e = fwd_lib.load_f32(das_slot) * exp_ex
      del exp_ex
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.store(s["p2"], das_e.astype(_BF16))
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["p2"], _raw(da_g), commit_group=False)
      plgpu.commit_smem_to_gmem_group()
      g_ex = das_e * fwd_lib.load_f32(s["x0"])
      del das_e
      plgpu.store(s["f2"], g_ex)
      plgpu.store(s["f0"], fwd_lib.load_f32(s["f1"]) + g_ex)
      del g_ex
      plgpu.commit_smem()
    else:
      plgpu.store(s["f0"], dv)
      del dv
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["f0"], _raw(dv_g))
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.copy_gmem_to_smem(drs_g.at[bi, hi, ci], s["f0"], s["bar_r"])
      plgpu.copy_gmem_to_smem(_raw(r_g), s["f1"], s["bar_r"])
      plgpu.barrier_wait(s["bar_r"])

      gk_val = fwd_lib.load_f32(w_slot)
      plgpu.store(s["f3"], gk_val)
      del gk_val
      g_cl = plgpu.load(s["g_cl_smem"], layout=plgpu.Layout.WGMMA.reduce(0))
      c_val = fwd_lib.load_f32(s["f2"])
      c_mid = jnp.maximum(
          _F32(0.5) * jnp.min(c_val, axis=0), _F32(-fwd_lib.EXP_CLIP)
      )
      c_tilde = jnp.clip(
          c_val - fwd_lib.col_bcast(c_mid),
          _F32(-fwd_lib.EXP_CLIP),
          _F32(fwd_lib.EXP_CLIP),
      )
      del c_val
      drs_e = fwd_lib.load_f32(s["f0"]) * jnp.exp(c_tilde)
      del c_tilde
      plgpu.store(s["f0"], drs_e)
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["f0"], _raw(dr_g))
      g_r = drs_e * fwd_lib.load_f32(s["f1"])
      del drs_e
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.copy_gmem_to_smem(g_bk_g.at[bi, hi, ci], s["f1"], s["bar_g"])
      plgpu.copy_gmem_to_smem(das_g.at[bi, hi, ci], s["f0"], s["bar_a1"])
      plgpu.barrier_wait(s["bar_g"])
      plgpu.store(s["f1"], fwd_lib.load_f32(s["f1"]) + g_r)
      del g_r
      plgpu.commit_smem()

      plgpu.barrier_wait(s["bar_a1"])
      ld = jnp.minimum(fwd_lib.load_f32(s["f3"]), _F32(0.0))
      c_ex_tilde = jnp.clip(
          fwd_lib.load_f32(s["f2"]) - ld - fwd_lib.col_bcast(c_mid),
          _F32(-fwd_lib.EXP_CLIP),
          _F32(fwd_lib.EXP_CLIP),
      )
      del ld, c_mid
      exp_ex = jnp.exp(c_ex_tilde)
      del c_ex_tilde
      das_e = fwd_lib.load_f32(s["f0"]) * exp_ex
      del exp_ex
      plgpu.store(s["f0"], das_e)
      del das_e
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["f0"], _raw(da_g))
      plgpu.copy_gmem_to_smem(_raw(a_g), s["f2"], s["bar_a2"])
      plgpu.barrier_wait(s["bar_a2"])
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      g_ex = fwd_lib.load_f32(s["f0"]) * fwd_lib.load_f32(s["f2"])
      plgpu.store(s["f2"], g_ex)
      plgpu.store(s["f0"], fwd_lib.load_f32(s["f1"]) + g_ex)
      del g_ex
      plgpu.commit_smem()

    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    fwd_lib.store_split3_smem(
        s["f0"], "upper", s["tri"], s["p0"], s["p1"], s["p2"]
    )
    suffix = fwd_lib.ones_matmul(s["tri"], s["p0"], s["p1"], s["p2"])
    dld = suffix - fwd_lib.load_f32(s["f2"]) + fwd_lib.col_bcast(g_cl)
    del suffix, g_cl
    dgk = jnp.where(fwd_lib.load_f32(s["f3"]) <= _F32(0.0), dld, _F32(0.0))
    del dld
    plgpu.commit_smem()
    dgk_slot = s["p0"] if gk_is_bf16 else s["f0"]
    plgpu.store(dgk_slot, dgk.astype(gk_dtype))
    del dgk
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(dgk_slot, _raw(dgk_g))
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads, nc),
      grid_names=("b", "h", "c"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name=(
          "rwkv7_k0_bwd_raw_bf16_sm90"
          if (is_bf16 and bf16_chunks)
          else "rwkv7_k0_bwd_raw_sm90"
      ),
  )
  return compiled(r, gk, a, das, drs, dv1, dv2, c, g_bk, g_cl)


def rwkv7_mgpu_bwd(
    q: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    grad_out: Array,
    *,
    residuals: tuple[Any, ...],
    chunk_size: int = _CHUNK_LEN,
    scale: float | None = None,
    reset: Array | None = None,
    initial_state: Array | None = None,
    d_final_state: Array | None = None,
    approx_math: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array, Array | None]:
  """Runs the Hopper SM90 RWKV-7 K2 + K1 + K0 backward pipeline."""
  fwd_lib.validate_inputs(
      q,
      k,
      v,
      alpha,
      beta,
      gk,
      chunk_size=chunk_size,
      initial_state=initial_state,
      grad_out=grad_out,
      d_final_state=d_final_state,
  )
  bsz, t_len, heads, k_dim = q.shape
  if scale is None:
    scale = float(k_dim**-0.5)

  (
      a_s,
      r_s,
      b_s,
      k_s,
      v_f,
      bt,
      kt,
      s0_decay,
      s0_mid_decay,
      inv,
      wp_raw,
      u0_raw,
      qo,
      states,
  ) = residuals

  io_dtype = jnp.result_type(q, k, v, alpha, beta)
  bf16_chunks = jnp.dtype(a_s.dtype) == jnp.dtype(_BF16)

  q_scaled = q if scale == 1.0 else (q.astype(_F32) * scale).astype(q.dtype)
  r_in, k_in, a_in, b_in = (
      x.astype(io_dtype) for x in (q_scaled, k, alpha, beta)
  )
  gk_in = gk
  if d_final_state is None:
    d_final_vk = jnp.zeros((bsz, heads, _HEAD_DIM, _HEAD_DIM), dtype=_F32)
  else:
    d_final_vk = jnp.swapaxes(d_final_state.astype(_F32), -1, -2)

  reset_mask = None if reset is None else jnp.asarray(reset, dtype=jnp.bool_)
  seg, first, last_f, keep_f = fwd_lib.seg_masks(
      reset_mask, _CHUNK_LEN, _HEAD_DIM
  )
  nc = t_len // _CHUNK_LEN
  orig_shape = (bsz, heads, nc, _CHUNK_LEN, _HEAD_DIM)
  u0 = u0_raw.reshape(orig_shape)
  wp = wp_raw.reshape(orig_shape)
  if first is not None:
    row_mask = first[:, None, :, :, None]
    wp = jnp.where(row_mask, wp, jnp.asarray(0.0, wp.dtype))

  if seg is None:
    seg_flat = None
  else:
    seg_flat = jnp.broadcast_to(
        seg[:, None, :, :], (bsz, heads, nc, _CHUNK_LEN)
    ).reshape(-1, _CHUNK_LEN)

  if bf16_chunks:
    dy_b = grad_out.astype(_BF16)
    if bsz * heads >= _K2_BWD_FUSED_MIN_CTAS:
      du, dwp, dqo, dbt, dkt, dv_k2, ds0_decay, d_init_vk = (
          _run_k2_bwd_fused_kernel_bf16(
              wp,
              u0,
              qo,
              bt,
              kt,
              v_f,
              s0_decay,
              s0_mid_decay,
              states,
              dy_b,
              d_final_vk,
              approx_math=approx_math,
          )
      )
    else:
      ds_next, du, d_init_vk = _run_k2_bwd_kernel_bf16(
          wp,
          qo,
          bt,
          s0_decay,
          s0_mid_decay,
          dy_b,
          d_final_vk,
          approx_math=approx_math,
      )
      dwp, dqo, dbt, dkt, dv_k2, ds0_decay = _run_k2_bwd_local_kernel_bf16(
          wp,
          u0,
          kt,
          v_f,
          states,
          s0_mid_decay,
          dy_b,
          ds_next,
          du,
          approx_math=approx_math,
      )
    if first is not None:
      row_mask = first[:, None, :, :, None]
      z0 = jnp.asarray(0.0, _BF16)
      dwp = jnp.where(row_mask, dwp, z0)
      dqo = jnp.where(row_mask, dqo, z0)
    das_f, drs_f, dbs_f, dks_f, dvs_f = _run_k1_intra_bwd_kernel_bf16(
        a_s.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        r_s.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        b_s.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        k_s.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        v_f.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        inv,
        wp_raw,
        u0_raw,
        dwp.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        du.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        dqo.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        dy_b,
        seg=seg_flat,
        bthn_shape=(bsz, heads, nc),
        approx_math=approx_math,
    )
  else:
    dy_in = grad_out.astype(io_dtype)
    ds_next, dut, d_init_vk = _run_k2_bwd_kernel_f32(
        wp,
        qo,
        bt,
        s0_decay,
        s0_mid_decay,
        dy_in,
        d_final_vk,
        approx_math=approx_math,
    )
    du, dwp, dqo, dbt, dkt, dv_k2, ds0_decay, dy_chunk = (
        _run_k2_bwd_local_kernel_f32(
            wp,
            u0,
            kt,
            v_f,
            states,
            s0_mid_decay,
            dy_in,
            ds_next,
            dut,
            approx_math=approx_math,
        )
    )
    if first is not None:
      row_mask = first[:, None, :, :, None]
      z0 = jnp.asarray(0.0, _F32)
      dwp = jnp.where(row_mask, dwp, z0)
      dqo = jnp.where(row_mask, dqo, z0)
    das_f, drs_f, dbs_f, dks_f, dvs_f = _run_k1_intra_bwd_kernel_f32(
        a_s.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        r_s.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        b_s.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        k_s.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        v_f.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        inv,
        wp_raw,
        u0_raw,
        dwp.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        du.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        dqo.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        dy_chunk.reshape(-1, _CHUNK_LEN, _HEAD_DIM),
        seg=seg_flat,
        approx_math=approx_math,
    )

  das = das_f.reshape(orig_shape)
  drs = drs_f.reshape(orig_shape)
  dbs = dbs_f.reshape(orig_shape)
  dks = dks_f.reshape(orig_shape)
  dv_k1 = dvs_f.reshape(orig_shape)

  db, dk, c, g_bk, g_cl = _run_k0_bwd_bk_kernel(
      gk_in,
      b_in,
      k_in,
      dbs,
      dks,
      dbt,
      dkt,
      ds0_decay.astype(_F32),
      last_f,
      keep_f,
      approx_math=approx_math,
  )
  dr, da, dv, dgk = _run_k0_bwd_raw_kernel(
      r_in,
      gk_in,
      a_in,
      das,
      drs,
      dv_k1,
      dv_k2,
      c,
      g_bk,
      g_cl,
      approx_math=approx_math,
  )

  dq = dr if scale == 1.0 else (dr.astype(_F32) * scale).astype(q.dtype)
  d_s0 = (
      None
      if initial_state is None
      else jnp.swapaxes(d_init_vk, -1, -2).astype(initial_state.dtype)
  )
  return (
      dq.astype(q.dtype),
      dk.astype(k.dtype),
      dv.astype(v.dtype),
      da.astype(alpha.dtype),
      db.astype(beta.dtype),
      dgk.astype(gk.dtype),
      d_s0,
  )
