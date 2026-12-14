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
"""Pallas Mosaic TPU kernels for the dense indexer KD loss."""

import dataclasses
import functools
from typing import NamedTuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.indexer_kd import reference

# Dimensions.
#   T, S, H, C, J, D  as in reference.py
#   tq, tk            query / key tile extents
#   nq, nk            grid extents: nq = T // tq, nk = S // tk
#   R  = tq * H       teacher rows of a query tile, query-major
#   RJ = tq * J       student rows of a query tile, query-major
#
# Every kernel recomputes its teacher and student tiles from the inputs, so no
# [T, S] tensor reaches HBM. Grid (nq, nk) unless stated otherwise.
#   stats:  per-(query, head) teacher lse and per-query student lse, online.
#   kl:     per-query KL and c = sum_s P Q / (Q + EPS).
#   dq:     dqi and dw from dscore = g * -Q (P / (Q + EPS) - c).
#   dk:     dk from the same dscore, grid (nk, nq).

_EPS = reference.EPS
_LSE_INIT = -1e30
_NT = (((1,), (1,)), ((), ()))  # [m, d] x [n, d] -> [m, n]
_NN = (((1,), (0,)), ((), ()))  # [m, d] x [d, n] -> [m, n]
_TN = (((0,), (0,)), ((), ()))  # [d, m] x [d, n] -> [m, n]


@dataclasses.dataclass(frozen=True)
class _Params:
  tq: int
  tk: int
  fp32_scores: bool
  vmem_limit_bytes: int | None
  interpret: bool


class _Dims(NamedTuple):
  T: int
  S: int
  H: int
  C: int
  J: int
  D: int
  nq: int
  nk: int


def check_tiling(
    *, T: int, S: int, H: int, J: int, block_q: int, block_k: int
) -> None:
  """Raises `ValueError` if the shapes cannot be tiled by the blocks."""
  if min(T, S, H, J, block_q, block_k) <= 0:
    raise ValueError(
        f"T ({T}), S ({S}), H ({H}), J ({J}), block_q ({block_q}) and block_k"
        f" ({block_k}) must be positive."
    )
  if block_q % 8 or T % block_q:
    raise ValueError(
        f"block_q ({block_q}) must be a multiple of 8 dividing T ({T})."
    )
  if block_k % 128 or S % block_k:
    raise ValueError(
        f"block_k ({block_k}) must be a multiple of 128 dividing S ({S})."
    )
  # The kernels fold heads into the sublane axis ([tq, H, tk] <-> [R, tk]),
  # which keeps the native tiling only for multiples of 8.
  if H % 8 or J % 8:
    raise ValueError(f"H ({H}) and J ({J}) must be multiples of 8.")


def _teacher_dot(x: jax.Array, y: jax.Array) -> jax.Array:
  # bf16 products are exact in f32, so DEFAULT loses nothing for bf16 inputs.
  precision = (
      lax.Precision.HIGHEST if x.dtype == jnp.float32 else lax.Precision.DEFAULT
  )
  return lax.dot_general(
      x, y, _NT, precision=precision, preferred_element_type=jnp.float32
  )


def _student_dot(
    x: jax.Array, y: jax.Array, dims, fp32_scores: bool
) -> jax.Array:
  if fp32_scores:
    return lax.dot_general(
        x.astype(jnp.float32),
        y.astype(jnp.float32),
        dims,
        precision=lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
  return lax.dot_general(
      x.astype(y.dtype), y, dims, preferred_element_type=jnp.float32
  )


def _repeat_rows(x: jax.Array, num_heads: int) -> jax.Array:
  """[tq, tk] -> [tq * num_heads, tk], each row repeated per head."""
  tq, tk = x.shape
  x = jnp.broadcast_to(x[:, None, :], (tq, num_heads, tk))
  return x.reshape(tq * num_heads, tk)


def _tile_scores(
    q_abs_ref,  # [1, R, C]
    qi_ref,  # [1, RJ, D]
    w_ref,  # [1, tq, J] f32
    q_pos_ref,  # [1, tq, 1] i32
    q_seg_ref,  # [1, tq, 1] i32
    latents_ref,  # [tk, C]
    k_ref,  # [tk, D]
    kv_seg_ref,  # [1, 1, tk] i32
    k_i: jax.Array,
    *,
    num_heads: int,
    fp32_scores: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Returns masked teacher logits, masked scores, ReLU input and mask."""
  _, tq, J = w_ref.shape
  tk = k_ref.shape[0]
  k_pos = k_i * tk + lax.broadcasted_iota(jnp.int32, (1, tk), 1)
  visible = (k_pos <= q_pos_ref[0]) & (kv_seg_ref[0] == q_seg_ref[0])
  z = _teacher_dot(q_abs_ref[0], latents_ref[...])  # [R, tk]
  z = jnp.where(_repeat_rows(visible, num_heads), z, -jnp.inf)
  a = _student_dot(qi_ref[0], k_ref[...], _NT, fp32_scores)  # [RJ, tk]
  relu_a = jnp.maximum(a, 0.0).reshape(tq, J, tk)
  score = jnp.sum(relu_a * w_ref[0][:, :, None], axis=1)  # [tq, tk]
  score = jnp.where(visible, score, -jnp.inf)
  return z, score, a, visible


def _teacher_probs(z: jax.Array, lse_t: jax.Array, num_heads: int) -> jax.Array:
  """[R, tk] logits and [R, 1] lse -> [tq, tk] head-averaged probabilities."""
  R, tk = z.shape
  p = jnp.exp(z - lse_t).reshape(R // num_heads, num_heads, tk)
  return jnp.sum(p, axis=1) * (1.0 / (num_heads + _EPS))


def _online_lse(m_scratch, l_scratch, x: jax.Array) -> None:
  m_prev = m_scratch[...]
  m_next = jnp.maximum(m_prev, jnp.max(x, axis=1, keepdims=True))
  l_scratch[...] = l_scratch[...] * jnp.exp(m_prev - m_next) + jnp.sum(
      jnp.exp(x - m_next), axis=1, keepdims=True
  )
  m_scratch[...] = m_next


def _finish_lse(m_scratch, l_scratch) -> jax.Array:
  return m_scratch[...] + jnp.log(jnp.maximum(l_scratch[...], 1e-30))


def _score_grads(
    tiles: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    w: jax.Array,  # [tq, J] f32
    lse_t: jax.Array,  # [R, 1] f32
    lse_s: jax.Array,  # [tq, 1] f32
    c: jax.Array,  # [tq, 1] f32
    g: jax.Array,  # [tq, 1] f32
    num_heads: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns d(ReLU input) [RJ, tk], dscore [tq, tk] and relu(a) [RJ, tk]."""
  z, score, a, visible = tiles
  p = _teacher_probs(z, lse_t, num_heads)
  q = jnp.exp(jnp.minimum(score - lse_s, 0.0))
  dscore = jnp.where(visible, -q * (p / (q + _EPS) - c), 0.0) * g
  tq, tk = dscore.shape
  J = w.shape[1]
  da = (dscore[:, None, :] * w[:, :, None]).reshape(tq * J, tk)
  da = jnp.where(a > 0, da, 0.0)
  return da, dscore, jnp.maximum(a, 0.0)


def _stats_kernel(
    # Scalar prefetch.
    k_end_smem_ref,  # [nq] i32  key tiles needed by each query tile
    # Inputs.
    q_abs_ref,  # [1, R, C]
    qi_ref,  # [1, RJ, D]
    w_ref,  # [1, tq, J] f32
    q_pos_ref,  # [1, tq, 1] i32
    q_seg_ref,  # [1, tq, 1] i32
    latents_ref,  # [tk, C]
    k_ref,  # [tk, D]
    kv_seg_ref,  # [1, 1, tk] i32
    # Outputs.
    lse_t_ref,  # [1, R, 1] f32
    lse_s_ref,  # [1, tq, 1] f32
    # Scratch.
    m_t_scratch,  # [R, 1] f32
    l_t_scratch,  # [R, 1] f32
    m_s_scratch,  # [tq, 1] f32
    l_s_scratch,  # [tq, 1] f32
    *,
    num_heads: int,
    nk: int,
    fp32_scores: bool,
):
  """Teacher and student log-sum-exp over the visible keys."""
  q_i, k_i = pl.program_id(0), pl.program_id(1)

  @pl.when(k_i == 0)
  def _():
    m_t_scratch[...] = jnp.full(m_t_scratch.shape, _LSE_INIT, jnp.float32)
    l_t_scratch[...] = jnp.zeros(l_t_scratch.shape, jnp.float32)
    m_s_scratch[...] = jnp.full(m_s_scratch.shape, _LSE_INIT, jnp.float32)
    l_s_scratch[...] = jnp.zeros(l_s_scratch.shape, jnp.float32)

  @pl.when(k_i < k_end_smem_ref[q_i])
  def _():
    z, score, _, _ = _tile_scores(
        q_abs_ref,
        qi_ref,
        w_ref,
        q_pos_ref,
        q_seg_ref,
        latents_ref,
        k_ref,
        kv_seg_ref,
        k_i,
        num_heads=num_heads,
        fp32_scores=fp32_scores,
    )
    _online_lse(m_t_scratch, l_t_scratch, z)
    _online_lse(m_s_scratch, l_s_scratch, score)

  @pl.when(k_i == nk - 1)
  def _():
    lse_t_ref[0] = _finish_lse(m_t_scratch, l_t_scratch)
    lse_s_ref[0] = _finish_lse(m_s_scratch, l_s_scratch)


def _kl_kernel(
    # Scalar prefetch.
    k_end_smem_ref,  # [nq] i32
    # Inputs.
    q_abs_ref,  # [1, R, C]
    qi_ref,  # [1, RJ, D]
    w_ref,  # [1, tq, J] f32
    q_pos_ref,  # [1, tq, 1] i32
    q_seg_ref,  # [1, tq, 1] i32
    latents_ref,  # [tk, C]
    k_ref,  # [tk, D]
    kv_seg_ref,  # [1, 1, tk] i32
    lse_t_ref,  # [1, R, 1] f32
    lse_s_ref,  # [1, tq, 1] f32
    # Outputs.
    kl_ref,  # [1, tq, 1] f32
    c_ref,  # [1, tq, 1] f32
    # Scratch.
    kl_scratch,  # [tq, 1] f32
    c_scratch,  # [tq, 1] f32
    *,
    num_heads: int,
    nk: int,
    fp32_scores: bool,
):
  """Per-query KL and the backward statistic c."""
  q_i, k_i = pl.program_id(0), pl.program_id(1)

  @pl.when(k_i == 0)
  def _():
    kl_scratch[...] = jnp.zeros(kl_scratch.shape, jnp.float32)
    c_scratch[...] = jnp.zeros(c_scratch.shape, jnp.float32)

  @pl.when(k_i < k_end_smem_ref[q_i])
  def _():
    z, score, _, visible = _tile_scores(
        q_abs_ref,
        qi_ref,
        w_ref,
        q_pos_ref,
        q_seg_ref,
        latents_ref,
        k_ref,
        kv_seg_ref,
        k_i,
        num_heads=num_heads,
        fp32_scores=fp32_scores,
    )
    p = _teacher_probs(z, lse_t_ref[0], num_heads)
    logq = jnp.minimum(score - lse_s_ref[0], 0.0)
    q = jnp.exp(logq)
    # Summed term by term: P log P and P log Q are each about log S while
    # their difference is near zero, so summing them apart cancels in f32.
    kl = jnp.where(visible, reference.kl_terms(p, logq), 0.0)
    kl_scratch[...] += jnp.sum(kl, axis=1, keepdims=True)
    c = jnp.where(visible, p * q / (q + _EPS), 0.0)
    c_scratch[...] += jnp.sum(c, axis=1, keepdims=True)

  @pl.when(k_i == nk - 1)
  def _():
    kl_ref[0] = kl_scratch[...]
    c_ref[0] = c_scratch[...]


def _dq_kernel(
    # Scalar prefetch.
    k_end_smem_ref,  # [nq] i32
    # Inputs.
    q_abs_ref,  # [1, R, C]
    qi_ref,  # [1, RJ, D]
    w_ref,  # [1, tq, J] f32
    q_pos_ref,  # [1, tq, 1] i32
    q_seg_ref,  # [1, tq, 1] i32
    latents_ref,  # [tk, C]
    k_ref,  # [tk, D]
    kv_seg_ref,  # [1, 1, tk] i32
    lse_t_ref,  # [1, R, 1] f32
    lse_s_ref,  # [1, tq, 1] f32
    c_ref,  # [1, tq, 1] f32
    g_ref,  # [1, tq, 1] f32  output cotangent
    # Outputs.
    dqi_ref,  # [1, RJ, D] f32
    dw_ref,  # [1, tq, J] f32
    # Scratch.
    dqi_scratch,  # [RJ, D] f32
    dw_scratch,  # [tq, J] f32
    *,
    num_heads: int,
    nk: int,
    fp32_scores: bool,
):
  """dqi and dw, accumulated over the key tiles of a query tile."""
  q_i, k_i = pl.program_id(0), pl.program_id(1)

  @pl.when(k_i == 0)
  def _():
    dqi_scratch[...] = jnp.zeros(dqi_scratch.shape, jnp.float32)
    dw_scratch[...] = jnp.zeros(dw_scratch.shape, jnp.float32)

  @pl.when(k_i < k_end_smem_ref[q_i])
  def _():
    tiles = _tile_scores(
        q_abs_ref,
        qi_ref,
        w_ref,
        q_pos_ref,
        q_seg_ref,
        latents_ref,
        k_ref,
        kv_seg_ref,
        k_i,
        num_heads=num_heads,
        fp32_scores=fp32_scores,
    )
    da, dscore, relu_a = _score_grads(
        tiles,
        w_ref[0],
        lse_t_ref[0],
        lse_s_ref[0],
        c_ref[0],
        g_ref[0],
        num_heads,
    )
    tq, tk = dscore.shape
    J = dw_scratch.shape[1]
    dqi_scratch[...] += _student_dot(da, k_ref[...], _NN, fp32_scores)
    dw_scratch[...] += jnp.sum(
        relu_a.reshape(tq, J, tk) * dscore[:, None, :], axis=2
    )

  @pl.when(k_i == nk - 1)
  def _():
    dqi_ref[0] = dqi_scratch[...]
    dw_ref[0] = dw_scratch[...]


def _dk_kernel(
    # Scalar prefetch.
    q_max_smem_ref,  # [nq] i32  largest query position of each query tile
    q_first_smem_ref,  # [nk] i32  first query tile that sees each key tile
    # Inputs.
    q_abs_ref,  # [1, R, C]
    qi_ref,  # [1, RJ, D]
    w_ref,  # [1, tq, J] f32
    q_pos_ref,  # [1, tq, 1] i32
    q_seg_ref,  # [1, tq, 1] i32
    latents_ref,  # [tk, C]
    k_ref,  # [tk, D]
    kv_seg_ref,  # [1, 1, tk] i32
    lse_t_ref,  # [1, R, 1] f32
    lse_s_ref,  # [1, tq, 1] f32
    c_ref,  # [1, tq, 1] f32
    g_ref,  # [1, tq, 1] f32
    # Outputs.
    dk_ref,  # [tk, D] f32
    # Scratch.
    dk_scratch,  # [tk, D] f32
    *,
    num_heads: int,
    nq: int,
    fp32_scores: bool,
):
  """dk, accumulated over the query tiles of a key tile."""
  del q_first_smem_ref  # Only used by the index maps.
  k_i, q_i = pl.program_id(0), pl.program_id(1)
  tk = dk_ref.shape[0]

  @pl.when(q_i == 0)
  def _():
    dk_scratch[...] = jnp.zeros(dk_scratch.shape, jnp.float32)

  # Same test as the index maps: the blocks they substitute for masked query
  # tiles are never used.
  @pl.when(k_i * tk <= q_max_smem_ref[q_i])
  def _():
    tiles = _tile_scores(
        q_abs_ref,
        qi_ref,
        w_ref,
        q_pos_ref,
        q_seg_ref,
        latents_ref,
        k_ref,
        kv_seg_ref,
        k_i,
        num_heads=num_heads,
        fp32_scores=fp32_scores,
    )
    da, _, _ = _score_grads(
        tiles,
        w_ref[0],
        lse_t_ref[0],
        lse_s_ref[0],
        c_ref[0],
        g_ref[0],
        num_heads,
    )
    dk_scratch[...] += _student_dot(da, qi_ref[0], _TN, fp32_scores)

  @pl.when(q_i == nq - 1)
  def _():
    dk_ref[...] = dk_scratch[...]


def _input_specs(dims: _Dims, p: _Params, q_map, k_map, kv_seg_map):
  R, RJ = p.tq * dims.H, p.tq * dims.J
  return [
      pl.BlockSpec((1, R, dims.C), q_map),
      pl.BlockSpec((1, RJ, dims.D), q_map),
      pl.BlockSpec((1, p.tq, dims.J), q_map),
      pl.BlockSpec((1, p.tq, 1), q_map),
      pl.BlockSpec((1, p.tq, 1), q_map),
      pl.BlockSpec((p.tk, dims.C), k_map),
      pl.BlockSpec((p.tk, dims.D), k_map),
      pl.BlockSpec((1, 1, p.tk), kv_seg_map),
  ]


def _stat_specs(dims: _Dims, p: _Params, q_map, num: int):
  shapes = [(1, p.tq * dims.H, 1)] + [(1, p.tq, 1)] * (num - 1)
  return [pl.BlockSpec(s, q_map) for s in shapes]


# Query-major grid (q_i, k_i). Key tiles past the last one a query tile needs
# repeat that tile's index, so they issue no DMA.
def _qm_q_map(q_i, k_i, k_end_ref):
  del k_i, k_end_ref
  return q_i, 0, 0


def _qm_k_map(q_i, k_i, k_end_ref):
  return jnp.minimum(k_i, k_end_ref[q_i] - 1), 0


def _qm_kv_seg_map(q_i, k_i, k_end_ref):
  return jnp.minimum(k_i, k_end_ref[q_i] - 1), 0, 0


# Key-major grid (k_i, q_i). A query tile that does not see key tile k_i maps
# to the first tile that does, so runs of masked tiles (the whole causal
# triangle for monotonic positions) issue no new DMA.
def _km_q_map(k_i, q_i, q_max_ref, q_first_ref, *, tk: int):
  live = q_max_ref[q_i] >= k_i * tk
  return jnp.where(live, q_i, q_first_ref[k_i]), 0, 0


def _km_k_map(k_i, q_i, q_max_ref, q_first_ref):
  del q_i, q_max_ref, q_first_ref
  return k_i, 0


def _km_kv_seg_map(k_i, q_i, q_max_ref, q_first_ref):
  del q_i, q_max_ref, q_first_ref
  return k_i, 0, 0


def _compiler_params(p: _Params) -> pltpu.CompilerParams:
  return pltpu.CompilerParams(
      dimension_semantics=("parallel", "arbitrary"),
      vmem_limit_bytes=p.vmem_limit_bytes,
  )


def _prepare(q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, p: _Params):
  """Returns the kernel operands, dims and the causal tile bounds."""
  T, H, C = q_abs.shape
  S = latents.shape[0]
  _, J, D = qi.shape
  check_tiling(T=T, S=S, H=H, J=J, block_q=p.tq, block_k=p.tk)
  nq, nk = T // p.tq, S // p.tk
  dims = _Dims(T=T, S=S, H=H, C=C, J=J, D=D, nq=nq, nk=nk)
  q_max = jnp.max(q_pos.reshape(nq, p.tq), axis=1)
  k_end = jnp.clip(q_max // p.tk + 1, 1, nk).astype(jnp.int32)
  k_start = jnp.arange(nk, dtype=jnp.int32) * p.tk
  q_ids = jnp.arange(nq, dtype=jnp.int32)
  q_first = jnp.min(
      jnp.where(q_max[None, :] >= k_start[:, None], q_ids[None, :], nq - 1),
      axis=1,
  ).astype(jnp.int32)
  operands = (
      q_abs.reshape(nq, p.tq * H, C),
      qi.reshape(nq, p.tq * J, D),
      w.astype(jnp.float32).reshape(nq, p.tq, J),
      q_pos.reshape(nq, p.tq, 1),
      q_seg.reshape(nq, p.tq, 1),
      latents,
      k,
      kv_seg.reshape(nk, 1, p.tk),
  )
  return operands, dims, (k_end, q_max.astype(jnp.int32), q_first)


def _forward(operands, dims: _Dims, k_end, p: _Params):
  R, tq = p.tq * dims.H, p.tq
  specs = _input_specs(dims, p, _qm_q_map, _qm_k_map, _qm_kv_seg_map)
  kernel_kwargs = dict(num_heads=dims.H, nk=dims.nk, fp32_scores=p.fp32_scores)
  lse_t, lse_s = pl.pallas_call(
      functools.partial(_stats_kernel, **kernel_kwargs),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(dims.nq, dims.nk),
          in_specs=specs,
          out_specs=_stat_specs(dims, p, _qm_q_map, 2),
          scratch_shapes=[pltpu.VMEM((R, 1), jnp.float32)] * 2
          + [pltpu.VMEM((tq, 1), jnp.float32)] * 2,
      ),
      out_shape=[
          jax.ShapeDtypeStruct((dims.nq, R, 1), jnp.float32),
          jax.ShapeDtypeStruct((dims.nq, tq, 1), jnp.float32),
      ],
      compiler_params=_compiler_params(p),
      interpret=p.interpret,
      name="indexer_kd_dense_stats",
  )(k_end, *operands)
  kl, c = pl.pallas_call(
      functools.partial(_kl_kernel, **kernel_kwargs),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(dims.nq, dims.nk),
          in_specs=specs + _stat_specs(dims, p, _qm_q_map, 2),
          out_specs=_stat_specs(dims, p, _qm_q_map, 3)[1:],
          scratch_shapes=[pltpu.VMEM((tq, 1), jnp.float32)] * 2,
      ),
      out_shape=[jax.ShapeDtypeStruct((dims.nq, tq, 1), jnp.float32)] * 2,
      compiler_params=_compiler_params(p),
      interpret=p.interpret,
      name="indexer_kd_dense_kl",
  )(k_end, *operands, lse_t, lse_s)
  return kl.reshape(dims.T), (lse_t, lse_s, c)


def _backward(operands, dims: _Dims, stats, g, bounds, p: _Params):
  k_end, q_max, q_first = bounds
  RJ, tq = p.tq * dims.J, p.tq
  g = g.astype(jnp.float32).reshape(dims.nq, tq, 1)
  dqi, dw = pl.pallas_call(
      functools.partial(
          _dq_kernel, num_heads=dims.H, nk=dims.nk, fp32_scores=p.fp32_scores
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(dims.nq, dims.nk),
          in_specs=_input_specs(dims, p, _qm_q_map, _qm_k_map, _qm_kv_seg_map)
          + _stat_specs(dims, p, _qm_q_map, 4),
          out_specs=[
              pl.BlockSpec((1, RJ, dims.D), _qm_q_map),
              pl.BlockSpec((1, tq, dims.J), _qm_q_map),
          ],
          scratch_shapes=[
              pltpu.VMEM((RJ, dims.D), jnp.float32),
              pltpu.VMEM((tq, dims.J), jnp.float32),
          ],
      ),
      out_shape=[
          jax.ShapeDtypeStruct((dims.nq, RJ, dims.D), jnp.float32),
          jax.ShapeDtypeStruct((dims.nq, tq, dims.J), jnp.float32),
      ],
      compiler_params=_compiler_params(p),
      interpret=p.interpret,
      name="indexer_kd_dense_dq",
  )(k_end, *operands, *stats, g)
  km_q_map = functools.partial(_km_q_map, tk=p.tk)
  dk = pl.pallas_call(
      functools.partial(
          _dk_kernel, num_heads=dims.H, nq=dims.nq, fp32_scores=p.fp32_scores
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(dims.nk, dims.nq),
          in_specs=_input_specs(dims, p, km_q_map, _km_k_map, _km_kv_seg_map)
          + _stat_specs(dims, p, km_q_map, 4),
          out_specs=pl.BlockSpec((p.tk, dims.D), _km_k_map),
          scratch_shapes=[pltpu.VMEM((p.tk, dims.D), jnp.float32)],
      ),
      out_shape=jax.ShapeDtypeStruct((dims.S, dims.D), jnp.float32),
      compiler_params=_compiler_params(p),
      interpret=p.interpret,
      name="indexer_kd_dense_dk",
  )(q_max, q_first, *operands, *stats, g)
  return (
      dqi.reshape(dims.T, dims.J, dims.D),
      dw.reshape(dims.T, dims.J),
      dk,
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(8,))
def _dense_kd(q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, p: _Params):
  return _dense_kd_fwd(q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, p)[0]


def _dense_kd_fwd(q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, p: _Params):
  operands, dims, bounds = _prepare(
      q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, p
  )
  kl, stats = _forward(operands, dims, bounds[0], p)
  return kl, (q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, stats)


def _dense_kd_bwd(p: _Params, res, g):
  q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, stats = res
  operands, dims, bounds = _prepare(
      q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, p
  )
  dqi, dw, dk = _backward(operands, dims, stats, g, bounds, p)
  # The teacher takes no gradient; positions and segment ids are integers.
  return (
      None,
      None,
      dqi.astype(qi.dtype),
      dw.astype(w.dtype),
      dk.astype(k.dtype),
      None,
      None,
      None,
  )


_dense_kd.defvjp(_dense_kd_fwd, _dense_kd_bwd)


def indexer_kd_dense(
    q_abs: jax.Array,
    latents: jax.Array,
    qi: jax.Array,
    w: jax.Array,
    k: jax.Array,
    *,
    q_positions: jax.Array | None = None,
    q_segment_ids: jax.Array | None = None,
    kv_segment_ids: jax.Array | None = None,
    block_q: int,
    block_k: int,
    fp32_scores: bool = False,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
  """Dense indexer KD loss per query, `[*B, T]`; see `reference.py`."""
  p = _Params(
      tq=block_q,
      tk=block_k,
      fp32_scores=fp32_scores,
      vmem_limit_bytes=vmem_limit_bytes,
      interpret=interpret,
  )

  def fn(q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg):
    T, S = q_abs.shape[0], latents.shape[0]
    q_pos, q_seg, kv_seg = reference.default_positions_and_segments(
        T, S, q_pos, q_seg, kv_seg
    )
    return _dense_kd(q_abs, latents, qi, w, k, q_pos, q_seg, kv_seg, p)

  return reference.map_batch_dims(
      fn,
      q_abs.ndim - 3,
      q_abs,
      latents,
      qi,
      w,
      k,
      q_positions,
      q_segment_ids,
      kv_segment_ids,
      use_vmap=False,
  )
