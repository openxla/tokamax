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
"""Boundary-pivoted tree and triangular-solve helpers for ``xla_chunked``."""

import functools

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.muir import reference

LEAF_SIZE = 8


def dot(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    lhs_t: bool = False,
    rhs_t: bool = False,
    high_prec: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.float32,
) -> jax.Array:
  """Batched matmul with float32 accumulation.

  Centralizes batched ``dot_general`` transpose flags, ``HIGHEST``/``DEFAULT``
  precision, operand casting, and ``float32`` accumulation across the chunkwise
  forward pass and custom VJP contractions.
  """
  ca = (lhs.ndim - 2,) if lhs_t else (lhs.ndim - 1,)
  cb = (rhs.ndim - 1,) if rhs_t else (rhs.ndim - 2,)
  b_dims = tuple(range(lhs.ndim - 2))
  in_dt = jnp.float32 if high_prec else jnp.bfloat16
  prec = jax.lax.Precision.HIGHEST if high_prec else jax.lax.Precision.DEFAULT
  return jax.lax.dot_general(
      lhs.astype(in_dt),
      rhs.astype(in_dt),
      ((ca, cb), (b_dims, b_dims)),
      precision=prec,
      preferred_element_type=jnp.float32,
  ).astype(out_dtype)


def _tril_2x2(a00: jax.Array, a10: jax.Array, a11: jax.Array) -> jax.Array:
  """Assembles a 2x2 block lower-triangular matrix [[a00, 0], [a10, a11]]."""
  z01 = jnp.zeros(
      (*a00.shape[:-2], a00.shape[-2], a11.shape[-1]), dtype=a00.dtype
  )
  return jnp.concatenate(
      [
          jnp.concatenate([a00, z01], axis=-1),
          jnp.concatenate([a10, a11], axis=-1),
      ],
      axis=-2,
  )


def _diag_blocks(mat: jax.Array, blk: int) -> jax.Array:
  """Extracts diagonal ``blk x blk`` blocks from ``[..., C, C]``."""
  nb = mat.shape[-1] // blk
  diag = jnp.diagonal(
      mat.reshape(*mat.shape[:-2], nb, blk, nb, blk), axis1=-4, axis2=-2
  )
  return jnp.moveaxis(diag, -1, -3)


def _leaf_blocks(
    q_b: jax.Array,
    k_b: jax.Array,
    kh_b: jax.Array,
    lam_b: jax.Array,
    work_dtype: jax.typing.DTypeLike,
) -> tuple[jax.Array, jax.Array]:
  """Evaluates causal readout M_leaf and strict lower L_leaf on 8x8 leaves."""
  leaf = q_b.shape[-2]
  stril = jnp.tri(leaf, leaf, k=-1, dtype=jnp.bool_)
  tril = jnp.tri(leaf, leaf, k=0, dtype=jnp.bool_)
  d_raw = reference.clamp_nonpositive(
      lam_b[..., :, None, :] - lam_b[..., None, :, :]
  )
  k_dec = k_b[..., None, :, :].astype(jnp.float32) * jnp.exp(
      jnp.where(tril[..., None], d_raw, 0.0)
  )
  l_blk = jnp.where(
      stril,
      jnp.sum(kh_b[..., :, None, :].astype(jnp.float32) * k_dec, axis=-1),
      0.0,
  )
  m_blk = jnp.where(
      tril,
      jnp.sum(q_b[..., :, None, :].astype(jnp.float32) * k_dec, axis=-1),
      0.0,
  )
  return m_blk.astype(work_dtype), l_blk


def _leaf_l_blocks(
    k_b: jax.Array,
    kh_b: jax.Array,
    lam_b: jax.Array,
) -> jax.Array:
  """Evaluates strict lower L_leaf on 8x8 leaves for T^{-1} recomputation."""
  leaf = k_b.shape[-2]
  stril = jnp.tri(leaf, leaf, k=-1, dtype=jnp.bool_)
  d_raw = reference.clamp_nonpositive(
      lam_b[..., :, None, :] - lam_b[..., None, :, :]
  )
  k_dec = k_b[..., None, :, :].astype(jnp.float32) * jnp.exp(
      jnp.where(stril[..., None], d_raw, 0.0)
  )
  return jnp.where(
      stril,
      jnp.sum(kh_b[..., :, None, :].astype(jnp.float32) * k_dec, axis=-1),
      0.0,
  )


def _neumann_inv(l_mat: jax.Array) -> jax.Array:
  """Computes exact nilpotent Neumann inverse (I + L)^{-1} on 8x8 leaves."""
  n0 = l_mat.shape[-1]
  eye = jnp.eye(n0, dtype=jnp.float32)
  t_inv = eye - l_mat
  l_pow = l_mat
  step = 2
  while step < n0:
    l_pow = jnp.tril(dot(l_pow, l_pow, high_prec=True), k=-step)
    t_inv = jnp.tril(t_inv + dot(t_inv, l_pow, high_prec=True), k=-1) + eye
    step *= 2
  return t_inv


def _split_level(
    q_hat: jax.Array,
    k: jax.Array,
    k_hat: jax.Array,
    lam: jax.Array,
    n: int,
):
  """Splits chunk operands into width-``n`` halves with pivot decays."""
  prefix = q_hat.shape[:-2]
  chunk_size, d_k = q_hat.shape[-2:]
  p_shape = (*prefix, chunk_size // (2 * n), 2 * n, d_k)
  q_p, k_p, kh_p, lam_p = [
      t.reshape(p_shape).astype(jnp.float32) for t in (q_hat, k, k_hat, lam)
  ]
  k_l, lam_l = k_p[..., :n, :], lam_p[..., :n, :]
  q_r, kh_r, lam_r = q_p[..., n:, :], kh_p[..., n:, :], lam_p[..., n:, :]
  lam_piv = lam_l[..., -1:, :]
  pi_r = jnp.exp(reference.clamp_nonpositive(lam_r - lam_piv))
  pi_l = jnp.exp(reference.clamp_nonpositive(lam_piv - lam_l))
  return k_l, q_r, kh_r, lam_l, lam_r, lam_piv, pi_l, pi_r


def _recompute_t_inv(
    k: jax.Array,
    k_hat: jax.Array,
    lam: jax.Array,
    work_dtype: jax.typing.DTypeLike,
    high_prec: bool,
) -> jax.Array:
  """Recomputes T^{-1} = (I + L_strict)^{-1} in the custom VJP backward pass."""
  prefix = k.shape[:-2]
  chunk_size, d_k = k.shape[-2:]
  leaf_shape = (*prefix, chunk_size // LEAF_SIZE, LEAF_SIZE, d_k)
  k_b, kh_b, lam_b = [t.reshape(leaf_shape) for t in (k, k_hat, lam)]
  l_blk = _leaf_l_blocks(k_b, kh_b, lam_b)
  t_inv_blk = _neumann_inv(l_blk).astype(work_dtype)

  n = LEAF_SIZE
  while n < chunk_size:
    p_shape = (*prefix, chunk_size // (2 * n), 2 * n, d_k)
    k_p, kh_p, lam_p = [
        t.reshape(p_shape).astype(jnp.float32) for t in (k, k_hat, lam)
    ]
    k_l, lam_l = k_p[..., :n, :], lam_p[..., :n, :]
    kh_r, lam_r = kh_p[..., n:, :], lam_p[..., n:, :]
    lam_piv = lam_l[..., -1:, :]
    pi_r = jnp.exp(reference.clamp_nonpositive(lam_r - lam_piv))
    pi_l = jnp.exp(reference.clamp_nonpositive(lam_piv - lam_l))

    t_cross = dot(
        (kh_r * pi_r).astype(work_dtype),
        (k_l * pi_l).astype(work_dtype),
        rhs_t=True,
        high_prec=high_prec,
        out_dtype=work_dtype,
    )
    t_inv_l = t_inv_blk[..., 0::2, :, :]
    t_inv_r = t_inv_blk[..., 1::2, :, :]
    tc_tl = dot(t_cross, t_inv_l, high_prec=high_prec, out_dtype=work_dtype)
    x_21 = -dot(t_inv_r, tc_tl, high_prec=high_prec, out_dtype=work_dtype)
    t_inv_blk = _tril_2x2(t_inv_l, x_21, t_inv_r)
    n *= 2

  return t_inv_blk[..., 0, :, :]


def _build_and_solve_impl(
    q_hat: jax.Array,
    k: jax.Array,
    k_hat: jax.Array,
    lam: jax.Array,
    rhs: jax.Array,
    work_dtype: jax.typing.DTypeLike,
    high_prec: bool,
) -> tuple[jax.Array, jax.Array]:
  """Builds M and T^{-1} via boundary-pivoted merges and solves T Z = rhs."""
  prefix = q_hat.shape[:-2]
  chunk_size, d_k = q_hat.shape[-2:]
  leaf_shape = (*prefix, chunk_size // LEAF_SIZE, LEAF_SIZE, d_k)
  q_b, k_b, kh_b, lam_b = [
      t.reshape(leaf_shape) for t in (q_hat, k, k_hat, lam)
  ]
  m_blk, l_blk = _leaf_blocks(q_b, k_b, kh_b, lam_b, work_dtype)
  t_inv_blk = _neumann_inv(l_blk).astype(work_dtype)

  n = LEAF_SIZE
  while n < chunk_size:
    k_l, q_r, kh_r, _, _, _, pi_l, pi_r = _split_level(q_hat, k, k_hat, lam, n)
    lhs_r = jnp.concatenate([kh_r * pi_r, q_r * pi_r], axis=-2).astype(
        work_dtype
    )
    rhs_l = (k_l * pi_l).astype(work_dtype)
    tm_cross = dot(
        lhs_r, rhs_l, rhs_t=True, high_prec=high_prec, out_dtype=work_dtype
    )
    t_cross, m_cross = tm_cross[..., :n, :], tm_cross[..., n:, :]

    t_inv_l = t_inv_blk[..., 0::2, :, :]
    t_inv_r = t_inv_blk[..., 1::2, :, :]
    tc_tl = dot(t_cross, t_inv_l, high_prec=high_prec, out_dtype=work_dtype)
    x_21 = -dot(t_inv_r, tc_tl, high_prec=high_prec, out_dtype=work_dtype)
    t_inv_blk = _tril_2x2(t_inv_l, x_21, t_inv_r)
    m_blk = _tril_2x2(m_blk[..., 0::2, :, :], m_cross, m_blk[..., 1::2, :, :])
    n *= 2

  m_mat = m_blk[..., 0, :, :]
  t_inv = t_inv_blk[..., 0, :, :]
  z_sol = dot(t_inv, rhs, high_prec=high_prec, out_dtype=work_dtype)
  return m_mat, z_sol


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def build_and_solve(
    q_hat: jax.Array,
    k: jax.Array,
    k_hat: jax.Array,
    lam: jax.Array,
    rhs: jax.Array,
    work_dtype: jax.typing.DTypeLike,
    high_prec: bool,
) -> tuple[jax.Array, jax.Array]:
  """Builds intra-chunk readout M and solves (I + L_strict) Z = rhs."""
  return _build_and_solve_impl(q_hat, k, k_hat, lam, rhs, work_dtype, high_prec)


def _build_and_solve_fwd(
    q_hat: jax.Array,
    k: jax.Array,
    k_hat: jax.Array,
    lam: jax.Array,
    rhs: jax.Array,
    work_dtype: jax.typing.DTypeLike,
    high_prec: bool,
):
  m_mat, z_sol = _build_and_solve_impl(
      q_hat, k, k_hat, lam, rhs, work_dtype, high_prec
  )
  # Omit t_inv from VJP residuals and rematerialize it in backward to avoid
  # keeping O(C^2) triangular inverses live across forward and backward.
  return (m_mat, z_sol), (q_hat, k, k_hat, lam, z_sol)


def _build_and_solve_bwd(
    work_dtype: jax.typing.DTypeLike,
    high_prec: bool,
    res: tuple[jax.Array, ...],
    cotangents: tuple[jax.Array, jax.Array],
):
  """Custom VJP recomputing T^{-1} and bounded boundary-pivot decays."""
  q_hat, k, k_hat, lam, z_sol = res
  dm, dz = cotangents
  prefix = q_hat.shape[:-2]
  chunk_size, d_k = q_hat.shape[-2:]

  t_inv = _recompute_t_inv(k, k_hat, lam, work_dtype, high_prec)

  # Adjoint of Z = T^{-1} rhs: drhs = T^{-T} dz and dL = -stril(drhs Z^T).
  drhs = dot(t_inv, dz, lhs_t=True, high_prec=high_prec, out_dtype=jnp.float32)
  dl = -jnp.tril(
      dot(drhs, z_sol, rhs_t=True, high_prec=True, out_dtype=jnp.float32),
      k=-1,
  )

  leaf_shape = (*prefix, chunk_size // LEAF_SIZE, LEAF_SIZE, d_k)
  leaf_inputs = [t.reshape(leaf_shape) for t in (q_hat, k, k_hat, lam)]
  _, leaf_vjp = jax.vjp(
      functools.partial(_leaf_blocks, work_dtype=work_dtype), *leaf_inputs
  )
  d_leaves = (
      _diag_blocks(dm.astype(work_dtype), LEAF_SIZE),
      _diag_blocks(dl, LEAF_SIZE),
  )
  dq, dk, dkh, dlam = [
      g.astype(jnp.float32).reshape(q_hat.shape) for g in leaf_vjp(d_leaves)
  ]

  n = LEAF_SIZE
  while n < chunk_size:
    k_l, q_r, kh_r, lam_l, lam_r, lam_piv, pi_l, pi_r = _split_level(
        q_hat, k, k_hat, lam, n
    )
    dtm = jnp.concatenate(
        [
            _diag_blocks(dl, 2 * n)[..., n:, :n].astype(work_dtype),
            _diag_blocks(dm.astype(work_dtype), 2 * n)[..., n:, :n],
        ],
        axis=-2,
    )
    lhs_r = jnp.concatenate([kh_r * pi_r, q_r * pi_r], axis=-2).astype(
        work_dtype
    )
    dkh_q_r = dot(
        dtm,
        (k_l * pi_l).astype(work_dtype),
        high_prec=high_prec,
        out_dtype=jnp.float32,
    )
    dkh_r_pi, dq_r_pi = dkh_q_r[..., :n, :], dkh_q_r[..., n:, :]
    dk_l_pi = dot(
        dtm, lhs_r, lhs_t=True, high_prec=high_prec, out_dtype=jnp.float32
    )

    flux_r = jnp.where(
        lam_r <= lam_piv, (dkh_r_pi * kh_r + dq_r_pi * q_r) * pi_r, 0.0
    )
    flux_l = jnp.where(lam_piv <= lam_l, (dk_l_pi * k_l) * pi_l, 0.0)
    dlam_l = (
        (-flux_l)
        .at[..., -1:, :]
        .add(jnp.sum(flux_l - flux_r, axis=-2, keepdims=True))
    )

    zeros = jnp.zeros_like(k_l)
    dq += jnp.concatenate([zeros, dq_r_pi * pi_r], axis=-2).reshape(q_hat.shape)
    dkh += jnp.concatenate([zeros, dkh_r_pi * pi_r], axis=-2).reshape(
        k_hat.shape
    )
    dk += jnp.concatenate([dk_l_pi * pi_l, zeros], axis=-2).reshape(k.shape)
    dlam += jnp.concatenate([dlam_l, flux_r], axis=-2).reshape(lam.shape)
    n *= 2

  return (
      dq.astype(q_hat.dtype),
      dk.astype(k.dtype),
      dkh.astype(k_hat.dtype),
      dlam.astype(lam.dtype),
      drhs.astype(work_dtype),
  )


build_and_solve.defvjp(_build_and_solve_fwd, _build_and_solve_bwd)
