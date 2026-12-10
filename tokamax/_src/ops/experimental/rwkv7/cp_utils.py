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
"""Context parallelism utilities for experimental RWKV-7."""

# Dimensions.
#   B        batch size
#   T        global sequence length
#   T_local  per-rank local sequence length
#   H        number of attention heads
#   K        key head dimension
#   V        value head dimension
#   tt       sequence chunk tile extent (chunk_size)
#   nt       number of chunks along the sequence axis: nt = T_pad // tt
#   P        context-parallel axis size (cp_size)

from collections.abc import Callable
import dataclasses
from typing import Any, Literal

import jax
from jax import ad_checkpoint
from jax import lax
import jax.numpy as jnp

Array = jax.Array
CpMode = Literal["auto", "head", "seq"]

_F32 = jnp.float32
_HIGHEST = jax.lax.Precision.HIGHEST
_EXP_CLIP = 76.0


@dataclasses.dataclass(frozen=True, eq=False)
class ContextParallelMetadata:
  """Context-parallel mesh and execution metadata for RWKV-7.

  Attributes:
    mesh: Active JAX mesh containing the context-parallel axis.
    axis_name: Name of the sequence-parallel mesh axis.
    cp_mode: Context-parallel algorithm: `"head"` (Ulysses `all_to_all`),
      `"seq"` (`O(log2 P)` Hillis-Steele `lax.ppermute` affine state scan), or
      `"auto"` (`"head"` when local heads are divisible by `cp_size`, else
      `"seq"`).
    cp_residual_checkpoint_name: Optional `ad_checkpoint.checkpoint_name` tag
      applied to cross-rank boundary states and segment halos.
  """

  mesh: "jax.sharding.Mesh"
  axis_name: str = "context"
  cp_mode: CpMode = "auto"
  cp_residual_checkpoint_name: str | None = None

  def __post_init__(self) -> None:
    if self.cp_mode not in ("auto", "head", "seq"):
      raise ValueError(
          f"Unsupported cp_mode={self.cp_mode!r}; expected 'auto', 'head', or"
          " 'seq'."
      )
    if self.axis_name not in self.mesh.axis_names:
      raise ValueError(
          f"axis_name={self.axis_name!r} not in mesh.axis_names"
          f" {self.mesh.axis_names}."
      )

  @property
  def cp_size(self) -> int:
    """Returns the number of devices along `axis_name`."""
    return int(self.mesh.shape[self.axis_name])

  def __hash__(self) -> int:
    return hash((
        id(self.mesh),
        self.axis_name,
        self.cp_mode,
        self.cp_residual_checkpoint_name,
    ))

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, ContextParallelMetadata):
      return NotImplemented
    return (
        self.mesh is other.mesh
        and self.axis_name == other.axis_name
        and self.cp_mode == other.cp_mode
        and self.cp_residual_checkpoint_name
        == other.cp_residual_checkpoint_name
    )


def cp_shift_right(x: Array, cp_axis: str) -> Array:
  """Sends `x` from rank `r - 1` to rank `r`, zeroing rank `0`."""
  cp_size = lax.axis_size(cp_axis)
  if cp_size <= 1:
    return jnp.zeros_like(x)
  perm = [(i, i + 1) for i in range(cp_size - 1)]
  shifted = lax.ppermute(x, axis_name=cp_axis, perm=perm)
  return jnp.where(
      lax.axis_index(cp_axis) == 0, jnp.zeros_like(shifted), shifted
  )


def _carry_last_valid_op(
    lhs: tuple[Array, Array], rhs: tuple[Array, Array]
) -> tuple[Array, Array]:
  """Associative operator carrying the rightmost valid `(has_valid, value)`."""
  l_has, l_val = lhs
  r_has, r_val = rhs
  return l_has | r_has, jnp.where(r_has, r_val, l_val)


def cp_canonicalize_segment_ids(
    segment_ids: Array,
    *,
    cp_axis: str | None = None,
    has_initial_state: bool = False,
    checkpoint_tag: str | None = None,
) -> tuple[Array, Array, Array]:
  """Derives local reset flags and padding mask from packed `segment_ids`.

  Tokens with `segment_ids <= 0` are padding and freeze recurrent state without
  resetting it, so `[5, 0, 5]` continues one document while `[1, 2, 1]` starts
  a fresh document, including across CP rank boundaries and all-padding ranks.

  Args:
    segment_ids: `[B, T]` integer segment IDs (`> 0` active, `<= 0` padding).
    cp_axis: Optional active `shard_map` axis name.
    has_initial_state: When True, rank 0's first active segment continues from
      `initial_state` instead of resetting at its first token.
    checkpoint_tag: Optional `ad_checkpoint.checkpoint_name` tag applied to the
      cross-rank incoming segment ID tensor.

  Returns:
    `(reset, pad, prev_active_raw)` where `reset` and `pad` are `[B, T]` bool
    arrays and `prev_active_raw` is `[B]` int32.
  """
  seg = jnp.maximum(segment_ids.astype(jnp.int32), 0)
  pad = seg == 0
  valid = ~pad

  _, last_raw_local = lax.associative_scan(
      _carry_last_valid_op, (valid, seg), axis=1
  )
  has_acc = jnp.any(valid, axis=1)
  val_acc = last_raw_local[:, -1]

  if cp_axis is not None and lax.axis_size(cp_axis) > 1:
    cp_size = lax.axis_size(cp_axis)
    rank = lax.axis_index(cp_axis)
    stride = 1
    while stride < cp_size:
      perm = [(i, i + stride) for i in range(cp_size - stride)]
      packed = jnp.stack([has_acc.astype(jnp.int32), val_acc], axis=-1)
      recv = lax.ppermute(packed, axis_name=cp_axis, perm=perm)
      prev_has = recv[:, 0] > 0
      prev_val = recv[:, 1]
      comb_has = prev_has | has_acc
      comb_val = jnp.where(has_acc, val_acc, prev_val)
      active = rank >= stride
      has_acc = jnp.where(active, comb_has, has_acc)
      val_acc = jnp.where(active, comb_val, val_acc)
      stride *= 2
    prev_packed = cp_shift_right(
        jnp.stack([has_acc.astype(jnp.int32), val_acc], axis=-1), cp_axis
    )
    prev_has_any = prev_packed[:, 0] > 0
    prev_active_raw = prev_packed[:, 1]
  else:
    prev_has_any = jnp.zeros_like(has_acc)
    prev_active_raw = jnp.zeros_like(val_acc)

  if has_initial_state:
    first_idx = jnp.argmax(valid.astype(jnp.int32), axis=1)
    first_seg = jnp.take_along_axis(seg, first_idx[:, None], axis=1)[:, 0]
    first_seg = jnp.where(jnp.any(valid, axis=1), first_seg, 0)
    prev_active_raw = jnp.where(~prev_has_any, first_seg, prev_active_raw)

  if checkpoint_tag is not None:
    prev_active_raw = ad_checkpoint.checkpoint_name(
        prev_active_raw, name=checkpoint_tag
    )

  seg_ext = jnp.concatenate([prev_active_raw[:, None], seg], axis=1)
  _, last_raw_ext = lax.associative_scan(
      _carry_last_valid_op, (seg_ext > 0, seg_ext), axis=1
  )
  prev_raw = last_raw_ext[:, :-1]
  reset = valid & (seg != prev_raw)
  return reset, pad, prev_active_raw


def mask_padding_inputs(
    q: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    pad: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
  """Zeros inputs at padding positions so recurrent state freezes cleanly."""
  keep = (~pad)[:, :, None, None]
  return (
      jnp.where(keep, q, jnp.zeros_like(q)),
      jnp.where(keep, k, jnp.zeros_like(k)),
      jnp.where(keep, v, jnp.zeros_like(v)),
      jnp.where(keep, alpha, jnp.zeros_like(alpha)),
      jnp.where(keep, beta, jnp.zeros_like(beta)),
      jnp.where(keep, gk, jnp.zeros_like(gk)),
  )


def _solve_lower_unit_batched(a_strict: Array, rhs: Array) -> Array:
  """Solves `(I - a_strict) X = rhs` in float32."""
  *_, chunk_len = a_strict.shape
  eye = jnp.eye(chunk_len, dtype=_F32)
  return lax.linalg.triangular_solve(
      eye - a_strict, rhs, left_side=True, lower=True, unit_diagonal=True
  )


def _chunk_affine_summary(
    k_c: Array,
    v_c: Array,
    alpha_c: Array,
    beta_c: Array,
    gk_c: Array,
    rs_c: Array | None,
) -> tuple[Array, Array]:
  """Computes exact `(M_c, S_ext_c)` for one `[B, H, L, K/V]` chunk.

  Satisfies `S_new = M_c @ S_0 + S_ext_c` for `[B, H, K, V]` states.

  Args:
    k_c: Key chunk of shape `[B, H, L, K]`.
    v_c: Value chunk of shape `[B, H, L, V]`.
    alpha_c: Removal vector chunk of shape `[B, H, L, K]`.
    beta_c: Replacement vector chunk of shape `[B, H, L, K]`.
    gk_c: Log-decay chunk of shape `[B, H, L, K]`.
    rs_c: Optional reset mask of shape `[B, L]`.

  Returns:
    Tuple `(m_c, s_ext_c)` of shapes `[B, H, K, K]` and `[B, H, K, V]`.
  """
  _, _, chunk_len, k_dim = gk_c.shape
  ld = jnp.minimum(gk_c.astype(_F32), 0.0)
  c = jnp.cumsum(ld, axis=-2)
  c_prev = c - ld
  c_last = c[:, :, chunk_len - 1 : chunk_len, :]

  alpha_f = alpha_c.astype(_F32)
  beta_f = beta_c.astype(_F32)
  k_f = k_c.astype(_F32)
  v_f = v_c.astype(_F32)
  a_s0 = alpha_f * jnp.exp(c_prev)

  idx = jnp.arange(chunk_len)
  strict = idx[:, None] > idx[None, :]
  if rs_c is not None:
    rs_f = rs_c.astype(_F32)
    seg = jnp.cumsum(rs_f, axis=-1)
    same = seg[:, None, :, None] == seg[:, None, None, :]
    m_strict_b = strict[None, None, :, :] & same
    from_s0 = (seg == 0.0).astype(_F32)[:, None, :, None]
    seg_last = seg[:, chunk_len - 1 : chunk_len]
    keep = (seg == seg_last).astype(_F32)[:, None, :, None]
    s0_keep = (seg_last == 0.0).astype(_F32)[:, None, :]
  else:
    m_strict_b = strict[None, None, :, :]
    from_s0 = jnp.ones((1, 1, chunk_len, 1), dtype=_F32)
    keep = jnp.ones((1, 1, chunk_len, 1), dtype=_F32)
    s0_keep = jnp.ones((1, 1, 1), dtype=_F32)

  # Sub-block into BC<=16 row blocks with local midpoint references so strong
  # per-step decay never overflows or clips float32 exp over long chunks.
  bc = 16 if chunk_len >= 32 else chunk_len
  a_ab_parts = []
  a_ak_parts = []
  for i_s in range(0, chunk_len, bc):
    i_e = min(i_s + bc, chunk_len)
    mid = i_s + (i_e - i_s) // 2
    c_ref = lax.stop_gradient(c[:, :, mid : mid + 1, :])
    a_e_i = alpha_f[:, :, i_s:i_e, :] * jnp.exp(
        jnp.clip(c_prev[:, :, i_s:i_e, :] - c_ref, -_EXP_CLIP, _EXP_CLIP)
    )
    valid_j = (idx < i_e)[None, None, :, None]
    diff_j = jnp.where(valid_j, jnp.clip(c_ref - c, -_EXP_CLIP, _EXP_CLIP), 0.0)
    exp_neg_j = jnp.where(valid_j, jnp.exp(diff_j), 0.0)
    b_neg_j = beta_f * exp_neg_j
    k_neg_j = k_f * exp_neg_j
    m_i = m_strict_b[:, :, i_s:i_e, :]
    a_ab_parts.append(
        jnp.where(
            m_i,
            jnp.matmul(a_e_i, b_neg_j.swapaxes(-1, -2), precision=_HIGHEST),
            0.0,
        )
    )
    a_ak_parts.append(
        jnp.where(
            m_i,
            jnp.matmul(a_e_i, k_neg_j.swapaxes(-1, -2), precision=_HIGHEST),
            0.0,
        )
    )
  a_ab = (
      a_ab_parts[0]
      if len(a_ab_parts) == 1
      else jnp.concatenate(a_ab_parts, axis=-2)
  )
  a_ak = (
      a_ak_parts[0]
      if len(a_ak_parts) == 1
      else jnp.concatenate(a_ak_parts, axis=-2)
  )
  rhs_v = jnp.matmul(a_ak, v_f, precision=_HIGHEST)
  rhs_both = jnp.concatenate([a_s0 * from_s0, rhs_v], axis=-1)
  sol_both = _solve_lower_unit_batched(a_ab, rhs_both)
  w_wy = sol_both[..., :k_dim]
  u_0 = sol_both[..., k_dim:]

  tail = jnp.exp(c_last - c) * keep
  b_tail = beta_c.astype(_F32) * tail
  k_tail = k_c.astype(_F32) * tail

  s0_decay = jnp.exp(c[:, :, chunk_len - 1, :]) * s0_keep
  eye_k = jnp.eye(k_dim, dtype=_F32)
  diag_decay = s0_decay[..., None] * eye_k
  bt_w = jnp.matmul(b_tail.swapaxes(-1, -2), w_wy, precision=_HIGHEST)
  m_c = diag_decay + bt_w
  s_ext_c = jnp.matmul(
      b_tail.swapaxes(-1, -2), u_0, precision=_HIGHEST
  ) + jnp.matmul(k_tail.swapaxes(-1, -2), v_f, precision=_HIGHEST)
  return m_c, s_ext_c


def compose_affine_left(
    left: tuple[Array, Array], right: tuple[Array, Array]
) -> tuple[Array, Array]:
  """Composes left-acting affine maps `(M_l, S_l)` then `(M_r, S_r)`."""
  m_l, s_l = left
  m_r, s_r = right
  return (
      jnp.matmul(m_r, m_l, precision=_HIGHEST),
      jnp.matmul(m_r, s_l, precision=_HIGHEST) + s_r,
  )


def compose_local_affine(
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    reset: Array | None = None,
    *,
    chunk_len: int = 64,
    checkpoint_tag: str | None = None,
) -> tuple[Array, Array]:
  """Folds a local `[B, T_local, H, K/V]` shard into `(M_loc, S_ext)`."""
  bsz, t_len, heads, k_dim = k.shape
  _, _, _, v_dim = v.shape
  cl = min(chunk_len, max(1, t_len))
  pad = (-t_len) % cl
  if pad:
    k = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
    v = jnp.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
    alpha = jnp.pad(alpha, ((0, 0), (0, pad), (0, 0), (0, 0)))
    beta = jnp.pad(beta, ((0, 0), (0, pad), (0, 0), (0, 0)))
    gk = jnp.pad(gk, ((0, 0), (0, pad), (0, 0), (0, 0)))
    if reset is not None:
      reset = jnp.pad(reset, ((0, 0), (0, pad)), constant_values=False)

  nc = (t_len + pad) // cl

  def _to_chunks(x: Array, dim: int) -> Array:
    return x.reshape(bsz, nc, cl, heads, dim).transpose(1, 0, 3, 2, 4)

  k_ch = _to_chunks(k, k_dim)
  v_ch = _to_chunks(v, v_dim)
  a_ch = _to_chunks(alpha, k_dim)
  b_ch = _to_chunks(beta, k_dim)
  gk_ch = _to_chunks(gk, k_dim)
  rs_ch = (
      None if reset is None else reset.reshape(bsz, nc, cl).transpose(1, 0, 2)
  )

  @jax.checkpoint
  def _body(
      carry: tuple[Array, Array], chunk_in: tuple[Array, ...]
  ) -> tuple[tuple[Array, Array], None]:
    if rs_ch is not None:
      kc, vc, ac, bc, gkc, rsc = chunk_in
    else:
      kc, vc, ac, bc, gkc = chunk_in
      rsc = None
    mc, sc = _chunk_affine_summary(kc, vc, ac, bc, gkc, rsc)
    return compose_affine_left(carry, (mc, sc)), None

  eye_k = jnp.eye(k_dim, dtype=_F32)
  init = (
      jnp.broadcast_to(eye_k, (bsz, heads, k_dim, k_dim)),
      jnp.zeros((bsz, heads, k_dim, v_dim), dtype=_F32),
  )
  xs = (
      (k_ch, v_ch, a_ch, b_ch, gk_ch, rs_ch)
      if rs_ch is not None
      else (k_ch, v_ch, a_ch, b_ch, gk_ch)
  )
  (m_loc, s_ext), _ = lax.scan(_body, init, xs)
  if checkpoint_tag is not None:
    m_loc = ad_checkpoint.checkpoint_name(m_loc, name=checkpoint_tag)
    s_ext = ad_checkpoint.checkpoint_name(s_ext, name=checkpoint_tag)
  return m_loc, s_ext


def cp_incoming_state(
    m_loc: Array,
    s_ext: Array,
    initial_state: Array | None,
    *,
    cp_axis: str,
    return_final_state: bool = True,
    checkpoint_tag: str | None = None,
) -> tuple[Array, Array | None]:
  """Computes per-rank incoming state `S_in` via `O(log2 P)` `lax.ppermute`."""
  m_run = m_loc.astype(_F32)
  s_run = s_ext.astype(_F32)
  *_, k_dim = m_run.shape
  cp_size = lax.axis_size(cp_axis)
  rank = lax.axis_index(cp_axis)

  if cp_size <= 1:
    if initial_state is None:
      s_in = jnp.zeros_like(s_run)
      s_final = s_run if return_final_state else None
    else:
      s_in = initial_state.astype(_F32)
      s_final = (
          jnp.matmul(m_run, s_in, precision=_HIGHEST) + s_run
          if return_final_state
          else None
      )
    return s_in, s_final

  stride = 1
  while stride < cp_size:
    perm = [(i, i + stride) for i in range(cp_size - stride)]
    packed = jnp.concatenate([m_run, s_run], axis=-1)
    recv = lax.ppermute(packed, axis_name=cp_axis, perm=perm)
    m_prev = recv[..., :k_dim]
    s_prev = recv[..., k_dim:]
    m_comb, s_comb = compose_affine_left((m_prev, s_prev), (m_run, s_run))
    active = rank >= stride
    m_run = jnp.where(active, m_comb, m_run)
    s_run = jnp.where(active, s_comb, s_run)
    stride *= 2

  m_prefix = cp_shift_right(m_run, cp_axis)
  s_prefix = cp_shift_right(s_run, cp_axis)

  if initial_state is None:
    s_in = s_prefix
  else:
    s0 = initial_state.astype(_F32)
    s_in_non0 = jnp.matmul(m_prefix, s0, precision=_HIGHEST) + s_prefix
    s_in = jnp.where(rank == 0, s0, s_in_non0)

  if checkpoint_tag is not None:
    s_in = ad_checkpoint.checkpoint_name(s_in, name=checkpoint_tag)

  if not return_final_state:
    return s_in, None

  if initial_state is None:
    s_end_local = s_run
  else:
    s_end_local = (
        jnp.matmul(m_run, initial_state.astype(_F32), precision=_HIGHEST)
        + s_run
    )
  s_final = lax.psum(
      jnp.where(rank == cp_size - 1, s_end_local, jnp.zeros_like(s_end_local)),
      axis_name=cp_axis,
  )
  return s_in, s_final


def _all_to_all_t_to_h(x: Array, cp_axis: str) -> Array:
  """`[B, T_local, H, D]` -> `[B, T_global, H // P, D]`."""
  return lax.all_to_all(
      x, axis_name=cp_axis, split_axis=2, concat_axis=1, tiled=True
  )


def _all_to_all_h_to_t(x: Array, cp_axis: str) -> Array:
  """`[B, T_global, H // P, D]` -> `[B, T_local, H, D]`."""
  return lax.all_to_all(
      x, axis_name=cp_axis, split_axis=1, concat_axis=2, tiled=True
  )


def apply_context_parallel(
    local_fn: Callable[..., tuple[Array, Array | None]],
    q: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    *,
    cp_metadata: ContextParallelMetadata,
    initial_state: Array | None = None,
    output_final_state: bool = False,
    segment_ids: Array | None = None,
    chunk_size: int = 64,
    **local_kwargs: Any,
) -> tuple[Array, Array | None]:
  """Executes `local_fn` across `cp_metadata.axis_name` inside `shard_map`.

  Args:
    local_fn: Single-rank local execution callback.
    q: Query tensor with shape `[B, T_local, H, K]`.
    k: Key tensor with shape `[B, T_local, H, K]`.
    v: Value tensor with shape `[B, T_local, H, V]`.
    alpha: Low-rank removal tensor with shape `[B, T_local, H, K]`.
    beta: Low-rank replacement tensor with shape `[B, T_local, H, K]`.
    gk: Log-decay tensor with shape `[B, T_local, H, K]`.
    cp_metadata: Context-parallel mesh and mode configuration.
    initial_state: Optional initial state tensor with shape `[B, H, K, V]`.
    output_final_state: Whether to return the final recurrent state.
    segment_ids: Optional packed segment IDs tensor with shape `[B, T_local]`.
    chunk_size: Tile sequence length.
    **local_kwargs: Additional keyword arguments forwarded to `local_fn`.

  Returns:
    A tuple `(output, final_state)` of output tokens and optional final state.
  """
  cp_axis = cp_metadata.axis_name
  cp_size = lax.axis_size(cp_axis)
  if cp_size <= 1:
    return local_fn(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        segment_ids=segment_ids,
        **local_kwargs,
    )

  _, _, num_heads, _ = q.shape
  mode = cp_metadata.cp_mode
  if mode == "auto":
    mode = "head" if num_heads % cp_size == 0 else "seq"

  ckpt_tag = cp_metadata.cp_residual_checkpoint_name

  if mode == "head":
    if num_heads % cp_size != 0:
      raise ValueError(
          f"cp_mode='head' requires H ({num_heads}) divisible by cp_size"
          f" ({cp_size})."
      )
    q_g, k_g, v_g, a_g, b_g, gk_g = (
        _all_to_all_t_to_h(x, cp_axis) for x in (q, k, v, alpha, beta, gk)
    )
    seg_g = (
        None
        if segment_ids is None
        else lax.all_gather(segment_ids, axis_name=cp_axis, axis=1, tiled=True)
    )
    h_local = num_heads // cp_size
    rank = lax.axis_index(cp_axis)
    if initial_state is None:
      s0_g = None
    else:
      s0_g = lax.dynamic_slice_in_dim(
          initial_state, rank * h_local, h_local, axis=1
      )
    o_g, s_final_g = local_fn(
        q_g,
        k_g,
        v_g,
        a_g,
        b_g,
        gk_g,
        chunk_size=chunk_size,
        initial_state=s0_g,
        output_final_state=output_final_state,
        segment_ids=seg_g,
        **local_kwargs,
    )
    o_local = _all_to_all_h_to_t(o_g, cp_axis)
    if not output_final_state:
      return o_local, None
    assert s_final_g is not None
    s_final = lax.all_gather(s_final_g, axis_name=cp_axis, axis=1, tiled=True)
    return o_local, s_final

  if segment_ids is not None:
    reset_local, pad_local, _ = cp_canonicalize_segment_ids(
        segment_ids,
        cp_axis=cp_axis,
        has_initial_state=initial_state is not None,
        checkpoint_tag=ckpt_tag,
    )
    q_m, k_m, v_m, a_m, b_m, gk_m = mask_padding_inputs(
        q, k, v, alpha, beta, gk, pad_local
    )
  else:
    reset_local = None
    pad_local = None
    q_m, k_m, v_m, a_m, b_m, gk_m = q, k, v, alpha, beta, gk

  m_loc, s_ext = compose_local_affine(
      k_m,
      v_m,
      a_m,
      b_m,
      gk_m,
      reset_local,
      chunk_len=min(chunk_size, 64),
      checkpoint_tag=ckpt_tag,
  )
  s_in, s_final = cp_incoming_state(
      m_loc,
      s_ext,
      initial_state,
      cp_axis=cp_axis,
      return_final_state=output_final_state,
      checkpoint_tag=ckpt_tag,
  )
  o_local, _ = local_fn(
      q_m,
      k_m,
      v_m,
      a_m,
      b_m,
      gk_m,
      chunk_size=chunk_size,
      initial_state=s_in,
      output_final_state=False,
      segment_ids=None,
      reset=reset_local,
      **local_kwargs,
  )
  if pad_local is not None:
    o_local = jnp.where(
        (~pad_local)[:, :, None, None], o_local, jnp.zeros_like(o_local)
    )
  if output_final_state and s_final is not None:
    s_final = s_final.astype(q.dtype)
  return o_local, s_final
