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
"""Pallas TPU forward kernel and chunk math for RWKV-7 (DPLR Delta Rule)."""

# Dimensions.
#   B      batch size
#   T      sequence length (nt * tt)
#   H      number of attention heads (nh * G * P)
#   K      key head dimension
#   V      value head dimension
#   P      lane head-packing factor (1 or 2)
#   G      head groups unrolled per grid step (head_groups)
#   tt     sequence chunk tile extent (chunk_size)
#   nt     grid extent over T: nt = T // tt
#   nh     grid extent over head blocks: nh = (H // P) // G

import functools
import math
from typing import Any

import immutabledict
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

# pylint: disable=invalid-name

Array = jax.Array
_F32 = jnp.float32
_RCP_LN2 = 1.0 / math.log(2.0)
_EXP2_CLIP = 110.0
_FAST_MIDPOINT_LIMIT = 100.0

_CHUNK_SIZE = 64
MIN_CHUNK_LEN = 8
MAX_CHUNK_LEN = 128
_LANES = 128
_MIN_ROWS_16BIT = 16
_DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024
_VMEM_FRACTION = 0.75

PRECISIONS: immutabledict.immutabledict[str, jax.lax.Precision] = (
    immutabledict.immutabledict({
        "highest": jax.lax.Precision.HIGHEST,
        "high": jax.lax.Precision.HIGH,
        "mixed": jax.lax.Precision.HIGH,
        "default": jax.lax.Precision.DEFAULT,
    })
)


def resolve_precisions(
    precision: str | jax.lax.Precision | None,
    input_dtype: jax.typing.DTypeLike,
) -> tuple[jax.lax.Precision, jax.lax.Precision]:
  """Returns `(solve_precision, data_precision)` for an op precision spec."""
  if precision is None:
    if jnp.dtype(input_dtype) == jnp.dtype(jnp.float32):
      return jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST
    return jax.lax.Precision.HIGH, jax.lax.Precision.HIGH
  if isinstance(precision, jax.lax.Precision):
    return precision, precision
  if precision == "mixed":
    return jax.lax.Precision.HIGH, jax.lax.Precision.DEFAULT
  if precision not in PRECISIONS:
    raise ValueError(
        f"Unknown precision={precision!r}; expected one of {tuple(PRECISIONS)}."
    )
  p = PRECISIONS[precision]
  return p, p


def _tpu_info() -> Any:
  get_info = getattr(pltpu, "get_tpu_info", None)
  if get_info is None:
    return None
  try:
    return get_info()
  except (ValueError, RuntimeError, NotImplementedError):
    return None


def _vmem_limit_bytes() -> int:
  info = _tpu_info()
  capacity = getattr(info, "vmem_capacity_bytes", None)
  if not capacity:
    return _DEFAULT_VMEM_LIMIT_BYTES
  return min(_DEFAULT_VMEM_LIMIT_BYTES, int(_VMEM_FRACTION * capacity))


def _tensorcores_per_device() -> int:
  info = _tpu_info()
  if info is not None:
    return int(info.num_cores)
  return 1


@jax.custom_vjp
def _roll_down_1(x: Array) -> Array:
  """Rolls axis 0 down by 1 row (`y[t] = x[t - 1]`) via `pltpu.roll`."""
  return pltpu.roll(x, 1, 0)


def _roll_down_1_bwd(_, g: Array) -> tuple[Array]:
  num_rows, *_ = g.shape
  return (pltpu.roll(g, num_rows - 1, 0),)


_roll_down_1.defvjp(
    lambda x: (pltpu.roll(x, 1, 0), None),
    _roll_down_1_bwd,
)


def _dot(a: Array, b: Array, precision: jax.lax.Precision) -> Array:
  return jnp.dot(a, b, precision=precision, preferred_element_type=_F32)


def _dot_nt(a: Array, b: Array, precision: jax.lax.Precision) -> Array:
  return jax.lax.dot_general(
      a,
      b,
      (((1,), (1,)), ((), ())),
      precision=precision,
      preferred_element_type=_F32,
  )


def _dot_tn(a: Array, b: Array, precision: jax.lax.Precision) -> Array:
  return jax.lax.dot_general(
      a,
      b,
      (((0,), (0,)), ((), ())),
      precision=precision,
      preferred_element_type=_F32,
  )


def _count(mask: Array, x: Array) -> Array:
  return _dot(mask, x, jax.lax.Precision.DEFAULT)


def _split3_bf16(x: Array) -> tuple[Array, Array, Array]:
  hi = x.astype(jnp.bfloat16)
  r = x - hi.astype(_F32)
  mid = r.astype(jnp.bfloat16)
  lo = (r - mid.astype(_F32)).astype(jnp.bfloat16)
  return hi, mid, lo


def _ones_dot_exact(ones: Array, x: Array) -> Array:
  out = None
  for part in _split3_bf16(x):
    d = _dot(ones, part, jax.lax.Precision.DEFAULT)
    out = d if out is None else out + d
  assert out is not None
  return out


def _tri_ones(ll: int, lower: bool) -> Array:
  row = jax.lax.broadcasted_iota(jnp.int32, (ll, ll), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (ll, ll), 1)
  return ((row >= col) if lower else (row <= col)).astype(jnp.bfloat16)


@jax.custom_vjp
def _cumsum_exact(x: Array) -> Array:
  """fp32-accurate inclusive cumsum over axis 0 via 3 single bf16 MXU passes."""
  num_rows, *_ = x.shape
  return _ones_dot_exact(_tri_ones(num_rows, lower=True), x)


def _cumsum_exact_bwd(_, g: Array) -> tuple[Array]:
  num_rows, *_ = g.shape
  return (_ones_dot_exact(_tri_ones(num_rows, lower=False), g),)


_cumsum_exact.defvjp(
    lambda x: (_cumsum_exact(x), None),
    _cumsum_exact_bwd,
)


def _lane_in_head(width: int, n: int, h: int) -> Array:
  lane = jax.lax.broadcasted_iota(jnp.int32, (1, width), 1)
  if h == 0:
    return lane < n
  return (lane >= h * n) & (lane < (h + 1) * n)


def _stack_heads_impl(x: Array, head_pack: int) -> Array:
  """Splits lane-packed heads (`head_pack` in `{1, 2}`) vertically on axis 0."""
  if head_pack == 1:
    return x
  _, width = x.shape
  head_width = width // head_pack
  h0 = _lane_in_head(width, head_width, 0)
  return jnp.concatenate(
      [jnp.where(h0, x, 0.0), jnp.where(h0, 0.0, x)], axis=0
  )


def _unstack_heads_impl(x: Array, head_pack: int) -> Array:
  """Merges vertically stacked head slices back into lane-packed layout."""
  if head_pack == 1:
    return x
  total_rows, width = x.shape
  rows = total_rows // head_pack
  head_width = width // head_pack
  return jnp.where(_lane_in_head(width, head_width, 0), x[:rows], x[rows:])


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _stack_heads(x: Array, head_pack: int) -> Array:
  return _stack_heads_impl(x, head_pack)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _unstack_heads(x: Array, head_pack: int) -> Array:
  return _unstack_heads_impl(x, head_pack)


_stack_heads.defvjp(
    lambda x, hp: (_stack_heads(x, hp), None),
    lambda hp, _, g: (_unstack_heads(g, hp),),
)
_unstack_heads.defvjp(
    lambda x, hp: (_unstack_heads(x, hp), None),
    lambda hp, _, g: (_stack_heads(g, hp),),
)


def _block_xor(m: int) -> tuple[Array, Array, Array]:
  row = jax.lax.broadcasted_iota(jnp.int32, (m, m), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (m, m), 1)
  return row, col, jnp.bitwise_xor(row, col)


def _tril_inverse(
    a: Array,
    precision: jax.lax.Precision,
    block_len: int,
    two_pass_bf16: bool | None = None,
) -> Array:
  """Computes `(I - a)^{-1}` for strictly lower-triangular `a` via block doubling."""
  if two_pass_bf16 is None:
    use_two_pass_refine = (
        precision == jax.lax.Precision.HIGH and block_len >= _LANES
    )
  else:
    use_two_pass_refine = two_pass_bf16 and precision == jax.lax.Precision.HIGH
  tree_prec = jax.lax.Precision.DEFAULT if use_two_pass_refine else precision

  num_rows, num_cols = a.shape
  head_pack = num_cols // num_rows
  if head_pack == 1:
    row, col, block = _block_xor(num_rows)
    strict_in_blk = (row > col) & (block < block_len)
    a = jnp.where(strict_in_blk, a.astype(_F32), 0.0)
    inv = (row == col).astype(_F32) + jnp.where(block < 2, a, 0.0)
    step = 2
    while step < block_len:
      a21 = jnp.where((block < 2 * step) & (block >= step), a, 0.0)
      if (
          2 * step == block_len
          and step >= MIN_CHUNK_LEN
          and num_rows == block_len
      ):
        upd = _dot(_dot(inv[step:], a21, tree_prec), inv, tree_prec)
        inv = jnp.concatenate([inv[:step], inv[step:] + upd], axis=0)
      elif (
          4 * step == block_len
          and step >= MIN_CHUNK_LEN
          and num_rows == block_len
      ):
        inv_1 = jnp.concatenate(
            [inv[step : 2 * step], inv[3 * step :]], axis=0
        )
        upd = _dot(_dot(inv_1, a21, tree_prec), inv, tree_prec)
        inv = jnp.concatenate(
            [
                inv[:step],
                inv_1[:step] + upd[:step],
                inv[2 * step : 3 * step],
                inv_1[step:] + upd[step:],
            ],
            axis=0,
        )
      else:
        inv = inv + _dot(_dot(inv, a21, tree_prec), inv, tree_prec)
      step *= 2
    if use_two_pass_refine:
      err = jnp.where(
          strict_in_blk, _dot(inv, a, jax.lax.Precision.HIGH) - inv, 0.0
      )
      inv = inv + jnp.where(
          strict_in_blk, _dot(err, inv, jax.lax.Precision.DEFAULT), 0.0
      )
    return inv

  if block_len >= _LANES:
    return jnp.concatenate(
        [
            _tril_inverse(
                a[:, head_i * block_len : (head_i + 1) * block_len],
                precision,
                block_len,
                two_pass_bf16=two_pass_bf16,
            )
            for head_i in range(head_pack)
        ],
        axis=1,
    )

  row = jax.lax.broadcasted_iota(jnp.int32, a.shape, 0)
  col = jax.lax.broadcasted_iota(jnp.int32, a.shape, 1) & (block_len - 1)
  block = jnp.bitwise_xor(row, col)
  a = jnp.where(row > col, a.astype(_F32), 0.0)
  inv = (row == col).astype(_F32) + jnp.where(block < 2, a, 0.0)
  step = 2
  while step < block_len:
    offdiag_mask = (block < 2 * step) & (block >= step)
    a21_s = jnp.concatenate(
        [
            jnp.where(
                offdiag_mask & _lane_in_head(num_cols, block_len, head_i),
                a,
                0.0,
            )
            for head_i in range(head_pack)
        ],
        axis=0,
    )
    if 2 * step == block_len and step >= MIN_CHUNK_LEN:
      prod = _dot(inv[step:], a21_s, tree_prec)
      inv_s = _stack_heads(inv, head_pack)
      inv = jnp.concatenate(
          [inv[:step], inv[step:] + _dot(prod, inv_s, tree_prec)], 0
      )
    elif 4 * step == block_len and step >= MIN_CHUNK_LEN:
      inv_1 = jnp.concatenate([inv[step : 2 * step], inv[3 * step :]], axis=0)
      prod = _dot(inv_1, a21_s, tree_prec)
      inv_s = _stack_heads(inv, head_pack)
      u_1 = inv_1 + _dot(prod, inv_s, tree_prec)
      inv = jnp.concatenate(
          [inv[:step], u_1[:step], inv[2 * step : 3 * step], u_1[step:]], axis=0
      )
    else:
      prod = _dot(inv, a21_s, tree_prec)
      inv_s = _stack_heads(inv, head_pack)
      inv = inv + _dot(prod, inv_s, tree_prec)
    step *= 2
  if use_two_pass_refine:
    a_s = _stack_heads(a, head_pack)
    inv_s = _stack_heads(inv, head_pack)
    err = jnp.where(
        row > col, _dot(inv, a_s, jax.lax.Precision.HIGH) - inv, 0.0
    )
    inv = inv + jnp.where(
        row > col, _dot(err, inv_s, jax.lax.Precision.DEFAULT), 0.0
    )
  return inv


def _chunk_masks(
    rs: Array, ll: int, head_pack: int, has_resets: bool
) -> tuple[Array, Array | float, Array | float, Array | float]:
  """Causal and segment-reset masks for one chunk."""
  w = head_pack * ll
  row = jax.lax.broadcasted_iota(jnp.int32, (ll, w), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (ll, w), 1) & (ll - 1)
  incl = (row >= col).astype(_F32)
  strict = (row > col).astype(_F32)
  if has_resets:
    tri_l = _tri_ones(ll, lower=True)
    resets_between = _count(tri_l, jnp.broadcast_to(rs, (ll, w)) * strict)
    same = (resets_between == 0.0).astype(_F32)
    seg = _count(tri_l, rs)
    from_s0 = (seg == 0.0).astype(_F32)
    seg_last = seg[ll - 1 : ll, :]
    keep = (seg == seg_last).astype(_F32)
    s0_keep = (seg_last == 0.0).astype(_F32)
    m_strict = strict * same
    m_incl = incl * same
    from_s0_2 = jnp.concatenate([from_s0, from_s0], axis=0)
  else:
    from_s0_2 = keep = s0_keep = 1.0
    m_strict, m_incl = strict, incl
  m_ab = jnp.concatenate([m_strict, m_incl], axis=0)
  return m_ab, from_s0_2, keep, s0_keep


def _chunk_math_fwd(
    s0: Array,
    q: Array,
    gk: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    rs: Array,
    precision: jax.lax.Precision,
    data_precision: jax.lax.Precision,
    has_resets: bool,
    head_pack: int,
    *,
    two_pass_bf16: bool | None = None,
    return_aux: bool = False,
    masks: tuple[Any, ...] | None = None,
    subblock: bool = False,
) -> tuple[Array, ...]:
  """Runs one chunk of RWKV-7 forward recurrence for `head_pack` packed heads."""
  dot = functools.partial(_dot, precision=data_precision)
  dot_nt = functools.partial(_dot_nt, precision=data_precision)
  ll, _ = q.shape
  stack = functools.partial(_stack_heads, head_pack=head_pack)

  ld = jnp.minimum(gk, 0.0)
  ld2 = ld * _RCP_LN2
  c2 = _cumsum_exact(ld2)
  c2_last = c2[ll - 1 : ll, :]
  row0 = jax.lax.broadcasted_iota(jnp.int32, c2.shape, 0) == 0

  if masks is None:
    masks = _chunk_masks(rs, ll, head_pack, has_resets)
  m_ab, from_s0_2, keep, s0_keep = masks
  m_ab_b = m_ab > 0.0

  if not subblock:
    m_idx = max(0, ll // 2 - 1)
    c2_mid = jax.lax.stop_gradient(c2[m_idx : m_idx + 1, :])
    c2_tilde = c2 - c2_mid
    exp_c = jnp.exp2(c2_tilde)
    exp_neg_c = jnp.exp2(-c2_tilde)
    exp_c_m = jnp.exp2(c2_mid)
    exp_neg_c_m = jnp.exp2(-c2_mid)
    exp_c_prev = jnp.where(
        row0, jnp.broadcast_to(exp_neg_c_m, exp_c.shape), _roll_down_1(exp_c)
    )
    ar_e = jnp.concatenate([alpha * exp_c_prev, q * exp_c], axis=0)
    b_s = stack(beta * exp_neg_c)
    k_s = stack(k * exp_neg_c)
    if data_precision != precision:
      a_ab = jnp.where(m_ab_b[:ll], _dot_nt(ar_e[:ll], b_s, precision), 0.0)
      a_qb = jnp.where(
          m_ab_b[ll:], _dot_nt(ar_e[ll:], b_s, data_precision), 0.0
      )
    else:
      ab_ub = jnp.where(m_ab_b, _dot_nt(ar_e, b_s, precision), 0.0)
      a_ab, a_qb = ab_ub[:ll], ab_ub[ll:]
    ab_vk = jnp.where(m_ab_b, dot_nt(ar_e, k_s), 0.0)
    rhs_and_o0 = dot_nt(ar_e, stack(s0 * exp_c_m)) * from_s0_2 + dot(
        ab_vk, stack(v)
    )
    exp_last_mid = jnp.exp2(c2_last - c2_mid)
    tail = (exp_last_mid * exp_neg_c) * keep
    s0_decay = (exp_c_m * exp_last_mid) * s0_keep
  else:
    c2_prev = jnp.where(row0, 0.0, _roll_down_1(c2))
    exp_c_s0 = jnp.exp2(c2)
    exp_c_prev_s0 = jnp.exp2(c2_prev)
    ar_s0 = jnp.concatenate([alpha * exp_c_prev_s0, q * exp_c_s0], axis=0)

    # Sub-block intra-chunk factored matmuls into BC<=16 row blocks with local
    # midpoint references so strong per-step decay (e.g. gk in [-5, 0]) never
    # overflows or clips float32 exp2 over 64/128-token chunks.
    bc = 16 if ll >= 32 else ll
    row_idx_k = jax.lax.broadcasted_iota(jnp.int32, c2.shape, 0)
    a_ab_parts = []
    a_qb_parts = []
    a_ak_parts = []
    a_qk_parts = []
    for i_s in range(0, ll, bc):
      i_e = i_s + bc
      c2_ref = jax.lax.stop_gradient(c2[i_s + bc // 2 : i_s + bc // 2 + 1, :])
      exp_c_i = jnp.exp2(
          jnp.clip(c2[i_s:i_e] - c2_ref, -_EXP2_CLIP, _EXP2_CLIP)
      )
      exp_cp_i = jnp.exp2(
          jnp.clip(c2_prev[i_s:i_e] - c2_ref, -_EXP2_CLIP, _EXP2_CLIP)
      )
      ar_e_i = jnp.concatenate(
          [alpha[i_s:i_e] * exp_cp_i, q[i_s:i_e] * exp_c_i], axis=0
      )
      valid_j = row_idx_k < i_e
      diff_j = jnp.where(
          valid_j, jnp.clip(c2_ref - c2, -_EXP2_CLIP, _EXP2_CLIP), 0.0
      )
      exp_neg_j = jnp.where(valid_j, jnp.exp2(diff_j), 0.0)
      b_s_j = stack(beta * exp_neg_j)
      k_s_j = stack(k * exp_neg_j)

      m_ab_i = m_ab_b[i_s:i_e]
      m_qb_i = m_ab_b[ll + i_s : ll + i_e]
      m_both_i = jnp.concatenate([m_ab_i, m_qb_i], axis=0)
      if data_precision != precision:
        a_ab_parts.append(
            jnp.where(m_ab_i, _dot_nt(ar_e_i[:bc], b_s_j, precision), 0.0)
        )
        a_qb_parts.append(
            jnp.where(m_qb_i, _dot_nt(ar_e_i[bc:], b_s_j, data_precision), 0.0)
        )
      else:
        ab_ub_i = jnp.where(m_both_i, _dot_nt(ar_e_i, b_s_j, precision), 0.0)
        a_ab_parts.append(ab_ub_i[:bc])
        a_qb_parts.append(ab_ub_i[bc:])
      ab_vk_i = jnp.where(m_both_i, dot_nt(ar_e_i, k_s_j), 0.0)
      a_ak_parts.append(ab_vk_i[:bc])
      a_qk_parts.append(ab_vk_i[bc:])

    a_ab = (
        a_ab_parts[0]
        if len(a_ab_parts) == 1
        else jnp.concatenate(a_ab_parts, axis=0)
    )
    a_qb = (
        a_qb_parts[0]
        if len(a_qb_parts) == 1
        else jnp.concatenate(a_qb_parts, axis=0)
    )
    ab_vk = jnp.concatenate(a_ak_parts + a_qk_parts, axis=0)
    rhs_and_o0 = dot_nt(ar_s0, stack(s0)) * from_s0_2 + dot(ab_vk, stack(v))
    tail = jnp.exp2(c2_last - c2) * keep
    s0_decay = jnp.exp2(c2_last) * s0_keep

  rhs, o_base = rhs_and_o0[:ll], rhs_and_o0[ll:]
  # In "mixed" precision (data_precision != precision), `a_ab` is formed at
  # `precision` (HIGH) above while the block-doubling inverse uses
  # `data_precision` (DEFAULT, single-pass BF16 MXU) for TPU throughput.
  inv_prec = data_precision if data_precision != precision else precision
  inv_two_pass = False if data_precision != precision else two_pass_bf16
  inv = _tril_inverse(
      a_ab,
      inv_prec,
      ll,
      two_pass_bf16=inv_two_pass,
  )
  u = _dot(inv, stack(rhs), data_precision)
  o = o_base + dot(a_qb, stack(u))

  bkt = jnp.concatenate([beta * tail, k * tail], axis=0)
  uv = jnp.concatenate([u, v], axis=0)
  s_new = s0 * s0_decay + _unstack_heads(
      _dot_tn(uv, bkt, data_precision), head_pack
  )
  if return_aux:
    return o, s_new, inv, u
  return o, s_new


def _advance_state(
    s0: Array,
    gk: Array,
    k: Array,
    v: Array,
    beta: Array,
    u: Array,
    keep: Array | float,
    s0_keep: Array | float,
    precision: jax.lax.Precision,
    head_pack: int,
) -> Array:
  """Advances compressed `[V, P*K]` state across a sub-chunk given solved `u`."""
  ll, _ = gk.shape
  ld2 = jnp.minimum(gk, 0.0) * _RCP_LN2
  c2 = _cumsum_exact(ld2)
  c2_last = c2[ll - 1 : ll, :]
  tail = jnp.exp2(c2_last - c2) * keep
  bkt = jnp.concatenate([beta * tail, k * tail], axis=0)
  uv = jnp.concatenate([u, v], axis=0)
  s0_decay = jnp.exp2(c2_last) * s0_keep
  return s0 * s0_decay + _unstack_heads(_dot_tn(uv, bkt, precision), head_pack)


def _use_block64(
    chunk_len: int,
    head_pack: int,
    precision: jax.lax.Precision,
    data_precision: jax.lax.Precision,
) -> bool:
  """Whether to couple two 64-token sub-chunks per 128-token grid step."""
  del precision
  return (
      chunk_len == 128
      and head_pack == 2
      and data_precision != jax.lax.Precision.DEFAULT
  )


def resolve_head_pack(
    num_heads: int,
    k_dim: int,
    v_dim: int,
    chunk_len: int,
    head_pack: int | None,
) -> int:
  """Selects lane head-packing factor `P` (`2` for 64-wide even heads, else `1`)."""
  if head_pack is not None:
    if head_pack not in (1, 2):
      raise ValueError(f"head_pack must be 1 or 2, got {head_pack}.")
    if head_pack == 2:
      if chunk_len < _MIN_ROWS_16BIT:
        raise NotImplementedError(
            f"head_pack=2 requires chunk_size >= {_MIN_ROWS_16BIT}, got"
            f" {chunk_len}."
        )
      if num_heads % 2 != 0:
        raise NotImplementedError(
            f"head_pack=2 requires even H, got H={num_heads}."
        )
      if (2 * k_dim) % _LANES != 0 or (2 * v_dim) % _LANES != 0:
        raise NotImplementedError(
            f"head_pack=2 requires 2*K and 2*V divisible by {_LANES}, got"
            f" K={k_dim}, V={v_dim}."
        )
    return head_pack
  if (
      num_heads % 2 == 0
      and k_dim == 64
      and v_dim == 64
      and chunk_len >= _MIN_ROWS_16BIT
  ):
    return 2
  return 1


def _residual_dtypes(
    in_place: bool,
    chunk_len: int,
    q_dtype: jax.typing.DTypeLike,
    data_precision: jax.lax.Precision,
) -> tuple[jax.typing.DTypeLike, jax.typing.DTypeLike]:
  """Returns `(inv_dtype, u_dtype)` shared by forward, backward, and torch_tpu."""
  if (
      in_place
      and chunk_len >= _MIN_ROWS_16BIT
      and data_precision == jax.lax.Precision.DEFAULT
  ):
    return jnp.bfloat16, jnp.bfloat16
  return q_dtype, _F32


def _needs_subblock(gk: Array, sub_chunk_len: int) -> Array:
  """Returns scalar bool: True when decay may exceed single-midpoint range."""
  fast_gk_min = -(_FAST_MIDPOINT_LIMIT * math.log(2.0)) / max(
      1, sub_chunk_len // 2
  )
  return jnp.min(gk) < fast_gk_min


def resolve_head_groups(
    bsz: int,
    num_heads: int,
    head_pack: int,
    in_place_tokens: bool,
    head_groups: int | None,
    *,
    interpret: bool = False,
) -> int:
  """Selects head groups unrolled per grid step while keeping all cores busy."""
  total_groups = num_heads // head_pack
  if head_groups is not None:
    if head_groups <= 0:
      raise ValueError(f"head_groups must be positive, got {head_groups}.")
    if total_groups % head_groups != 0:
      raise NotImplementedError(
          f"head_groups ({head_groups}) must divide H // head_pack"
          f" ({total_groups})."
      )
    return head_groups
  if not in_place_tokens:
    return 1
  num_cores = 1 if interpret else _tensorcores_per_device()
  candidates = [
      g for g in range(1, min(8, total_groups) + 1) if total_groups % g == 0
  ]
  if num_cores > 1:
    min_programs = 2 * num_cores
    busy = [g for g in candidates if bsz * (total_groups // g) >= min_programs]
    candidates = busy or [1]
  return max(candidates)


def _pack_states(s: Array, head_pack: int) -> Array:
  """`[B, H, V, K]` -> `[B, H // P, V, P*K]`."""
  if head_pack == 1:
    return s
  bsz, h, v_dim, k_dim = s.shape
  s = s.reshape(bsz, h // head_pack, head_pack, v_dim, k_dim)
  return jnp.swapaxes(s, 2, 3).reshape(
      bsz, h // head_pack, v_dim, head_pack * k_dim
  )


def _unpack_states(s: Array, head_pack: int) -> Array:
  """`[B, H // P, V, P*K]` -> `[B, H, V, K]`."""
  if head_pack == 1:
    return s
  bsz, groups, v_dim, pk = s.shape
  k_dim = pk // head_pack
  s = s.reshape(bsz, groups, v_dim, head_pack, k_dim)
  return jnp.swapaxes(s, 2, 3).reshape(bsz, groups * head_pack, v_dim, k_dim)


def _tile_index(
    group: int, *, in_place: bool, chunk_len: int, width: int, sub: int = 0
) -> tuple[Any, ...]:
  rows = slice(sub * chunk_len, (sub + 1) * chunk_len)
  if in_place:
    return (0, rows, slice(group * width, (group + 1) * width))
  return (0, group, rows, slice(None))


def _load_f32(ref: Any, idx: tuple[Any, ...]) -> Array:
  return ref[idx].astype(_F32)


class _Layout:
  """Block specs and views for in-place `[B, T, H*D]` or per-head `[B, H, T, D]`."""

  def __init__(
      self,
      q_shape: tuple[int, int, int, int],
      v_dim: int,
      *,
      chunk_len: int,
      head_pack: int,
      head_groups: int,
      reverse: bool,
      precision: jax.lax.Precision,
      data_precision: jax.lax.Precision,
  ):
    self.bsz, self.t_len, self.n_head, self.k_dim = q_shape
    self.v_dim = v_dim
    self.chunk_len = chunk_len
    self.head_pack = head_pack
    self.k_width = head_pack * self.k_dim
    self.v_width = head_pack * self.v_dim
    self.in_place = (
        self.k_width % _LANES == 0
        and self.v_width % _LANES == 0
        and self.chunk_len >= _MIN_ROWS_16BIT
    )
    self.groups = head_groups
    self.n_head_blocks = (self.n_head // head_pack) // self.groups
    self.nc = self.t_len // chunk_len
    chunk = (lambda ci: self.nc - 1 - ci) if reverse else (lambda ci: ci)
    g = self.groups
    if self.in_place:
      self.tile_k = pl.BlockSpec(
          (1, chunk_len, g * self.k_width),
          lambda bi, gi, ci: (bi, chunk(ci), gi),
      )
      self.tile_v = pl.BlockSpec(
          (1, chunk_len, g * self.v_width),
          lambda bi, gi, ci: (bi, chunk(ci), gi),
      )
    else:
      self.tile_k = pl.BlockSpec(
          (1, g, chunk_len, self.k_dim),
          lambda bi, gi, ci: (bi, gi, chunk(ci), 0),
      )
      self.tile_v = pl.BlockSpec(
          (1, g, chunk_len, self.v_dim),
          lambda bi, gi, ci: (bi, gi, chunk(ci), 0),
      )
    self.state = pl.BlockSpec(
        (1, g, self.v_dim, self.k_width), lambda bi, gi, ci: (bi, gi, 0, 0)
    )
    self.chunk_state = pl.BlockSpec(
        (1, g, 1, self.v_dim, self.k_width),
        lambda bi, gi, ci: (bi, gi, chunk(ci), 0, 0),
    )
    self.inv_cols = (
        head_pack * 64
        if _use_block64(chunk_len, head_pack, precision, data_precision)
        else head_pack * chunk_len
    )
    self.chunk_inv = pl.BlockSpec(
        (1, g, 1, chunk_len, self.inv_cols),
        lambda bi, gi, ci: (bi, gi, chunk(ci), 0, 0),
    )
    self.chunk_u = pl.BlockSpec(
        (1, g, 1, chunk_len, self.v_width),
        lambda bi, gi, ci: (bi, gi, chunk(ci), 0, 0),
    )
    self.reset = pl.BlockSpec(
        (1, chunk_len, 1), lambda bi, gi, ci: (bi, chunk(ci), 0)
    )
    self.grid = (self.bsz, self.n_head_blocks, self.nc)

  def tokens_in_k(self, x: Array) -> Array:
    if self.in_place:
      return x.reshape(self.bsz, self.t_len, self.n_head * self.k_dim)
    return jnp.transpose(x, (0, 2, 1, 3)).astype(_F32)

  def tokens_in_v(self, x: Array) -> Array:
    if self.in_place:
      return x.reshape(self.bsz, self.t_len, self.n_head * self.v_dim)
    return jnp.transpose(x, (0, 2, 1, 3)).astype(_F32)

  def tokens_out_k(self, x: Array) -> Array:
    if self.in_place:
      return x.reshape(self.bsz, self.t_len, self.n_head, self.k_dim)
    return jnp.transpose(x, (0, 2, 1, 3))

  def tokens_out_v(self, x: Array) -> Array:
    if self.in_place:
      return x.reshape(self.bsz, self.t_len, self.n_head, self.v_dim)
    return jnp.transpose(x, (0, 2, 1, 3))

  def token_shape_k(self, dtype: jax.typing.DTypeLike) -> jax.ShapeDtypeStruct:
    if self.in_place:
      return jax.ShapeDtypeStruct(
          (self.bsz, self.t_len, self.n_head * self.k_dim), dtype
      )
    return jax.ShapeDtypeStruct(
        (self.bsz, self.n_head, self.t_len, self.k_dim), _F32
    )

  def token_shape_v(self, dtype: jax.typing.DTypeLike) -> jax.ShapeDtypeStruct:
    if self.in_place:
      return jax.ShapeDtypeStruct(
          (self.bsz, self.t_len, self.n_head * self.v_dim), dtype
      )
    return jax.ShapeDtypeStruct(
        (self.bsz, self.n_head, self.t_len, self.v_dim), _F32
    )

  def state_shape(self, chunks: int | None = None) -> jax.ShapeDtypeStruct:
    lead = (self.bsz, self.n_head // self.head_pack)
    tail = (self.v_dim, self.k_width)
    return jax.ShapeDtypeStruct(
        lead + ((chunks,) if chunks else ()) + tail, _F32
    )

  def inv_shape(self, dtype: jax.typing.DTypeLike) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(
        (
            self.bsz,
            self.n_head // self.head_pack,
            self.nc,
            self.chunk_len,
            self.inv_cols,
        ),
        dtype,
    )

  def u_shape(self, dtype: jax.typing.DTypeLike = _F32) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(
        (
            self.bsz,
            self.n_head // self.head_pack,
            self.nc,
            self.chunk_len,
            self.v_width,
        ),
        dtype,
    )

  def state_scratch(self) -> Any:
    return pltpu.VMEM((self.groups, self.v_dim, self.k_width), _F32)

  def compiler_params(self, io_itemsize: int = 4) -> pltpu.CompilerParams:
    limit = _vmem_limit_bytes()
    if self.in_place and self.groups <= 8 and io_itemsize <= 2:
      if self.chunk_len <= 64:
        limit = min(limit, 24 * 1024 * 1024)
      elif self.chunk_len <= 128:
        limit = min(limit, 32 * 1024 * 1024)
    return pltpu.CompilerParams(
        dimension_semantics=("parallel", "parallel", "arbitrary"),
        vmem_limit_bytes=limit,
    )


def _rwkv7_fwd_kernel(
    # Inputs.
    q_ref,      # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    k_ref,      # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    v_ref,      # [1, tt, G*P*V] or [1, G, tt, V]   one chunk block
    alpha_ref,  # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    beta_ref,   # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    gk_ref,     # [1, tt, G*P*K] or [1, G, tt, K]   one chunk block
    rs_ref,     # [1, tt, 1] f32                    one chunk block
    s0_ref,     # [1, G, V, P*K] f32                initial state block
    # Outputs and Scratch (packed because residuals are optional).
    *refs,
    save_residuals: bool,
    precision: jax.lax.Precision,
    data_precision: jax.lax.Precision,
    two_pass_bf16: bool | None,
    has_resets: bool,
    head_pack: int,
    in_place: bool,
    chunk_len: int,
    k_width: int,
    v_width: int,
    subblock: bool = False,
):
  """Single-pass RWKV-7 forward kernel over `(batch, head_block, chunk)`."""
  if save_residuals:
    # o_ref: [1, tt, G*P*V] or [1, G, tt, V]
    # st_ref: [1, G, V, P*K] f32
    # inv_ref: [1, G, 1, tt, P*sub_tt] inv_dtype
    # u_ref: [1, G, 1, tt, P*V] u_dtype
    # sc_ref: [1, G, 1, V, P*K] f32
    # s_scratch: [G, V, P*K] f32   persists across the chunk grid axis
    o_ref, st_ref, inv_ref, u_ref, sc_ref, s_scratch = refs
  else:
    (o_ref, st_ref, s_scratch), inv_ref, u_ref, sc_ref = refs, None, None, None

  chunk_i = pl.program_id(2)

  @pl.when(chunk_i == 0)
  def _():
    s_scratch[...] = s0_ref[0]

  groups, _, _ = s_scratch.shape
  states = [s_scratch[g] for g in range(groups)]
  use_block64 = _use_block64(chunk_len, head_pack, precision, data_precision)

  if use_block64:
    if sc_ref is not None:
      for g in range(groups):
        sc_ref[0, g, 0] = states[g]
    for sub_i in range(2):
      rs_sub = rs_ref[0, sub_i * 64 : (sub_i + 1) * 64, :]
      masks = _chunk_masks(rs_sub, 64, head_pack, has_resets)
      row_sl = slice(sub_i * 64, (sub_i + 1) * 64)
      for g in range(groups):
        idx_k = _tile_index(
            g, in_place=in_place, chunk_len=64, width=k_width, sub=sub_i
        )
        idx_v = _tile_index(
            g, in_place=in_place, chunk_len=64, width=v_width, sub=sub_i
        )
        q_i, k_i, alpha_i, beta_i, gk_i = (
            _load_f32(ref, idx_k)
            for ref in (q_ref, k_ref, alpha_ref, beta_ref, gk_ref)
        )
        v_i = _load_f32(v_ref, idx_v)
        if sc_ref is not None and inv_ref is not None and u_ref is not None:
          o_i, states[g], inv_u, u_u = _chunk_math_fwd(
              states[g],
              q_i,
              gk_i,
              k_i,
              v_i,
              alpha_i,
              beta_i,
              rs_sub,
              precision,
              data_precision,
              has_resets,
              head_pack,
              two_pass_bf16=two_pass_bf16,
              return_aux=True,
              masks=masks,
              subblock=subblock,
          )
          inv_ref[0, g, 0, row_sl, :] = inv_u.astype(inv_ref.dtype)
          u_ref[0, g, 0, row_sl, :] = u_u.astype(u_ref.dtype)
        else:
          o_i, states[g] = _chunk_math_fwd(
              states[g],
              q_i,
              gk_i,
              k_i,
              v_i,
              alpha_i,
              beta_i,
              rs_sub,
              precision,
              data_precision,
              has_resets,
              head_pack,
              two_pass_bf16=two_pass_bf16,
              masks=masks,
              subblock=subblock,
          )
        o_ref[idx_v] = o_i.astype(o_ref.dtype)
  else:
    rs = rs_ref[0, :, :]
    masks = _chunk_masks(rs, chunk_len, head_pack, has_resets)
    for g in range(groups):
      idx_k = _tile_index(
          g, in_place=in_place, chunk_len=chunk_len, width=k_width
      )
      idx_v = _tile_index(
          g, in_place=in_place, chunk_len=chunk_len, width=v_width
      )
      q_i, k_i, alpha_i, beta_i, gk_i = (
          _load_f32(ref, idx_k)
          for ref in (q_ref, k_ref, alpha_ref, beta_ref, gk_ref)
      )
      v_i = _load_f32(v_ref, idx_v)
      if sc_ref is not None and inv_ref is not None and u_ref is not None:
        sc_ref[0, g, 0] = states[g]
        o_i, states[g], inv_u, u_u = _chunk_math_fwd(
            states[g],
            q_i,
            gk_i,
            k_i,
            v_i,
            alpha_i,
            beta_i,
            rs,
            precision,
            data_precision,
            has_resets,
            head_pack,
            two_pass_bf16=two_pass_bf16,
            return_aux=True,
            masks=masks,
            subblock=subblock,
        )
        inv_ref[0, g, 0] = inv_u.astype(inv_ref.dtype)
        u_ref[0, g, 0] = u_u.astype(u_ref.dtype)
      else:
        o_i, states[g] = _chunk_math_fwd(
            states[g],
            q_i,
            gk_i,
            k_i,
            v_i,
            alpha_i,
            beta_i,
            rs,
            precision,
            data_precision,
            has_resets,
            head_pack,
            two_pass_bf16=two_pass_bf16,
            masks=masks,
            subblock=subblock,
        )
      o_ref[idx_v] = o_i.astype(o_ref.dtype)

  for g in range(groups):
    s_scratch[g] = states[g]
    st_ref[0, g] = states[g]


def residual_shapes(
    q_shape: tuple[int, int, int, int],
    v_dim: int,
    q_dtype: jax.typing.DTypeLike,
    *,
    chunk_size: int = _CHUNK_SIZE,
    precision: str | jax.lax.Precision | None = None,
    head_pack: int | None = None,
) -> tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct, jax.ShapeDtypeStruct]:
  """Returns the 3-tuple `(a_ab_inv, merged_out, s_in)` residual specs."""
  B, _, H, K = q_shape
  solve_prec, data_prec = resolve_precisions(precision, q_dtype)
  hp = resolve_head_pack(H, K, v_dim, chunk_size, head_pack)
  in_place = (
      (hp * K) % _LANES == 0
      and (hp * v_dim) % _LANES == 0
      and chunk_size >= _MIN_ROWS_16BIT
  )
  hg = resolve_head_groups(B, H, hp, in_place, None)
  lay = _Layout(
      q_shape,
      v_dim,
      chunk_len=chunk_size,
      head_pack=hp,
      head_groups=hg,
      reverse=False,
      precision=solve_prec,
      data_precision=data_prec,
  )
  inv_dtype, u_dtype = _residual_dtypes(
      in_place, chunk_size, q_dtype, data_prec
  )
  return (
      lay.inv_shape(inv_dtype),
      lay.u_shape(u_dtype),
      lay.state_shape(lay.nc),
  )


def rwkv7_pallas_fwd(
    q: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    *,
    chunk_size: int = _CHUNK_SIZE,
    scale: float | None = None,
    initial_state: Array | None = None,
    output_final_state: bool = False,
    reset: Array | None = None,
    precision: str | jax.lax.Precision | None = None,
    two_pass_bf16: bool | None = None,
    head_pack: int | None = None,
    head_groups: int | None = None,
    interpret: bool | None = None,
    return_residuals: bool = False,
) -> tuple[Any, ...]:
  """Computes RWKV-7 forward pass using the Pallas TPU kernel."""
  B, T, H, K = q.shape
  _, _, _, V = v.shape
  if B == 0 or T == 0 or H == 0:
    raise NotImplementedError("Empty dimensions are not supported on TPU.")
  tt = chunk_size
  if tt < MIN_CHUNK_LEN or tt > MAX_CHUNK_LEN or (tt & (tt - 1)) != 0:
    raise NotImplementedError(
        f"chunk_size must be a power of 2 in [{MIN_CHUNK_LEN},"
        f" {MAX_CHUNK_LEN}], got {tt}."
    )
  if T % tt != 0:
    raise ValueError(f"seq_len ({T}) must be divisible by chunk_size ({tt}).")
  if scale is None:
    scale = K**-0.5

  solve_prec, data_prec = resolve_precisions(precision, q.dtype)
  hp = resolve_head_pack(H, K, V, tt, head_pack)
  in_place = (
      (hp * K) % _LANES == 0
      and (hp * V) % _LANES == 0
      and tt >= _MIN_ROWS_16BIT
  )
  use_interpret = (
      jax.default_backend() != "tpu" if interpret is None else interpret
  )
  hg = resolve_head_groups(
      B, H, hp, in_place, head_groups, interpret=use_interpret
  )

  lay = _Layout(
      (B, T, H, K),
      V,
      chunk_len=tt,
      head_pack=hp,
      head_groups=hg,
      reverse=False,
      precision=solve_prec,
      data_precision=data_prec,
  )

  q_scaled = q if scale == 1.0 else (q.astype(_F32) * scale).astype(q.dtype)
  q_in = lay.tokens_in_k(q_scaled)
  k_in = lay.tokens_in_k(k)
  v_in = lay.tokens_in_v(v)
  a_in = lay.tokens_in_k(alpha)
  b_in = lay.tokens_in_k(beta)
  gk_in = lay.tokens_in_k(gk)

  has_resets = reset is not None
  rs_in = (
      jnp.zeros((B, T, 1), dtype=_F32)
      if reset is None
      else reset.astype(_F32)[..., None]
  )
  if initial_state is None:
    s0_vk = jnp.zeros((B, H, V, K), dtype=_F32)
  else:
    s0_vk = jnp.swapaxes(initial_state.astype(_F32), -1, -2)
  s0_in = _pack_states(s0_vk, hp)

  out_specs = [lay.tile_v, lay.state]
  out_shape = [lay.token_shape_v(q.dtype), lay.state_shape()]
  if return_residuals:
    inv_dtype, u_dtype = _residual_dtypes(in_place, tt, q.dtype, data_prec)
    out_specs.extend([lay.chunk_inv, lay.chunk_u, lay.chunk_state])
    out_shape.extend([
        lay.inv_shape(inv_dtype),
        lay.u_shape(u_dtype),
        lay.state_shape(lay.nc),
    ])

  if _use_block64(tt, hp, solve_prec, data_prec):
    sub_tt = 64
    n_sub = 2
  else:
    sub_tt = tt
    n_sub = 1
  inv_stages = max(1, sub_tt.bit_length() - 2)
  fwd_flops = (
      2
      * B
      * H
      * lay.nc
      * n_sub
      * (
          4 * sub_tt * sub_tt * K
          + 2 * sub_tt * sub_tt * V
          + 2 * inv_stages * sub_tt * sub_tt * sub_tt
          + 4 * sub_tt * K * V
      )
  )
  fwd_bytes = sum(
      int(x.size) * jnp.dtype(x.dtype).itemsize
      for x in (q_in, k_in, v_in, a_in, b_in, gk_in, rs_in, s0_in)
  ) + sum(int(s.size) * jnp.dtype(s.dtype).itemsize for s in out_shape)
  fwd_cost = pl.CostEstimate(
      flops=fwd_flops,
      transcendentals=4 * B * T * H * K,
      bytes_accessed=fwd_bytes,
  )

  def _launch_fwd(subblock: bool) -> list[Array]:
    return pl.pallas_call(
        functools.partial(
            _rwkv7_fwd_kernel,
            save_residuals=return_residuals,
            precision=solve_prec,
            data_precision=data_prec,
            two_pass_bf16=two_pass_bf16,
            has_resets=has_resets,
            head_pack=hp,
            in_place=lay.in_place,
            chunk_len=tt,
            k_width=lay.k_width,
            v_width=lay.v_width,
            subblock=subblock,
        ),
        grid=lay.grid,
        in_specs=[
            lay.tile_k,
            lay.tile_k,
            lay.tile_v,
            lay.tile_k,
            lay.tile_k,
            lay.tile_k,
            lay.reset,
            lay.state,
        ],
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=[lay.state_scratch()],
        compiler_params=lay.compiler_params(q.dtype.itemsize),
        cost_estimate=fwd_cost,
        interpret=use_interpret,
    )(q_in, k_in, v_in, a_in, b_in, gk_in, rs_in, s0_in)

  # Keep each Pallas TPU kernel body 100% branch-free for VLIW overlap across
  # unrolled head groups, selecting the BC=16 sub-blocked kernel only when log
  # decay can exceed the single-midpoint float32/bf16 exponent budget.
  outs = jax.lax.cond(
      _needs_subblock(gk_in, sub_tt),
      lambda: _launch_fwd(True),
      lambda: _launch_fwd(False),
  )

  o = lay.tokens_out_v(outs[0]).astype(q.dtype)
  s_final = jnp.swapaxes(_unpack_states(outs[1], hp), -1, -2)
  final_state = s_final.astype(q.dtype) if output_final_state else None
  if return_residuals:
    return o, final_state, outs[2], outs[3], outs[4]
  return o, final_state
