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
"""Pallas Mosaic GPU (Hopper SM90) forward kernels for RWKV-7 (DPLR Delta Rule)."""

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
#   Chunkwise parallel RWKV-7 recurrence
#     S_t = S_{t-1} @ (diag(exp(gk_t)) + alpha_t beta_t^T) + v_t k_t^T,
#     y_t = S_t q_t,
#   for fixed tile dimensions CHUNK_LEN = 64 and HEAD_DIM = K = V = 64
#   (state tiles are stored in [V, K] layout inside the kernels and transposed
#   at the [B, H, K, V] API boundary).
#
#   Three Hopper SM90 Pallas Mosaic GPU stages:
#   - K0 (run_k0_fwd_kernel, grid (B, H, nc)): exact fp32 prefix log-decay via
#     3-way bf16 split WGMMA against a lower-triangular ones matrix, midpoint
#     centering c_mid = max(0.5 * c_last, -70), emitting scaled chunk operands.
#   - K1 (run_k1_intra_fwd_kernel*, grid (B*H*nc,)): causal Gram matrices,
#     5-stage block-recursive WGMMA inversion of (I - A_ab) in 6 SMEM tiles,
#     emitting per-chunk WY factors (plus inv when return_residuals=True).
#   - K2 (run_k2_fwd_kernel_*, grid (B, H)): inter-chunk recurrent state scan
#     with TMA prefetching, scaling chunk-start state by s0_mid_decay for u/y.
#
#   SMEM tiles use 128B swizzles ((8, 32) for fp32 TF32 WGMMA and (8, 64) for
#   native bf16 WGMMA). Packed sequences use seg_masks(reset) to mask
#   cross-segment Gram interactions and state carries.

from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
import jax.numpy as jnp

# pylint: disable=invalid-name

Array = jax.Array
_F32 = jnp.float32
_BF16 = jnp.bfloat16

CHUNK_LEN = 64
HEAD_DIM = 64
EXP_CLIP = 70.0
F32_TILE_TRANSFORMS = (
    plgpu.TilingTransform((8, 32)),
    plgpu.SwizzleTransform(128),
)
BF16_TILE_TRANSFORMS = (
    plgpu.TilingTransform((8, 64)),
    plgpu.SwizzleTransform(128),
)
SUPPORTED_DTYPES = (jnp.dtype(_F32), jnp.dtype(_BF16))


def io_tile(dtype: jax.typing.DTypeLike) -> Any:
  """Returns a `[64, 64]` SMEM tile matching a raw `[B, T, H, 64]` dtype."""
  if jnp.dtype(dtype) == jnp.dtype(_F32):
    return plgpu.SMEM(
        (CHUNK_LEN, HEAD_DIM), _F32, transforms=F32_TILE_TRANSFORMS
    )
  return plgpu.SMEM(
      (CHUNK_LEN, HEAD_DIM), _BF16, transforms=BF16_TILE_TRANSFORMS
  )


def load_f32(ref: Any) -> Array:
  """Loads a WGMMA-layout SMEM tile as float32."""
  return plgpu.load(ref, layout=plgpu.Layout.WGMMA).astype(_F32)


def row_bcast(vec_smem: Any) -> Array:
  """Loads a `[L]` SMEM vector and broadcasts it across columns."""
  return plgpu.layout_cast(
      lax.broadcast_in_dim(
          plgpu.load(
              vec_smem, layout=plgpu.Layout.WGMMA.reduce(1), optimized=False
          ),
          (CHUNK_LEN, HEAD_DIM),
          [0],
      ),
      plgpu.Layout.WGMMA,
  )


def col_bcast(vec: Array) -> Array:
  """Broadcasts an `[N]` `WGMMA.reduce(0)` vector across rows."""
  return plgpu.layout_cast(
      lax.broadcast_in_dim(vec, (CHUNK_LEN, HEAD_DIM), [1]),
      plgpu.Layout.WGMMA,
  )


def wgmma_nt(lhs_smem: Any, rhs_smem: Any, ll: int = CHUNK_LEN) -> Array:
  """Computes `lhs_smem @ rhs_smem^T`."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_smem, rhs_smem.transpose((1, 0)))
    return acc[...]

  return pl.run_scoped(_body, plgpu.ACC((ll, ll), _F32))


def wgmma_nt_acc(init_val: Array, lhs_smem: Any, rhs_smem: Any) -> Array:
  """Computes `init_val + lhs_smem @ rhs_smem^T`."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_smem, rhs_smem.transpose((1, 0)))

  return pl.run_state(_body)(plgpu.ACC.init(init_val))


def wgmma_nt_pair(
    lhs1_smem: Any,
    rhs1_smem: Any,
    lhs2_smem: Any,
    rhs2_smem: Any,
    ll: int = CHUNK_LEN,
) -> Array:
  """Computes `lhs1 @ rhs1^T + lhs2 @ rhs2^T` in one accumulator."""

  def _body(acc):
    plgpu.wgmma(acc, lhs1_smem, rhs1_smem.transpose((1, 0)))
    plgpu.wgmma(acc, lhs2_smem, rhs2_smem.transpose((1, 0)))
    return acc[...]

  return pl.run_scoped(_body, plgpu.ACC((ll, ll), _F32))


def wgmma_nt_pair_acc(
    init_val: Array,
    lhs1_smem: Any,
    rhs1_smem: Any,
    lhs2_smem: Any,
    rhs2_smem: Any,
) -> Array:
  """Computes `init_val + lhs1 @ rhs1^T + lhs2 @ rhs2^T`."""

  def _body(acc):
    plgpu.wgmma(acc, lhs1_smem, rhs1_smem.transpose((1, 0)))
    plgpu.wgmma(acc, lhs2_smem, rhs2_smem.transpose((1, 0)))

  return pl.run_state(_body)(plgpu.ACC.init(init_val))


def wgmma_nn(lhs_smem: Any, rhs_smem: Any, ll: int = CHUNK_LEN) -> Array:
  """Computes `lhs_smem @ rhs_smem` (16-bit Hopper WGMMA)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_smem, rhs_smem)
    return acc[...]

  return pl.run_scoped(_body, plgpu.ACC((ll, ll), _F32))


def wgmma_nn_acc(init_val: Array, lhs_smem: Any, rhs_smem: Any) -> Array:
  """Computes `init_val + lhs_smem @ rhs_smem` (16-bit Hopper WGMMA)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_smem, rhs_smem)

  return pl.run_state(_body)(plgpu.ACC.init(init_val))


def wgmma_nn_pair(
    lhs1_smem: Any,
    rhs1_smem: Any,
    lhs2_smem: Any,
    rhs2_smem: Any,
    ll: int = CHUNK_LEN,
) -> Array:
  """Computes `lhs1 @ rhs1 + lhs2 @ rhs2` (16-bit Hopper WGMMA)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs1_smem, rhs1_smem)
    plgpu.wgmma(acc, lhs2_smem, rhs2_smem)
    return acc[...]

  return pl.run_scoped(_body, plgpu.ACC((ll, ll), _F32))


def wgmma_tn(lhs_smem: Any, rhs_smem: Any, ll: int = CHUNK_LEN) -> Array:
  """Computes `lhs_smem^T @ rhs_smem` (16-bit Hopper WGMMA)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_smem.transpose((1, 0)), rhs_smem)
    return acc[...]

  return pl.run_scoped(_body, plgpu.ACC((ll, ll), _F32))


def wgmma_tn_acc(init_val: Array, lhs_smem: Any, rhs_smem: Any) -> Array:
  """Computes `init_val + lhs_smem^T @ rhs_smem` (16-bit Hopper WGMMA)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_smem.transpose((1, 0)), rhs_smem)

  return pl.run_state(_body)(plgpu.ACC.init(init_val))


def wgmma_tn_pair(
    lhs1_smem: Any,
    rhs1_smem: Any,
    lhs2_smem: Any,
    rhs2_smem: Any,
    ll: int = CHUNK_LEN,
) -> Array:
  """Computes `lhs1^T @ rhs1 + lhs2^T @ rhs2` (16-bit Hopper WGMMA)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs1_smem.transpose((1, 0)), rhs1_smem)
    plgpu.wgmma(acc, lhs2_smem.transpose((1, 0)), rhs2_smem)
    return acc[...]

  return pl.run_scoped(_body, plgpu.ACC((ll, ll), _F32))


def wgmma_tn_pair_acc(
    init_val: Array,
    lhs1_smem: Any,
    rhs1_smem: Any,
    lhs2_smem: Any,
    rhs2_smem: Any,
) -> Array:
  """Computes `init_val + lhs1^T @ rhs1 + lhs2^T @ rhs2` (16-bit WGMMA)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs1_smem.transpose((1, 0)), rhs1_smem)
    plgpu.wgmma(acc, lhs2_smem.transpose((1, 0)), rhs2_smem)

  return pl.run_state(_body)(plgpu.ACC.init(init_val))


def wgmma_reg_nt(
    lhs_reg_bf16: Array, rhs_smem: Any, ll: int = CHUNK_LEN
) -> Array:
  """Computes `lhs_reg_bf16 @ rhs_smem^T` (16-bit WGMMA, register LHS)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_reg_bf16, rhs_smem.transpose((1, 0)))
    return acc[...]

  return pl.run_scoped(_body, plgpu.ACC((ll, ll), _F32))


def wgmma_reg_nn(
    lhs_reg_bf16: Array, rhs_smem: Any, ll: int = CHUNK_LEN
) -> Array:
  """Computes `lhs_reg_bf16 @ rhs_smem` (16-bit WGMMA, register LHS)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_reg_bf16, rhs_smem)
    return acc[...]

  return pl.run_scoped(_body, plgpu.ACC((ll, ll), _F32))


def wgmma_reg_nn_acc(
    init_val: Array, lhs_reg_bf16: Array, rhs_smem: Any
) -> Array:
  """Computes `init_val + lhs_reg_bf16 @ rhs_smem` (16-bit WGMMA, reg LHS)."""

  def _body(acc):
    plgpu.wgmma(acc, lhs_reg_bf16, rhs_smem)

  return pl.run_state(_body)(plgpu.ACC.init(init_val))


def store_eye(smem_ref, ll: int, n: int) -> None:
  """Stores an fp32 identity matrix into SMEM."""
  r_idx = plgpu.broadcasted_iota(
      jnp.int32, (ll, n), 0, layout=plgpu.Layout.WGMMA
  )
  c_idx = plgpu.broadcasted_iota(
      jnp.int32, (ll, n), 1, layout=plgpu.Layout.WGMMA
  )
  plgpu.store(smem_ref, jnp.where(r_idx == c_idx, _F32(1.0), _F32(0.0)))


def _ones_lhs(kind: str) -> Array:
  """Returns a bf16 `[64, 64]` lower or upper triangular 0/1 matrix."""
  r_idx = plgpu.broadcasted_iota(
      jnp.int32, (CHUNK_LEN, CHUNK_LEN), 0, layout=plgpu.Layout.WGMMA
  )
  c_idx = plgpu.broadcasted_iota(
      jnp.int32, (CHUNK_LEN, CHUNK_LEN), 1, layout=plgpu.Layout.WGMMA
  )
  if kind == "lower":
    cond = c_idx <= r_idx
  elif kind == "upper":
    cond = c_idx >= r_idx
  else:
    raise ValueError(f"Unsupported triangular kind: {kind!r}")
  return jnp.where(cond, _F32(1.0), _F32(0.0)).astype(_BF16)


def store_split3(
    x: Array, kind: str, tri: Any, p0: Any, p1: Any, p2: Any
) -> None:
  """Stores `_ones_lhs(kind)` into `tri` and a 3-way bf16 split of `x`."""
  plgpu.store(tri, _ones_lhs(kind))
  hi = x.astype(_BF16)
  plgpu.store(p0, hi)
  r1 = x - hi.astype(_F32)
  del hi
  mid = r1.astype(_BF16)
  plgpu.store(p1, mid)
  plgpu.store(p2, (r1 - mid.astype(_F32)).astype(_BF16))
  del r1, mid
  plgpu.commit_smem()


def store_split3_smem(
    src_smem: Any, kind: str, tri: Any, p0: Any, p1: Any, p2: Any
) -> None:
  """Stores `_ones_lhs(kind)` and a 3-way bf16 split loaded from `src_smem`."""
  plgpu.store(tri, _ones_lhs(kind))
  x = load_f32(src_smem)
  hi = x.astype(_BF16)
  plgpu.store(p0, hi)
  r1 = x - hi.astype(_F32)
  del x, hi
  mid = r1.astype(_BF16)
  plgpu.store(p1, mid)
  plgpu.store(p2, (r1 - mid.astype(_F32)).astype(_BF16))
  del r1, mid
  plgpu.commit_smem()


def ones_matmul(tri: Any, p0: Any, p1: Any, p2: Any) -> Array:
  """Returns `tri @ (p0 + p1 + p2)` in fp32 via 3 bf16 WGMMAs."""

  def _scoped(acc):
    plgpu.wgmma(acc, tri, p0)
    plgpu.wgmma(acc, tri, p1)
    plgpu.wgmma(acc, tri, p2)
    return acc[...]

  return pl.run_scoped(_scoped, plgpu.ACC((CHUNK_LEN, HEAD_DIM), _F32))


def decay_prefix(
    xgk: Any, tri: Any, p0: Any, p1: Any, p2: Any
) -> tuple[Array, Array, Array, Array]:
  """Returns `(ld, c, cl, c_last)` from chunk log-decay `xgk <= 0`."""
  ld = jnp.minimum(load_f32(xgk), _F32(0.0))
  plgpu.commit_smem()
  store_split3(ld, "lower", tri, p0, p1, p2)
  c = ones_matmul(tri, p0, p1, p2)
  plgpu.commit_smem()
  c_last = jnp.min(c, axis=0)
  cl = col_bcast(c_last)
  return ld, c, cl, c_last


def _same_seg(ll: int, n: int, seg_smem: Any) -> Array:
  """Builds the `[ll, n]` boolean mask where row and column share a segment."""
  sr = plgpu.layout_cast(
      lax.broadcast_in_dim(
          plgpu.load(
              seg_smem, layout=plgpu.Layout.WGMMA.reduce(1), optimized=False
          ),
          (ll, n),
          [0],
      ),
      plgpu.Layout.WGMMA,
  )
  sc = plgpu.layout_cast(
      lax.broadcast_in_dim(
          plgpu.load(seg_smem, layout=plgpu.Layout.WGMMA.reduce(0)),
          (ll, n),
          [1],
      ),
      plgpu.Layout.WGMMA,
  )
  same = sr == sc
  del sr, sc
  return same


def mask_by_cmp(
    x: Array, ll: int, n: int, cmp_op: Any, seg_smem: Any = None
) -> Array:
  """Masks register tile `x` by `cmp_op(row, col)` and optional `seg_smem`."""
  r_idx = plgpu.broadcasted_iota(
      jnp.int32, (ll, n), 0, layout=plgpu.Layout.WGMMA
  )
  c_idx = plgpu.broadcasted_iota(
      jnp.int32, (ll, n), 1, layout=plgpu.Layout.WGMMA
  )
  cond = cmp_op(r_idx, c_idx)
  del r_idx, c_idx
  if seg_smem is not None:
    cond = cond & _same_seg(ll, n, seg_smem)
  res = jnp.where(cond, x, _F32(0.0))
  del cond
  return res


def mask_slot_by_cmp(
    slot: Any, ll: int, n: int, cmp_op: Any, seg_smem: Any = None
) -> None:
  """Masks SMEM `slot` in place by `cmp_op(row, col)` and optional `seg_smem`."""
  r_idx = plgpu.broadcasted_iota(
      jnp.int32, (ll, n), 0, layout=plgpu.Layout.WGMMA
  )
  c_idx = plgpu.broadcasted_iota(
      jnp.int32, (ll, n), 1, layout=plgpu.Layout.WGMMA
  )
  cond = cmp_op(r_idx, c_idx)
  del r_idx, c_idx
  if seg_smem is not None:
    cond = cond & _same_seg(ll, n, seg_smem)
  plgpu.store(slot, jnp.where(cond, load_f32(slot), _F32(0.0)))
  del cond


def mask_strict_lo(x: Array, ll: int, n: int, seg_smem: Any = None) -> Array:
  return mask_by_cmp(x, ll, n, lambda r, c: r > c, seg_smem)


def mask_incl_lo(x: Array, ll: int, n: int, seg_smem: Any = None) -> Array:
  return mask_by_cmp(x, ll, n, lambda r, c: r >= c, seg_smem)


def mask_strict_hi(x: Array, ll: int, n: int, seg_smem: Any = None) -> Array:
  return mask_by_cmp(x, ll, n, lambda r, c: c > r, seg_smem)


def mask_incl_hi(x: Array, ll: int, n: int, seg_smem: Any = None) -> Array:
  return mask_by_cmp(x, ll, n, lambda r, c: c >= r, seg_smem)


def seg_masks(
    reset: Array | None, chunk_len: int = CHUNK_LEN, head_dim: int = HEAD_DIM
) -> tuple[Array | None, Array | None, Array | None, Array | None]:
  """Computes per-chunk segment masks `(seg, first, last_f, keep_f)`."""
  if reset is None:
    return None, None, None, None
  bsz, t_len = reset.shape
  num_chunks = t_len // chunk_len
  seg = jnp.cumsum(
      reset.reshape(bsz, num_chunks, chunk_len).astype(jnp.int32),
      axis=2,
  )
  first = seg == 0
  last_f = (seg == seg[..., -1:]).astype(_F32)
  keep_f = jnp.broadcast_to(
      (seg[..., -1:] == 0).astype(_F32),
      (bsz, num_chunks, head_dim),
  )
  return seg, first, last_f, keep_f


def _invert_64x64_in_smem(
    ll: int,
    a_smem: Any,
    at_smem: Any,
    x_smem: Any,
    y_smem: Any,
    a21_smem: Any,
    b12_smem: Any,
) -> None:
  """Inverts `I - a` into `x_smem` in 6 SMEM tiles via 5-stage WGMMA loop."""
  store_eye(a21_smem, ll, ll)
  plgpu.commit_smem()

  at_init = wgmma_nt(a21_smem, a_smem, ll)
  plgpu.store(at_smem, at_init)
  del at_init
  plgpu.commit_smem()

  r0 = plgpu.broadcasted_iota(jnp.int32, (ll, ll), 0, layout=plgpu.Layout.WGMMA)
  c0 = plgpu.broadcasted_iota(jnp.int32, (ll, ll), 1, layout=plgpu.Layout.WGMMA)
  y_diag = r0 == c0
  b2_hi = (jnp.bitwise_xor(r0, c0) < 2) & (c0 > r0)
  del r0, c0
  plgpu.store(
      y_smem,
      jnp.where(
          y_diag, _F32(1.0), jnp.where(b2_hi, load_f32(at_smem), _F32(0.0))
      ),
  )
  del y_diag, b2_hi

  r0 = plgpu.broadcasted_iota(jnp.int32, (ll, ll), 0, layout=plgpu.Layout.WGMMA)
  c0 = plgpu.broadcasted_iota(jnp.int32, (ll, ll), 1, layout=plgpu.Layout.WGMMA)
  x_diag = r0 == c0
  b2_lo = (jnp.bitwise_xor(r0, c0) < 2) & (r0 > c0)
  del r0, c0
  plgpu.store(
      x_smem,
      jnp.where(
          x_diag, _F32(1.0), jnp.where(b2_lo, load_f32(a_smem), _F32(0.0))
      ),
  )
  del x_diag, b2_lo
  plgpu.commit_smem()

  for shift in (1, 2, 3, 4):
    shift_arr = lax.broadcast_in_dim(jnp.int32(shift), (ll, ll), ())
    r_idx = plgpu.broadcasted_iota(
        jnp.int32, (ll, ll), 0, layout=plgpu.Layout.WGMMA
    )
    c_idx = plgpu.broadcasted_iota(
        jnp.int32, (ll, ll), 1, layout=plgpu.Layout.WGMMA
    )
    in_band = (
        lax.shift_right_logical(jnp.bitwise_xor(r_idx, c_idx), shift_arr) == 1
    )
    is_lo = in_band & (r_idx > c_idx)
    del r_idx, c_idx, in_band
    plgpu.store(a21_smem, jnp.where(is_lo, load_f32(a_smem), _F32(0.0)))
    del is_lo

    r_idx = plgpu.broadcasted_iota(
        jnp.int32, (ll, ll), 0, layout=plgpu.Layout.WGMMA
    )
    c_idx = plgpu.broadcasted_iota(
        jnp.int32, (ll, ll), 1, layout=plgpu.Layout.WGMMA
    )
    in_band = (
        lax.shift_right_logical(jnp.bitwise_xor(r_idx, c_idx), shift_arr) == 1
    )
    is_hi = in_band & (c_idx > r_idx)
    del r_idx, c_idx, in_band, shift_arr
    plgpu.store(b12_smem, jnp.where(is_hi, load_f32(at_smem), _F32(0.0)))
    del is_hi
    plgpu.commit_smem()

    t_val = wgmma_nt(x_smem, b12_smem, ll)
    plgpu.store(b12_smem, t_val)
    del t_val

    u_val = wgmma_nt(y_smem, a21_smem, ll)
    plgpu.store(a21_smem, u_val)
    del u_val
    plgpu.commit_smem()

    x_prev = plgpu.load(x_smem, layout=plgpu.Layout.WGMMA)
    x_next = wgmma_nt_acc(x_prev, b12_smem, y_smem)
    del x_prev
    plgpu.commit_smem()
    plgpu.store(b12_smem, x_next)
    del x_next

    y_prev = plgpu.load(y_smem, layout=plgpu.Layout.WGMMA)
    y_next = wgmma_nt_acc(y_prev, a21_smem, x_smem)
    del y_prev
    plgpu.store(y_smem, y_next)
    del y_next
    plgpu.commit_smem()
    x_smem, b12_smem = b12_smem, x_smem

  r_last = plgpu.broadcasted_iota(
      jnp.int32, (ll, ll), 0, layout=plgpu.Layout.WGMMA
  )
  c_last = plgpu.broadcasted_iota(
      jnp.int32, (ll, ll), 1, layout=plgpu.Layout.WGMMA
  )
  shift_5 = lax.broadcast_in_dim(jnp.int32(5), (ll, ll), ())
  is_hi_32 = (
      lax.shift_right_logical(jnp.bitwise_xor(r_last, c_last), shift_5) == 1
  ) & (c_last > r_last)
  del r_last, c_last, shift_5
  at_last = plgpu.load(at_smem, layout=plgpu.Layout.WGMMA)
  plgpu.store(b12_smem, jnp.where(is_hi_32, at_last, _F32(0.0)))
  del at_last, is_hi_32
  plgpu.commit_smem()

  t_last = wgmma_nt(x_smem, b12_smem, ll)
  plgpu.store(a21_smem, t_last)
  del t_last
  plgpu.commit_smem()

  x_prev_last = plgpu.load(x_smem, layout=plgpu.Layout.WGMMA)
  x_final = wgmma_nt_acc(x_prev_last, a21_smem, y_smem)
  del x_prev_last
  plgpu.store(x_smem, x_final)
  del x_final
  plgpu.commit_smem()


def run_k0_fwd_kernel(
    r: Array,
    gk: Array,
    k: Array,
    v: Array,
    a: Array,
    b: Array,
    last_f: Array | None,
    keep_f: Array | None,
    *,
    approx_math: bool = False,
    bf16_chunks: bool = False,
) -> tuple[Array, ...]:
  """K0 prologue: transforms raw `[B, T, H, 64]` inputs into chunk operands."""
  bsz, t_len, heads, n = r.shape
  nc = t_len // CHUNK_LEN
  dtype = r.dtype
  is_f32 = jnp.dtype(dtype) == jnp.dtype(_F32)
  emit_bf16 = bf16_chunks and not is_f32
  gk_is_bf16 = jnp.dtype(gk.dtype) == jnp.dtype(_BF16)
  has_seg = last_f is not None
  f32_tile = plgpu.SMEM((CHUNK_LEN, n), _F32, transforms=F32_TILE_TRANSFORMS)
  bf_tile = plgpu.SMEM((CHUNK_LEN, n), _BF16, transforms=BF16_TILE_TRANSFORMS)

  if is_f32:
    scratch_types: dict[str, Any] = dict(
        f0=f32_tile,
        f1=f32_tile,
        f2=f32_tile,
        f3=f32_tile,
        tri=bf_tile,
        p0=bf_tile,
        p1=bf_tile,
        p2=bf_tile,
        d_smem=plgpu.SMEM((n,), _F32),
        bar_w=plgpu.Barrier(num_arrivals=3 if has_seg else 1),
        bar_x1=plgpu.Barrier(num_arrivals=3),
        bar_x2=plgpu.Barrier(num_arrivals=2),
    )
  elif emit_bf16 and gk_is_bf16:
    scratch_types = dict(
        xr=bf_tile,
        xk=bf_tile,
        xv=bf_tile,
        xa=bf_tile,
        xb=bf_tile,
        tri=bf_tile,
        p0=bf_tile,
        p1=bf_tile,
        p2=bf_tile,
        d_smem=plgpu.SMEM((n,), _F32),
        bar_w=plgpu.Barrier(num_arrivals=3 if has_seg else 1),
        bar_x=plgpu.Barrier(num_arrivals=5),
    )
  elif emit_bf16:
    scratch_types = dict(
        o0=f32_tile,
        xr=bf_tile,
        xv=bf_tile,
        xa=bf_tile,
        tri=bf_tile,
        p0=bf_tile,
        p1=bf_tile,
        p2=bf_tile,
        d_smem=plgpu.SMEM((n,), _F32),
        bar_w=plgpu.Barrier(num_arrivals=3 if has_seg else 1),
        bar_x=plgpu.Barrier(num_arrivals=3),
        bar_bk=plgpu.Barrier(num_arrivals=2),
    )
  else:
    scratch_types = dict(
        xr=bf_tile,
        xk=bf_tile,
        xv=bf_tile,
        xa=bf_tile,
        xb=bf_tile,
        tri=bf_tile,
        p0=bf_tile,
        p1=bf_tile,
        p2=bf_tile,
        o0=f32_tile,
        o1=f32_tile,
        d_smem=plgpu.SMEM((n,), _F32),
        bar_w=plgpu.Barrier(num_arrivals=3 if has_seg else 1),
        bar_x=plgpu.Barrier(num_arrivals=5),
    )
  scratch_types["m_smem"] = plgpu.SMEM((n,), _F32)
  if has_seg:
    scratch_types["last_smem"] = plgpu.SMEM((CHUNK_LEN,), _F32)
    scratch_types["keep_smem"] = plgpu.SMEM((n,), _F32)

  chunk_f32 = jax.ShapeDtypeStruct((bsz, heads, nc, CHUNK_LEN, n), _F32)
  chunk_c = (
      jax.ShapeDtypeStruct((bsz, heads, nc, CHUNK_LEN, n), _BF16)
      if emit_bf16
      else chunk_f32
  )
  vec_f32 = jax.ShapeDtypeStruct((bsz, heads, nc, n), _F32)
  out_type = (
      chunk_c,
      chunk_c,
      chunk_c,
      chunk_c,
      chunk_c,
      chunk_c,
      chunk_c,
      vec_f32,
      vec_f32,
  )

  def _kernel_body(*refs, **s):
    if has_seg:
      r_g, gk_g, k_g, v_g, a_g, b_g, last_g, keep_g, *outs = refs
    else:
      r_g, gk_g, k_g, v_g, a_g, b_g, *outs = refs
      last_g = keep_g = None
    as_g, rs_g, bs_g, ks_g, vf_g, bt_g, kt_g, d_g, m_g = outs
    bi = lax.axis_index("b")
    hi = lax.axis_index("h")
    ci = lax.axis_index("c")
    t0 = ci * CHUNK_LEN

    def _src(x_g):
      return x_g.at[bi, pl.ds(t0, CHUNK_LEN), hi]

    if is_f32:
      w_slot = s["p0"] if gk_is_bf16 else s["f0"]
      plgpu.copy_gmem_to_smem(_src(gk_g), w_slot, s["bar_w"])
      if last_g is not None and keep_g is not None:
        plgpu.copy_gmem_to_smem(last_g.at[bi, ci], s["last_smem"], s["bar_w"])
        plgpu.copy_gmem_to_smem(keep_g.at[bi, ci], s["keep_smem"], s["bar_w"])
      plgpu.copy_gmem_to_smem(_src(v_g), s["f1"], s["bar_x1"])
      plgpu.copy_gmem_to_smem(_src(a_g), s["f2"], s["bar_x1"])
      plgpu.copy_gmem_to_smem(_src(r_g), s["f3"], s["bar_x1"])
      if gk_is_bf16:
        plgpu.copy_gmem_to_smem(_src(b_g), s["f0"], s["bar_x2"])
      plgpu.barrier_wait(s["bar_w"])

      ld, c, cl, c_last = decay_prefix(
          w_slot, s["tri"], s["p0"], s["p1"], s["p2"]
      )
      if not gk_is_bf16:
        plgpu.copy_gmem_to_smem(_src(b_g), s["f0"], s["bar_x2"])
      d_vec = jnp.exp(c_last)
      if has_seg:
        d_vec = d_vec * plgpu.load(
            s["keep_smem"], layout=plgpu.Layout.WGMMA.reduce(0)
        )
      c_mid = jnp.maximum(_F32(0.5) * c_last, _F32(-EXP_CLIP))
      s["d_smem"][...] = d_vec
      s["m_smem"][...] = jnp.exp(c_mid)
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(
          s["d_smem"], d_g.at[bi, hi, ci], commit_group=False
      )
      plgpu.copy_smem_to_gmem(
          s["m_smem"], m_g.at[bi, hi, ci], commit_group=False
      )
      plgpu.barrier_wait(s["bar_x1"])

      c_mid_b = col_bcast(c_mid)
      c_tilde = jnp.clip(c - c_mid_b, _F32(-EXP_CLIP), _F32(EXP_CLIP))
      c_ex_tilde = jnp.clip(c - ld - c_mid_b, _F32(-EXP_CLIP), _F32(EXP_CLIP))
      plgpu.copy_smem_to_gmem(s["f1"], vf_g.at[bi, hi, ci], commit_group=False)
      plgpu.store(s["f2"], load_f32(s["f2"]) * jnp.exp(c_ex_tilde))
      plgpu.store(s["f3"], load_f32(s["f3"]) * jnp.exp(c_tilde))
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["f2"], as_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["f3"], rs_g.at[bi, hi, ci], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

      tail = jnp.exp(cl - c)
      if has_seg:
        tail = tail * row_bcast(s["last_smem"])
      e_nc = jnp.exp(-c_tilde)
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      plgpu.copy_gmem_to_smem(_src(k_g), s["f1"], s["bar_x2"])
      plgpu.barrier_wait(s["bar_x2"])

      b_val = load_f32(s["f0"])
      k_val = load_f32(s["f1"])
      plgpu.commit_smem()
      plgpu.store(s["f2"], b_val * tail)
      plgpu.store(s["f3"], k_val * tail)
      plgpu.store(s["f0"], b_val * e_nc)
      plgpu.store(s["f1"], k_val * e_nc)
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["f2"], bt_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["f3"], kt_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["f0"], bs_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["f1"], ks_g.at[bi, hi, ci], commit_group=False)
      plgpu.commit_smem_to_gmem_group()
      plgpu.wait_smem_to_gmem(0)
    elif emit_bf16 and gk_is_bf16:
      plgpu.copy_gmem_to_smem(_src(gk_g), s["p0"], s["bar_w"])
      if last_g is not None and keep_g is not None:
        plgpu.copy_gmem_to_smem(last_g.at[bi, ci], s["last_smem"], s["bar_w"])
        plgpu.copy_gmem_to_smem(keep_g.at[bi, ci], s["keep_smem"], s["bar_w"])
      for x_g, name in (
          (v_g, "xv"),
          (a_g, "xa"),
          (r_g, "xr"),
          (b_g, "xb"),
          (k_g, "xk"),
      ):
        plgpu.copy_gmem_to_smem(_src(x_g), s[name], s["bar_x"])
      plgpu.barrier_wait(s["bar_w"])

      ld, c, cl, c_last = decay_prefix(
          s["p0"], s["tri"], s["p0"], s["p1"], s["p2"]
      )
      d_vec = jnp.exp(c_last)
      c_mid = jnp.maximum(_F32(0.5) * c_last, _F32(-EXP_CLIP))
      del c_last
      if has_seg:
        d_vec = d_vec * plgpu.load(
            s["keep_smem"], layout=plgpu.Layout.WGMMA.reduce(0)
        )
      s["d_smem"][...] = d_vec
      s["m_smem"][...] = jnp.exp(c_mid)
      del d_vec
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(
          s["d_smem"], d_g.at[bi, hi, ci], commit_group=False
      )
      plgpu.copy_smem_to_gmem(
          s["m_smem"], m_g.at[bi, hi, ci], commit_group=False
      )
      plgpu.barrier_wait(s["bar_x"])

      c_mid_b = col_bcast(c_mid)
      del c_mid
      c_ex_tilde = jnp.clip(c - ld - c_mid_b, _F32(-EXP_CLIP), _F32(EXP_CLIP))
      del ld
      plgpu.copy_smem_to_gmem(s["xv"], vf_g.at[bi, hi, ci], commit_group=False)
      as_bf = (load_f32(s["xa"]) * jnp.exp(c_ex_tilde)).astype(_BF16)
      del c_ex_tilde
      plgpu.commit_smem()
      plgpu.store(s["xa"], as_bf)
      del as_bf
      c_tilde = jnp.clip(c - c_mid_b, _F32(-EXP_CLIP), _F32(EXP_CLIP))
      del c_mid_b
      plgpu.store(
          s["tri"], (load_f32(s["xr"]) * jnp.exp(c_tilde)).astype(_BF16)
      )
      tail = jnp.exp(cl - c)
      del cl, c
      if has_seg:
        tail = tail * row_bcast(s["last_smem"])
      plgpu.store(s["p0"], (load_f32(s["xb"]) * tail).astype(_BF16))
      plgpu.store(s["p1"], (load_f32(s["xk"]) * tail).astype(_BF16))
      del tail
      e_nc = jnp.exp(-c_tilde)
      del c_tilde
      bs_bf = (load_f32(s["xb"]) * e_nc).astype(_BF16)
      plgpu.commit_smem()
      plgpu.store(s["xb"], bs_bf)
      del bs_bf
      plgpu.store(s["p2"], (load_f32(s["xk"]) * e_nc).astype(_BF16))
      del e_nc
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["xa"], as_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["tri"], rs_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["p0"], bt_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["p1"], kt_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["xb"], bs_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["p2"], ks_g.at[bi, hi, ci], commit_group=False)
      plgpu.commit_smem_to_gmem_group()
      plgpu.wait_smem_to_gmem(0)
    elif emit_bf16:
      plgpu.copy_gmem_to_smem(_src(gk_g), s["o0"], s["bar_w"])
      if last_g is not None and keep_g is not None:
        plgpu.copy_gmem_to_smem(last_g.at[bi, ci], s["last_smem"], s["bar_w"])
        plgpu.copy_gmem_to_smem(keep_g.at[bi, ci], s["keep_smem"], s["bar_w"])
      for x_g, name in ((v_g, "xv"), (a_g, "xa"), (r_g, "xr")):
        plgpu.copy_gmem_to_smem(_src(x_g), s[name], s["bar_x"])
      plgpu.barrier_wait(s["bar_w"])

      ld = jnp.minimum(load_f32(s["o0"]), _F32(0.0))
      plgpu.commit_smem()
      plgpu.store(s["o0"], ld)
      del ld
      plgpu.commit_smem()
      store_split3_smem(s["o0"], "lower", s["tri"], s["p0"], s["p1"], s["p2"])
      c = ones_matmul(s["tri"], s["p0"], s["p1"], s["p2"])
      c_last = jnp.min(c, axis=0)
      d_vec = jnp.exp(c_last)
      c_mid = jnp.maximum(_F32(0.5) * c_last, _F32(-EXP_CLIP))
      if has_seg:
        d_vec = d_vec * plgpu.load(
            s["keep_smem"], layout=plgpu.Layout.WGMMA.reduce(0)
        )
      s["d_smem"][...] = d_vec
      s["m_smem"][...] = jnp.exp(c_mid)
      del d_vec
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(
          s["d_smem"], d_g.at[bi, hi, ci], commit_group=False
      )
      plgpu.copy_smem_to_gmem(
          s["m_smem"], m_g.at[bi, hi, ci], commit_group=False
      )
      plgpu.copy_gmem_to_smem(_src(b_g), s["p0"], s["bar_bk"])
      plgpu.copy_gmem_to_smem(_src(k_g), s["p1"], s["bar_bk"])
      plgpu.barrier_wait(s["bar_x"])

      c_mid_b = col_bcast(c_mid)
      del c_mid
      c_ex_tilde = jnp.clip(
          c - load_f32(s["o0"]) - c_mid_b, _F32(-EXP_CLIP), _F32(EXP_CLIP)
      )
      plgpu.copy_smem_to_gmem(s["xv"], vf_g.at[bi, hi, ci], commit_group=False)
      as_bf = (load_f32(s["xa"]) * jnp.exp(c_ex_tilde)).astype(_BF16)
      del c_ex_tilde
      plgpu.commit_smem()
      plgpu.store(s["xa"], as_bf)
      del as_bf
      c_tilde = jnp.clip(c - c_mid_b, _F32(-EXP_CLIP), _F32(EXP_CLIP))
      del c_mid_b
      rs_bf = (load_f32(s["xr"]) * jnp.exp(c_tilde)).astype(_BF16)
      plgpu.commit_smem()
      plgpu.store(s["xr"], rs_bf)
      del rs_bf
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["xa"], as_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["xr"], rs_g.at[bi, hi, ci], commit_group=False)

      plgpu.barrier_wait(s["bar_bk"])
      e_nc = jnp.exp(-c_tilde)
      del c_tilde
      plgpu.store(s["p2"], (load_f32(s["p0"]) * e_nc).astype(_BF16))
      plgpu.store(s["tri"], (load_f32(s["p1"]) * e_nc).astype(_BF16))
      del e_nc
      tail = jnp.exp(col_bcast(c_last) - c)
      del c, c_last
      if has_seg:
        tail = tail * row_bcast(s["last_smem"])
      bt_bf = (load_f32(s["p0"]) * tail).astype(_BF16)
      plgpu.commit_smem()
      plgpu.store(s["p0"], bt_bf)
      del bt_bf
      kt_bf = (load_f32(s["p1"]) * tail).astype(_BF16)
      del tail
      plgpu.commit_smem()
      plgpu.store(s["p1"], kt_bf)
      del kt_bf
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["p2"], bs_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["tri"], ks_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["p0"], bt_g.at[bi, hi, ci], commit_group=False)
      plgpu.copy_smem_to_gmem(s["p1"], kt_g.at[bi, hi, ci], commit_group=False)
      plgpu.commit_smem_to_gmem_group()
      plgpu.wait_smem_to_gmem(0)
    else:
      w_slot = s["p0"] if gk_is_bf16 else s["o0"]
      plgpu.copy_gmem_to_smem(_src(gk_g), w_slot, s["bar_w"])
      if last_g is not None and keep_g is not None:
        plgpu.copy_gmem_to_smem(last_g.at[bi, ci], s["last_smem"], s["bar_w"])
        plgpu.copy_gmem_to_smem(keep_g.at[bi, ci], s["keep_smem"], s["bar_w"])
      for x_g, name in (
          (v_g, "xv"),
          (a_g, "xa"),
          (r_g, "xr"),
          (b_g, "xb"),
          (k_g, "xk"),
      ):
        plgpu.copy_gmem_to_smem(_src(x_g), s[name], s["bar_x"])
      plgpu.barrier_wait(s["bar_w"])

      ld, c, cl, c_last = decay_prefix(
          w_slot, s["tri"], s["p0"], s["p1"], s["p2"]
      )
      d_vec = jnp.exp(c_last)
      c_mid = jnp.maximum(_F32(0.5) * c_last, _F32(-EXP_CLIP))
      if has_seg:
        d_vec = d_vec * plgpu.load(
            s["keep_smem"], layout=plgpu.Layout.WGMMA.reduce(0)
        )
      s["d_smem"][...] = d_vec
      s["m_smem"][...] = jnp.exp(c_mid)
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(s["d_smem"], d_g.at[bi, hi, ci])
      plgpu.copy_smem_to_gmem(s["m_smem"], m_g.at[bi, hi, ci])
      plgpu.barrier_wait(s["bar_x"])

      c_mid_b = col_bcast(c_mid)
      c_tilde = jnp.clip(c - c_mid_b, _F32(-EXP_CLIP), _F32(EXP_CLIP))
      c_ex_tilde = jnp.clip(c - ld - c_mid_b, _F32(-EXP_CLIP), _F32(EXP_CLIP))
      n_emitted = [0]

      def _emit(val: Array, dst_g) -> None:
        slot = s["o0"] if n_emitted[0] % 2 == 0 else s["o1"]
        if n_emitted[0] >= 2:
          plgpu.wait_smem_to_gmem(1, wait_read_only=True)
        plgpu.store(slot, val)
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(slot, dst_g.at[bi, hi, ci])
        n_emitted[0] += 1

      _emit(load_f32(s["xv"]), vf_g)
      _emit(load_f32(s["xa"]) * jnp.exp(c_ex_tilde), as_g)
      _emit(load_f32(s["xr"]) * jnp.exp(c_tilde), rs_g)
      tail = jnp.exp(cl - c)
      if has_seg:
        tail = tail * row_bcast(s["last_smem"])
      _emit(load_f32(s["xb"]) * tail, bt_g)
      _emit(load_f32(s["xk"]) * tail, kt_g)
      e_nc = jnp.exp(-c_tilde)
      _emit(load_f32(s["xb"]) * e_nc, bs_g)
      _emit(load_f32(s["xk"]) * e_nc, ks_g)
      plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads, nc),
      grid_names=("b", "h", "c"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name=(
          "rwkv7_k0_fwd_bf16_sm90" if emit_bf16 else "rwkv7_k0_fwd_sm90"
      ),
  )
  args: tuple[Any, ...] = (r, gk, k, v, a, b)
  if has_seg:
    args += (last_f, keep_f)
  return compiled(*args)


def run_k1_intra_fwd_kernel(
    a_s: Array,
    r_s: Array,
    b_s: Array,
    k_s: Array,
    v_s: Array,
    seg: Array | None = None,
    *,
    approx_math: bool = False,
    save_inv: bool = True,
) -> tuple[Array, ...]:
  """Fused fp32 TF32 K1 intra-chunk WY forward kernel over `grid=(B*H*NC,)`."""
  nb, ll, n = a_s.shape
  has_seg = seg is not None

  def _tile_smem():
    return plgpu.SMEM((ll, n), _F32, transforms=F32_TILE_TRANSFORMS)

  scratch_types: dict[str, Any] = dict(
      s0=_tile_smem(),
      s1=_tile_smem(),
      s2=_tile_smem(),
      s3=_tile_smem(),
      s4=_tile_smem(),
      s5=_tile_smem(),
      s6=_tile_smem(),
      bar_a=plgpu.Barrier(num_arrivals=3 if has_seg else 2),
      bar_b=plgpu.Barrier(num_arrivals=4),
  )
  if has_seg:
    scratch_types["seg_smem"] = plgpu.SMEM((ll,), jnp.int32)
  tile_struct = jax.ShapeDtypeStruct((nb, ll, n), _F32)
  out_type = (tile_struct,) * (5 if save_inv else 4)

  def _kernel_body(*gmem_refs, **sc):
    s0, s1, s2 = sc["s0"], sc["s1"], sc["s2"]
    s3, s4, s5, s6 = sc["s3"], sc["s4"], sc["s5"], sc["s6"]
    bar_a, bar_b = sc["bar_a"], sc["bar_b"]
    idx = lax.axis_index("n")
    if has_seg:
      as_g, rs_g, bs_g, ks_g, vs_g, seg_g, *out_refs = gmem_refs
      seg_smem = sc["seg_smem"]
      plgpu.copy_gmem_to_smem(seg_g.at[idx], seg_smem, bar_a)
    else:
      as_g, rs_g, bs_g, ks_g, vs_g, *out_refs = gmem_refs
      seg_smem = None
    if save_inv:
      wp_g, u0_g, qo_g, y0_g, inv_g = out_refs
    else:
      wp_g, u0_g, qo_g, y0_g = out_refs
      inv_g = None

    plgpu.copy_gmem_to_smem(as_g.at[idx], s0, bar_a)
    plgpu.copy_gmem_to_smem(bs_g.at[idx], s1, bar_a)
    plgpu.barrier_wait(bar_a)

    def _store_masked(slot, raw, cmp_op):
      plgpu.store(slot, raw)
      del raw
      plgpu.commit_smem()
      mask_slot_by_cmp(slot, ll, n, cmp_op, seg_smem)
      plgpu.commit_smem()

    _store_masked(s2, wgmma_nt(s0, s1, ll), lambda r, c: r > c)
    _invert_64x64_in_smem(ll, s2, s3, s4, s5, s6, s0)
    if inv_g is not None:
      plgpu.copy_smem_to_gmem(s4, inv_g.at[idx], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

    plgpu.copy_gmem_to_smem(as_g.at[idx], s0, bar_b)
    plgpu.copy_gmem_to_smem(rs_g.at[idx], s2, bar_b)
    plgpu.copy_gmem_to_smem(ks_g.at[idx], s3, bar_b)
    plgpu.copy_gmem_to_smem(vs_g.at[idx], s5, bar_b)
    store_eye(s6, ll, n)
    plgpu.commit_smem()
    plgpu.barrier_wait(bar_b)

    _store_masked(s1, wgmma_nt(s2, s1, ll), lambda r, c: r >= c)
    vt = wgmma_nt(s6, s5, ll)
    plgpu.commit_smem()
    plgpu.store(s5, vt)
    del vt

    ast = wgmma_nt(s6, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s6, ast)
    del ast

    _store_masked(s0, wgmma_nt(s0, s3, ll), lambda r, c: r > c)
    _store_masked(s3, wgmma_nt(s2, s3, ll), lambda r, c: r >= c)

    bk_v = wgmma_nt(s0, s5, ll)
    plgpu.commit_smem()
    plgpu.store(s0, bk_v)
    del bk_v

    wp = wgmma_nt(s4, s6, ll)
    plgpu.commit_smem()
    plgpu.store(s6, wp)
    del wp

    mk_v = wgmma_nt(s3, s5, ll)
    plgpu.commit_smem()
    plgpu.store(s3, mk_v)
    del mk_v
    store_eye(s5, ll, n)
    plgpu.commit_smem()

    bk_vt = wgmma_nt(s5, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s0, bk_vt)
    del bk_vt
    plgpu.commit_smem()

    u0 = wgmma_nt(s4, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s0, u0)
    del u0
    plgpu.commit_smem()
    if inv_g is not None:
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.copy_smem_to_gmem(s6, wp_g.at[idx], commit_group=False)
    plgpu.copy_smem_to_gmem(s0, u0_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()

    wpt = wgmma_nt(s5, s6, ll)
    plgpu.commit_smem()
    plgpu.store(s4, wpt)
    del wpt
    u0t = wgmma_nt(s5, s0, ll)
    plgpu.commit_smem()
    plgpu.store(s5, u0t)
    del u0t
    plgpu.commit_smem()

    r_init = plgpu.load(s2, layout=plgpu.Layout.WGMMA)
    qo = wgmma_nt_acc(r_init, s1, s4)
    del r_init
    plgpu.commit_smem()
    plgpu.store(s2, qo)
    del qo

    mkv_init = plgpu.load(s3, layout=plgpu.Layout.WGMMA)
    y0 = wgmma_nt_acc(mkv_init, s1, s5)
    del mkv_init
    plgpu.commit_smem()
    plgpu.store(s3, y0)
    del y0
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s2, qo_g.at[idx], commit_group=False)
    plgpu.copy_smem_to_gmem(s3, y0_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(nb,),
      grid_names=("n",),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name=(
          "rwkv7_k1_fwd_sm90" if save_inv else "rwkv7_k1_fwd_nosave_sm90"
      ),
  )
  if has_seg:
    return compiled(a_s, r_s, b_s, k_s, v_s, seg)
  return compiled(a_s, r_s, b_s, k_s, v_s)


def run_k1_intra_fwd_kernel_bf16(
    a_s: Array,
    r_s: Array,
    b_s: Array,
    k_s: Array,
    v_s: Array,
    seg: Array | None = None,
    *,
    approx_math: bool = False,
    save_inv: bool = True,
) -> tuple[Array, ...]:
  """Native bf16 WGMMA K1 intra-chunk forward kernel over `grid=(B*H*NC,)`."""
  nb, ll, n = a_s.shape
  has_seg = seg is not None
  bf16_ab = jnp.dtype(a_s.dtype) == jnp.dtype(_BF16)
  f32_tile = plgpu.SMEM((ll, n), _F32, transforms=F32_TILE_TRANSFORMS)
  bf_tile = plgpu.SMEM((ll, n), _BF16, transforms=BF16_TILE_TRANSFORMS)
  scratch_types: dict[str, Any] = dict(
      s0=f32_tile,
      s1=f32_tile,
      s2=f32_tile,
      s3=f32_tile,
      s4=f32_tile,
      s5=f32_tile,
      b0=bf_tile,
      b1=bf_tile,
      bar_a=plgpu.Barrier(num_arrivals=3 if has_seg else 2),
      bar_b=plgpu.Barrier(num_arrivals=1 if bf16_ab else 2),
      bar_k=plgpu.Barrier(num_arrivals=1),
      bar_v=plgpu.Barrier(num_arrivals=1),
  )
  if has_seg:
    scratch_types["seg_smem"] = plgpu.SMEM((ll,), jnp.int32)
  bf_struct = jax.ShapeDtypeStruct((nb, ll, n), _BF16)
  f32_struct = jax.ShapeDtypeStruct((nb, ll, n), _F32)
  out_type: tuple[Any, ...] = (bf_struct,) * 4 + (
      (f32_struct,) if save_inv else ()
  )

  def _kernel_body(*gmem_refs, **sc):
    s0, s1, s2 = sc["s0"], sc["s1"], sc["s2"]
    s3, s4, s5 = sc["s3"], sc["s4"], sc["s5"]
    b0, b1 = sc["b0"], sc["b1"]
    bar_a, bar_b = sc["bar_a"], sc["bar_b"]
    bar_k, bar_v = sc["bar_k"], sc["bar_v"]
    idx = lax.axis_index("n")
    if has_seg:
      as_g, rs_g, bs_g, ks_g, vs_g, seg_g, *out_refs = gmem_refs
      seg_smem = sc["seg_smem"]
      plgpu.copy_gmem_to_smem(seg_g.at[idx], seg_smem, bar_a)
    else:
      as_g, rs_g, bs_g, ks_g, vs_g, *out_refs = gmem_refs
      seg_smem = None
    if save_inv:
      wp_g, u0_g, qo_g, y0_g, inv_g = out_refs
    else:
      wp_g, u0_g, qo_g, y0_g = out_refs
      inv_g = None

    def _store_masked(slot, raw, cmp_op):
      plgpu.store(slot, raw)
      del raw
      plgpu.commit_smem()
      mask_slot_by_cmp(slot, ll, n, cmp_op, seg_smem)
      plgpu.commit_smem()

    if bf16_ab:
      plgpu.copy_gmem_to_smem(as_g.at[idx], b1, bar_a)
      plgpu.copy_gmem_to_smem(bs_g.at[idx], b0, bar_a)
      plgpu.barrier_wait(bar_a)
      _store_masked(s2, wgmma_nt(b1, b0, ll), lambda r, c: r > c)
    else:
      plgpu.copy_gmem_to_smem(as_g.at[idx], s0, bar_a)
      plgpu.copy_gmem_to_smem(bs_g.at[idx], s1, bar_a)
      plgpu.barrier_wait(bar_a)
      _store_masked(s2, wgmma_nt(s0, s1, ll), lambda r, c: r > c)
      plgpu.store(b0, load_f32(s1).astype(_BF16))
      plgpu.commit_smem()

    _invert_64x64_in_smem(ll, s2, s3, s4, s5, s1, s0)
    if inv_g is not None:
      plgpu.copy_smem_to_gmem(s4, inv_g.at[idx], commit_group=False)
      plgpu.commit_smem_to_gmem_group()

    if bf16_ab:
      plgpu.store(s0, load_f32(b1))
      store_eye(s5, ll, n)
      plgpu.commit_smem()
      plgpu.copy_gmem_to_smem(rs_g.at[idx], b1, bar_b)

      ast = wgmma_nt(s5, s0, ll)
      plgpu.store(s2, ast)
      del ast
      plgpu.commit_smem()
      wp = wgmma_nt(s4, s2, ll)
      plgpu.store(s3, wp)
      del wp
      plgpu.commit_smem()

      plgpu.barrier_wait(bar_b)
      mb_raw = wgmma_nt(b1, b0, ll)
      plgpu.copy_gmem_to_smem(ks_g.at[idx], b0, bar_k)
      _store_masked(s1, mb_raw, lambda r, c: r >= c)
    else:
      plgpu.copy_gmem_to_smem(as_g.at[idx], s0, bar_b)
      plgpu.copy_gmem_to_smem(rs_g.at[idx], b1, bar_b)
      store_eye(s5, ll, n)
      plgpu.commit_smem()
      plgpu.barrier_wait(bar_b)

      _store_masked(s1, wgmma_nt(b1, b0, ll), lambda r, c: r >= c)
      plgpu.copy_gmem_to_smem(ks_g.at[idx], b0, bar_k)
      ast = wgmma_nt(s5, s0, ll)
      plgpu.store(s2, ast)
      del ast
      plgpu.commit_smem()
      wp = wgmma_nt(s4, s2, ll)
      plgpu.store(s3, wp)
      del wp
      plgpu.commit_smem()

    plgpu.barrier_wait(bar_k)
    _store_masked(s2, wgmma_nt(b1, b0, ll), lambda r, c: r >= c)
    a_bf = load_f32(s0).astype(_BF16)
    bk_raw = wgmma_reg_nt(a_bf, b0, ll)
    del a_bf
    _store_masked(s0, bk_raw, lambda r, c: r > c)

    plgpu.store(b0, load_f32(s3).astype(_BF16))
    r_init = load_f32(b1)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b0, wp_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()
    plgpu.copy_gmem_to_smem(vs_g.at[idx], b1, bar_v)

    mb_bf = load_f32(s1).astype(_BF16)
    qo = wgmma_reg_nn_acc(r_init, mb_bf, b0)
    del r_init, mb_bf
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.store(b0, qo.astype(_BF16))
    del qo
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b0, qo_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()

    plgpu.barrier_wait(bar_v)
    bk_m_bf = load_f32(s0).astype(_BF16)
    bk_v = wgmma_reg_nn(bk_m_bf, b1, ll)
    del bk_m_bf
    plgpu.store(s0, bk_v)
    del bk_v
    mk_bf = load_f32(s2).astype(_BF16)
    mk_v = wgmma_reg_nn(mk_bf, b1, ll)
    del mk_bf
    plgpu.store(s2, mk_v)
    del mk_v
    plgpu.commit_smem()

    bk_vt = wgmma_nt(s5, s0, ll)
    plgpu.store(s0, bk_vt)
    del bk_vt
    plgpu.commit_smem()

    u0 = wgmma_nt(s4, s0, ll)
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.store(b0, u0.astype(_BF16))
    del u0
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b0, u0_g.at[idx], commit_group=False)

    mkv_init = load_f32(s2)
    mb_bf = load_f32(s1).astype(_BF16)
    y0 = wgmma_reg_nn_acc(mkv_init, mb_bf, b0)
    del mkv_init, mb_bf
    plgpu.store(b1, y0.astype(_BF16))
    del y0
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(b1, y0_g.at[idx], commit_group=False)
    plgpu.commit_smem_to_gmem_group()
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(nb,),
      grid_names=("n",),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name=(
          "rwkv7_k1_fwd_bf16_sm90"
          if save_inv
          else "rwkv7_k1_fwd_bf16_nosave_sm90"
      ),
  )
  if has_seg:
    return compiled(a_s, r_s, b_s, k_s, v_s, seg)
  return compiled(a_s, r_s, b_s, k_s, v_s)


def _wgmma_phase_a_f32(u0_smem, y0_smem, s_smem, wp_smem, qo_smem):
  u0_init = plgpu.load(u0_smem, layout=plgpu.Layout.WGMMA)
  y0_init = plgpu.load(y0_smem, layout=plgpu.Layout.WGMMA)

  def _issue(accs):
    u_acc, y_acc = accs
    plgpu.wgmma(u_acc, wp_smem, s_smem.transpose((1, 0)))
    plgpu.wgmma(y_acc, qo_smem, s_smem.transpose((1, 0)))

  return pl.run_state(_issue)((
      plgpu.ACC.init(u0_init),
      plgpu.ACC.init(y0_init),
  ))


def _wgmma_phase_b_f32(s, d_smem, ut_smem, btt_smem, vt_smem, ktt_smem):
  d = plgpu.load(d_smem, layout=plgpu.Layout.WGMMA.reduce(0))
  d_bcast = lax.broadcast_in_dim(d, (HEAD_DIM, HEAD_DIM), [1])
  s_decayed = s * d_bcast

  def _issue(s_acc):
    plgpu.wgmma(s_acc, ut_smem, btt_smem.transpose((1, 0)))
    plgpu.wgmma(s_acc, vt_smem, ktt_smem.transpose((1, 0)))

  return pl.run_state(_issue)(plgpu.ACC.init(s_decayed))


def _wgmma_phase_a_bf16(u0_smem, y0_smem, s_bf_smem, wp_smem, qo_smem):
  u0_init = load_f32(u0_smem)
  y0_init = load_f32(y0_smem)

  def _issue(accs):
    u_acc, y_acc = accs
    plgpu.wgmma(u_acc, wp_smem, s_bf_smem.transpose((1, 0)))
    plgpu.wgmma(y_acc, qo_smem, s_bf_smem.transpose((1, 0)))

  return pl.run_state(_issue)((
      plgpu.ACC.init(u0_init),
      plgpu.ACC.init(y0_init),
  ))


def _wgmma_phase_b_bf16(s, d_smem, u_smem, bt_smem, v_smem, kt_smem):
  d = plgpu.load(d_smem, layout=plgpu.Layout.WGMMA.reduce(0))
  d_bcast = lax.broadcast_in_dim(d, (HEAD_DIM, HEAD_DIM), [1])
  s_decayed = s * d_bcast

  def _issue(s_acc):
    plgpu.wgmma(s_acc, u_smem.transpose((1, 0)), bt_smem)
    plgpu.wgmma(s_acc, v_smem.transpose((1, 0)), kt_smem)

  return pl.run_state(_issue)(plgpu.ACC.init(s_decayed))


def run_k2_fwd_kernel_f32(
    qo: Array,
    y0: Array,
    wp: Array,
    u0: Array,
    bt: Array,
    v: Array,
    kt: Array,
    d: Array,
    m: Array,
    s0: Array,
    *,
    out_dtype: jax.typing.DTypeLike,
    approx_math: bool = False,
    save_states: bool = True,
) -> tuple[Array, ...]:
  """Pipelined fp32 TF32 K2 inter-chunk state scan over `grid=(B, H)`."""
  bsz, heads, num_chunks, chunk_len, head_dim = qo.shape
  y_dtype = jnp.dtype(out_dtype)

  def _tile_smem():
    return plgpu.SMEM(
        (chunk_len, head_dim), _F32, transforms=F32_TILE_TRANSFORMS
    )

  scratch_types = dict(
      s_smem=_tile_smem(),
      s_mid_smem=_tile_smem(),
      eye_smem=_tile_smem(),
      ut_smem=_tile_smem(),
      y_smem=io_tile(y_dtype),
      s2=_tile_smem(),
      s3=_tile_smem(),
      s4=_tile_smem(),
      d_smem=plgpu.SMEM((head_dim,), _F32),
      m_smem=plgpu.SMEM((head_dim,), _F32),
      bar_s=plgpu.Barrier(num_arrivals=1),
      bar_a=plgpu.Barrier(num_arrivals=5),
      bar_b=plgpu.Barrier(num_arrivals=4),
  )
  out_type: tuple[Any, ...] = (
      jax.ShapeDtypeStruct(
          (bsz, num_chunks * chunk_len, heads, head_dim), y_dtype
      ),
      jax.ShapeDtypeStruct((bsz, heads, head_dim, head_dim), _F32),
  )
  if save_states:
    out_type = out_type + (
        jax.ShapeDtypeStruct(
            (bsz, heads, num_chunks, head_dim, head_dim), _F32
        ),
    )

  def _kernel_body(
      # Inputs and Outputs (packed because `states` checkpoint is optional).
      *refs,
      # Scratch.
      s_smem,  # [V, K] f32     running state tile
      s_mid_smem,  # [V, K] f32     midpoint-scaled state tile
      eye_smem,  # [K, K] f32     identity transpose helper
      ut_smem,  # [V, tt] f32    transposed solved u tile
      y_smem,  # [tt, V] f32    output tile
      s2,  # [tt, K] f32    staged operand tile
      s3,  # [tt, K] f32    staged operand tile
      s4,  # [tt, V] f32    staged operand tile
      d_smem,  # [K] f32        chunk-end state decay
      m_smem,  # [K] f32        chunk-midpoint state decay
      bar_s,  # barrier        initial state TMA
      bar_a,  # barrier        operand group A TMA
      bar_b,  # barrier        operand group B TMA
  ):
    if save_states:
      (
          qo_g,
          y0_g,
          wp_g,
          u0_g,
          bt_g,
          v_g,
          kt_g,
          d_g,
          m_g,
          s0_g,
          y_g,
          s_final_g,
          states_g,
      ) = refs
    else:
      (
          qo_g,
          y0_g,
          wp_g,
          u0_g,
          bt_g,
          v_g,
          kt_g,
          d_g,
          m_g,
          s0_g,
          y_g,
          s_final_g,
      ) = refs
      states_g = None
    b = lax.axis_index("b")
    h = lax.axis_index("h")

    def _issue_tma_a(c):
      plgpu.copy_gmem_to_smem(qo_g.at[b, h, c], s2, bar_a)
      plgpu.copy_gmem_to_smem(y0_g.at[b, h, c], s3, bar_a)
      plgpu.copy_gmem_to_smem(wp_g.at[b, h, c], s4, bar_a)
      plgpu.copy_gmem_to_smem(u0_g.at[b, h, c], ut_smem, bar_a)
      plgpu.copy_gmem_to_smem(m_g.at[b, h, c], m_smem, bar_a)

    def _issue_tma_b(c):
      plgpu.copy_gmem_to_smem(bt_g.at[b, h, c], s2, bar_b)
      plgpu.copy_gmem_to_smem(v_g.at[b, h, c], s3, bar_b)
      plgpu.copy_gmem_to_smem(kt_g.at[b, h, c], s4, bar_b)
      plgpu.copy_gmem_to_smem(d_g.at[b, h, c], d_smem, bar_b)

    plgpu.copy_gmem_to_smem(s0_g.at[b, h], s_smem, bar_s)
    if num_chunks > 0:
      _issue_tma_a(0)
    store_eye(eye_smem, chunk_len, head_dim)
    plgpu.commit_smem()
    plgpu.barrier_wait(bar_s)
    s_init = plgpu.load(s_smem, layout=plgpu.Layout.WGMMA)

    def _step(c, s):
      if states_g is not None:
        plgpu.wait_smem_to_gmem(1, wait_read_only=True)
        plgpu.store(s_smem, s)
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(s_smem, states_g.at[b, h, c], commit_group=True)

      plgpu.barrier_wait(bar_a)
      m_vec = plgpu.load(m_smem, layout=plgpu.Layout.WGMMA.reduce(0))
      s_mid = s * lax.broadcast_in_dim(m_vec, (head_dim, head_dim), [1])
      plgpu.store(s_mid_smem, s_mid)
      del m_vec, s_mid
      plgpu.commit_smem()
      u, y = _wgmma_phase_a_f32(ut_smem, s3, s_mid_smem, s4, s2)
      plgpu.wait_smem_to_gmem(1 if save_states else 0, wait_read_only=True)
      plgpu.store(y_smem, y.astype(y_dtype))
      plgpu.store(ut_smem, u)
      plgpu.commit_smem()
      _issue_tma_b(c)
      plgpu.copy_smem_to_gmem(
          y_smem,
          y_g.at[b, pl.ds(c * chunk_len, chunk_len), h],
          commit_group=True,
      )

      ut = wgmma_nt(eye_smem, ut_smem, chunk_len)
      plgpu.store(ut_smem, ut)

      plgpu.barrier_wait(bar_b)
      plgpu.store(s2, wgmma_nt(eye_smem, s2, chunk_len))
      plgpu.store(s3, wgmma_nt(eye_smem, s3, chunk_len))
      plgpu.store(s4, wgmma_nt(eye_smem, s4, chunk_len))
      plgpu.commit_smem()
      s_next = _wgmma_phase_b_f32(s, d_smem, ut_smem, s2, s3, s4)

      @pl.when(c + 1 < num_chunks)
      def _prefetch_next_a():
        _issue_tma_a(c + 1)

      return s_next

    s_final = lax.fori_loop(0, num_chunks, _step, s_init)
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.store(s_smem, s_final)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s_smem, s_final_g.at[b, h])
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads),
      grid_names=("b", "h"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name=(
          "rwkv7_k2_fwd_sm90" if save_states else "rwkv7_k2_fwd_nosave_sm90"
      ),
  )
  return compiled(qo, y0, wp, u0, bt, v, kt, d, m, s0)


def run_k2_fwd_kernel_bf16(
    qo: Array,
    y0: Array,
    wp: Array,
    u0: Array,
    bt: Array,
    v: Array,
    kt: Array,
    d: Array,
    m: Array,
    s0: Array,
    *,
    out_dtype: jax.typing.DTypeLike,
    approx_math: bool = False,
    save_states: bool = True,
) -> tuple[Array, ...]:
  """Native bf16 WGMMA K2 inter-chunk state scan over `grid=(B, H)`."""
  bsz, heads, num_chunks, chunk_len, head_dim = qo.shape
  y_dtype = jnp.dtype(out_dtype)
  overlap_vd = y_dtype == jnp.dtype(_BF16)
  f32_tile = plgpu.SMEM(
      (chunk_len, head_dim), _F32, transforms=F32_TILE_TRANSFORMS
  )
  bf_tile = plgpu.SMEM(
      (chunk_len, head_dim), _BF16, transforms=BF16_TILE_TRANSFORMS
  )
  scratch_types: dict[str, Any] = dict(
      s_smem=f32_tile,
      s_bf=bf_tile,
      s_mid_bf=bf_tile,
      u_smem=bf_tile,
      y_smem=io_tile(y_dtype),
      s2=bf_tile,
      s3=bf_tile,
      s4=bf_tile,
      d_smem=plgpu.SMEM((head_dim,), _F32),
      m_smem=plgpu.SMEM((head_dim,), _F32),
      bar_s=plgpu.Barrier(num_arrivals=1),
      bar_a=plgpu.Barrier(num_arrivals=5),
      bar_b=plgpu.Barrier(num_arrivals=4),
  )
  if overlap_vd:
    scratch_types["s5"] = bf_tile
  out_type: tuple[Any, ...] = (
      jax.ShapeDtypeStruct(
          (bsz, num_chunks * chunk_len, heads, head_dim), y_dtype
      ),
      jax.ShapeDtypeStruct((bsz, heads, head_dim, head_dim), _F32),
  )
  if save_states:
    out_type = out_type + (
        jax.ShapeDtypeStruct(
            (bsz, heads, num_chunks, head_dim, head_dim), _BF16
        ),
    )

  def _kernel_body(*refs, **sc):
    s_smem = sc["s_smem"]
    s_bf = sc["s_bf"]
    s_mid_bf = sc["s_mid_bf"]
    u_smem = sc["u_smem"]
    y_smem = sc["y_smem"]
    s2, s3, s4 = sc["s2"], sc["s3"], sc["s4"]
    v_slot = sc["s5"] if overlap_vd else s3
    d_smem, m_smem = sc["d_smem"], sc["m_smem"]
    bar_s, bar_a, bar_b = sc["bar_s"], sc["bar_a"], sc["bar_b"]
    if save_states:
      (
          qo_g,
          y0_g,
          wp_g,
          u0_g,
          bt_g,
          v_g,
          kt_g,
          d_g,
          m_g,
          s0_g,
          y_g,
          s_final_g,
          states_g,
      ) = refs
    else:
      (
          qo_g,
          y0_g,
          wp_g,
          u0_g,
          bt_g,
          v_g,
          kt_g,
          d_g,
          m_g,
          s0_g,
          y_g,
          s_final_g,
      ) = refs
      states_g = None
    b = lax.axis_index("b")
    h = lax.axis_index("h")

    def _issue_tma_a(c):
      plgpu.copy_gmem_to_smem(qo_g.at[b, h, c], s2, bar_a)
      plgpu.copy_gmem_to_smem(y0_g.at[b, h, c], s3, bar_a)
      plgpu.copy_gmem_to_smem(wp_g.at[b, h, c], s4, bar_a)
      plgpu.copy_gmem_to_smem(u0_g.at[b, h, c], u_smem, bar_a)
      plgpu.copy_gmem_to_smem(m_g.at[b, h, c], m_smem, bar_a)

    def _issue_tma_b(c):
      plgpu.copy_gmem_to_smem(bt_g.at[b, h, c], s2, bar_b)
      plgpu.copy_gmem_to_smem(kt_g.at[b, h, c], s4, bar_b)
      if not overlap_vd:
        plgpu.copy_gmem_to_smem(v_g.at[b, h, c], v_slot, bar_b)
        plgpu.copy_gmem_to_smem(d_g.at[b, h, c], d_smem, bar_b)

    plgpu.copy_gmem_to_smem(s0_g.at[b, h], s_smem, bar_s)
    if num_chunks > 0:
      _issue_tma_a(0)
    plgpu.barrier_wait(bar_s)
    s_init = plgpu.load(s_smem, layout=plgpu.Layout.WGMMA)

    def _step(c, s):
      if save_states:
        plgpu.wait_smem_to_gmem(1, wait_read_only=True)
        plgpu.store(s_bf, s.astype(_BF16))
        plgpu.commit_smem()
      if overlap_vd:
        plgpu.copy_gmem_to_smem(v_g.at[b, h, c], v_slot, bar_b)
        plgpu.copy_gmem_to_smem(d_g.at[b, h, c], d_smem, bar_b)
      if states_g is not None:
        plgpu.copy_smem_to_gmem(s_bf, states_g.at[b, h, c], commit_group=True)

      plgpu.barrier_wait(bar_a)
      m_vec = plgpu.load(m_smem, layout=plgpu.Layout.WGMMA.reduce(0))
      s_mid = s * lax.broadcast_in_dim(m_vec, (head_dim, head_dim), [1])
      plgpu.store(s_mid_bf, s_mid.astype(_BF16))
      del m_vec, s_mid
      plgpu.commit_smem()
      u, y = _wgmma_phase_a_bf16(u_smem, s3, s_mid_bf, s4, s2)
      plgpu.wait_smem_to_gmem(1 if save_states else 0, wait_read_only=True)
      plgpu.store(y_smem, y.astype(y_dtype))
      plgpu.store(u_smem, u.astype(_BF16))
      del u, y
      plgpu.commit_smem()
      _issue_tma_b(c)
      plgpu.copy_smem_to_gmem(
          y_smem,
          y_g.at[b, pl.ds(c * chunk_len, chunk_len), h],
          commit_group=True,
      )

      plgpu.barrier_wait(bar_b)
      s_next = _wgmma_phase_b_bf16(s, d_smem, u_smem, s2, v_slot, s4)

      @pl.when(c + 1 < num_chunks)
      def _prefetch_next_a():
        _issue_tma_a(c + 1)

      return s_next

    s_final = lax.fori_loop(0, num_chunks, _step, s_init)
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
    plgpu.store(s_smem, s_final)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(s_smem, s_final_g.at[b, h])
    plgpu.wait_smem_to_gmem(0)

  compiled = plgpu.kernel(
      _kernel_body,
      out_type=out_type,
      scratch_types=scratch_types,
      grid=(bsz, heads),
      grid_names=("b", "h"),
      compiler_params=plgpu.CompilerParams(approx_math=approx_math),
      kernel_name=(
          "rwkv7_k2_fwd_bf16_sm90"
          if save_states
          else "rwkv7_k2_fwd_bf16_nosave_sm90"
      ),
  )
  return compiled(qo, y0, wp, u0, bt, v, kt, d, m, s0)


def validate_inputs(
    q: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    *,
    chunk_size: int = CHUNK_LEN,
    initial_state: Array | None = None,
    grad_out: Array | None = None,
    d_final_state: Array | None = None,
    check_seq_len_divisible: bool = True,
) -> None:
  """Validates SM90 RWKV-7 input shapes, chunk size, and dtypes."""
  bsz, t_len, heads, k_dim = q.shape
  v_bsz, v_t_len, v_heads, v_dim = v.shape
  if bsz == 0 or t_len == 0 or heads == 0:
    raise NotImplementedError(
        "SM90 RWKV-7 kernel requires non-empty batch, sequence, and head"
        f" dimensions, got B={bsz}, T={t_len}, H={heads}."
    )
  if chunk_size != CHUNK_LEN:
    raise NotImplementedError(
        f"SM90 RWKV-7 kernel requires chunk_size={CHUNK_LEN}, got {chunk_size}."
    )
  if k_dim != HEAD_DIM or v_dim != HEAD_DIM:
    raise NotImplementedError(
        f"SM90 RWKV-7 kernel requires K=V={HEAD_DIM}, got K={k_dim}, V={v_dim}."
    )
  expected_qk = (bsz, t_len, heads, k_dim)
  for name, arr in (("k", k), ("alpha", alpha), ("beta", beta), ("gk", gk)):
    if arr.shape != expected_qk:
      raise ValueError(
          f"{name} shape {arr.shape} must match q shape {expected_qk}."
      )
  expected_v = (bsz, t_len, heads, v_dim)
  if (v_bsz, v_t_len, v_heads) != (bsz, t_len, heads):
    raise ValueError(f"v shape {v.shape} must match {expected_v}.")
  if grad_out is not None and grad_out.shape != expected_v:
    raise ValueError(
        f"grad_out shape {grad_out.shape} must match v shape {expected_v}."
    )
  expected_state = (bsz, heads, k_dim, v_dim)
  for name, arr in (
      ("initial_state", initial_state),
      ("d_final_state", d_final_state),
  ):
    if arr is not None and arr.shape != expected_state:
      raise ValueError(f"{name} shape {arr.shape} must match {expected_state}.")
  if check_seq_len_divisible and t_len % CHUNK_LEN != 0:
    raise ValueError(
        f"seq_len ({t_len}) must be divisible by chunk_size ({CHUNK_LEN})."
    )
  for name, arr in (
      ("q", q),
      ("k", k),
      ("v", v),
      ("alpha", alpha),
      ("beta", beta),
      ("gk", gk),
      ("initial_state", initial_state),
      ("grad_out", grad_out),
      ("d_final_state", d_final_state),
  ):
    if arr is not None and jnp.dtype(arr.dtype) not in SUPPORTED_DTYPES:
      raise NotImplementedError(
          f"SM90 RWKV-7 kernel supports float32 and bfloat16, got {name}"
          f" dtype {arr.dtype}."
      )


def rwkv7_mgpu_fwd(
    q: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    *,
    chunk_size: int = CHUNK_LEN,
    scale: float | None = None,
    initial_state: Array | None = None,
    output_final_state: bool = False,
    reset: Array | None = None,
    approx_math: bool = False,
    return_residuals: bool = False,
) -> tuple[Any, ...]:
  """Runs the Hopper SM90 RWKV-7 K0 + K1 + K2 forward pipeline."""
  validate_inputs(
      q,
      k,
      v,
      alpha,
      beta,
      gk,
      chunk_size=chunk_size,
      initial_state=initial_state,
  )
  bsz, t_len, heads, k_dim = q.shape
  if scale is None:
    scale = float(k_dim**-0.5)

  out_dtype = q.dtype
  io_dtype = jnp.result_type(q, k, v, alpha, beta)
  q_scaled = q if scale == 1.0 else (q.astype(_F32) * scale).astype(out_dtype)
  r_in, k_in, v_in, a_in, b_in = (
      x.astype(io_dtype) for x in (q_scaled, k, v, alpha, beta)
  )
  gk_in = gk
  bf16_chunks = jnp.dtype(io_dtype) == jnp.dtype(_BF16)

  if initial_state is None:
    s0_vk = jnp.zeros((bsz, heads, HEAD_DIM, HEAD_DIM), dtype=_F32)
  else:
    s0_vk = jnp.swapaxes(initial_state.astype(_F32), -1, -2)

  reset_mask = None if reset is None else jnp.asarray(reset, dtype=jnp.bool_)
  seg, first, last_f, keep_f = seg_masks(reset_mask, CHUNK_LEN, HEAD_DIM)
  a_s, r_s, b_s, k_s, v_f, bt, kt, s0_decay, s0_mid_decay = run_k0_fwd_kernel(
      r_in,
      gk_in,
      k_in,
      v_in,
      a_in,
      b_in,
      last_f,
      keep_f,
      approx_math=approx_math,
      bf16_chunks=bf16_chunks,
  )

  nc = t_len // CHUNK_LEN
  orig_shape = (bsz, heads, nc, CHUNK_LEN, HEAD_DIM)
  a_flat = a_s.reshape(-1, CHUNK_LEN, HEAD_DIM)
  r_flat = r_s.reshape(-1, CHUNK_LEN, HEAD_DIM)
  b_flat = b_s.reshape(-1, CHUNK_LEN, HEAD_DIM)
  k_flat = k_s.reshape(-1, CHUNK_LEN, HEAD_DIM)
  v_flat = v_f.reshape(-1, CHUNK_LEN, HEAD_DIM)
  if seg is None:
    seg_flat = None
  else:
    seg_flat = jnp.broadcast_to(
        seg[:, None, :, :], (bsz, heads, nc, CHUNK_LEN)
    ).reshape(-1, CHUNK_LEN)

  if bf16_chunks:
    k1_outs = run_k1_intra_fwd_kernel_bf16(
        a_flat,
        r_flat,
        b_flat,
        k_flat,
        v_flat,
        seg=seg_flat,
        approx_math=approx_math,
        save_inv=return_residuals,
    )
  else:
    k1_outs = run_k1_intra_fwd_kernel(
        a_flat,
        r_flat,
        b_flat,
        k_flat,
        v_flat,
        seg=seg_flat,
        approx_math=approx_math,
        save_inv=return_residuals,
    )

  wp_raw, u0_raw, qo_raw, y0_raw = k1_outs[:4]
  inv = k1_outs[4] if return_residuals else None
  wp = wp_raw.reshape(orig_shape)
  u0 = u0_raw.reshape(orig_shape)
  qo = qo_raw.reshape(orig_shape)
  y0 = y0_raw.reshape(orig_shape)
  if first is not None:
    row_mask = first[:, None, :, :, None]
    z0 = jnp.asarray(0.0, wp.dtype)
    wp = jnp.where(row_mask, wp, z0)
    qo = jnp.where(row_mask, qo, z0)

  if bf16_chunks:
    k2_outs = run_k2_fwd_kernel_bf16(
        qo,
        y0,
        wp,
        u0,
        bt,
        v_f,
        kt,
        s0_decay,
        s0_mid_decay,
        s0_vk,
        out_dtype=io_dtype,
        approx_math=approx_math,
        save_states=return_residuals,
    )
  else:
    k2_outs = run_k2_fwd_kernel_f32(
        qo,
        y0,
        wp,
        u0,
        bt,
        v_f,
        kt,
        s0_decay,
        s0_mid_decay,
        s0_vk,
        out_dtype=io_dtype,
        approx_math=approx_math,
        save_states=return_residuals,
    )

  y = k2_outs[0].astype(out_dtype)
  s_final_kv = jnp.swapaxes(k2_outs[1], -1, -2)
  final_state = s_final_kv.astype(out_dtype) if output_final_state else None
  if not return_residuals:
    return y, final_state

  states = k2_outs[2]
  residuals = (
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
  )
  return y, final_state, residuals
