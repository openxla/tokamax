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
"""Pallas TPU kernels for unpaged Lightning Indexer scores and gradients.

  scores[b, t, s] = sum_h w[b, t, h] * relu(q[b, t, h] . k[b, s])

for visible pairs (causal by position and same segment), `mask_value`
elsewhere. All kernels keep `[block_q, block_kv]` tiles in VMEM and loop over
heads inside a grid step, so no `[B, T, S, H]` tensor reaches HBM.

With `block_skip=True`, a `(query tile, key tile)` pair is skipped when no pair
in it can be visible: every key is after the last query position (causal), or
the segment-id ranges of the two tiles do not overlap. Skipped tiles are not
computed, and their block indices map to a live tile of the same row (forward,
`dq`) or column (`dk`), so runs of skipped tiles issue no DMA. This holds for
any query positions (e.g. context-parallel striped shards) and segment layout;
the skip test is conservative and the per-element mask stays exact.
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

# Scoped VMEM limit in interpret mode, where there is no TPU to query.
INTERPRET_VMEM_LIMIT_BYTES = 48 * 1024 * 1024
# Fraction of the TensorCore VMEM capacity used as the scoped VMEM limit.
_VMEM_LIMIT_FRACTION = 0.75

_F32 = jnp.float32
_NT = (((1,), (1,)), ((), ()))  # [m, d] x [n, d] -> [m, n]
_NN = (((1,), (0,)), ((), ()))  # [m, n] x [n, d] -> [m, d]
_TN = (((0,), (0,)), ((), ()))  # [m, n] x [m, d] -> [n, d]
_ALWAYS_LIVE = 2**31 - 1

# Fields of the per-query-tile scalar-prefetch table.
_Q_MAX_POS, _Q_MIN_SEG, _Q_MAX_SEG, _Q_LO_KV, _Q_HI_KV = range(5)
_Q_FIELDS = 5
# Fields of the per-key-tile scalar-prefetch table.
_KV_MIN_SEG, _KV_MAX_SEG, _KV_LO_Q, _KV_HI_Q = range(4)
_KV_FIELDS = 4


def default_vmem_limit_bytes() -> int:
  """Returns the scoped VMEM limit for the active TPU, or interpret default."""
  try:
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
  except (ValueError, RuntimeError):
    return INTERPRET_VMEM_LIMIT_BYTES
  return int(capacity * _VMEM_LIMIT_FRACTION)


def _vmem_limit(vmem_limit_bytes: int | None, interpret: bool) -> int:
  if vmem_limit_bytes is not None:
    return vmem_limit_bytes
  if interpret:
    return INTERPRET_VMEM_LIMIT_BYTES
  return default_vmem_limit_bytes()


def _precision(dtype) -> lax.Precision:
  if jnp.dtype(dtype) == jnp.float32:
    return lax.Precision.HIGHEST
  return lax.Precision.DEFAULT


def _column(x: jax.Array, h: int) -> jax.Array:
  """Column `h` of `x [rows, H]` as `[rows, 1]` without unaligned lane slices."""
  iota = lax.broadcasted_iota(jnp.int32, x.shape, 1)
  return jnp.sum(jnp.where(iota == h, x, 0.0), axis=1, keepdims=True)


def _visible(qpos_ref, qseg_ref, kseg_ref, k0, tk, causal):
  """`[tq, tk]` visibility of one tile."""
  vis = kseg_ref[...] == qseg_ref[...]
  if causal:
    kpos = k0 + lax.broadcasted_iota(jnp.int32, (1, tk), 1)
    vis = vis & (kpos <= qpos_ref[...])
  return vis


def _when(cond, fn):
  if cond is True:
    fn()
  else:
    pl.when(cond)(fn)


def _q_field(qt_ref, b, i, field, nq):
  return qt_ref[(b * nq + i) * _Q_FIELDS + field]


def _kv_field(kt_ref, b, j, field, nk):
  return kt_ref[(b * nk + j) * _KV_FIELDS + field]


def _live(qt_ref, kt_ref, b, i, j, *, nq, nk, tk, block_skip):
  """Whether tile `(i, j)` of batch `b` may hold a visible pair."""
  if not block_skip:
    return True
  causal_ok = j * tk <= _q_field(qt_ref, b, i, _Q_MAX_POS, nq)
  seg_ok = (
      _kv_field(kt_ref, b, j, _KV_MAX_SEG, nk)
      >= _q_field(qt_ref, b, i, _Q_MIN_SEG, nq)
  ) & (
      _kv_field(kt_ref, b, j, _KV_MIN_SEG, nk)
      <= _q_field(qt_ref, b, i, _Q_MAX_SEG, nq)
  )
  return causal_ok & seg_ok


def _fwd_kernel(
    qt_ref,
    kt_ref,
    q_ref,
    w_ref,
    k_ref,
    qpos_ref,
    qseg_ref,
    kseg_ref,
    o_ref,
    *,
    heads,
    d,
    tk,
    nq,
    nk,
    causal,
    block_skip,
    mask_value,
):
  """One `(batch, query tile, key tile)` step of the scores."""
  b, i, j = pl.program_id(0), pl.program_id(1), pl.program_id(2)
  k0 = j * tk
  live = _live(
      qt_ref, kt_ref, b, i, j, nq=nq, nk=nk, tk=tk, block_skip=block_skip
  )

  def compute():
    k = k_ref[...]
    prec = _precision(k.dtype)
    w = w_ref[...].astype(_F32)
    acc = jnp.zeros(o_ref.shape, _F32)
    for h in range(heads):
      g = lax.dot_general(
          q_ref[:, h * d : (h + 1) * d],
          k,
          _NT,
          preferred_element_type=_F32,
          precision=prec,
      )
      acc = acc + _column(w, h) * jnp.maximum(g, 0.0)
    # Store zero as +0.0 so bitwise top-k selectors rank it like the value.
    acc = jnp.where(acc == 0.0, 0.0, acc)
    vis = _visible(qpos_ref, qseg_ref, kseg_ref, k0, tk, causal)
    o_ref[...] = jnp.where(vis, acc, mask_value)

  _when(live, compute)
  if block_skip:

    @pl.when(jnp.logical_not(live))
    def _():
      o_ref[...] = jnp.full(o_ref.shape, mask_value, _F32)


def _dq_kernel(
    qt_ref,
    kt_ref,
    q_ref,
    w_ref,
    k_ref,
    qpos_ref,
    qseg_ref,
    kseg_ref,
    ds_ref,
    dq_ref,
    dw_ref,
    u_acc,
    dw_acc,
    *,
    heads,
    d,
    tk,
    nq,
    nk,
    causal,
    block_skip,
):
  """One `(batch, query tile, key tile)` step of `dq` and `dw`."""
  b, i, j = pl.program_id(0), pl.program_id(1), pl.program_id(2)
  k0 = j * tk
  live = _live(
      qt_ref, kt_ref, b, i, j, nq=nq, nk=nk, tk=tk, block_skip=block_skip
  )

  @pl.when(j == 0)
  def _():
    u_acc[...] = jnp.zeros_like(u_acc)
    dw_acc[...] = jnp.zeros_like(dw_acc)

  def compute():
    k = k_ref[...]
    prec = _precision(k.dtype)
    vis = _visible(qpos_ref, qseg_ref, kseg_ref, k0, tk, causal)
    ds = jnp.where(vis, ds_ref[...].astype(_F32), 0.0)
    iota = lax.broadcasted_iota(jnp.int32, dw_acc.shape, 1)
    dw = jnp.zeros(dw_acc.shape, _F32)
    for h in range(heads):
      g = lax.dot_general(
          q_ref[:, h * d : (h + 1) * d],
          k,
          _NT,
          preferred_element_type=_F32,
          precision=prec,
      )
      m = jnp.where(g > 0.0, ds, 0.0)
      dw = dw + jnp.where(
          iota == h,
          jnp.sum(jnp.where(g > 0.0, ds * g, 0.0), axis=1, keepdims=True),
          0.0,
      )
      u_acc[:, h * d : (h + 1) * d] += lax.dot_general(
          m.astype(k.dtype), k, _NN, preferred_element_type=_F32, precision=prec
      )
    dw_acc[...] += dw

  _when(live, compute)

  @pl.when(j == nk - 1)
  def _():
    w = w_ref[...].astype(_F32)
    for h in range(heads):
      u = u_acc[:, h * d : (h + 1) * d]
      dq_ref[:, h * d : (h + 1) * d] = (_column(w, h) * u).astype(dq_ref.dtype)
    dw_ref[...] = dw_acc[...].astype(dw_ref.dtype)


def _dk_kernel(
    qt_ref,
    kt_ref,
    q_ref,
    w_ref,
    k_ref,
    qpos_ref,
    qseg_ref,
    kseg_ref,
    ds_ref,
    dk_ref,
    dk_acc,
    *,
    heads,
    d,
    tk,
    nq,
    nk,
    causal,
    block_skip,
):
  """One `(batch, key tile, query tile)` step of `dk`."""
  b, j, i = pl.program_id(0), pl.program_id(1), pl.program_id(2)
  k0 = j * tk
  live = _live(
      qt_ref, kt_ref, b, i, j, nq=nq, nk=nk, tk=tk, block_skip=block_skip
  )

  @pl.when(i == 0)
  def _():
    dk_acc[...] = jnp.zeros_like(dk_acc)

  def compute():
    k = k_ref[...]
    prec = _precision(k.dtype)
    vis = _visible(qpos_ref, qseg_ref, kseg_ref, k0, tk, causal)
    ds = jnp.where(vis, ds_ref[...].astype(_F32), 0.0)
    w = w_ref[...].astype(_F32)
    acc = jnp.zeros(dk_acc.shape, _F32)
    for h in range(heads):
      q_h = q_ref[:, h * d : (h + 1) * d]
      g = lax.dot_general(
          q_h, k, _NT, preferred_element_type=_F32, precision=prec
      )
      m = jnp.where(g > 0.0, ds, 0.0)
      qw = (_column(w, h) * q_h.astype(_F32)).astype(q_h.dtype)
      acc = acc + lax.dot_general(
          m.astype(q_h.dtype),
          qw,
          _TN,
          preferred_element_type=_F32,
          precision=prec,
      )
    dk_acc[...] += acc

  _when(live, compute)

  @pl.when(i == nq - 1)
  def _():
    dk_ref[...] = dk_acc[...].astype(dk_ref.dtype)


def min_block_q(dtype) -> int:
  """Smallest query block (sublane tile) for `dtype` query blocks."""
  return 8 * max(1, 4 // jnp.dtype(dtype).itemsize)


def _pad_lanes(n: int) -> int:
  return ((n + 127) // 128) * 128


def _side_vmem_bytes(tq: int, tk: int) -> int:
  """VMEM for double-buffered `qpos`, `qseg`, and `kseg` (TPU 8x128 padded)."""
  return 4 * tq * 128 * 4 + 2 * 8 * tk * 4


def dq_vmem_bytes(
    tq: int,
    tk: int,
    h: int,
    d: int,
    q_itemsize: int,
    w_itemsize: int,
    ds_itemsize: int,
) -> int:
  """Upper estimate of `_dq_kernel` VMEM usage for query block `tq`."""
  hd = h * d
  hp = _pad_lanes(h)
  return (
      4 * tq * hd * q_itemsize  # q_ref + dq_ref (double-buffered)
      + 2 * tq * hd * 4  # u_acc f32 + Mosaic stack/spill headroom
      + 4 * tq * hp * w_itemsize  # w_ref + dw_ref (double-buffered)
      + 3 * tq * hp * 4  # dw_acc + local dw + iota (f32/i32)
      + 3 * tk * d * q_itemsize  # k_ref (double-buffered) + local k
      + 2 * tq * tk * ds_itemsize  # ds_ref (double-buffered)
      + 4 * tq * tk * 4  # per-head [tq, tk] temporaries
      + _side_vmem_bytes(tq, tk)
  )


def dk_vmem_bytes(
    tq: int,
    tk: int,
    h: int,
    d: int,
    q_itemsize: int,
    w_itemsize: int,
    ds_itemsize: int,
) -> int:
  """Upper estimate of `_dk_kernel` VMEM usage for `(tq, tk)`."""
  hd = h * d
  hp = _pad_lanes(h)
  return (
      2 * tq * hd * q_itemsize  # q_ref (double-buffered)
      + 2 * tq * hp * w_itemsize  # w_ref (double-buffered)
      + 2 * tq * hp * 4  # local w + iota (f32/i32)
      + 5 * tk * d * q_itemsize  # k_ref + dk_ref (double-buffered) + local k
      + 2 * tk * d * 4  # dk_acc + local acc (f32)
      + 2 * tq * tk * ds_itemsize  # ds_ref (double-buffered)
      + 4 * tq * tk * 4  # per-head [tq, tk] temporaries
      + _side_vmem_bytes(tq, tk)
  )


def fwd_vmem_bytes(
    tq: int,
    tk: int,
    h: int,
    d: int,
    q_itemsize: int,
    w_itemsize: int,
) -> int:
  """Upper estimate of `_fwd_kernel` VMEM usage for `(tq, tk)`."""
  hd = h * d
  hp = _pad_lanes(h)
  return (
      2 * tq * hd * q_itemsize  # q_ref (double-buffered)
      + 2 * tq * hp * w_itemsize  # w_ref (double-buffered)
      + 2 * tq * hp * 4  # local w + iota (f32/i32)
      + 3 * tk * d * q_itemsize  # k_ref (double-buffered) + local k
      + 5 * tq * tk * 4  # o_ref (double-buffered) + acc/g/vis f32 locals
      + _side_vmem_bytes(tq, tk)
  )


def fit_dq_block_q(
    t: int,
    tq: int,
    tk: int,
    h: int,
    d: int,
    q_dtype,
    w_dtype,
    ds_dtype,
    limit: int,
) -> int:
  """Halves `_dq_kernel` query block until its VMEM estimate fits `limit`."""
  q_itemsize = jnp.dtype(q_dtype).itemsize
  w_itemsize = jnp.dtype(w_dtype).itemsize
  ds_itemsize = jnp.dtype(ds_dtype).itemsize
  min_tq = max(
      min_block_q(q_dtype), min_block_q(w_dtype), min_block_q(ds_dtype)
  )
  while (
      dq_vmem_bytes(tq, tk, h, d, q_itemsize, w_itemsize, ds_itemsize) > limit
      and tq // 2 >= min_tq
      and (tq // 2) % min_tq == 0
      and t % (tq // 2) == 0
  ):
    tq //= 2
  return tq


def _check_shapes(
    q,
    w,
    k,
    block_q,
    block_kv,
    *,
    q_positions=None,
    q_segment_ids=None,
    kv_segment_ids=None,
    dscores=None,
):
  """Validates the shapes and returns `(b, t, h, d, s, tq, tk)`."""
  b, t, h, d = q.shape
  s = k.shape[1]
  if block_q <= 0 or block_kv <= 0:
    raise ValueError(
        f"block_q ({block_q}) and block_kv ({block_kv}) must be positive."
    )
  if w.shape != (b, t, h):
    raise ValueError(f"weights shape {w.shape} != {(b, t, h)}.")
  if k.shape != (b, s, d):
    raise ValueError(f"k shape {k.shape} != {(b, s, d)}.")
  if dscores is not None and dscores.shape != (b, t, s):
    raise ValueError(f"dscores shape {dscores.shape} != {(b, t, s)}.")
  for name, arr, expected in (
      ("q_positions", q_positions, (b, t)),
      ("q_segment_ids", q_segment_ids, (b, t)),
      ("kv_segment_ids", kv_segment_ids, (b, s)),
  ):
    if arr is not None and arr.shape != expected:
      raise ValueError(f"{name} shape {arr.shape} != {expected}.")
  supported_dtypes = (jnp.float32, jnp.bfloat16)
  if q.dtype not in supported_dtypes or w.dtype not in supported_dtypes:
    raise NotImplementedError(
        f"Expected float32 or bfloat16 inputs, got q={q.dtype}, w={w.dtype}."
    )
  if dscores is not None and dscores.dtype not in supported_dtypes:
    raise NotImplementedError(
        f"Expected float32 or bfloat16 dscores, got {dscores.dtype}."
    )
  if q.dtype != k.dtype:
    raise NotImplementedError(
        f"q and k must have the same dtype, got {q.dtype} and {k.dtype}."
    )
  if not b * t * s * h * d:
    raise NotImplementedError(
        "Empty inputs are not supported, got (B, T, S, H, D) ="
        f" {(b, t, s, h, d)}."
    )
  tq, tk = min(block_q, t), min(block_kv, s)
  sublanes = max(min_block_q(q.dtype), min_block_q(w.dtype))
  if dscores is not None:
    sublanes = max(sublanes, min_block_q(dscores.dtype))
  if d % 128:
    raise NotImplementedError(f"head_dim ({d}) must be a multiple of 128.")
  if t % tq or (tq % sublanes and tq != t):
    dtypes = (
        f"q={jnp.dtype(q.dtype).name}, weights={jnp.dtype(w.dtype).name}"
        + (
            f", dscores={jnp.dtype(dscores.dtype).name}"
            if dscores is not None
            else ""
        )
    )
    raise NotImplementedError(
        f"q_len ({t}) must be divisible by block_q ({tq}), a multiple of"
        f" {sublanes} for {dtypes}."
    )
  if s % tk or tk % 128:
    raise NotImplementedError(
        f"kv_len ({s}) must be divisible by block_kv ({tk}), a multiple of 128."
    )
  return b, t, h, d, s, tq, tk


def _first_last(live: jax.Array) -> tuple[jax.Array, jax.Array]:
  """First and last True index along the last axis (0 where none)."""
  n = live.shape[-1]
  any_live = jnp.any(live, axis=-1)
  first = jnp.argmax(live, axis=-1)
  last = n - 1 - jnp.argmax(live[..., ::-1], axis=-1)
  return (
      jnp.where(any_live, first, 0).astype(jnp.int32),
      jnp.where(any_live, last, 0).astype(jnp.int32),
  )


def tile_tables(
    q_positions: jax.Array,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    *,
    block_q: int,
    block_kv: int,
    causal: bool,
) -> tuple[jax.Array, jax.Array]:
  """Returns the flat int32 scalar-prefetch tables of the tile-skip test.

  Args:
    q_positions: `[B, T]` int32 key-space position of each query.
    q_segment_ids: `[B, T]` int32 segment of each query.
    kv_segment_ids: `[B, S]` int32 segment of each key.
    block_q: Query rows per tile.
    block_kv: Key columns per tile.
    causal: Whether keys after the query position are masked.

  Returns:
    `(q_table, kv_table)`: per query tile `(max position, min segment, max
    segment, first live key tile, last live key tile)` and per key tile `(min
    segment, max segment, first live query tile, last live query tile)`,
    flattened over batch and tiles.
  """
  b, t = q_positions.shape
  s = kv_segment_ids.shape[1]
  nq, nk = t // block_q, s // block_kv
  qseg = q_segment_ids.reshape(b, nq, block_q)
  kseg = kv_segment_ids.reshape(b, nk, block_kv)
  if causal:
    q_max_pos = jnp.max(q_positions.reshape(b, nq, block_q), axis=-1)
  else:
    q_max_pos = jnp.full((b, nq), _ALWAYS_LIVE, jnp.int32)
  q_min_seg, q_max_seg = jnp.min(qseg, axis=-1), jnp.max(qseg, axis=-1)
  kv_min_seg, kv_max_seg = jnp.min(kseg, axis=-1), jnp.max(kseg, axis=-1)
  k0 = jnp.arange(nk, dtype=jnp.int32) * block_kv
  live = (
      (k0[None, None, :] <= q_max_pos[:, :, None])
      & (kv_max_seg[:, None, :] >= q_min_seg[:, :, None])
      & (kv_min_seg[:, None, :] <= q_max_seg[:, :, None])
  )  # [b, nq, nk]
  lo_kv, hi_kv = _first_last(live)
  lo_q, hi_q = _first_last(jnp.swapaxes(live, 1, 2))
  q_table = jnp.stack(
      [q_max_pos, q_min_seg, q_max_seg, lo_kv, hi_kv], axis=-1
  ).astype(jnp.int32)
  kv_table = jnp.stack([kv_min_seg, kv_max_seg, lo_q, hi_q], axis=-1).astype(
      jnp.int32
  )
  return q_table.reshape(-1), kv_table.reshape(-1)


def _compiler_params(semantics, vmem_limit_bytes):
  return pltpu.CompilerParams(
      dimension_semantics=semantics, vmem_limit_bytes=vmem_limit_bytes
  )


def _side_inputs(q_positions, q_segment_ids, kv_segment_ids, b, t, s):
  qpos = q_positions.reshape(b, t, 1)
  qseg = q_segment_ids.reshape(b, t, 1)
  kseg = kv_segment_ids.reshape(b, 1, s)
  return qpos, qseg, kseg


def _kv_index(block_skip, nq, nk, tk):
  """Key tile fetched at step `(bi, i, j)` of a query-major grid."""

  def index(bi, i, j, qt, kt):
    if not block_skip:
      return j
    live = _live(qt, kt, bi, i, j, nq=nq, nk=nk, tk=tk, block_skip=True)
    lo = _q_field(qt, bi, i, _Q_LO_KV, nq)
    hi = _q_field(qt, bi, i, _Q_HI_KV, nq)
    return jnp.where(live, j, jnp.where(j > hi, hi, lo))

  return index


def _q_index(block_skip, nq, nk, tk):
  """Query tile fetched at step `(bi, j, i)` of a key-major grid."""

  def index(bi, j, i, qt, kt):
    if not block_skip:
      return i
    live = _live(qt, kt, bi, i, j, nq=nq, nk=nk, tk=tk, block_skip=True)
    lo = _kv_field(kt, bi, j, _KV_LO_Q, nk)
    hi = _kv_field(kt, bi, j, _KV_HI_Q, nk)
    return jnp.where(live, i, jnp.where(i > hi, hi, lo))

  return index


@functools.partial(
    jax.jit,
    static_argnames=(
        "causal",
        "mask_value",
        "block_q",
        "block_kv",
        "block_skip",
        "vmem_limit_bytes",
        "interpret",
    ),
)
def scores_fwd(
    q: jax.Array,
    weights: jax.Array,
    k: jax.Array,
    q_positions: jax.Array,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    *,
    causal: bool,
    mask_value: float,
    block_q: int,
    block_kv: int,
    block_skip: bool = True,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
  """Returns float32 `scores [B, T, S]`.

  Args:
    q: `[B, T, H, D]` indexer queries.
    weights: `[B, T, H]` per-head weights.
    k: `[B, S, D]` indexer keys (one head shared by all query heads).
    q_positions: `[B, T]` int32 key-space position of each query.
    q_segment_ids: `[B, T]` int32 segment of each query.
    kv_segment_ids: `[B, S]` int32 segment of each key.
    causal: Mask keys after the query position.
    mask_value: Score of pairs that are not visible.
    block_q: Query rows per grid step.
    block_kv: Key columns per grid step.
    block_skip: Skip tiles with no visible pair.
    vmem_limit_bytes: Scoped VMEM limit. Defaults to a fraction of the TPU
      VMEM capacity.
    interpret: Run in Pallas interpret mode.
  """
  b, t, h, d, s, tq, tk = _check_shapes(
      q,
      weights,
      k,
      block_q,
      block_kv,
      q_positions=q_positions,
      q_segment_ids=q_segment_ids,
      kv_segment_ids=kv_segment_ids,
  )
  nq, nk = t // tq, s // tk
  vmem_limit_bytes = _vmem_limit(vmem_limit_bytes, interpret)
  q_positions = q_positions.astype(jnp.int32)
  q_segment_ids = q_segment_ids.astype(jnp.int32)
  kv_segment_ids = kv_segment_ids.astype(jnp.int32)
  qt, kt = tile_tables(
      q_positions,
      q_segment_ids,
      kv_segment_ids,
      block_q=tq,
      block_kv=tk,
      causal=causal,
  )
  qpos, qseg, kseg = _side_inputs(
      q_positions, q_segment_ids, kv_segment_ids, b, t, s
  )
  kv_idx = _kv_index(block_skip, nq, nk, tk)
  kernel = functools.partial(
      _fwd_kernel,
      heads=h,
      d=d,
      tk=tk,
      nq=nq,
      nk=nk,
      causal=causal,
      block_skip=block_skip,
      mask_value=mask_value,
  )
  return pl.pallas_call(
      kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(b, nq, nk),
          in_specs=[
              pl.BlockSpec((None, tq, h * d), lambda bi, i, j, *_: (bi, i, 0)),
              pl.BlockSpec((None, tq, h), lambda bi, i, j, *_: (bi, i, 0)),
              pl.BlockSpec(
                  (None, tk, d),
                  lambda bi, i, j, qt, kt: (bi, kv_idx(bi, i, j, qt, kt), 0),
              ),
              pl.BlockSpec((None, tq, 1), lambda bi, i, j, *_: (bi, i, 0)),
              pl.BlockSpec((None, tq, 1), lambda bi, i, j, *_: (bi, i, 0)),
              pl.BlockSpec(
                  (None, 1, tk),
                  lambda bi, i, j, qt, kt: (bi, 0, kv_idx(bi, i, j, qt, kt)),
              ),
          ],
          out_specs=pl.BlockSpec(
              (None, tq, tk), lambda bi, i, j, *_: (bi, i, j)
          ),
      ),
      out_shape=jax.ShapeDtypeStruct((b, t, s), _F32),
      compiler_params=_compiler_params(
          (pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY), vmem_limit_bytes
      ),
      interpret=interpret,
      name="lightning_indexer_scores_fwd",
  )(qt, kt, q.reshape(b, t, h * d), weights, k, qpos, qseg, kseg)


@functools.partial(
    jax.jit,
    static_argnames=(
        "causal",
        "block_q",
        "block_kv",
        "block_skip",
        "vmem_limit_bytes",
        "interpret",
    ),
)
def scores_bwd(
    q: jax.Array,
    weights: jax.Array,
    k: jax.Array,
    q_positions: jax.Array,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    dscores: jax.Array,
    *,
    causal: bool,
    block_q: int,
    block_kv: int,
    block_skip: bool = True,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns `(dq, dweights, dk)` for the cotangent `dscores [B, T, S]`.

  The cotangent of pairs that are not visible is ignored.

  Args:
    q: `[B, T, H, D]` indexer queries.
    weights: `[B, T, H]` per-head weights.
    k: `[B, S, D]` indexer keys.
    q_positions: `[B, T]` int32 key-space position of each query.
    q_segment_ids: `[B, T]` int32 segment of each query.
    kv_segment_ids: `[B, S]` int32 segment of each key.
    dscores: `[B, T, S]` cotangent of the scores.
    causal: Mask keys after the query position.
    block_q: Query rows per grid step. The `dq` pass may halve `block_q` to fit
      within `vmem_limit_bytes` while `dk` uses the requested `block_q`.
    block_kv: Key columns per grid step.
    block_skip: Skip tiles with no visible pair.
    vmem_limit_bytes: Scoped VMEM limit. Defaults to a fraction of the TPU
      VMEM capacity.
    interpret: Run in Pallas interpret mode.
  """
  b, t, h, d, s, tq, tk = _check_shapes(
      q,
      weights,
      k,
      block_q,
      block_kv,
      q_positions=q_positions,
      q_segment_ids=q_segment_ids,
      kv_segment_ids=kv_segment_ids,
      dscores=dscores,
  )
  nq, nk = t // tq, s // tk
  vmem_limit_bytes = _vmem_limit(vmem_limit_bytes, interpret)
  q_positions = q_positions.astype(jnp.int32)
  q_segment_ids = q_segment_ids.astype(jnp.int32)
  kv_segment_ids = kv_segment_ids.astype(jnp.int32)
  qt, kt = tile_tables(
      q_positions,
      q_segment_ids,
      kv_segment_ids,
      block_q=tq,
      block_kv=tk,
      causal=causal,
  )
  qpos, qseg, kseg = _side_inputs(
      q_positions, q_segment_ids, kv_segment_ids, b, t, s
  )
  q2 = q.reshape(b, t, h * d)
  static = dict(
      heads=h, d=d, tk=tk, nq=nq, nk=nk, causal=causal, block_skip=block_skip
  )
  semantics = (pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY)

  tq_dq = fit_dq_block_q(
      t, tq, tk, h, d, q.dtype, weights.dtype, dscores.dtype, vmem_limit_bytes
  )
  nq_dq = t // tq_dq
  if tq_dq == tq:
    qt_dq, kt_dq = qt, kt
  else:
    qt_dq, kt_dq = tile_tables(
        q_positions,
        q_segment_ids,
        kv_segment_ids,
        block_q=tq_dq,
        block_kv=tk,
        causal=causal,
    )
  static_dq = dict(static, nq=nq_dq)

  kv_idx = _kv_index(block_skip, nq_dq, nk, tk)
  dq, dw = pl.pallas_call(
      functools.partial(_dq_kernel, **static_dq),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(b, nq_dq, nk),
          in_specs=[
              pl.BlockSpec(
                  (None, tq_dq, h * d), lambda bi, i, j, *_: (bi, i, 0)
              ),
              pl.BlockSpec((None, tq_dq, h), lambda bi, i, j, *_: (bi, i, 0)),
              pl.BlockSpec(
                  (None, tk, d),
                  lambda bi, i, j, qt, kt: (bi, kv_idx(bi, i, j, qt, kt), 0),
              ),
              pl.BlockSpec((None, tq_dq, 1), lambda bi, i, j, *_: (bi, i, 0)),
              pl.BlockSpec((None, tq_dq, 1), lambda bi, i, j, *_: (bi, i, 0)),
              pl.BlockSpec(
                  (None, 1, tk),
                  lambda bi, i, j, qt, kt: (bi, 0, kv_idx(bi, i, j, qt, kt)),
              ),
              pl.BlockSpec(
                  (None, tq_dq, tk),
                  lambda bi, i, j, qt, kt: (bi, i, kv_idx(bi, i, j, qt, kt)),
              ),
          ],
          out_specs=[
              pl.BlockSpec(
                  (None, tq_dq, h * d), lambda bi, i, j, *_: (bi, i, 0)
              ),
              pl.BlockSpec((None, tq_dq, h), lambda bi, i, j, *_: (bi, i, 0)),
          ],
          scratch_shapes=[
              pltpu.VMEM((tq_dq, h * d), _F32),
              pltpu.VMEM((tq_dq, h), _F32),
          ],
      ),
      out_shape=[
          jax.ShapeDtypeStruct((b, t, h * d), q.dtype),
          jax.ShapeDtypeStruct((b, t, h), weights.dtype),
      ],
      compiler_params=_compiler_params(semantics, vmem_limit_bytes),
      interpret=interpret,
      name="lightning_indexer_scores_dq",
  )(qt_dq, kt_dq, q2, weights, k, qpos, qseg, kseg, dscores)

  q_idx = _q_index(block_skip, nq, nk, tk)

  def q_map(bi, j, i, qt, kt):
    return (bi, q_idx(bi, j, i, qt, kt), 0)

  dk = pl.pallas_call(
      functools.partial(_dk_kernel, **static),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(b, nk, nq),
          in_specs=[
              pl.BlockSpec((None, tq, h * d), q_map),
              pl.BlockSpec((None, tq, h), q_map),
              pl.BlockSpec((None, tk, d), lambda bi, j, i, *_: (bi, j, 0)),
              pl.BlockSpec((None, tq, 1), q_map),
              pl.BlockSpec((None, tq, 1), q_map),
              pl.BlockSpec((None, 1, tk), lambda bi, j, i, *_: (bi, 0, j)),
              pl.BlockSpec(
                  (None, tq, tk),
                  lambda bi, j, i, qt, kt: (bi, q_idx(bi, j, i, qt, kt), j),
              ),
          ],
          out_specs=pl.BlockSpec(
              (None, tk, d), lambda bi, j, i, *_: (bi, j, 0)
          ),
          scratch_shapes=[pltpu.VMEM((tk, d), _F32)],
      ),
      out_shape=jax.ShapeDtypeStruct((b, s, d), k.dtype),
      compiler_params=_compiler_params(semantics, vmem_limit_bytes),
      interpret=interpret,
      name="lightning_indexer_scores_dk",
  )(qt, kt, q2, weights, k, qpos, qseg, kseg, dscores)
  return dq.reshape(b, t, h, d), dw, dk
