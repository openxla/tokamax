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
"""Union metadata for unpaged training SparseMLA."""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
from tokamax._src.ops.sparse_mla import training_bitonic

BIG = 2**30
_BITONIC_STEP_ELEMS = 65536
# 576-dim DeepSeek latent (512 nope + 64 rope) padded to 128-lane multiple, f32.
_DEFAULT_PARTIAL_ROW_BYTES = 640 * 4
_DEFAULT_SC_MAX_BYTES = 16 * 2**30


def _require(cond: bool, msg: str) -> None:
  if not cond:
    raise ValueError(msg)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class UnionMeta:
  """Per-query-block key unions and segment table for one query chunk.

  Attributes:
    ukey: `[NB, NC, SEG]` int32 sorted unique key indices per block (`BIG` past
      the block's valid union size).
    seg_group: `[cap]` int32 query-block index per segment.
    seg_start: `[cap]` int32 starting union slot inside the block's union row.
    num_seg: `[]` int32 dynamic count of active segments (`<= num_seg_cap`).
    x_rows: `[cap * SEG]` int32 staged row indices in segment order.
    x_mem: `[cap, 1, SEG]` int32 per-segment query-membership bitmasks.
    qb: Queries per block (`<= 32`).
    seg: Union slots per segment.
    num_seg_cap: Static segment grid capacity.
    num_keys: Total KV sequence length.
    x_keys: Optional precomputed `[cap * SEG]` int32 scatter keys (`BIG` pad).
    x_ranges_fine: Optional precomputed `[E + 1, NB]` fine scatter ranges.
    x_key_tile: Optional `key_tile` used to compute `x_ranges_fine`.
  """

  ukey: jax.Array
  seg_group: jax.Array
  seg_start: jax.Array
  num_seg: jax.Array
  x_rows: jax.Array
  x_mem: jax.Array
  qb: int = dataclasses.field(metadata={"static": True})
  seg: int = dataclasses.field(metadata={"static": True})
  num_seg_cap: int = dataclasses.field(metadata={"static": True})
  num_keys: int = dataclasses.field(default=0, metadata={"static": True})
  x_keys: jax.Array | None = None
  x_ranges_fine: jax.Array | None = None
  x_key_tile: int | None = dataclasses.field(
      default=None, metadata={"static": True}
  )

  @property
  def nb(self) -> int:
    """Number of query blocks in this chunk."""
    return self.ukey.shape[0]


def _validate_union_inputs(
    topk_indices: jax.Array,
    valid: jax.Array | None,
    num_keys: int,
    qb: int,
    seg: int,
) -> tuple[int, int, int, jax.Array]:
  """Validates `union_core` arguments and returns `(nb, n, r_bits, valid)`."""
  _require(
      topk_indices.ndim == 2,
      f"Expected 2D topk_indices [T, K], got shape {topk_indices.shape}.",
  )
  t, k = topk_indices.shape
  _require(t > 0 and k > 0, f"Expected positive T and K, got {(t, k)}.")
  _require(num_keys > 0, f"num_keys must be positive, got {num_keys}.")
  _require(qb > 0, f"qb must be positive, got {qb}.")
  _require(seg > 0, f"seg must be positive, got {seg}.")
  _require(
      t % qb == 0,
      f"Query length ({t}) must be divisible by query block size ({qb}).",
  )
  _require(
      qb <= 32,
      f"Query block size ({qb}) must be <= 32 to fit int32 membership masks.",
  )
  r_bits = max(1, (qb - 1).bit_length())
  _require(
      (num_keys + 1) << r_bits < 2**31,
      f"num_keys={num_keys} with qb={qb} overflows 31-bit key/query packing.",
  )
  bounds_mask = (topk_indices >= 0) & (topk_indices < num_keys)
  if valid is None:
    valid_mask = bounds_mask
  else:
    _require(
        valid.shape == topk_indices.shape,
        f"valid shape {valid.shape} != topk_indices shape"
        f" {topk_indices.shape}.",
    )
    valid_mask = valid.astype(jnp.bool_) & bounds_mask
  return t // qb, qb * k, r_bits, valid_mask


def _pack_key_rows(
    topk_indices: jax.Array,
    valid_mask: jax.Array,
    num_keys: int,
    nb: int,
    qb: int,
    k: int,
    r_bits: int,
) -> jax.Array:
  """Packs valid keys and in-block query indices into `[NB, QB * K]` int32."""
  key = (
      jnp.where(valid_mask, topk_indices, num_keys)
      .astype(jnp.int32)
      .reshape(nb, qb, k)
  )
  r = jnp.broadcast_to(
      jnp.arange(qb, dtype=jnp.int32)[None, :, None], key.shape
  )
  return ((key << r_bits) | r).reshape(nb, qb * k)


def _pad_union_outputs(
    ukey: jax.Array, umem: jax.Array, nb: int, n: int, seg: int
) -> tuple[jax.Array, jax.Array]:
  """Pads compacted `(ukey, umem)` into segment chunks with 2 spare chunks."""
  nc = -(-n // seg) + 2
  pad = nc * seg - n
  ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=BIG).reshape(
      nb, nc, seg
  )
  umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
  return ukey, umem


def union_core(
    topk_indices: jax.Array,
    num_keys: int,
    qb: int,
    seg: int,
    *,
    valid: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Computes per-block sorted unique key unions and membership bitmasks (XLA).

  Preconditions:
    - Each query's valid keys in `topk_indices` must be distinct; duplicate
      valid keys within a single query can create sorted runs longer than `qb`
      and drop membership bits in the `step < qb` OR loop.

  Args:
    topk_indices: `[T, K]` int32 selected key indices (`< 0` or `>= num_keys`
      marks invalid).
    num_keys: Total KV sequence length `S`.
    qb: Number of consecutive queries per query block (`1 <= qb <= 32`).
    seg: Segment length for chunked union storage.
    valid: Optional `[T, K]` bool mask intersected with `(0 <= idx < num_keys)`.

  Returns:
    `(ukey [NB, NC, SEG], umem [NB, NC, 1, SEG], usize [NB])`.
  """
  nb, n, r_bits, valid_mask = _validate_union_inputs(
      topk_indices, valid, num_keys, qb, seg
  )
  k = topk_indices.shape[1]
  packed = jnp.sort(
      _pack_key_rows(topk_indices, valid_mask, num_keys, nb, qb, k, r_bits),
      axis=-1,
  )
  skey = packed >> r_bits
  bit = jnp.left_shift(1, packed & ((1 << r_bits) - 1)).astype(jnp.int32)
  is_new = jnp.concatenate(
      [jnp.ones((nb, 1), jnp.bool_), skey[:, 1:] != skey[:, :-1]], axis=1
  ) & (skey < num_keys)
  mem = bit
  step = 1
  while step < qb:
    sk = jnp.pad(skey[:, step:], ((0, 0), (0, step)), constant_values=-1)
    mm = jnp.pad(mem[:, step:], ((0, 0), (0, step)))
    mem = mem | jnp.where(sk == skey, mm, 0)
    step *= 2
  ukey, umem = jax.lax.sort(
      (jnp.where(is_new, skey, BIG), mem), dimension=1, num_keys=1
  )
  umem = jnp.where(ukey < num_keys, umem, 0)
  usize = jnp.sum(is_new, axis=1).astype(jnp.int32)
  ukey, umem = _pad_union_outputs(ukey, umem, nb, n, seg)
  return ukey, umem, usize


def union_core_fast(
    topk_indices: jax.Array,
    num_keys: int,
    qb: int,
    seg: int,
    *,
    valid: jax.Array | None = None,
    use_bitonic: bool = False,
    step_elems: int = _BITONIC_STEP_ELEMS,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Computes per-block unions using fused bitonic Pallas when eligible.

  Falls back to XLA `union_core` when `use_bitonic=False`, an explicit `valid`
  mask is provided (arbitrary masks can break intra-run sort order), or
  power-of-2 bitonic preconditions (`qb * K >= 1024`, `qb` and `K` powers of 2)
  do not hold.

  Preconditions:
    - Each query's valid keys in `topk_indices` must be distinct; duplicate
      valid keys within a single query can create sorted runs longer than `qb`
      and drop membership bits in the `step < qb` OR loop.
    - When bitonic execution is eligible (`use_bitonic=True`, `valid is None`,
      `qb * K >= 1024`, and both `qb` and `K` are powers of 2), each query's
      `topk_indices` row must be pre-sorted ascending with invalid entries at
      the tail, and execution requires a TPU device unless `interpret=True`.

  Args:
    topk_indices: `[T, K]` int32 selected key indices (`< 0` or `>= num_keys`
      marks invalid).
    num_keys: Total KV sequence length `S`.
    qb: Number of consecutive queries per query block (`1 <= qb <= 32`).
    seg: Segment length for chunked union storage.
    valid: Optional `[T, K]` bool mask intersected with `(0 <= idx < num_keys)`;
      when provided, falls back to XLA `union_core`.
    use_bitonic: Whether to use the Pallas bitonic kernel when eligible.
    step_elems: Target elements per bitonic grid step for row grouping.
    interpret: Whether to run Pallas in interpret mode off-TPU.

  Returns:
    `(ukey [NB, NC, SEG], umem [NB, NC, 1, SEG], usize [NB])`.
  """
  nb, n, r_bits, valid_mask = _validate_union_inputs(
      topk_indices, valid, num_keys, qb, seg
  )
  k = topk_indices.shape[1]
  can_bitonic = (
      use_bitonic
      and valid is None
      and n >= training_bitonic.MIN_ROW_LEN
      and (n & (n - 1)) == 0
      and (k & (k - 1)) == 0
  )
  if not can_bitonic:
    return union_core(topk_indices, num_keys, qb, seg, valid=valid_mask)

  g = 1
  while g * n < step_elems and nb % (2 * g) == 0:
    g *= 2
  packed = _pack_key_rows(topk_indices, valid_mask, num_keys, nb, qb, k, r_bits)
  ukey, umem = training_bitonic.union_rows(
      packed,
      k,
      r_bits=r_bits,
      qb=qb,
      num_keys=num_keys,
      empty=BIG,
      g=g,
      interpret=interpret,
  )
  usize = jnp.sum(ukey < num_keys, axis=1).astype(jnp.int32)
  ukey, umem = _pad_union_outputs(ukey, umem, nb, n, seg)
  return ukey, umem, usize


def segment_capacity(
    t: int,
    *,
    qb: int,
    seg: int,
    topk: int,
    num_chunks: int = 1,
    cap_frac: float = 1.0,
    seg_prior: float = 0.0,
    partial_row_bytes: int = _DEFAULT_PARTIAL_ROW_BYTES,
    sc_max_bytes: int = _DEFAULT_SC_MAX_BYTES,
) -> int:
  """Computes static segment capacity per query chunk (multiple of 16)."""
  _require(
      t > 0 and qb > 0 and seg > 0 and topk > 0 and num_chunks > 0,
      f"Expected positive sizes, got {(t, qb, seg, topk, num_chunks)}.",
  )
  _require(
      t % (qb * num_chunks) == 0,
      f"t ({t}) must be divisible by qb * num_chunks ({qb * num_chunks}).",
  )
  _require(cap_frac > 0.0, f"cap_frac must be positive, got {cap_frac}.")
  _require(
      seg_prior >= 0.0, f"seg_prior must be non-negative, got {seg_prior}."
  )
  _require(
      partial_row_bytes > 0 and sc_max_bytes > 0,
      f"Expected positive byte limits, got"
      f" {(partial_row_bytes, sc_max_bytes)}.",
  )
  nb_c = t // qb // num_chunks
  prior = seg_prior if seg_prior > 0 else 3.0 * topk / seg + 1.0
  worst = -(-qb * topk // seg) + 1
  per_block = min(prior * cap_frac, worst)
  cap = max(16, -(-int(math.ceil(nb_c * per_block)) // 16) * 16)
  sc_max = sc_max_bytes // (seg * partial_row_bytes) // 16 * 16
  return min(cap, max(16, sc_max))


def pack_latent(
    k_nope: jax.Array, k_rope: jax.Array | None = None
) -> jax.Array:
  """Packs bf16 `k_nope` and optional `k_rope` into uint32 pairs.

  Each uint32 word holds `(lo_bf16 | hi_bf16 << 16)` where
  `lo = [k_nope[..., :D_nope//2], k_rope[..., :D_rope//2]]` and
  `hi = [k_nope[..., D_nope//2:], k_rope[..., D_rope//2:]]`. When `k_rope` is
  `None`, packs `k_nope` alone (`D_rope = 0`).

  Args:
    k_nope: `[..., D_nope]` latent KV tensor (`D_nope` positive even).
    k_rope: Optional `[..., D_rope]` RoPE key tensor (`D_rope` positive even).

  Returns:
    Packed `[..., (D_nope + D_rope) // 2]` uint32 tensor.
  """
  d_nope = k_nope.shape[-1]
  _require(
      d_nope > 0 and d_nope % 2 == 0,
      f"Expected positive even d_nope, got {d_nope}.",
  )
  half_nope = d_nope // 2
  to_u32 = lambda x: jax.lax.bitcast_convert_type(
      x.astype(jnp.bfloat16), jnp.uint16
  ).astype(jnp.uint32)
  if k_rope is None:
    lo = to_u32(k_nope[..., :half_nope])
    hi = to_u32(k_nope[..., half_nope:])
    return lo | (hi << 16)
  d_rope = k_rope.shape[-1]
  _require(
      k_nope.shape[:-1] == k_rope.shape[:-1],
      f"Leading shapes must match: {k_nope.shape} vs {k_rope.shape}.",
  )
  _require(
      d_rope > 0 and d_rope % 2 == 0,
      f"Expected positive even dims, got (d_nope={d_nope}, d_rope={d_rope}).",
  )
  half_rope = d_rope // 2
  lo = jnp.concatenate(
      [to_u32(k_nope[..., :half_nope]), to_u32(k_rope[..., :half_rope])],
      axis=-1,
  )
  hi = jnp.concatenate(
      [to_u32(k_nope[..., half_nope:]), to_u32(k_rope[..., half_rope:])],
      axis=-1,
  )
  return lo | (hi << 16)
