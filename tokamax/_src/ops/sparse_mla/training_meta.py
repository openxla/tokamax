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
from typing import TypedDict

import jax
import jax.numpy as jnp
from tokamax._src.ops.sparse_mla import training_bitonic

BIG = 2**30
_BITONIC_STEP_ELEMS = 65536
# 576-dim DeepSeek latent (512 nope + 64 rope) padded to 128-lane multiple, f32.
_DEFAULT_PARTIAL_ROW_BYTES = 640 * 4
_DEFAULT_SC_MAX_BYTES = 16 * 2**30


class SegTable(TypedDict):
  """Flat segment table fields returned by `seg_table`."""

  seg_group: jax.Array
  seg_part: jax.Array
  seg_start: jax.Array
  seg_count: jax.Array
  num_seg: jax.Array
  num_seg_cap: int
  part_size: int


def _require(cond: bool, msg: str) -> None:
  if not cond:
    raise ValueError(msg)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class UnionMeta:
  """Per-query-block key unions and segment table for one query chunk.

  Attributes:
    ukey: `[NB, NC, SEG]` int32 sorted unique key indices per block (`BIG` past
      `usize`).
    umem: `[NB, NC, 1, SEG]` int32 query-membership bitmasks (`0` past `usize`).
    usize: `[NB]` int32 number of unique keys per query block.
    seg_group: `[cap]` int32 group index (`part * NB + block`).
    seg_part: `[cap]` int32 key-range partition index.
    seg_start: `[cap]` int32 starting union slot inside the block's union row.
    seg_count: `[cap]` int32 number of valid union slots in the segment.
    num_seg: `[]` int32 dynamic count of active segments (`<= num_seg_cap`).
    qb: Queries per block (`<= 32`).
    seg: Union slots per segment.
    num_seg_cap: Static segment grid capacity.
    num_parts: Number of key-range partitions (`1` for forward).
    part_size: Keys per partition (8-aligned).
    num_keys: Total KV sequence length.
    x_rows: Optional precomputed `[cap * SEG]` int32 staged row indices.
    x_mem: Optional precomputed `[cap, 1, SEG]` int32 per-segment masks.
    x_keys: Optional precomputed `[cap, SEG]` int32 scatter keys.
    x_ranges: Optional precomputed coarse scatter ranges.
    x_ranges_fine: Optional precomputed fine scatter ranges.
  """

  ukey: jax.Array
  umem: jax.Array
  usize: jax.Array
  seg_group: jax.Array
  seg_part: jax.Array
  seg_start: jax.Array
  seg_count: jax.Array
  num_seg: jax.Array
  qb: int = dataclasses.field(metadata={"static": True})
  seg: int = dataclasses.field(metadata={"static": True})
  num_seg_cap: int = dataclasses.field(metadata={"static": True})
  num_parts: int = dataclasses.field(default=1, metadata={"static": True})
  part_size: int = dataclasses.field(default=0, metadata={"static": True})
  num_keys: int = dataclasses.field(default=0, metadata={"static": True})
  x_rows: jax.Array | None = None
  x_mem: jax.Array | None = None
  x_keys: jax.Array | None = None
  x_ranges: jax.Array | None = None
  x_ranges_fine: jax.Array | None = None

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
  key = (
      jnp.where(valid_mask, topk_indices, num_keys)
      .astype(jnp.int32)
      .reshape(nb, qb, k)
  )
  r = jnp.broadcast_to(
      jnp.arange(qb, dtype=jnp.int32)[None, :, None], key.shape
  )
  packed = jnp.sort(((key << r_bits) | r).reshape(nb, n), axis=-1)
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
  nc = -(-n // seg) + 2
  pad = nc * seg - n
  ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=BIG).reshape(
      nb, nc, seg
  )
  umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
  return ukey, umem, usize


def union_core_fast(
    topk_indices: jax.Array,
    num_keys: int,
    qb: int,
    seg: int,
    *,
    valid: jax.Array | None = None,
    use_bitonic: bool = True,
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
  key = (
      jnp.where(valid_mask, topk_indices, num_keys)
      .astype(jnp.int32)
      .reshape(nb, qb, k)
  )
  r = jnp.broadcast_to(
      jnp.arange(qb, dtype=jnp.int32)[None, :, None], key.shape
  )
  packed = ((key << r_bits) | r).reshape(nb, n)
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
  nc = -(-n // seg) + 2
  pad = nc * seg - n
  ukey = jnp.pad(ukey, ((0, 0), (0, pad)), constant_values=BIG).reshape(
      nb, nc, seg
  )
  umem = jnp.pad(umem, ((0, 0), (0, pad))).reshape(nb, nc, 1, seg)
  return ukey, umem, usize


def seg_table(
    ukey: jax.Array,
    usize: jax.Array,
    num_keys: int,
    seg: int,
    *,
    num_parts: int = 1,
    num_seg_cap: int | None = None,
) -> SegTable:
  """Builds the flat segment table over per-block key unions."""
  _require(num_keys > 0, f"num_keys must be positive, got {num_keys}.")
  _require(seg > 0, f"seg must be positive, got {seg}.")
  _require(num_parts > 0, f"num_parts must be positive, got {num_parts}.")
  _require(
      ukey.ndim == 3 and ukey.shape[2] == seg,
      f"Expected ukey shape [NB, NC, {seg}], got {ukey.shape}.",
  )
  nb, nc, _ = ukey.shape
  _require(nc >= 2, f"Expected nc >= 2 (with 2 spare chunks), got {nc}.")
  _require(
      usize.shape == (nb,),
      f"Expected usize shape ({nb},), got {usize.shape}.",
  )
  n = (nc - 2) * seg
  pstart, pcount, part_size = part_bounds(ukey, usize, num_keys, num_parts)
  nseg_g = (pcount + seg - 1) // seg
  if num_parts == 1:
    nseg_g = jnp.maximum(nseg_g, 1)
  cum = jnp.cumsum(nseg_g)
  ng = num_parts * nb
  cap = (
      num_seg_cap
      if num_seg_cap is not None
      else nb * (-(-n // seg)) + (num_parts - 1) * nb
  )
  _require(cap > 0, f"num_seg_cap must be positive, got {cap}.")
  num_seg = jnp.minimum(cum[-1], cap).astype(jnp.int32)
  s_ids = jnp.arange(cap, dtype=jnp.int32)
  grp = jnp.minimum(jnp.searchsorted(cum, s_ids, side="right"), ng - 1).astype(
      jnp.int32
  )
  j = s_ids - (cum[grp] - nseg_g[grp])
  real = s_ids < num_seg
  j = jnp.where(real, j, 0)
  start = pstart[grp] + j * seg
  count = jnp.where(real, jnp.clip(pcount[grp] - j * seg, 0, seg), 0).astype(
      jnp.int32
  )
  return {
      "seg_group": grp,
      "seg_part": (grp // nb).astype(jnp.int32),
      "seg_start": start.astype(jnp.int32),
      "seg_count": count,
      "num_seg": num_seg,
      "num_seg_cap": cap,
      "part_size": part_size,
  }


def needed_segments(usize: jax.Array, seg: int) -> jax.Array:
  """Total forward segments needed (`num_parts == 1`); compare to `num_seg_cap`."""
  _require(seg > 0, f"seg must be positive, got {seg}.")
  return jnp.sum(jnp.maximum((usize + seg - 1) // seg, 1)).astype(jnp.int32)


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


def build_union_meta(
    topk_indices: jax.Array,
    num_keys: int,
    qb: int,
    seg: int,
    *,
    valid: jax.Array | None = None,
    num_parts: int = 1,
    num_seg_cap: int | None = None,
    use_bitonic: bool = True,
    interpret: bool = False,
    core: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> UnionMeta:
  """Builds a `UnionMeta` PyTree for one sequence or query chunk.

  Preconditions (when `core` is `None`):
    - Each query's valid keys in `topk_indices` must be distinct; duplicate
      valid keys within a single query can create sorted runs longer than `qb`
      and drop membership bits in the `step < qb` OR loop.
    - When `use_bitonic=True`, `valid is None`, `qb * K >= 1024`, and both `qb`
      and `K` are powers of 2, each query's `topk_indices` row must be
      pre-sorted ascending with invalid entries at the tail, and execution
      requires a TPU device unless `interpret=True`.

  Args:
    topk_indices: `[T, K]` int32 selected key indices (`< 0` or `>= num_keys`
      marks invalid).
    num_keys: Total KV sequence length `S`.
    qb: Number of consecutive queries per query block (`1 <= qb <= 32`).
    seg: Segment length for chunked union storage.
    valid: Optional `[T, K]` bool mask intersected with `(0 <= idx < num_keys)`.
    num_parts: Number of key-range partitions (`1` for forward).
    num_seg_cap: Optional static segment grid capacity override.
    use_bitonic: Whether to use `union_core_fast` (Pallas bitonic when
      eligible) instead of XLA `union_core`.
    interpret: Whether to run Pallas in interpret mode off-TPU.
    core: Optional precomputed `(ukey, umem, usize)` tuple bypassing union
      computation.

  Returns:
    A `UnionMeta` PyTree containing per-block unions and the flat segment table.
  """
  if core is not None:
    ukey, umem, usize = core
  elif use_bitonic:
    ukey, umem, usize = union_core_fast(
        topk_indices,
        num_keys,
        qb,
        seg,
        valid=valid,
        use_bitonic=True,
        interpret=interpret,
    )
  else:
    ukey, umem, usize = union_core(
        topk_indices, num_keys, qb, seg, valid=valid
    )
  tb = seg_table(
      ukey,
      usize,
      num_keys,
      seg,
      num_parts=num_parts,
      num_seg_cap=num_seg_cap,
  )
  return UnionMeta(
      ukey=ukey,
      umem=umem,
      usize=usize,
      seg_group=tb["seg_group"],
      seg_part=tb["seg_part"],
      seg_start=tb["seg_start"],
      seg_count=tb["seg_count"],
      num_seg=tb["num_seg"],
      qb=qb,
      seg=seg,
      num_seg_cap=int(tb["num_seg_cap"]),
      num_parts=num_parts,
      part_size=int(tb["part_size"]),
      num_keys=num_keys,
  )


def segments_dense(meta: UnionMeta) -> tuple[jax.Array, jax.Array]:
  """Materializes per-segment keys `[cap, SEG]` (`-1` pad) and membership masks."""
  nb = meta.nb
  flat_k = meta.ukey.reshape(nb, -1)
  flat_m = meta.umem.reshape(nb, -1)
  b = meta.seg_group % nb
  pos = meta.seg_start[:, None] + jnp.arange(meta.seg, dtype=jnp.int32)[None, :]
  ok = jnp.arange(meta.seg, dtype=jnp.int32)[None, :] < meta.seg_count[:, None]
  rows = jnp.where(ok, flat_k[b[:, None], pos], -1)
  mem = jnp.where(ok, flat_m[b[:, None], pos], 0)
  return rows, mem


def part_bounds(
    ukey: jax.Array, usize: jax.Array, num_keys: int, num_parts: int
) -> tuple[jax.Array, jax.Array, int]:
  """Returns `(pstart, pcount, part_size)` for `(part, block)` groups."""
  _require(
      num_keys > 0 and num_parts > 0, "num_keys and num_parts must be > 0."
  )
  _require(
      ukey.ndim >= 2,
      f"Expected ukey with ndim >= 2, got shape {ukey.shape}.",
  )
  nb = ukey.shape[0]
  _require(
      usize.shape == (nb,),
      f"Expected usize shape ({nb},), got {usize.shape}.",
  )
  part_size = -(-num_keys // num_parts)
  part_size = -(-part_size // 8) * 8
  if num_parts == 1:
    return jnp.zeros((nb,), jnp.int32), usize.astype(jnp.int32), part_size
  idx = jnp.arange(num_parts + 1, dtype=jnp.int32)
  limit = num_keys // part_size
  bounds = jnp.where(
      idx <= limit,
      jnp.minimum(idx, limit) * jnp.int32(part_size),
      jnp.int32(num_keys),
  )
  pos = jax.vmap(
      lambda row: jnp.searchsorted(row, bounds, side="left")
  )(ukey.reshape(nb, -1)).astype(jnp.int32)
  return (
      pos[:, :-1].T.reshape(-1),
      (pos[:, 1:] - pos[:, :-1]).T.reshape(-1),
      part_size,
  )


def pack_latent(k_nope: jax.Array, k_rope: jax.Array) -> jax.Array:
  """Packs bf16 `(k_nope, k_rope)` into `[..., (D_nope + D_rope) // 2]` uint32.

  Each uint32 word holds `(lo_bf16 | hi_bf16 << 16)` where
  `lo = [k_nope[..., :D_nope//2], k_rope[..., :D_rope//2]]` and
  `hi = [k_nope[..., D_nope//2:], k_rope[..., D_rope//2:]]`.

  Args:
    k_nope: `[..., D_nope]` latent KV tensor (`D_nope` positive even).
    k_rope: `[..., D_rope]` RoPE key tensor (`D_rope` positive even).

  Returns:
    Packed `[..., (D_nope + D_rope) // 2]` uint32 tensor.
  """
  d_nope = k_nope.shape[-1]
  d_rope = k_rope.shape[-1]
  _require(
      k_nope.shape[:-1] == k_rope.shape[:-1],
      f"Leading shapes must match: {k_nope.shape} vs {k_rope.shape}.",
  )
  _require(
      d_nope > 0 and d_nope % 2 == 0 and d_rope > 0 and d_rope % 2 == 0,
      f"Expected positive even dims, got (d_nope={d_nope}, d_rope={d_rope}).",
  )
  half_nope = d_nope // 2
  half_rope = d_rope // 2
  to_u32 = lambda x: jax.lax.bitcast_convert_type(
      x.astype(jnp.bfloat16), jnp.uint16
  ).astype(jnp.uint32)
  lo = jnp.concatenate(
      [to_u32(k_nope[..., :half_nope]), to_u32(k_rope[..., :half_rope])],
      axis=-1,
  )
  hi = jnp.concatenate(
      [to_u32(k_nope[..., half_nope:]), to_u32(k_rope[..., half_rope:])],
      axis=-1,
  )
  return lo | (hi << 16)


def split_q(
    q: jax.Array,
    *,
    d_nope: int,
    d_rope: int,
) -> tuple[jax.Array, jax.Array]:
  """Splits `[..., d_nope + d_rope]` into `(q_lo, q_hi)` matching `pack_latent`."""
  _require(
      d_nope > 0 and d_nope % 2 == 0 and d_rope > 0 and d_rope % 2 == 0,
      f"Expected positive even dims, got (d_nope={d_nope}, d_rope={d_rope}).",
  )
  _require(
      q.shape[-1] == d_nope + d_rope,
      f"Expected q last dim {d_nope + d_rope}, got {q.shape[-1]}.",
  )
  half_nope = d_nope // 2
  half_rope = d_rope // 2
  q_lo = jnp.concatenate(
      [q[..., :half_nope], q[..., d_nope : d_nope + half_rope]], axis=-1
  )
  q_hi = jnp.concatenate(
      [q[..., half_nope:d_nope], q[..., d_nope + half_rope :]], axis=-1
  )
  return q_lo, q_hi
