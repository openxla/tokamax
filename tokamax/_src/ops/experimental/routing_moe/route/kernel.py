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

"""Modular routing sort and GMM tile-metadata subkernel.

Sorts top-k expert assignments into per-expert contiguous order and builds
gather/scatter index maps plus pre-computed GMM tile schedule tables in a
single TensorCore kernel, with an XLA fallback for large batches.
"""

import dataclasses
import enum
import functools
from typing import Any, Self

import jax
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib


class RouteMethod(enum.StrEnum):
  """Backend implementation used to sort routing indices and build metadata."""

  # Single-kernel TensorCore SMEM counting sort + fused tile-metadata build.
  TC_SMEM = enum.auto()
  # Pure-XLA sort_key_val + one_hot; routing_gmm builds tile tables in-kernel.
  XLA = enum.auto()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RoutingResult[T]:
  """Outputs of the routing sort and metadata subkernel."""

  gather: arg.RoutingWrapper[T]
  scatter: arg.RoutingWrapper[T]
  # Populated when the subkernel pre-computes GMM tile tables (e.g. TC_SMEM).
  tile_metadata: arg.TileMetadataWrapper[T] | None = None
  # Populated by the XLA path for routing_gmm's in-kernel metadata walk.
  group_sizes: T | None = None
  row_group: T | None = None


@dataclass_util.require_none_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutePlan:
  """User-provided plan where None fields are determined by heuristic."""

  method: RouteMethod | None = None


def _use_bitmask(size_local_groups: int, num_rows: int) -> bool:
  """Returns whether active-expert bitmasking beats a direct static scan."""
  if size_local_groups <= 64:
    return False
  return size_local_groups > 128 or size_local_groups > 2 * num_rows


@dataclass_util.resolves_from(RoutePlan)
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedRoutePlan:
  """Plan with None fields from `RoutePlan` resolved by heuristic."""

  method: RouteMethod

  @classmethod
  def create(cls, plan: RoutePlan | None, *, num_rows: int) -> Self:
    """Resolves unset plan fields into concrete execution parameters."""
    if plan is None:
      plan = RoutePlan()
    if num_rows == 0:
      return cls(method=RouteMethod.XLA)
    method = (
        (RouteMethod.TC_SMEM if num_rows <= 512 else RouteMethod.XLA)
        if plan.method is None
        else plan.method
    )
    return cls(method=method)


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class _RouteConfig:
  """Compile-time static configuration of the routing sort subkernel."""

  num_tokens: int
  topk: int
  num_global_groups: int
  size_local_groups: int
  tile_m: int
  remote_axis: str | None
  plan: ResolvedRoutePlan
  tpu_info: extended_tpu_info.ExtendedTpuInfo

  @property
  def num_rows(self) -> int:
    return self.num_tokens * self.topk

  @property
  def is_sharded(self) -> bool:
    return self.size_local_groups < self.num_global_groups

  @property
  def metadata_spec(self) -> spec_lib.TileMetadataSpec:
    return spec_lib.TileMetadataSpec(
        num_rows=self.num_rows,
        num_global_groups=self.num_global_groups,
        size_local_groups=self.size_local_groups,
        tile_m=self.tile_m,
    )

  @property
  def max_num_gm(self) -> int:
    return self.metadata_spec.max_num_gm

  @property
  def use_bitmask(self) -> bool:
    return _use_bitmask(self.size_local_groups, self.num_rows)

  @property
  def num_mask_words(self) -> int:
    return pl.cdiv(self.size_local_groups, 32)

  @property
  def kernel_name(self) -> str:
    return (
        f"routing_sort_tc_smem-t{self.num_tokens}-k{self.topk}"
        f"-g{self.size_local_groups}-tm{self.tile_m}"
    )


def _zero_smem(
    ref: hijax.TransformedRef,
    length: int,
    *,
    dtype: jnp.dtype = jnp.dtype(jnp.int32),
) -> None:
  """Zeroes `ref[:length]` in SMEM using static or hybrid unrolled stores."""
  zero = jnp.asarray(0, dtype=dtype)
  if length <= 132:
    for idx in range(length):
      ref[idx] = zero
    return
  unroll = 32
  full_blocks = length // unroll

  @jax.named_scope("zero_block")
  def _zero_block(blk_idx: jax.Array, _: None) -> None:
    base = blk_idx * unroll
    for i in range(unroll):
      ref[base + i] = zero

  lax.fori_loop(0, full_blocks, _zero_block, None)
  for idx in range(full_blocks * unroll, length):
    ref[idx] = zero


@jax.named_scope("count_local_experts")
def _count_local_experts(
    topk_ref: hijax.TransformedRef,
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    group_start: jax.Array,
    *,
    num_rows: int,
    size_local_groups: int,
    num_mask_words: int,
    is_sharded: bool,
    use_bitmask: bool,
) -> None:
  """Counts rows per local expert and optionally populates the active mask."""
  limit_u32 = jnp.uint32(size_local_groups)
  sink_slot = jnp.int32(size_local_groups)
  one_i32 = jnp.int32(1)
  sink_word = jnp.uint32(num_mask_words)
  one_u32 = jnp.uint32(1)
  shift5 = jnp.uint32(5)
  mask31 = jnp.uint32(31)

  def _inc_one(r_idx: jax.Array | int) -> None:
    g = topk_ref[r_idx]
    local_g = g - group_start if is_sharded else g
    local_u32 = local_g.astype(jnp.uint32)
    is_local = local_u32 < limit_u32
    slot = jnp.where(is_local, local_g, sink_slot)
    counts_ref[slot] = counts_ref[slot] + one_i32
    if use_bitmask:
      word_idx = jnp.where(
          is_local, jnp.right_shift(local_u32, shift5), sink_word
      )
      bit_pos = jnp.bitwise_and(local_u32, mask31)
      active_mask_ref[word_idx] = jnp.bitwise_or(
          active_mask_ref[word_idx], jnp.left_shift(one_u32, bit_pos)
      )

  if num_rows <= 64:
    for r_idx in range(num_rows):
      _inc_one(r_idx)
    return

  unroll = 16
  full_blocks = num_rows // unroll

  @jax.named_scope("count_block")
  def _block_body(blk_idx: jax.Array, _: None) -> None:
    base = blk_idx * unroll
    for i in range(unroll):
      _inc_one(base + i)

  lax.fori_loop(0, full_blocks, _block_body, None)
  for r_idx in range(full_blocks * unroll, num_rows):
    _inc_one(r_idx)


def _emit_group_tiles(
    local_g: jax.Array,
    row_offset: jax.Array,
    count: jax.Array,
    num_gm: jax.Array,
    *,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    tile_m: int,
) -> jax.Array:
  """Emits tile schedule entries for one non-empty local expert."""

  @jax.named_scope("single_tile")
  def _single_tile() -> jax.Array:
    gm_group_ref[num_gm] = local_g
    gm_offset_ref[num_gm] = row_offset
    gm_rows_ref[num_gm] = count
    return num_gm + jnp.int32(1)

  @jax.named_scope("multi_tile")
  def _multi_tile() -> jax.Array:
    end = row_offset + count
    num_tiles = lax.div(
        (count + (tile_m - 1)).astype(jnp.uint32), jnp.uint32(tile_m)
    ).astype(jnp.int32)
    next_num_gm = num_gm + num_tiles

    @jax.named_scope("write_tile")
    def _write_tile(gm_id: jax.Array, offset: jax.Array) -> jax.Array:
      rows = jnp.minimum(end - offset, tile_m)
      gm_group_ref[gm_id] = local_g
      gm_offset_ref[gm_id] = offset
      gm_rows_ref[gm_id] = rows
      return offset + rows

    lax.fori_loop(num_gm, next_num_gm, _write_tile, row_offset)
    return next_num_gm

  return lax.cond(count <= tile_m, _single_tile, _multi_tile)


@jax.named_scope("prefix_direct_fast")
def _prefix_direct_fast(
    counts_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    size_local_groups: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Branchless statically-unrolled prefix sum and single-tile emit."""
  zero = jnp.int32(0)
  row_offset = zero
  num_gm = zero
  max_c = zero
  for g in range(size_local_groups):
    c = counts_ref[g]
    write_ptr_ref[g] = row_offset
    gm_group_ref[num_gm] = jnp.int32(g)
    gm_offset_ref[num_gm] = row_offset
    gm_rows_ref[num_gm] = c
    num_gm = num_gm + (c > zero).astype(jnp.int32)
    row_offset = row_offset + c
    max_c = jnp.maximum(max_c, c)
  return row_offset, num_gm, max_c


@jax.named_scope("rebuild_multi_tile")
def _rebuild_multi_tile_direct(
    counts_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    size_local_groups: int,
    tile_m: int,
) -> jax.Array:
  """Rebuilds tile tables when any expert exceeds `tile_m` rows."""
  zero = jnp.int32(0)

  @jax.named_scope("rebuild_group")
  def _group_body(g: jax.Array, cur_gm: jax.Array) -> jax.Array:
    c = counts_ref[g]
    return lax.cond(
        c > zero,
        lambda: _emit_group_tiles(
            g,
            write_ptr_ref[g],
            c,
            cur_gm,
            gm_group_ref=gm_group_ref,
            gm_offset_ref=gm_offset_ref,
            gm_rows_ref=gm_rows_ref,
            tile_m=tile_m,
        ),
        lambda: cur_gm,
    )

  return lax.fori_loop(0, size_local_groups, _group_body, zero)


@jax.named_scope("rebuild_bitmask_word")
def _rebuild_bitmask_word(
    word_idx: jax.Array | int,
    num_gm: jax.Array,
    *,
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    tile_m: int,
) -> jax.Array:
  """Rebuilds multi-tile schedule for active experts in one 32-bit word."""
  mask = active_mask_ref[word_idx]
  base_g = jnp.left_shift(jnp.int32(word_idx), jnp.int32(5))
  zero_u32 = jnp.uint32(0)
  one_u32 = jnp.uint32(1)
  thirty_one_u32 = jnp.uint32(31)

  @jax.named_scope("rebuild_bitmask_step")
  def _step(
      inner: tuple[jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array]:
    cur_mask, cur_gm = inner
    lowest_bit = jnp.bitwise_and(cur_mask, zero_u32 - cur_mask)
    bit_idx = (thirty_one_u32 - lax.clz(lowest_bit)).astype(jnp.int32)
    local_g = base_g + bit_idx
    next_gm = _emit_group_tiles(
        local_g,
        write_ptr_ref[local_g],
        counts_ref[local_g],
        cur_gm,
        gm_group_ref=gm_group_ref,
        gm_offset_ref=gm_offset_ref,
        gm_rows_ref=gm_rows_ref,
        tile_m=tile_m,
    )
    next_mask = jnp.bitwise_and(cur_mask, cur_mask - one_u32)
    return next_mask, next_gm

  _, next_gm = lax.while_loop(
      lambda inner: inner[0] != zero_u32, _step, (mask, num_gm)
  )
  return next_gm


@jax.named_scope("rebuild_multi_tile")
def _rebuild_multi_tile_bitmask(
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    num_mask_words: int,
    tile_m: int,
) -> jax.Array:
  """Rebuilds tile tables over active bitmask words for multi-tile experts."""
  word_fn = functools.partial(
      _rebuild_bitmask_word,
      counts_ref=counts_ref,
      active_mask_ref=active_mask_ref,
      write_ptr_ref=write_ptr_ref,
      gm_group_ref=gm_group_ref,
      gm_offset_ref=gm_offset_ref,
      gm_rows_ref=gm_rows_ref,
      tile_m=tile_m,
  )
  num_gm = jnp.int32(0)
  if num_mask_words <= 16:
    for word_idx in range(num_mask_words):
      num_gm = word_fn(word_idx, num_gm)
    return num_gm
  return lax.fori_loop(0, num_mask_words, word_fn, num_gm)


def _prefix_bitmask_fast(
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    *,
    num_mask_words: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs single-tile prefix sum across all 32-bit active-expert words."""
  state = (jnp.int32(0), jnp.int32(0), jnp.int32(0))
  word_fn = functools.partial(
      _prefix_bitmask_word_fast,
      counts_ref=counts_ref,
      active_mask_ref=active_mask_ref,
      write_ptr_ref=write_ptr_ref,
      gm_group_ref=gm_group_ref,
      gm_offset_ref=gm_offset_ref,
      gm_rows_ref=gm_rows_ref,
  )
  if num_mask_words <= 16:
    for word_idx in range(num_mask_words):
      state = word_fn(word_idx, state)
    return state
  return lax.fori_loop(0, num_mask_words, word_fn, state)


@jax.named_scope("prefix_bitmask_word")
def _prefix_bitmask_word_fast(
    word_idx: jax.Array | int,
    state: tuple[jax.Array, jax.Array, jax.Array],
    *,
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Scans one 32-bit active-expert word assuming single-tile experts."""
  row_offset, num_gm, max_c = state
  mask = active_mask_ref[word_idx]
  base_g = jnp.left_shift(jnp.int32(word_idx), jnp.int32(5))
  zero_u32 = jnp.uint32(0)
  one_u32 = jnp.uint32(1)
  thirty_one_u32 = jnp.uint32(31)
  one_i32 = jnp.int32(1)

  @jax.named_scope("bitmask_step")
  def _step(
      inner: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    cur_mask, cur_off, cur_gm, cur_max = inner
    lowest_bit = jnp.bitwise_and(cur_mask, zero_u32 - cur_mask)
    bit_idx = (thirty_one_u32 - lax.clz(lowest_bit)).astype(jnp.int32)
    local_g = base_g + bit_idx
    count = counts_ref[local_g]
    write_ptr_ref[local_g] = cur_off
    gm_group_ref[cur_gm] = local_g
    gm_offset_ref[cur_gm] = cur_off
    gm_rows_ref[cur_gm] = count
    next_mask = jnp.bitwise_and(cur_mask, cur_mask - one_u32)
    return (
        next_mask,
        cur_off + count,
        cur_gm + one_i32,
        jnp.maximum(cur_max, count),
    )

  _, next_off, next_gm, next_max = lax.while_loop(
      lambda inner: inner[0] != zero_u32,
      _step,
      (mask, row_offset, num_gm, max_c),
  )
  return next_off, next_gm, next_max


@jax.named_scope("prefix_and_build_tiles")
def _prefix_and_build_tiles(
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    num_gm_ref: hijax.TransformedRef,
    *,
    cfg: _RouteConfig,
) -> jax.Array:
  """Builds expert row offsets and GMM tile schedule tables in SMEM."""
  if cfg.use_bitmask:
    total_local_rows, num_gm, max_c = _prefix_bitmask_fast(
        counts_ref,
        active_mask_ref,
        write_ptr_ref,
        gm_group_ref,
        gm_offset_ref,
        gm_rows_ref,
        num_mask_words=cfg.num_mask_words,
    )
    rebuild_fn = lambda: _rebuild_multi_tile_bitmask(
        counts_ref,
        active_mask_ref,
        write_ptr_ref,
        gm_group_ref,
        gm_offset_ref,
        gm_rows_ref,
        num_mask_words=cfg.num_mask_words,
        tile_m=cfg.tile_m,
    )
  else:
    total_local_rows, num_gm, max_c = _prefix_direct_fast(
        counts_ref,
        write_ptr_ref,
        gm_group_ref,
        gm_offset_ref,
        gm_rows_ref,
        size_local_groups=cfg.size_local_groups,
    )
    rebuild_fn = lambda: _rebuild_multi_tile_direct(
        counts_ref,
        write_ptr_ref,
        gm_group_ref,
        gm_offset_ref,
        gm_rows_ref,
        size_local_groups=cfg.size_local_groups,
        tile_m=cfg.tile_m,
    )

  if cfg.num_rows > cfg.tile_m:
    num_gm = lax.cond(
        max_c > jnp.int32(cfg.tile_m),
        rebuild_fn,
        lambda: num_gm,
    )

  sink = cfg.max_num_gm - 1
  zero = jnp.int32(0)
  gm_group_ref[sink] = zero
  gm_offset_ref[sink] = zero
  gm_rows_ref[sink] = zero
  num_gm_ref[0] = num_gm
  return total_local_rows


@jax.named_scope("zero_index_tail")
def _zero_index_tail(
    gather_ref: hijax.TransformedRef,
    scatter_ref: hijax.TransformedRef,
    num_local_rows: jax.Array,
    *,
    tail_count: int,
    buf_len: int,
) -> None:
  """Zeroes trailing entries after `num_local_rows` before scatter writes."""
  zero = jnp.int32(0)
  last_idx = jnp.int32(buf_len - 1)

  def _zero_one(offset: jax.Array | int) -> None:
    idx = jnp.minimum(num_local_rows + offset, last_idx)
    gather_ref[idx] = zero
    scatter_ref[idx] = zero

  if tail_count <= 64:
    for i in range(tail_count):
      _zero_one(i)
    return

  @jax.named_scope("zero_tail_step")
  def _zero_tail_step(i: jax.Array, _: None) -> None:
    _zero_one(i)

  lax.fori_loop(0, tail_count, _zero_tail_step, None)


def _scatter_token_blocks(
    scatter_one: Any,
    *,
    num_tokens: int,
    topk: int,
) -> None:
  """Unrolls scatter over multi-token blocks."""
  tokens_per_blk = max(1, 16 // topk)
  full_blks = num_tokens // tokens_per_blk

  @jax.named_scope("scatter_token_block")
  def _tok_blk(blk_idx: jax.Array, _: None) -> None:
    base_t = blk_idx * tokens_per_blk
    for dt in range(tokens_per_blk):
      t = base_t + dt
      base_r = t * topk
      for k in range(topk):
        scatter_one(t, base_r + k)

  lax.fori_loop(0, full_blks, _tok_blk, None)
  for t in range(full_blks * tokens_per_blk, num_tokens):
    for k in range(topk):
      scatter_one(jnp.int32(t), jnp.int32(t * topk + k))


@jax.named_scope("scatter_local_indices")
def _scatter_local_indices(
    topk_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gather_ref: hijax.TransformedRef,
    scatter_ref: hijax.TransformedRef,
    group_start: jax.Array,
    *,
    num_tokens: int,
    topk: int,
    size_local_groups: int,
    buf_len: int,
    is_sharded: bool,
) -> None:
  """Branchlessly scatters token and flat row indices into sorted positions."""
  limit_u32 = jnp.uint32(size_local_groups)
  sink_slot = jnp.int32(size_local_groups)
  sink_dst = jnp.int32(buf_len - 1)
  zero_i32 = jnp.int32(0)
  one_i32 = jnp.int32(1)
  num_rows = num_tokens * topk

  def _scatter_one(token_idx: jax.Array | int, r_idx: jax.Array | int) -> None:
    g = topk_ref[r_idx]
    local_g = g - group_start if is_sharded else g
    is_local = local_g.astype(jnp.uint32) < limit_u32
    slot = jnp.where(is_local, local_g, sink_slot)
    dst = write_ptr_ref[slot]
    write_ptr_ref[slot] = dst + one_i32
    safe_dst = jnp.where(is_local, dst, sink_dst)
    gather_ref[safe_dst] = jnp.where(is_local, token_idx, zero_i32)
    scatter_ref[safe_dst] = jnp.where(is_local, r_idx, zero_i32)

  if num_rows <= 64:
    for r in range(num_rows):
      _scatter_one(jnp.int32(r // topk), jnp.int32(r))
    return

  _scatter_token_blocks(_scatter_one, num_tokens=num_tokens, topk=topk)


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutePrefetch:
  """In-flight async DMA handle staging `topk_indices` into SMEM."""

  topk_src_ref: Any
  topk_smem_ref: Any
  sem: Any


def start_route_prefetch(topk_indices: jax.Array) -> RoutePrefetch:
  """Starts an async VMEM->SMEM DMA of flattened `topk_indices`."""
  tpu_info = extended_tpu_info.get_extended_tpu_info()
  if tpu_info.num_cores != 1:
    raise ValueError(
        "start_route_prefetch requires a single-core TPU (num_cores == 1),"
        f" got {tpu_info.num_cores}."
    )
  topk_flat = topk_indices.reshape(-1).astype(jnp.int32)
  # Hold the VMEM source in a Ref aliased across start and wait kernels so XLA
  # keeps the VMEM buffer live while the async DMA is in flight.
  topk_src_ref = jax.new_ref(topk_flat, memory_space=pltpu.VMEM)
  topk_smem_ref = pl.empty_ref_like(pltpu.SMEM(topk_flat.shape, jnp.int32))
  sem = pl.empty_ref_like(pltpu.SemaphoreType.DMA(()))

  def _start_copy() -> None:
    pltpu.make_async_copy(topk_src_ref, topk_smem_ref, sem).start()

  pl.kernel(
      _start_copy,
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
      name=f"routing_sort_prefetch_start-r{topk_flat.size}",
  )()
  return RoutePrefetch(
      topk_src_ref=topk_src_ref, topk_smem_ref=topk_smem_ref, sem=sem
  )


def _tc_route_core(
    topk_ref: hijax.TransformedRef,
    group_offset_ref: hijax.TransformedRef,
    gather_smem_ref: hijax.TransformedRef,
    scatter_smem_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    num_gm_ref: hijax.TransformedRef,
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    *,
    cfg: _RouteConfig,
    prefetch_src_ref: hijax.TransformedRef | None = None,
    prefetch_sem: Any = None,
) -> None:
  """Executes counting sort and tile-metadata generation in SMEM."""
  group_start = group_offset_ref[0]
  with jax.named_scope("zero_counts"):
    _zero_smem(counts_ref, cfg.size_local_groups + 1)
  if cfg.use_bitmask:
    with jax.named_scope("zero_active_mask"):
      _zero_smem(
          active_mask_ref, cfg.num_mask_words + 1, dtype=jnp.dtype(jnp.uint32)
      )
  if prefetch_sem is not None:
    with jax.named_scope("wait_topk_prefetch"):
      pltpu.make_async_copy(prefetch_src_ref, topk_ref, prefetch_sem).wait()
  _count_local_experts(
      topk_ref,
      counts_ref,
      active_mask_ref,
      group_start,
      num_rows=cfg.num_rows,
      size_local_groups=cfg.size_local_groups,
      num_mask_words=cfg.num_mask_words,
      is_sharded=cfg.is_sharded,
      use_bitmask=cfg.use_bitmask,
  )
  num_local_rows = _prefix_and_build_tiles(
      counts_ref,
      active_mask_ref,
      write_ptr_ref,
      gm_group_ref,
      gm_offset_ref,
      gm_rows_ref,
      num_gm_ref,
      cfg=cfg,
  )
  _zero_index_tail(
      gather_smem_ref,
      scatter_smem_ref,
      num_local_rows,
      tail_count=cfg.tile_m,
      buf_len=cfg.num_rows,
  )
  _scatter_local_indices(
      topk_ref,
      write_ptr_ref,
      gather_smem_ref,
      scatter_smem_ref,
      group_start,
      num_tokens=cfg.num_tokens,
      topk=cfg.topk,
      size_local_groups=cfg.size_local_groups,
      buf_len=cfg.num_rows,
      is_sharded=cfg.is_sharded,
  )


def _run_xla_route(
    topk_indices: jax.Array,
    cfg: _RouteConfig,
) -> RoutingResult[jax.Array]:
  """Runs the XLA sort_key_val + one_hot path."""
  topk_flat = topk_indices.reshape(-1).astype(jnp.int32)
  row_group, argsort_indices = lax.sort_key_val(
      topk_flat,
      jnp.arange(topk_flat.size, dtype=jnp.int32),
      is_stable=True,
  )
  group_sizes = jax.nn.one_hot(
      topk_flat, cfg.num_global_groups, dtype=jnp.int32
  ).sum(axis=0)
  return RoutingResult(
      gather=arg.RoutingWrapper.create(argsort_indices // cfg.topk),
      scatter=arg.RoutingWrapper.create(
          argsort_indices, remote_axis=cfg.remote_axis
      ),
      tile_metadata=None,
      group_sizes=group_sizes,
      row_group=row_group,
  )


def _run_tc_smem_route(
    topk_indices: jax.Array,
    group_offset: jax.Array,
    cfg: _RouteConfig,
    *,
    prefetch: RoutePrefetch | None = None,
) -> RoutingResult[jax.Array]:
  """Launches the TC SMEM counting sort + tile-metadata kernel."""
  offset_smem = pltpu.with_memory_space_constraint(
      jnp.atleast_1d(group_offset).astype(jnp.int32), pltpu.SMEM
  )
  idx_out_type = pltpu.SMEM((cfg.num_rows,), jnp.int32)
  tile_out_types = (
      pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
      pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
      pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
      pltpu.SMEM((1,), jnp.int32),
  )
  mask_len = cfg.num_mask_words + 1 if cfg.use_bitmask else 1
  scratch_types: tuple[Any, ...] = (
      pltpu.SMEM((cfg.size_local_groups + 1,), jnp.int32),
      pltpu.SMEM((mask_len,), jnp.uint32),
      pltpu.SMEM((cfg.size_local_groups + 1,), jnp.int32),
  )

  if prefetch is not None:

    def _prefetched_core(*args: hijax.TransformedRef) -> None:
      _tc_route_core(
          prefetch.topk_smem_ref,
          *args,
          cfg=cfg,
          prefetch_src_ref=prefetch.topk_src_ref,
          prefetch_sem=prefetch.sem,
      )

    gather_idx, scatter_idx, gm_group, gm_offset, gm_rows, num_gm = pl.kernel(
        _prefetched_core,
        mesh=pltpu.TensorCoreMesh(
            axis_name="core", num_cores=cfg.tpu_info.num_cores
        ),
        out_type=(idx_out_type, idx_out_type, *tile_out_types),
        scratch_types=scratch_types,
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=cfg.kernel_name,
    )(offset_smem)
  else:
    topk_smem = pltpu.with_memory_space_constraint(
        topk_indices.reshape(-1).astype(jnp.int32), pltpu.SMEM
    )
    gather_idx, scatter_idx, gm_group, gm_offset, gm_rows, num_gm = pl.kernel(
        functools.partial(_tc_route_core, cfg=cfg),
        mesh=pltpu.TensorCoreMesh(
            axis_name="core", num_cores=cfg.tpu_info.num_cores
        ),
        out_type=(idx_out_type, idx_out_type, *tile_out_types),
        scratch_types=scratch_types,
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=cfg.kernel_name,
    )(topk_smem, offset_smem)

  return RoutingResult(
      gather=arg.RoutingWrapper.create(gather_idx),
      scatter=arg.RoutingWrapper.create(
          scatter_idx, remote_axis=cfg.remote_axis
      ),
      tile_metadata=arg.TileMetadataWrapper.create(
          gm_id_to_group_id=gm_group,
          gm_id_to_m_offset=gm_offset,
          gm_id_to_num_rows=gm_rows,
          num_gm=num_gm,
          num_rows=cfg.num_rows,
          num_global_groups=cfg.num_global_groups,
          size_local_groups=cfg.size_local_groups,
          tile_m=cfg.tile_m,
      ),
  )


def routing_sort_with_prefetch(
    topk_indices: jax.Array,
    *,
    num_global_groups: int,
    size_local_groups: int,
    tile_m: int,
    group_offset: jax.Array | None = None,
    remote_axis: str | None = None,
    plan: RoutePlan | None = None,
    prefetch: RoutePrefetch | None = None,
) -> RoutingResult[jax.Array]:
  """Non-jitted entry point accepting an in-flight `RoutePrefetch` handle."""
  if topk_indices.ndim != 2:
    raise ValueError(
        f"Expected 2D topk_indices (num_tokens, topk), got {topk_indices.shape}"
    )
  num_tokens, topk = topk_indices.shape
  if topk <= 0:
    raise ValueError(f"topk must be positive. Got {topk}.")
  tpu_info = extended_tpu_info.get_extended_tpu_info()
  resolved_plan = ResolvedRoutePlan.create(plan, num_rows=num_tokens * topk)
  cfg = _RouteConfig(
      num_tokens=num_tokens,
      topk=topk,
      num_global_groups=num_global_groups,
      size_local_groups=size_local_groups,
      tile_m=tile_m,
      remote_axis=remote_axis,
      plan=resolved_plan,
      tpu_info=tpu_info,
  )
  if group_offset is None:
    group_offset = jnp.array([0], dtype=jnp.int32)

  match cfg.plan.method:
    case RouteMethod.TC_SMEM:
      return _run_tc_smem_route(
          topk_indices, group_offset, cfg, prefetch=prefetch
      )
    case RouteMethod.XLA:
      if prefetch is not None:
        raise ValueError(
            "RoutePrefetch cannot be passed when routing resolves to XLA."
        )
      return _run_xla_route(topk_indices, cfg)


@jax.jit(
    static_argnames=(
        "num_global_groups",
        "size_local_groups",
        "tile_m",
        "remote_axis",
        "plan",
    )
)
def routing_sort(
    topk_indices: jax.Array,
    *,
    num_global_groups: int,
    size_local_groups: int,
    tile_m: int,
    group_offset: jax.Array | None = None,
    remote_axis: str | None = None,
    plan: RoutePlan | None = None,
) -> RoutingResult[jax.Array]:
  """Sorts top-k expert assignments and builds GMM routing metadata.

  Args:
    topk_indices: Selected global expert indices `[num_tokens, topk]`.
    num_global_groups: Total number of experts across all EP shards.
    size_local_groups: Number of experts owned by this shard.
    tile_m: Row tile size used by the downstream `routing_gmm` call.
    group_offset: Starting global expert index for this shard `[1]`. Defaults to
      `[0]`.
    remote_axis: Optional mesh axis for remote EP scatter.
    plan: Optional execution plan selecting the backend routing method.

  Returns:
    `RoutingResult` holding `gather`, `scatter`, and either `tile_metadata`
    (for kernel-precomputed backends) or `group_sizes` + `row_group` (for XLA).
  """
  return routing_sort_with_prefetch(
      topk_indices,
      num_global_groups=num_global_groups,
      size_local_groups=size_local_groups,
      tile_m=tile_m,
      group_offset=group_offset,
      remote_axis=remote_axis,
      plan=plan,
  )
