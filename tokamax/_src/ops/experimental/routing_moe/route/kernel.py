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
  # Whether TC_SMEM emits gather/scatter indices in SMEM (True) or HBM (False).
  smem_indices: bool | None = None
  # Minimum trailing zero-padded entries on gather/scatter index buffers.
  pad_size: int | None = None
  # Upper bound on routed rows (`num_tokens * topk`) for auto TC_SMEM selection.
  max_tc_rows: int | None = None

  def __post_init__(self) -> None:
    if self.pad_size is not None and self.pad_size < 0:
      raise ValueError(f"pad_size must be non-negative. Got {self.pad_size}.")
    if self.max_tc_rows is not None and self.max_tc_rows <= 0:
      raise ValueError(
          f"max_tc_rows must be positive. Got {self.max_tc_rows}."
      )


def _max_tc_rows(plan: RoutePlan) -> int:
  """Returns the row threshold below which TC_SMEM is selected by default."""
  return 512 if plan.max_tc_rows is None else plan.max_tc_rows


def uses_precomputed_metadata(
    plan: RoutePlan | None, *, num_rows: int
) -> bool:
  """Returns whether `plan` intends to emit pre-computed tile metadata."""
  if plan is None:
    plan = RoutePlan()
  if plan.method is not None:
    return plan.method != RouteMethod.XLA
  return 0 < num_rows <= _max_tc_rows(plan)


def _tc_smem_bytes(
    *,
    num_rows: int,
    buf_len: int,
    size_local_groups: int,
    max_num_gm: int,
) -> int:
  """Estimates SMEM bytes used by the TC_SMEM routing kernel."""
  word = 4
  num_mask_words = pl.cdiv(size_local_groups, 32) + 1
  input_bytes = word * (num_rows + 1)
  index_bytes = 2 * word * buf_len
  tile_table_bytes = word * (3 * max_num_gm + 1)
  hist_bytes = word * (2 * size_local_groups + 1 + num_mask_words)
  return input_bytes + index_bytes + tile_table_bytes + hist_bytes


def _aligned_hbm_len(
    num_rows: int, pad_size: int, align: int
) -> int:
  """Rounds `num_rows + pad_size` up to `align` for 1D SMEM->HBM DMA."""
  return pl.cdiv(max(1, num_rows + pad_size), align) * align


def _resolve_route_method(
    plan: RoutePlan,
    *,
    num_rows: int,
    fits_smem: bool,
    smem_budget_bytes: int,
) -> RouteMethod:
  """Selects the routing backend method and validates SMEM fit."""
  if plan.method is None:
    return (
        RouteMethod.TC_SMEM
        if 0 < num_rows <= _max_tc_rows(plan) and fits_smem
        else RouteMethod.XLA
    )
  if plan.method == RouteMethod.TC_SMEM and num_rows > 0 and not fits_smem:
    raise ValueError(
        f"TC_SMEM routing for {num_rows=} exceeds SMEM budget"
        f" ({smem_budget_bytes} bytes)."
    )
  return plan.method


@dataclass_util.resolves_from(RoutePlan, dropped=("max_tc_rows",))
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResolvedRoutePlan:
  """Plan with None fields from `RoutePlan` resolved by heuristic."""

  method: RouteMethod
  smem_indices: bool
  pad_size: int

  @classmethod
  def create(
      cls,
      plan: RoutePlan | None,
      *,
      metadata_spec: spec_lib.TileMetadataSpec,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Resolves unset plan fields into concrete execution parameters."""
    if plan is None:
      plan = RoutePlan()

    smem_indices = True if plan.smem_indices is None else plan.smem_indices
    pad_size = 0 if plan.pad_size is None else plan.pad_size
    num_rows = metadata_spec.num_rows
    buf_len = (
        num_rows + pad_size
        if smem_indices
        else _aligned_hbm_len(num_rows, pad_size, tpu_info.num_lanes)
    )
    fits_smem = (
        _tc_smem_bytes(
            num_rows=num_rows,
            buf_len=buf_len,
            size_local_groups=metadata_spec.size_local_groups,
            max_num_gm=metadata_spec.max_num_gm,
        )
        <= tpu_info.smem_budget_bytes
    )
    method = _resolve_route_method(
        plan,
        num_rows=num_rows,
        fits_smem=fits_smem,
        smem_budget_bytes=tpu_info.smem_budget_bytes,
    )
    return cls(method=method, smem_indices=smem_indices, pad_size=pad_size)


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
  def actual_pad_size(self) -> int:
    if self.plan.smem_indices:
      return self.plan.pad_size
    buf_len = _aligned_hbm_len(
        self.num_rows, self.plan.pad_size, self.tpu_info.num_lanes
    )
    return buf_len - self.num_rows

  @property
  def buf_len(self) -> int:
    return self.num_rows + self.actual_pad_size

  @property
  def num_mask_words(self) -> int:
    return pl.cdiv(self.size_local_groups, 32)

  @property
  def kernel_name(self) -> str:
    idx_loc = "smem" if self.plan.smem_indices else "hbm"
    return (
        f"routing_sort_tc_{idx_loc}-t{self.num_tokens}-k{self.topk}"
        f"-g{self.size_local_groups}-tm{self.tile_m}"
    )


def _zero_smem(
    ref: hijax.TransformedRef,
    length: int,
    *,
    dtype: jnp.dtype = jnp.dtype(jnp.int32),
) -> None:
  """Zeroes `ref[:length]` in SMEM using an unrolled scalar loop."""
  zero = jnp.asarray(0, dtype=dtype)
  unroll = 16 if length >= 32 else 8
  full_blocks = length // unroll
  if full_blocks > 0:
    def _zero_block(blk_idx: jax.Array, _: None) -> None:
      base = blk_idx * unroll
      for i in range(unroll):
        ref[base + i] = zero

    lax.fori_loop(0, full_blocks, _zero_block, None)
  for idx in range(full_blocks * unroll, length):
    ref[idx] = zero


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
) -> None:
  """Counts rows per local expert and marks active experts in the bitmask."""
  unroll = 8 if num_rows >= 32 else 1
  full_blocks = num_rows // unroll
  limit_u32 = jnp.uint32(size_local_groups)
  sink_slot = jnp.int32(size_local_groups)
  sink_word = jnp.uint32(num_mask_words)
  one_u32 = jnp.uint32(1)
  shift5 = jnp.uint32(5)
  mask31 = jnp.uint32(31)

  def _inc_one(r_idx: jax.Array | int) -> None:
    g = topk_ref[r_idx]
    local_g = g - group_start if is_sharded else g
    local_u32 = local_g.astype(jnp.uint32)
    is_local = local_u32 < limit_u32
    word_idx = jnp.where(
        is_local, jnp.right_shift(local_u32, shift5), sink_word
    )
    bit_pos = jnp.bitwise_and(local_u32, mask31)
    slot = jnp.where(is_local, local_g, sink_slot)
    counts_ref[slot] = counts_ref[slot] + jnp.int32(1)
    active_mask_ref[word_idx] = jnp.bitwise_or(
        active_mask_ref[word_idx], jnp.left_shift(one_u32, bit_pos)
    )

  if full_blocks > 0:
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
  def _single_tile() -> jax.Array:
    gm_group_ref[num_gm] = local_g
    gm_offset_ref[num_gm] = row_offset
    gm_rows_ref[num_gm] = count
    return num_gm + jnp.int32(1)

  def _multi_tile() -> jax.Array:
    end = row_offset + count
    num_tiles = lax.div(
        (count + (tile_m - 1)).astype(jnp.uint32), jnp.uint32(tile_m)
    ).astype(jnp.int32)
    next_num_gm = num_gm + num_tiles

    def _write_tile(gm_id: jax.Array, offset: jax.Array) -> jax.Array:
      rows = jnp.minimum(end - offset, tile_m)
      gm_group_ref[gm_id] = local_g
      gm_offset_ref[gm_id] = offset
      gm_rows_ref[gm_id] = rows
      return offset + rows

    lax.fori_loop(num_gm, next_num_gm, _write_tile, row_offset)
    return next_num_gm

  return lax.cond(count <= tile_m, _single_tile, _multi_tile)


def _prefix_and_build_tiles(
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    num_gm_ref: hijax.TransformedRef,
    *,
    num_mask_words: int,
    tile_m: int,
    max_num_gm: int,
) -> jax.Array:
  """Iterates active experts via 32-bit bitmask to build prefix and tiles."""
  sink = max_num_gm - 1
  gm_group_ref[sink] = jnp.int32(0)
  gm_offset_ref[sink] = jnp.int32(0)
  gm_rows_ref[sink] = jnp.int32(0)

  def _word_body(
      word_idx: jax.Array, state: tuple[jax.Array, jax.Array]
  ) -> tuple[jax.Array, jax.Array]:
    row_offset, num_gm = state
    mask = active_mask_ref[word_idx]
    base_g = jnp.left_shift(word_idx, jnp.int32(5))

    def _step(
        inner: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      cur_mask, cur_off, cur_gm = inner
      lowest_bit = jnp.bitwise_and(cur_mask, jnp.uint32(0) - cur_mask)
      bit_idx = (jnp.uint32(31) - lax.clz(lowest_bit)).astype(jnp.int32)
      local_g = base_g + bit_idx
      count = counts_ref[local_g]
      write_ptr_ref[local_g] = cur_off
      next_gm = _emit_group_tiles(
          local_g,
          cur_off,
          count,
          cur_gm,
          gm_group_ref=gm_group_ref,
          gm_offset_ref=gm_offset_ref,
          gm_rows_ref=gm_rows_ref,
          tile_m=tile_m,
      )
      next_mask = jnp.bitwise_and(cur_mask, cur_mask - jnp.uint32(1))
      return next_mask, cur_off + count, next_gm

    _, next_off, next_gm = lax.while_loop(
        lambda inner: inner[0] != jnp.uint32(0),
        _step,
        (mask, row_offset, num_gm),
    )
    return next_off, next_gm

  total_local_rows, num_gm = lax.fori_loop(
      0, num_mask_words, _word_body, (jnp.int32(0), jnp.int32(0))
  )
  num_gm_ref[0] = num_gm
  return total_local_rows


def _zero_index_tail(
    gather_ref: hijax.TransformedRef,
    scatter_ref: hijax.TransformedRef,
    num_local_rows: jax.Array,
    *,
    tail_count: int,
    buf_len: int,
) -> None:
  """Zeroes trailing entries after `num_local_rows` for safe dead-row reads."""
  end = jnp.minimum(num_local_rows + tail_count, buf_len)

  def _body(idx: jax.Array, _: None) -> None:
    gather_ref[idx] = jnp.int32(0)
    scatter_ref[idx] = jnp.int32(0)

  lax.fori_loop(num_local_rows, end, _body, None)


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
    is_sharded: bool,
) -> None:
  """Scatters token and flat row indices into per-expert sorted positions."""
  limit_u32 = jnp.uint32(size_local_groups)

  def _scatter_one(token_idx: jax.Array, r_idx: jax.Array) -> None:
    g = topk_ref[r_idx]
    local_g = g - group_start if is_sharded else g

    def _write() -> None:
      dst = write_ptr_ref[local_g]
      write_ptr_ref[local_g] = dst + jnp.int32(1)
      gather_ref[dst] = token_idx
      scatter_ref[dst] = r_idx

    pl.when(local_g.astype(jnp.uint32) < limit_u32)(_write)

  def _token_body(token_idx: jax.Array, _: None) -> None:
    base_r = token_idx * topk
    if topk <= 16:
      for k in range(topk):
        _scatter_one(token_idx, base_r + k)
    else:
      lax.fori_loop(
          0, topk, lambda k, _: _scatter_one(token_idx, base_r + k), None
      )

  lax.fori_loop(0, num_tokens, _token_body, None)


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
) -> None:
  """Executes counting sort and tile-metadata generation in SMEM."""
  group_start = group_offset_ref[0]
  _zero_smem(counts_ref, cfg.size_local_groups + 1)
  _zero_smem(
      active_mask_ref, cfg.num_mask_words + 1, dtype=jnp.dtype(jnp.uint32)
  )
  _count_local_experts(
      topk_ref,
      counts_ref,
      active_mask_ref,
      group_start,
      num_rows=cfg.num_rows,
      size_local_groups=cfg.size_local_groups,
      num_mask_words=cfg.num_mask_words,
      is_sharded=cfg.is_sharded,
  )
  num_local_rows = _prefix_and_build_tiles(
      counts_ref,
      active_mask_ref,
      write_ptr_ref,
      gm_group_ref,
      gm_offset_ref,
      gm_rows_ref,
      num_gm_ref,
      num_mask_words=cfg.num_mask_words,
      tile_m=cfg.tile_m,
      max_num_gm=cfg.max_num_gm,
  )
  tail_count = max(cfg.tile_m, cfg.actual_pad_size)
  _zero_index_tail(
      gather_smem_ref,
      scatter_smem_ref,
      num_local_rows,
      tail_count=tail_count,
      buf_len=cfg.buf_len,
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
      is_sharded=cfg.is_sharded,
  )


def _tc_route_hbm_kernel(
    topk_ref: hijax.TransformedRef,
    group_offset_ref: hijax.TransformedRef,
    gather_hbm_ref: hijax.TransformedRef,
    scatter_hbm_ref: hijax.TransformedRef,
    gm_group_ref: hijax.TransformedRef,
    gm_offset_ref: hijax.TransformedRef,
    gm_rows_ref: hijax.TransformedRef,
    num_gm_ref: hijax.TransformedRef,
    counts_ref: hijax.TransformedRef,
    active_mask_ref: hijax.TransformedRef,
    write_ptr_ref: hijax.TransformedRef,
    gather_smem_ref: hijax.TransformedRef,
    scatter_smem_ref: hijax.TransformedRef,
    *,
    cfg: _RouteConfig,
) -> None:
  """TC kernel writing tile tables to SMEM and padded indices to HBM."""
  _tc_route_core(
      topk_ref,
      group_offset_ref,
      gather_smem_ref,
      scatter_smem_ref,
      gm_group_ref,
      gm_offset_ref,
      gm_rows_ref,
      num_gm_ref,
      counts_ref,
      active_mask_ref,
      write_ptr_ref,
      cfg=cfg,
  )
  def _copy_to_hbm() -> None:
    pltpu.sync_copy(gather_smem_ref, gather_hbm_ref)
    pltpu.sync_copy(scatter_smem_ref, scatter_hbm_ref)

  if cfg.tpu_info.num_cores == 1:
    _copy_to_hbm()
  else:
    pl.when(lax.axis_index("core") == 0)(_copy_to_hbm)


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


def _run_empty_tc_route(cfg: _RouteConfig) -> RoutingResult[jax.Array]:
  """Returns empty pre-computed routing outputs without launching a kernel."""
  pad = cfg.actual_pad_size
  zeros_idx = jnp.zeros((pad,), dtype=jnp.int32)
  zeros_gm = jnp.zeros((cfg.max_num_gm,), dtype=jnp.int32)
  tile_meta = arg.TileMetadataWrapper.create(
      gm_id_to_group_id=zeros_gm,
      gm_id_to_m_offset=zeros_gm,
      gm_id_to_num_rows=zeros_gm,
      num_gm=jnp.zeros((1,), dtype=jnp.int32),
      num_rows=cfg.num_rows,
      num_global_groups=cfg.num_global_groups,
      size_local_groups=cfg.size_local_groups,
      tile_m=cfg.tile_m,
  )
  return RoutingResult(
      gather=arg.RoutingWrapper.create(zeros_idx, pad_size=pad),
      scatter=arg.RoutingWrapper.create(
          zeros_idx, remote_axis=cfg.remote_axis, pad_size=pad
      ),
      tile_metadata=tile_meta,
  )


def _run_tc_smem_route(
    topk_indices: jax.Array,
    group_offset: jax.Array,
    cfg: _RouteConfig,
) -> RoutingResult[jax.Array]:
  """Launches the TC SMEM counting sort + tile-metadata kernel."""
  if cfg.num_rows == 0:
    return _run_empty_tc_route(cfg)

  topk_smem = pltpu.with_memory_space_constraint(
      topk_indices.reshape(-1).astype(jnp.int32), pltpu.SMEM
  )
  offset_smem = pltpu.with_memory_space_constraint(
      jnp.atleast_1d(group_offset).astype(jnp.int32), pltpu.SMEM
  )
  tile_out_types = (
      pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
      pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
      pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
      pltpu.SMEM((1,), jnp.int32),
  )
  base_scratches: tuple[Any, ...] = (
      pltpu.SMEM((cfg.size_local_groups + 1,), jnp.int32),
      pltpu.SMEM((cfg.num_mask_words + 1,), jnp.uint32),
      pltpu.SMEM((cfg.size_local_groups,), jnp.int32),
  )

  if cfg.plan.smem_indices:
    idx_out_type = pltpu.SMEM((cfg.buf_len,), jnp.int32)
    kernel_fn = functools.partial(_tc_route_core, cfg=cfg)
    scratch_types = base_scratches
  else:
    idx_out_type = pltpu.HBM((cfg.buf_len,), jnp.int32)
    kernel_fn = functools.partial(_tc_route_hbm_kernel, cfg=cfg)
    idx_scratch = pltpu.SMEM((cfg.buf_len,), jnp.int32)
    scratch_types = (*base_scratches, idx_scratch, idx_scratch)

  gather_idx, scatter_idx, gm_group, gm_offset, gm_rows, num_gm = pl.kernel(
      kernel_fn,
      mesh=pltpu.TensorCoreMesh(
          axis_name="core", num_cores=cfg.tpu_info.num_cores
      ),
      out_type=(idx_out_type, idx_out_type, *tile_out_types),
      scratch_types=scratch_types,
      compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
      name=cfg.kernel_name,
  )(topk_smem, offset_smem)

  pad = cfg.actual_pad_size
  return RoutingResult(
      gather=arg.RoutingWrapper.create(gather_idx, pad_size=pad),
      scatter=arg.RoutingWrapper.create(
          scatter_idx, remote_axis=cfg.remote_axis, pad_size=pad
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
    group_offset: Starting global expert index for this shard `[1]`. Defaults
      to `[0]`.
    remote_axis: Optional mesh axis for remote EP scatter.
    plan: Optional execution plan selecting backend method and index placement.

  Returns:
    `RoutingResult` holding `gather`, `scatter`, and either `tile_metadata`
    (for kernel-precomputed backends) or `group_sizes` + `row_group` (for XLA).
  """
  if topk_indices.ndim != 2:
    raise ValueError(
        f"Expected 2D topk_indices (num_tokens, topk), got {topk_indices.shape}"
    )
  num_tokens, topk = topk_indices.shape
  if topk <= 0:
    raise ValueError(f"topk must be positive. Got {topk}.")
  metadata_spec = spec_lib.TileMetadataSpec(
      num_rows=num_tokens * topk,
      num_global_groups=num_global_groups,
      size_local_groups=size_local_groups,
      tile_m=tile_m,
  )
  tpu_info = extended_tpu_info.ExtendedTpuInfo.current()
  resolved_plan = ResolvedRoutePlan.create(
      plan, metadata_spec=metadata_spec, tpu_info=tpu_info
  )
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
      return _run_tc_smem_route(topk_indices, group_offset, cfg)
    case RouteMethod.XLA:
      return _run_xla_route(topk_indices, cfg)
