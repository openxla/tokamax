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
"""Module that encapsulates metadata used for DMA and scheduling."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools

import jax
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.gmm import config


def _searchsorted_left(
    sorted_ref: hijax.TransformedRef, size: int, target: jax.Array
) -> jax.Array:
  """Returns the first index in `[0, size]` with `sorted_ref[i] >= target`."""
  assert size > 0
  # Unrolled scalar SMEM bit-stepping avoids loading `sorted_ref` into VREGs
  # (as `jnp.searchsorted` would) or emitting a scalar `while_loop`.
  lo = jnp.int32(0)
  for bit in range(size.bit_length() - 1, -1, -1):
    probe = lo + (1 << bit)
    idx = jnp.minimum(probe, size) - 1
    lo = jnp.where(
        jnp.logical_and(probe <= size, sorted_ref[idx] < target),
        probe,
        lo,
    )
  return lo


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataInputs[T]:
  """Inputs required to calculate tile metadata."""

  group_sizes: T
  group_offset: T
  row_group: T | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef[T]:
  """Stores per-tile SMEM metadata used for routing and pipeline scheduling."""

  gm_id_to_group_id: T
  gm_id_to_m_offset: T
  gm_id_to_num_rows: T
  num_gm: T
  cfg: config.RoutingGmmConfig = dataclasses.field(metadata=dict(static=True))

  @classmethod
  def create_smem_types(
      cls, cfg: config.RoutingGmmConfig
  ) -> MetadataRef[pl.MemoryRef]:
    """Creates SMEM output specs for the tile metadata tables."""
    return cls(
        gm_id_to_group_id=pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
        gm_id_to_m_offset=pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
        gm_id_to_num_rows=pltpu.SMEM((cfg.max_num_gm,), jnp.int32),
        num_gm=pltpu.SMEM((1,), jnp.int32),
        cfg=cfg,
    )

  @property
  def sink_gm_id(self) -> int:
    return self.cfg.sink_gm_id

  @property
  def num_steps(self: MetadataRef[hijax.TransformedRef]) -> jax.Array:
    return self.cfg.num_n * self.num_gm[0]

  def step(
      self: MetadataRef[hijax.TransformedRef],
      n_id: jax.Array | int,
      gm_id: jax.Array | int,
      k2_id: jax.Array | int,
      k1_id: jax.Array | int,
  ) -> jax.Array:
    """Convert (n, gm, k2, k1) grid into a linear grid over (n, gm)."""
    # TODO: Fold k into the step once num_k > 1 is supported.
    del k2_id, k1_id
    return n_id * self.num_gm[0] + gm_id

  def slot(
      self: MetadataRef[hijax.TransformedRef],
      n_id: jax.Array | int,
      gm_id: jax.Array | int,
      k2_id: jax.Array | int,
      k1_id: jax.Array | int,
      buffer_count: int,
  ) -> jax.Array:
    """Returns the buffer slot index for the given grid coordinates."""
    # Because gm_id is used for lookahead/lookback, the smallest possible
    # value is -buffer_count. To protect against uint underflow, we add
    # buffer_count first to ensure slot indexing is always correct.
    step = self.step(n_id, gm_id + buffer_count, k2_id, k1_id)
    return lax.rem(step.astype(jnp.uint32), jnp.uint32(buffer_count))

  def resolve(
      self: MetadataRef[hijax.TransformedRef],
      n_id: jax.Array | int,
      gm_id: jax.Array | int,
      k2_id: jax.Array | int,
      k1_id: jax.Array | int,
      dtype: jax.typing.DTypeLike = jnp.int32,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Maps a possibly out-of-range (n, gm, k2, k1) to in-range or the sink."""
    step = self.step(n_id, gm_id, k2_id, k1_id)
    valid = jnp.logical_and(0 <= step, step < self.num_steps)
    # TODO: Add equivalent logic for K tiling when the feature lands.
    if self.cfg.num_n > 1:
      # Because of truncated division, if signed integer is used, compiler
      # introduces various additional costly instructions to ensure division
      # returns correct number. This can be avoided if unsigned integer is used.
      num_gm_u32 = self.num_gm[0].astype(jnp.uint32)
      step_u32 = step.astype(jnp.uint32)
      # Even if step_u32 is negative and returns incorrect n_id, it will not
      # cause any issues as it means the step is invalid and issue no-op DMA.
      n_id = lax.div(step_u32, num_gm_u32)
      # Even if step_u32 is negative and returns incorrect gm_id, they will be
      # clamped into sink value anyway.
      gm_id = lax.rem(step_u32, num_gm_u32)
    gm_id = jnp.where(valid, gm_id, self.sink_gm_id)
    return (
        jnp.asarray(n_id, dtype),
        jnp.asarray(gm_id, dtype),
        jnp.asarray(k2_id, dtype),
        jnp.asarray(k1_id, dtype),
    )


def _write_single_tile(
    gm_id: jax.Array,
    local_group_id: jax.Array,
    offset: jax.Array,
    num_rows: jax.Array,
    *,
    metadata_ref: MetadataRef[hijax.TransformedRef],
) -> None:
  """Writes one tile entry into the SMEM metadata tables."""
  metadata_ref.gm_id_to_group_id[gm_id] = local_group_id
  metadata_ref.gm_id_to_m_offset[gm_id] = offset
  metadata_ref.gm_id_to_num_rows[gm_id] = num_rows


@jax.named_scope("write_tile")
def _write_tile(
    gm_id: jax.Array,
    offset: jax.Array,
    *,
    metadata_ref: MetadataRef[hijax.TransformedRef],
    local_group_id: jax.Array,
    end: jax.Array,
) -> jax.Array:
  """Writes metadata for one tile and returns the next row offset."""
  num_rows = jnp.minimum(end - offset, metadata_ref.cfg.plan.tile_m)
  _write_single_tile(
      gm_id, local_group_id, offset, num_rows, metadata_ref=metadata_ref
  )
  return offset + num_rows


@jax.named_scope("write_group")
def _write_group(
    group_id: jax.Array,
    start: jax.Array,
    count: jax.Array,
    num_gm: jax.Array,
    *,
    metadata_ref: MetadataRef[hijax.TransformedRef],
    group_start: jax.Array,
) -> jax.Array:
  """Writes all tiles of one group and returns the next tile index."""
  tile_m = metadata_ref.cfg.plan.tile_m
  end = start + count
  next_num_gm = num_gm + pl.cdiv(count, tile_m)
  local_group_id = group_id - group_start
  # Write the first tile unconditionally so single-tile groups skip the loop.
  # When count == 0, next_num_gm == num_gm so a later group overwrites the slot
  # (and sink_gm_id is zeroed after the walk).
  _write_single_tile(
      num_gm,
      local_group_id,
      start,
      jnp.minimum(count, tile_m),
      metadata_ref=metadata_ref,
  )
  lax.fori_loop(
      num_gm + 1,
      next_num_gm,
      functools.partial(
          _write_tile,
          metadata_ref=metadata_ref,
          local_group_id=local_group_id,
          end=end,
      ),
      start + tile_m,
  )
  return next_num_gm


def _tree_sum(vals: Sequence[jax.Array]) -> jax.Array:
  """Sums `vals` pairwise to shorten the scalar dependency chain."""
  if len(vals) == 1:
    return vals[0]
  mid = len(vals) // 2
  return _tree_sum(vals[:mid]) + _tree_sum(vals[mid:])


def _sum_prefix_chunk(
    chunk_idx: jax.Array,
    acc: jax.Array,
    *,
    group_sizes: hijax.TransformedRef,
    unroll: int,
) -> jax.Array:
  """Adds one `unroll`-wide chunk of `group_sizes` to `acc`."""
  base = chunk_idx * unroll
  vals = [group_sizes[base + i] for i in range(unroll)]
  return acc + _tree_sum(vals)


def _sum_prefix(
    group_sizes: hijax.TransformedRef,
    count: jax.Array,
    *,
    unroll: int,
) -> jax.Array:
  """Sums `group_sizes[:count]` with unrolled scalar loads."""
  num_chunks = lax.div(count.astype(jnp.uint32), jnp.uint32(unroll)).astype(
      jnp.int32
  )
  main_end = num_chunks * unroll
  acc = lax.fori_loop(
      0,
      num_chunks,
      functools.partial(
          _sum_prefix_chunk, group_sizes=group_sizes, unroll=unroll
      ),
      jnp.int32(0),
  )
  return lax.fori_loop(
      main_end, count, lambda idx, total: total + group_sizes[idx], acc
  )


def _write_single_tile_chunk(
    row: jax.Array,
    num_gm: jax.Array,
    *,
    local_base: jax.Array,
    counts: Sequence[jax.Array],
    metadata_ref: MetadataRef[hijax.TransformedRef],
) -> tuple[jax.Array, jax.Array]:
  """Writes one chunk where every group fits in at most one tile."""
  for i, count in enumerate(counts):
    _write_single_tile(
        num_gm, local_base + i, row, count, metadata_ref=metadata_ref
    )
    num_gm = num_gm + (count > 0).astype(jnp.int32)
    row = row + count
  return row, num_gm


def _write_group_step(
    i: jax.Array,
    state: tuple[jax.Array, jax.Array],
    *,
    base: jax.Array,
    group_sizes: hijax.TransformedRef,
    metadata_ref: MetadataRef[hijax.TransformedRef],
    group_start: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Writes all tiles of group `base + i` and advances `(row, num_gm)`."""
  row, num_gm = state
  group_id = base + i
  count = group_sizes[group_id]
  num_gm = _write_group(
      group_id,
      row,
      count,
      num_gm,
      metadata_ref=metadata_ref,
      group_start=group_start,
  )
  return row + count, num_gm


def _write_group_chunk(
    chunk_idx: jax.Array,
    state: tuple[jax.Array, jax.Array],
    *,
    group_sizes: hijax.TransformedRef,
    metadata_ref: MetadataRef[hijax.TransformedRef],
    group_start: jax.Array,
    unroll: int,
) -> tuple[jax.Array, jax.Array]:
  """Walks `unroll` consecutive local groups."""
  row, num_gm = state
  local_base = chunk_idx * unroll
  base = group_start + local_base
  counts = tuple(group_sizes[base + i] for i in range(unroll))
  max_count = functools.reduce(jnp.maximum, counts)
  return lax.cond(
      max_count <= metadata_ref.cfg.plan.tile_m,
      functools.partial(
          _write_single_tile_chunk,
          row,
          num_gm,
          local_base=local_base,
          counts=counts,
          metadata_ref=metadata_ref,
      ),
      functools.partial(
          lax.fori_loop,
          0,
          unroll,
          functools.partial(
              _write_group_step,
              base=base,
              group_sizes=group_sizes,
              metadata_ref=metadata_ref,
              group_start=group_start,
          ),
          (row, num_gm),
      ),
  )


def _walk_all_groups(
    metadata_in: MetadataInputs[hijax.TransformedRef],
    metadata_ref: MetadataRef[hijax.TransformedRef],
    group_start: jax.Array,
    group_end: jax.Array,
) -> jax.Array:
  """Walks every local group in order; empty groups write no tiles."""
  del group_end
  cfg = metadata_ref.cfg
  # Empirical scalar unroll factors: 8-way prefix sum overlaps independent SMEM
  # loads; 4-way group walk keeps scalar register spills low.
  prefix_sum_unroll = 8
  group_walk_unroll = 4
  row = jnp.int32(0)
  if cfg.spec.size_local_groups < cfg.spec.num_global_groups:
    row = _sum_prefix(
        metadata_in.group_sizes, group_start, unroll=prefix_sum_unroll
    )

  num_gm = jnp.int32(0)
  num_chunks = cfg.spec.size_local_groups // group_walk_unroll
  if num_chunks > 0:
    row, num_gm = lax.fori_loop(
        0,
        num_chunks,
        functools.partial(
            _write_group_chunk,
            group_sizes=metadata_in.group_sizes,
            metadata_ref=metadata_ref,
            group_start=group_start,
            unroll=group_walk_unroll,
        ),
        (row, num_gm),
    )

  for local_group in range(
      num_chunks * group_walk_unroll, cfg.spec.size_local_groups
  ):
    group_id = group_start + local_group
    count = metadata_in.group_sizes[group_id]
    num_gm = _write_group(
        group_id,
        row,
        count,
        num_gm,
        metadata_ref=metadata_ref,
        group_start=group_start,
    )
    row = row + count
  return num_gm


def _walk_live_groups(
    metadata_in: MetadataInputs[hijax.TransformedRef],
    metadata_ref: MetadataRef[hijax.TransformedRef],
    group_start: jax.Array,
    group_end: jax.Array,
) -> jax.Array:
  """Walks only the local groups that have at least one routed row."""
  cfg = metadata_ref.cfg
  row_group = metadata_in.row_group
  size_out_m = cfg.spec.size_out_m
  assert row_group is not None and size_out_m > 0

  def group_at(row_idx: jax.Array) -> jax.Array:
    return row_group[jnp.minimum(row_idx, size_out_m - 1)]

  row = jnp.int32(0)
  if cfg.spec.size_local_groups < cfg.spec.num_global_groups:
    row = _searchsorted_left(row_group, size_out_m, group_start)

  def cond_fn(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
    row_idx, group_id, _ = state
    return jnp.logical_and(row_idx < size_out_m, group_id < group_end)

  def body_fn(
      state: tuple[jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    row_idx, group_id, num_gm = state
    count = metadata_in.group_sizes[group_id]
    next_num_gm = _write_group(
        group_id,
        row_idx,
        count,
        num_gm,
        metadata_ref=metadata_ref,
        group_start=group_start,
    )
    next_row = row_idx + count
    return (next_row, group_at(next_row), next_num_gm)

  _, _, num_gm = lax.while_loop(
      cond_fn, body_fn, (row, group_at(row), jnp.int32(0))
  )
  return num_gm


def _fill_metadata_kernel(
    metadata_in_ref: MetadataInputs[hijax.TransformedRef],
    metadata_ref: MetadataRef[hijax.TransformedRef],
) -> None:
  """Fills per-tile SMEM metadata tables from sorted group counts."""
  # Unlike GMM v2, issuing one DMA per row avoids sublane alignment issues from
  # shared chunks or non-zero starting offsets.
  group_start = metadata_in_ref.group_offset[0]
  group_end = group_start + metadata_ref.cfg.spec.size_local_groups
  sink_gm_id = metadata_ref.sink_gm_id
  walk_fn = (
      _walk_live_groups
      if metadata_ref.cfg.plan.live_group_walk
      else _walk_all_groups
  )
  metadata_ref.num_gm[0] = walk_fn(
      metadata_in_ref, metadata_ref, group_start, group_end
  )
  # Zero the sentinel after the walk since speculative writes for empty groups
  # may land on sink_gm_id when num_gm reaches sink_gm_id.
  metadata_ref.gm_id_to_group_id[sink_gm_id] = 0
  metadata_ref.gm_id_to_m_offset[sink_gm_id] = 0
  metadata_ref.gm_id_to_num_rows[sink_gm_id] = 0


def _prepare_metadata_inputs(
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    cfg: config.RoutingGmmConfig,
    *,
    row_group: jax.Array | None = None,
) -> MetadataInputs[jax.Array]:
  """Normalizes metadata inputs and binds SMEM memory space constraints."""
  if group_offset is None:
    group_offset = jnp.array([0], dtype=jnp.int32)
  else:
    group_offset = jnp.atleast_1d(group_offset).astype(jnp.int32)
  row_group_i32 = None
  if cfg.plan.live_group_walk:
    if row_group is None:
      raise ValueError("live_group_walk=True requires row_group.")
    row_group_i32 = row_group.astype(jnp.int32)
  metadata_in = MetadataInputs(
      group_sizes=group_sizes.astype(jnp.int32),
      group_offset=group_offset,
      row_group=row_group_i32,
  )
  return jax.tree.map(
      lambda x: pltpu.with_memory_space_constraint(x, pltpu.SMEM), metadata_in
  )


@jax.named_scope("compute_metadata")
def compute_metadata(
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    cfg: config.RoutingGmmConfig,
    *,
    row_group: jax.Array | None = None,
) -> MetadataRef[jax.Array]:
  """Computes per-tile SMEM metadata in a standalone helper kernel."""
  metadata_in = _prepare_metadata_inputs(
      group_sizes, group_offset, cfg, row_group=row_group
  )
  # XLA can stage 1-element SMEM inputs through one VMEM register tile on the
  # stack (e.g. num_experts=1 on TPU v6e). Cap scoped VMEM to one int32 VREG
  # tile per input instead of Mosaic's default so live VMEM buffers (such as
  # prefetched_x) stay resident across this helper.
  vreg_bytes = (
      cfg.tpu_info.num_sublanes
      * cfg.tpu_info.num_lanes
      * jnp.dtype(jnp.int32).itemsize
  )
  vmem_limit_bytes = len(jax.tree.leaves(metadata_in)) * vreg_bytes
  return pl.kernel(
      _fill_metadata_kernel,
      mesh=pltpu.TensorCoreMesh(
          axis_name="core", num_cores=cfg.tpu_info.num_cores
      ),
      out_type=MetadataRef.create_smem_types(cfg),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      name=cfg.metadata_kernel_name,
  )(metadata_in)
