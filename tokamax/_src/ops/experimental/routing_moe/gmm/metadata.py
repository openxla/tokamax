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
  metadata_ref.gm_id_to_group_id[gm_id] = local_group_id
  metadata_ref.gm_id_to_m_offset[gm_id] = offset
  metadata_ref.gm_id_to_num_rows[gm_id] = num_rows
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
  end = start + count
  next_num_gm = num_gm + pl.cdiv(count, metadata_ref.cfg.plan.tile_m)
  local_group_id = group_id - group_start
  lax.fori_loop(
      num_gm,
      next_num_gm,
      functools.partial(
          _write_tile,
          metadata_ref=metadata_ref,
          local_group_id=local_group_id,
          end=end,
      ),
      start,
  )
  return next_num_gm


def _walk_all_groups(
    metadata_in: MetadataInputs[hijax.TransformedRef],
    metadata_ref: MetadataRef[hijax.TransformedRef],
    group_start: jax.Array,
    group_end: jax.Array,
) -> jax.Array:
  """Walks every local group in order; empty groups write no tiles."""
  cfg = metadata_ref.cfg
  init_row = jnp.int32(0)
  if cfg.spec.size_local_groups < cfg.spec.num_global_groups:
    init_row = lax.fori_loop(
        0,
        group_start,
        lambda g, acc: acc + metadata_in.group_sizes[g],
        init_row,
    )

  def step_fn(
      group_id: jax.Array, state: tuple[jax.Array, jax.Array]
  ) -> tuple[jax.Array, jax.Array]:
    row, num_gm = state
    count = metadata_in.group_sizes[group_id]
    next_num_gm = _write_group(
        group_id,
        row,
        count,
        num_gm,
        metadata_ref=metadata_ref,
        group_start=group_start,
    )
    return row + count, next_num_gm

  _, num_gm = lax.fori_loop(
      group_start, group_end, step_fn, (init_row, jnp.int32(0))
  )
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
  metadata_ref.gm_id_to_group_id[sink_gm_id] = 0
  metadata_ref.gm_id_to_m_offset[sink_gm_id] = 0
  metadata_ref.gm_id_to_num_rows[sink_gm_id] = 0

  walk_fn = (
      _walk_live_groups
      if metadata_ref.cfg.plan.live_group_walk
      else _walk_all_groups
  )
  metadata_ref.num_gm[0] = walk_fn(
      metadata_in_ref, metadata_ref, group_start, group_end
  )


def _normalize_metadata_inputs(
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    cfg: config.RoutingGmmConfig,
    *,
    row_group: jax.Array | None = None,
) -> MetadataInputs[jax.Array]:
  """Normalizes metadata inputs to int32 and validates `row_group`."""
  if group_offset is None:
    group_offset = jnp.array([0], dtype=jnp.int32)
  else:
    group_offset = jnp.atleast_1d(group_offset).astype(jnp.int32)
  row_group_i32 = None
  if cfg.plan.live_group_walk:
    if row_group is None:
      raise ValueError("live_group_walk=True requires row_group.")
    row_group_i32 = row_group.astype(jnp.int32)
  return MetadataInputs(
      group_sizes=group_sizes.astype(jnp.int32),
      group_offset=group_offset,
      row_group=row_group_i32,
  )


def _metadata_vmem_limit_bytes(
    metadata_in: MetadataInputs[jax.Array],
    cfg: config.RoutingGmmConfig,
) -> int:
  """Caps scoped VMEM to one int32 VREG tile per metadata input."""
  # XLA can place 1-element inputs in kNone (S(6)) and stage them through one
  # scoped VMEM register tile (e.g. num_experts=1 on TPU v6e). Cap scoped VMEM
  # instead of using Mosaic's default so live VMEM buffers stay resident across
  # this helper.
  vreg_bytes = (
      cfg.tpu_info.num_sublanes
      * cfg.tpu_info.num_lanes
      * jnp.dtype(jnp.int32).itemsize
  )
  return len(jax.tree.leaves(metadata_in)) * vreg_bytes


def _prepare_metadata_inputs(
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    cfg: config.RoutingGmmConfig,
    *,
    row_group: jax.Array | None = None,
) -> MetadataInputs[jax.Array]:
  """Normalizes metadata inputs and binds SMEM memory space constraints."""
  metadata_in = _normalize_metadata_inputs(
      group_sizes, group_offset, cfg, row_group=row_group
  )
  return jax.tree.map(
      lambda x: pltpu.with_memory_space_constraint(x, pltpu.SMEM), metadata_in
  )


def _fill_metadata_with_x_prefetch_kernel(
    # Inputs (`group_sizes`/`row_group` in VMEM, `group_offset` in SMEM).
    metadata_in_ref: MetadataInputs[hijax.TransformedRef],
    x_hbm_ref: hijax.TransformedRef,
    # Outputs.
    metadata_ref: MetadataRef[hijax.TransformedRef],
    x_vmem_ref: hijax.TransformedRef,
    # Scratch.
    group_sizes_smem_ref: hijax.TransformedRef,
    row_group_smem_ref: hijax.TransformedRef | None,
    x_dma_sem: hijax.TransformedRef,
    group_sizes_sem: hijax.TransformedRef,
    row_group_sem: hijax.TransformedRef | None,
) -> None:
  """Overlaps `x` HBM->VMEM prefetch with VMEM->SMEM staging and walk."""
  x_copy = pltpu.make_async_copy(x_hbm_ref, x_vmem_ref, x_dma_sem)
  x_copy.start()
  group_sizes_copy = pltpu.make_async_copy(
      metadata_in_ref.group_sizes, group_sizes_smem_ref, group_sizes_sem
  )
  group_sizes_copy.start()
  row_group_copy = None
  if metadata_in_ref.row_group is not None:
    assert row_group_smem_ref is not None and row_group_sem is not None
    row_group_copy = pltpu.make_async_copy(
        metadata_in_ref.row_group, row_group_smem_ref, row_group_sem
    )
    row_group_copy.start()
  group_sizes_copy.wait()
  if row_group_copy is not None:
    row_group_copy.wait()
  smem_in = MetadataInputs(
      group_sizes=group_sizes_smem_ref,
      group_offset=metadata_in_ref.group_offset,
      row_group=row_group_smem_ref,
  )
  _fill_metadata_kernel(smem_in, metadata_ref)
  x_copy.wait()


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
  vmem_limit_bytes = _metadata_vmem_limit_bytes(metadata_in, cfg)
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


def _prepare_prefetch_x_inputs_and_scratch(
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    cfg: config.RoutingGmmConfig,
    *,
    row_group: jax.Array | None = None,
) -> tuple[MetadataInputs[jax.Array], MetadataInputs[pl.MemoryRef | None]]:
  """Prepares VMEM/SMEM inputs and SMEM scratch specs for x-prefetching."""
  raw_in = _normalize_metadata_inputs(
      group_sizes, group_offset, cfg, row_group=row_group
  )
  # Keep `group_sizes` and `row_group` in VMEM so their VMEM->SMEM staging
  # runs concurrently with the `x_data` HBM->VMEM DMA instead of blocking it
  # in Mosaic's prologue.
  row_group_vmem = (
      None
      if raw_in.row_group is None
      else pltpu.with_memory_space_constraint(raw_in.row_group, pltpu.VMEM)
  )
  metadata_in = MetadataInputs(
      group_sizes=pltpu.with_memory_space_constraint(
          raw_in.group_sizes, pltpu.VMEM
      ),
      group_offset=pltpu.with_memory_space_constraint(
          raw_in.group_offset, pltpu.SMEM
      ),
      row_group=row_group_vmem,
  )
  smem_scratch = MetadataInputs(
      group_sizes=pltpu.SMEM(
          metadata_in.group_sizes.shape, metadata_in.group_sizes.dtype
      ),
      group_offset=None,
      row_group=(
          None
          if row_group_vmem is None
          else pltpu.SMEM(row_group_vmem.shape, row_group_vmem.dtype)
      ),
  )
  return metadata_in, smem_scratch


@jax.named_scope("compute_metadata")
def compute_metadata_and_prefetch_x(
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    x_data: jax.Array,
    cfg: config.RoutingGmmConfig,
    *,
    row_group: jax.Array | None = None,
) -> tuple[MetadataRef[jax.Array], jax.Array]:
  """Computes SMEM metadata while staging `x_data` from HBM into VMEM."""
  if cfg.tpu_info.num_cores != 1:
    raise ValueError(
        "compute_metadata_and_prefetch_x requires single-core TPU, got"
        f" num_cores={cfg.tpu_info.num_cores}."
    )
  metadata_in, smem_scratch = _prepare_prefetch_x_inputs_and_scratch(
      group_sizes, group_offset, cfg, row_group=row_group
  )
  x_hbm = pltpu.with_memory_space_constraint(x_data, pltpu.HBM)
  vmem_limit_bytes = _metadata_vmem_limit_bytes(metadata_in, cfg)
  row_group_sem = (
      None if smem_scratch.row_group is None else pltpu.SemaphoreType.DMA
  )
  return pl.kernel(
      _fill_metadata_with_x_prefetch_kernel,
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      out_type=(
          MetadataRef.create_smem_types(cfg),
          pltpu.VMEM(x_data.shape, x_data.dtype),
      ),
      scratch_types=(
          smem_scratch.group_sizes,
          smem_scratch.row_group,
          pltpu.SemaphoreType.DMA,
          pltpu.SemaphoreType.DMA,
          row_group_sem,
      ),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      name=cfg.metadata_kernel_name,
  )(metadata_in, x_hbm)
