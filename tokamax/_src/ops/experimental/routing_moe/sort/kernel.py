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
"""MoE routing sort and expert-count kernels for TPU."""

from collections.abc import Sequence
import typing

import jax
from jax import lax
# Keep jax.experimental.pallas for tokamax's jax>=0.12.0 compatibility.
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib
from tokamax._src.ops.experimental.sorting import transpose_planar_sort
from tokamax._src.ops.experimental.sorting import vmem_utils


def _vreg_lane_bits() -> int:
  """Returns `log2(VREG_LANES)` for packing row/lane indices."""
  return vmem_utils.VREG_LANES.bit_length() - 1


def _validate_keys_1d(keys: jax.Array) -> None:
  """Validates that `keys` is a 1D array."""
  if keys.ndim != 1:
    raise ValueError(
        f"routing_sort expects 1D topk_indices_flat, got {keys.shape}."
    )


def _cast_to_safe_int32(
    keys: jax.Array, num_experts: int, *, needs_clamp: bool
) -> jax.Array:
  """Casts 1D integer `keys` to `int32`, clamping wider/unsigned out-of-range."""
  if needs_clamp:
    dtype = keys.dtype
    zero = jnp.asarray(0, dtype=dtype)
    sentinel = jnp.asarray(num_experts, dtype=dtype)
    in_bounds = (keys >= zero) & (keys <= sentinel)
    keys = jnp.where(in_bounds, keys, sentinel)
  return keys.astype(jnp.int32)


def _clamp_routing_keys(keys: jax.Array, num_experts: int) -> jax.Array:
  """Maps keys outside `[0, num_experts]` to the sentinel `num_experts`."""
  in_bounds = (keys >= jnp.int32(0)) & (keys <= jnp.int32(num_experts))
  return jnp.where(in_bounds, keys, jnp.int32(num_experts))


def _pad_1d_keys(keys: jax.Array, target_rows: int) -> jax.Array:
  """Zero-pads 1D keys to `target_rows`; callers mask padded tail lanes."""
  return jnp.pad(keys, (0, target_rows - keys.shape[0]))


def _compute_histogram(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> jax.Array:
  """Computes exact `[0, num_experts)` counts via dense `one_hot`."""
  return jax.nn.one_hot(keys, cfg.spec.num_experts, dtype=jnp.int32).sum(axis=0)


def _vmem_out_specs_and_shapes(
    shapes: Sequence[tuple[int, int]],
) -> tuple[tuple[pl.BlockSpec, ...], tuple[jax.ShapeDtypeStruct, ...]]:
  """Builds VMEM output BlockSpecs and `int32` ShapeDtypeStructs."""
  specs = tuple(pl.BlockSpec(memory_space=pltpu.VMEM) for _ in shapes)
  out_shapes = tuple(jax.ShapeDtypeStruct(shape, jnp.int32) for shape in shapes)
  return specs, out_shapes


def _tp_compiler_params(
    cfg: config_lib.RoutingSortConfig,
) -> pltpu.CompilerParams | None:
  """Returns Pallas TPU compiler params carrying `vmem_limit_bytes` if set."""
  if cfg.plan.vmem_limit_bytes is None:
    return None
  return pltpu.CompilerParams(vmem_limit_bytes=cfg.plan.vmem_limit_bytes)


def _pack_active_keys(
    raw_keys: jax.Array,
    pos: jax.Array,
    *,
    num_rows: int,
    num_experts: int,
    pos_bits: int,
) -> jax.Array:
  """Packs active clamped keys as `(key << pos_bits) | pos` and pads tail."""
  sanitized = _clamp_routing_keys(raw_keys, num_experts)
  packed = (sanitized << jnp.int32(pos_bits)) | pos
  return jnp.where(
      pos < jnp.int32(num_rows), packed, jnp.int32(vmem_utils.PAD_I32)
  )


def _sort_tp_16k_tile_tpu(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array]:
  """Single `(128, 128)` VREG transpose-planar sort for `N <= 16,384`."""
  lanes = vmem_utils.VREG_LANES
  num_rows = cfg.spec.num_rows
  num_experts = cfg.spec.num_experts
  pos_bits = cfg.spec.pos_bits
  pos_mask = (1 << pos_bits) - 1
  need_rg = cfg.spec.need_row_group
  active_blocks = cfg.tp_active_blocks
  active_rows = active_blocks * vmem_utils.VREG_SUBLANES
  padded_rows = active_blocks * vmem_utils.PAGE_ELEMS
  num_merge_stages = cfg.tp_num_merge_stages
  keys_padded = (
      _pad_1d_keys(keys, padded_rows) if cfg.tp_single_tile_needs_pad else keys
  )
  keys_2d = keys_padded.reshape((active_rows, lanes))

  def _kernel_16k(
      # Inputs.
      in_ref,  # [active_rows, lanes] int32, full array, VMEM
      # Outputs.
      order_ref,  # [active_rows, lanes] int32, full array, VMEM
      *rest,  # [active_rows, lanes] int32 (row_group_ref if need_rg)
  ):
    pos = (
        lax.broadcasted_iota(jnp.int32, (active_rows, lanes), 0)
        << jnp.int32(_vreg_lane_bits())
    ) | lax.broadcasted_iota(jnp.int32, (active_rows, lanes), 1)
    packed_active = _pack_active_keys(
        in_ref[...],
        pos,
        num_rows=num_rows,
        num_experts=num_experts,
        pos_bits=pos_bits,
    )
    if cfg.tp_single_tile_needs_tail_pad:
      pad_tail = jnp.full(
          (vmem_utils.TILE_ROWS - active_rows, lanes),
          vmem_utils.PAD_I32,
          dtype=jnp.int32,
      )
      packed_128 = jnp.concatenate([packed_active, pad_tail], axis=0)
    else:
      packed_128 = packed_active
    sorted_packed = transpose_planar_sort.tp_sort_16k_tile(
        packed_128, num_merge_stages=num_merge_stages
    )[:active_rows, :]
    order_ref[...] = sorted_packed & jnp.int32(pos_mask)
    if need_rg:
      (row_group_ref,) = rest
      row_group_ref[...] = lax.shift_right_arithmetic(
          sorted_packed, jnp.int32(pos_bits)
      )

  out_specs, out_shapes = _vmem_out_specs_and_shapes(
      [(active_rows, lanes)] * (1 + int(need_rg))
  )
  outputs = pl.pallas_call(
      _kernel_16k,
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=out_specs,
      out_shape=out_shapes,
      compiler_params=_tp_compiler_params(cfg),
      name=f"routing_sort_tp_16k_{active_blocks}k",
  )(keys_2d)
  order = outputs[0].reshape((-1,))[:num_rows]
  row_group = outputs[1].reshape((-1,))[:num_rows] if need_rg else None
  return row_group, order


def _compute_untouched_last_stage_tiles(
    num_tiles: int,
    last_stage_pairs: int,
) -> tuple[int, ...]:
  """Returns tile indices not touched by the final merge-exchange stage."""
  last_pairs = transpose_planar_sort.odd_even_merge_exchange_pairs(num_tiles)[
      -last_stage_pairs:
  ]
  touched: set[int] = set()
  for i0, i1 in last_pairs:
    touched.add(i0)
    touched.add(i1)
  return tuple(sorted(set(range(num_tiles)) - touched))


def _write_unpacked_tile(
    tile: jax.Array,
    row_slice: slice | pl.Slice,
    order_ref,  # [num_tiles * tile_rows, lanes] int32, full array, VMEM
    row_group_ref,  # [num_tiles * tile_rows, lanes] int32 | None, VMEM
    *,
    pos_mask: int,
    pos_bits: int,
) -> None:
  """Unpacks a packed `(key << pos_bits) | pos` tile into output VMEM refs."""
  order_ref[row_slice, :] = tile & jnp.int32(pos_mask)
  if row_group_ref is not None:
    row_group_ref[row_slice, :] = lax.shift_right_arithmetic(
        tile, jnp.int32(pos_bits)
    )


def _run_merge_exchange_stage(
    order_ref,  # [num_tiles * tile_rows, lanes] int32, full array, VMEM
    row_group_ref,  # [num_tiles * tile_rows, lanes] int32 | None, VMEM
    stage: tuple[int, int, int, int],
    *,
    unpack_here: bool,
    pos_mask: int,
    pos_bits: int,
) -> None:
  """Runs one Batcher odd-even merge-exchange stage over sorted 16K tiles."""
  tile_rows = vmem_utils.TILE_ROWS
  p_val, d_val, r_val, n_pairs = stage

  def _stage_pair(idx, _):
    i0, i1 = transpose_planar_sort.merge_exchange_pair_indices(
        idx, p_val, d_val, r_val
    )
    slice_a = pl.ds(i0 * tile_rows, tile_rows)
    slice_b = pl.ds(i1 * tile_rows, tile_rows)
    out_a, out_b = transpose_planar_sort.tp_merge_2x16k_sorted_pair(
        order_ref[slice_a, :], order_ref[slice_b, :]
    )
    if unpack_here:
      _write_unpacked_tile(
          out_a,
          slice_a,
          order_ref,
          row_group_ref,
          pos_mask=pos_mask,
          pos_bits=pos_bits,
      )
      _write_unpacked_tile(
          out_b,
          slice_b,
          order_ref,
          row_group_ref,
          pos_mask=pos_mask,
          pos_bits=pos_bits,
      )
    else:
      order_ref[slice_a, :] = out_a
      order_ref[slice_b, :] = out_b
    return None

  lax.fori_loop(0, n_pairs, _stage_pair, None)


def _init_merge_exchange_tiles(
    in_ref,  # [num_tiles * tile_rows, lanes] int32, full array, VMEM
    order_ref,  # [num_tiles * tile_rows, lanes] int32, full array, VMEM
    *,
    num_rows: int,
    num_tiles: int,
    num_experts: int,
    pos_bits: int,
) -> None:
  """Sanitizes, packs, and sorts each 16K tile in VMEM."""
  tile_rows = vmem_utils.TILE_ROWS
  lanes = vmem_utils.VREG_LANES
  tile_lin = (
      lax.broadcasted_iota(jnp.int32, (tile_rows, lanes), 0)
      << jnp.int32(_vreg_lane_bits())
  ) | lax.broadcasted_iota(jnp.int32, (tile_rows, lanes), 1)

  def _init_tile(t_idx, _):
    tile_slice = pl.ds(t_idx * tile_rows, tile_rows)
    pos = t_idx * jnp.int32(vmem_utils.TILE_ELEMS) + tile_lin
    packed = _pack_active_keys(
        in_ref[tile_slice, :],
        pos,
        num_rows=num_rows,
        num_experts=num_experts,
        pos_bits=pos_bits,
    )
    order_ref[tile_slice, :] = transpose_planar_sort.tp_sort_16k_tile(packed)
    return None

  lax.fori_loop(0, num_tiles, _init_tile, None)


def _sort_tp_merge_exchange_tpu(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array]:
  """Batcher odd-even merge-exchange over `num_tiles >= 2` 16K tiles."""
  tile_rows = vmem_utils.TILE_ROWS
  lanes = vmem_utils.VREG_LANES
  num_rows = cfg.spec.num_rows
  num_experts = cfg.spec.num_experts
  pos_bits = cfg.spec.pos_bits
  pos_mask = (1 << pos_bits) - 1
  need_rg = cfg.spec.need_row_group
  num_tiles = cfg.tp_num_tiles
  padded_rows = num_tiles * vmem_utils.TILE_ELEMS
  keys_padded = (
      _pad_1d_keys(keys, padded_rows) if cfg.tp_me_needs_pad else keys
  )
  keys_2d = keys_padded.reshape((num_tiles * tile_rows, lanes))
  stages = transpose_planar_sort.odd_even_merge_exchange_stages(num_tiles)
  untouched_tiles = _compute_untouched_last_stage_tiles(
      num_tiles, stages[-1][3]
  )

  def _kernel_merge_exchange(
      # Inputs.
      in_ref,  # [num_tiles * tile_rows, lanes] int32, full array, VMEM
      # Outputs.
      order_ref,  # [num_tiles * tile_rows, lanes] int32, full array, VMEM
      *rest,  # [num_tiles * tile_rows, lanes] int32 (row_group_ref if need_rg)
  ):
    row_group_ref = rest[0] if need_rg else None
    _init_merge_exchange_tiles(
        in_ref,
        order_ref,
        num_rows=num_rows,
        num_tiles=num_tiles,
        num_experts=num_experts,
        pos_bits=pos_bits,
    )
    for stage in stages[:-1]:
      _run_merge_exchange_stage(
          order_ref,
          row_group_ref,
          stage,
          unpack_here=False,
          pos_mask=pos_mask,
          pos_bits=pos_bits,
      )
    _run_merge_exchange_stage(
        order_ref,
        row_group_ref,
        stages[-1],
        unpack_here=True,
        pos_mask=pos_mask,
        pos_bits=pos_bits,
    )
    for t_idx in untouched_tiles:
      row_slice = slice(t_idx * tile_rows, (t_idx + 1) * tile_rows)
      _write_unpacked_tile(
          order_ref[row_slice, :],
          row_slice,
          order_ref,
          row_group_ref,
          pos_mask=pos_mask,
          pos_bits=pos_bits,
      )

  out_specs, out_shapes = _vmem_out_specs_and_shapes(
      [(num_tiles * tile_rows, lanes)] * (1 + int(need_rg))
  )
  outputs = pl.pallas_call(
      _kernel_merge_exchange,
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=out_specs,
      out_shape=out_shapes,
      compiler_params=_tp_compiler_params(cfg),
      name=f"routing_sort_tp_me_{num_tiles}x16k",
  )(keys_2d)
  order = outputs[0].reshape((-1,))[:num_rows]
  row_group = outputs[1].reshape((-1,))[:num_rows] if need_rg else None
  return row_group, order


def _sort_transpose_planar_tpu(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array]:
  """Dispatches `TRANSPOSE_PLANAR` to single-tile or merge-exchange kernel."""
  if cfg.tp_is_single_tile:
    return _sort_tp_16k_tile_tpu(keys, cfg)
  return _sort_tp_merge_exchange_tpu(keys, cfg)


def _maybe_clamp_keys(
    keys: jax.Array, num_experts: int, *, keys_in_bounds: bool
) -> jax.Array:
  """Returns `keys` unchanged when `keys_in_bounds`, else clamps to `[0, E]`."""
  return keys if keys_in_bounds else _clamp_routing_keys(keys, num_experts)


def _sort_trivial(
    keys: jax.Array,
    spec: spec_lib.RoutingSortSpec,
    *,
    keys_in_bounds: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Handles `num_rows <= 1` without launching a sort kernel."""
  if spec.is_empty:
    empty = jnp.empty((0,), dtype=jnp.int32)
    return (
        empty if spec.need_row_group else None,
        empty,
        jnp.zeros((spec.num_experts,), dtype=jnp.int32),
    )
  sanitized = _maybe_clamp_keys(
      keys, spec.num_experts, keys_in_bounds=keys_in_bounds
  )
  group_sizes = jax.nn.one_hot(
      sanitized, spec.num_experts, dtype=jnp.int32
  ).sum(axis=0)
  return (
      sanitized if spec.need_row_group else None,
      jnp.zeros((1,), dtype=jnp.int32),
      group_sizes,
  )


def _sort_xla(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
    *,
    keys_in_bounds: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Stably sorts `keys` via XLA and returns `(row_group, order, counts)`."""
  safe_keys = _maybe_clamp_keys(
      keys, cfg.spec.num_experts, keys_in_bounds=keys_in_bounds
  )
  row_group, order = lax.sort_key_val(
      safe_keys, jnp.arange(cfg.spec.num_rows, dtype=jnp.int32), is_stable=True
  )
  return (
      row_group if cfg.spec.need_row_group else None,
      order,
      _compute_histogram(safe_keys, cfg),
  )


def routing_sort(
    topk_indices_flat: jax.Array,
    num_experts: int,
    *,
    need_row_group: bool = True,
    keys_in_bounds: bool = False,
    plan: plan_lib.RoutingSortPlan | None = None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Stably sorts MoE routing indices and computes per-expert counts.

  Args:
    topk_indices_flat: 1D integer expert IDs in `[0, num_experts]`, where
      `num_experts` marks inactive rows. Values outside `[0, num_experts]` are
      clamped to `num_experts` unless `keys_in_bounds=True`.
    num_experts: Number of global routed experts `E` (`0 <= E <= 2^31 - 1`).
    need_row_group: Whether to return sorted keys (`row_group`). When `False`,
      the first element of the returned tuple is `None`.
    keys_in_bounds: Whether the caller guarantees all elements already lie in
      `[0, num_experts]`, letting XLA sort paths skip redundant clamping.
    plan: Optional execution plan overrides, or `None` for hardware-derived
      defaults.
    tpu_info: Target TPU hardware info, or `None` to query the active TPU device
      (falling back to XLA on non-TPU hosts).

  Returns:
    `(row_group, order, group_sizes)` with sorted keys (or `None` when
    `need_row_group=False`), stable gather indices, and per-expert counts of
    shape `(num_experts,)`.

  Raises:
    ValueError: If `topk_indices_flat` is not 1D integer, `num_experts` is out
      of range, or `plan` is invalid for the input shape.
  """
  _validate_keys_1d(topk_indices_flat)
  spec = spec_lib.RoutingSortSpec.create(
      num_rows=topk_indices_flat.shape[0],
      num_experts=num_experts,
      in_dtype=topk_indices_flat.dtype,
      need_row_group=need_row_group,
  )
  if keys_in_bounds:
    keys = topk_indices_flat.astype(jnp.int32)
  else:
    keys = _cast_to_safe_int32(
        topk_indices_flat, num_experts, needs_clamp=spec.needs_int32_clamp
    )
  if tpu_info is None:
    tpu_info = plan_lib.get_active_tpu_info()
  resolved_plan = plan_lib.ResolvedRoutingSortPlan.create(
      plan, spec=spec, tpu_info=tpu_info
  )
  if spec.is_trivial:
    return _sort_trivial(keys, spec, keys_in_bounds=keys_in_bounds)
  cfg = config_lib.RoutingSortConfig.create(
      spec=spec, plan=resolved_plan, tpu_info=tpu_info
  )

  match cfg.plan.sort_backend:
    case plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR:
      row_group, order = _sort_transpose_planar_tpu(keys, cfg)
      return row_group, order, _compute_histogram(keys, cfg)
    case plan_lib.RoutingSortBackend.XLA:
      return _sort_xla(keys, cfg, keys_in_bounds=keys_in_bounds)
    case _:
      typing.assert_never(cfg.plan.sort_backend)
