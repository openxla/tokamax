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
from tokamax._src.ops.experimental.sorting import all_pairs_sort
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


def _pad_1d_keys(keys: jax.Array, target_rows: int, pad_key: int) -> jax.Array:
  """Pads 1D `int32` keys on the right to `target_rows` with `pad_key`."""
  return jnp.pad(
      keys,
      (0, target_rows - keys.shape[0]),
      constant_values=jnp.int32(pad_key),
  )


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


def _mxu_histogram_row(
    keys_row: jax.Array,
    num_experts: int,
    num_sublanes: int,
) -> jax.Array:
  """Computes exact `[0, num_experts)` counts for one replicated 128-key row."""
  lanes = vmem_utils.VREG_LANES
  rows = lax.broadcasted_iota(jnp.int32, (num_sublanes, lanes), 0)
  iota_row = lax.broadcasted_iota(jnp.int32, (lanes, lanes), 1)
  valid = (keys_row >= jnp.int32(0)) & (keys_row < jnp.int32(num_experts))
  hi = jnp.where(
      valid,
      lax.shift_right_logical(keys_row, jnp.int32(_vreg_lane_bits())),
      jnp.int32(-1),
  )
  lo_tiled = jnp.tile(
      keys_row & jnp.int32(lanes - 1), (lanes // num_sublanes, 1)
  )
  lo_col = jnp.transpose(lo_tiled, (1, 0))
  lhs = (hi == rows).astype(jnp.bfloat16)
  rhs = (lo_col == iota_row).astype(jnp.bfloat16)
  return jnp.dot(lhs, rhs, preferred_element_type=jnp.float32).astype(jnp.int32)


def _all_pairs_128_sort_packed(
    k_1d: jax.Array,
    pos: jax.Array,
    *,
    need_row_group: bool,
) -> tuple[jax.Array, jax.Array | None]:
  """Sorts 128 packed `(key << 7) | pos` entries via all-pairs rank sort."""
  packed = (k_1d << jnp.int32(_vreg_lane_bits())) | pos
  precedes = packed[:, None] < packed[None, :]
  ranks = jnp.sum(precedes.astype(jnp.int32), axis=0, dtype=jnp.int32)
  matches = ranks[:, None] == pos[None, :]
  sorted_packed = jnp.sum(
      jnp.where(matches, packed[:, None], jnp.int32(0)),
      axis=0,
      dtype=jnp.int32,
      keepdims=True,
  )
  order = sorted_packed & jnp.int32(vmem_utils.VREG_LANES - 1)
  row_group = (
      lax.shift_right_arithmetic(sorted_packed, jnp.int32(_vreg_lane_bits()))
      if need_row_group
      else None
  )
  return order, row_group


def _all_pairs_128_sort_unpacked(
    k_1d: jax.Array,
    pos: jax.Array,
    *,
    need_row_group: bool,
) -> tuple[jax.Array, jax.Array | None]:
  """Sorts 128 unpacked `(key, pos)` entries via all-pairs rank sort."""
  precedes = (k_1d[:, None] < k_1d[None, :]) | (
      (k_1d[:, None] == k_1d[None, :]) & (pos[:, None] < pos[None, :])
  )
  ranks = jnp.sum(precedes.astype(jnp.int32), axis=0, dtype=jnp.int32)
  matches = ranks[:, None] == pos[None, :]
  order = jnp.sum(
      jnp.where(matches, pos[:, None], jnp.int32(0)),
      axis=0,
      dtype=jnp.int32,
      keepdims=True,
  )
  row_group = None
  if need_row_group:
    row_group = jnp.sum(
        jnp.where(matches, k_1d[:, None], jnp.int32(0)),
        axis=0,
        dtype=jnp.int32,
        keepdims=True,
    )
  return order, row_group


def _unpack_all_pairs_outputs(
    outputs: Sequence[jax.Array],
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
    *,
    emit_row_group: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Extracts `(row_group, order, group_sizes)` from all-pairs outputs."""
  num_rows = cfg.spec.num_rows
  num_experts = cfg.spec.num_experts
  padded_rows = cfg.all_pairs_padded_rows
  fuse_hist = cfg.fuse_histogram
  idx = 0
  order = outputs[idx].reshape((padded_rows,))[:num_rows]
  idx += 1
  row_group = None
  if emit_row_group:
    row_group = outputs[idx].reshape((padded_rows,))[:num_rows]
    idx += 1
  if fuse_hist:
    group_sizes = outputs[idx].reshape((-1,))[:num_experts]
  else:
    group_sizes = _compute_histogram(keys, cfg)
  return row_group, order, group_sizes


def _sort_all_pairs_128_tpu(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Single-row VPU all-pairs sort for `N <= 128`."""
  lanes = vmem_utils.VREG_LANES
  num_experts = cfg.spec.num_experts
  need_rg = cfg.spec.need_row_group
  fuse_hist = cfg.fuse_histogram
  hist_sublanes = cfg.fused_hist_sublanes
  can_pack = cfg.all_pairs_can_pack
  pad_key = num_experts + 1 if can_pack else vmem_utils.PAD_I32
  keys_128 = (
      _pad_1d_keys(keys, lanes, pad_key) if cfg.all_pairs_needs_pad else keys
  )
  hist_idx = int(need_rg)
  sort_fn = (
      _all_pairs_128_sort_packed if can_pack else _all_pairs_128_sort_unpacked
  )

  def _kernel_128(keys_ref, order_ref, *rest):
    pos = jnp.arange(lanes, dtype=jnp.int32)
    k_1d = _clamp_routing_keys(keys_ref[...], num_experts)
    order, row_group = sort_fn(k_1d, pos, need_row_group=need_rg)
    order_ref[...] = order
    if row_group is not None:
      rest[0][...] = row_group
    if fuse_hist:
      keys_tile = jnp.broadcast_to(k_1d[None, :], (hist_sublanes, lanes))
      rest[hist_idx][...] = _mxu_histogram_row(
          keys_tile, num_experts, hist_sublanes
      )

  shapes = [(1, lanes)]
  if need_rg:
    shapes.append((1, lanes))
  if fuse_hist:
    shapes.append((hist_sublanes, lanes))
  out_specs, out_shapes = _vmem_out_specs_and_shapes(shapes)

  outputs = pl.pallas_call(
      _kernel_128,
      grid=(1,),
      in_specs=[
          pl.BlockSpec((lanes,), lambda _: (0,), memory_space=pltpu.VMEM)
      ],
      out_specs=out_specs,
      out_shape=out_shapes,
      name="routing_sort_all_pairs_128",
  )(keys_128)
  return _unpack_all_pairs_outputs(outputs, keys, cfg, emit_row_group=need_rg)


def _all_pairs_multi_block_histogram(
    key_blocks: Sequence[jax.Array],
    cfg: config_lib.RoutingSortConfig,
) -> jax.Array:
  """Accumulates exact `[0, num_experts)` counts across active rows."""
  sublanes_8 = vmem_utils.VREG_SUBLANES
  hist_sublanes = cfg.fused_hist_sublanes
  hist_acc = jnp.zeros((hist_sublanes, vmem_utils.VREG_LANES), dtype=jnp.int32)
  tile_factor = cfg.fused_hist_tile_factor
  for row_idx in range(cfg.all_pairs_active_rows):
    row_8 = vmem_utils.bcast_row_8x128(
        key_blocks[row_idx // sublanes_8], row_idx & (sublanes_8 - 1)
    )
    if cfg.fused_hist_needs_tile:
      row_tile = jnp.tile(row_8, (tile_factor, 1))
    else:
      row_tile = row_8
    hist_acc = hist_acc + _mxu_histogram_row(
        row_tile, cfg.spec.num_experts, hist_sublanes
    )
  return hist_acc


def _concat_blocks(
    blocks: Sequence[jax.Array], *, single_page: bool
) -> jax.Array:
  """Returns the sole block or concatenates `blocks` along axis 0."""
  return blocks[0] if single_page else jnp.concatenate(blocks, axis=0)


def _load_all_pairs_blocks(
    all_keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Slices `all_keys` into sanitized `(8, 128)` key and index blocks."""
  sublanes_8 = vmem_utils.VREG_SUBLANES
  lanes = vmem_utils.VREG_LANES
  rows_8 = lax.broadcasted_iota(jnp.int32, (sublanes_8, lanes), 0)
  cols_8 = lax.broadcasted_iota(jnp.int32, (sublanes_8, lanes), 1)
  base_lin = (rows_8 << jnp.int32(_vreg_lane_bits())) | cols_8
  key_blocks = []
  lin_blocks = []
  for blk in range(cfg.all_pairs_num_blocks):
    lin_b = base_lin + jnp.int32(blk * vmem_utils.PAGE_ELEMS)
    raw_b = all_keys[blk * sublanes_8 : (blk + 1) * sublanes_8, :]
    key_blocks.append(_clamp_routing_keys(raw_b, cfg.spec.num_experts))
    lin_blocks.append(lin_b)
  return key_blocks, lin_blocks


def _sort_all_pairs_blocks(
    key_blocks: Sequence[jax.Array],
    lin_blocks: Sequence[jax.Array],
    *,
    active_rows: int,
    can_pack: bool,
    emit_row_group: bool,
    pos_bits: int,
) -> tuple[list[jax.Array], list[jax.Array] | None]:
  """Sorts `(8, 128)` blocks via packed or unpacked all-pairs sort."""
  if not can_pack:
    order_blocks = all_pairs_sort.vpu_only_all_pairs_sort_multi_block(
        key_blocks, active_rows=active_rows, val_blocks=lin_blocks
    )
    return order_blocks, None
  pos_mask = (1 << pos_bits) - 1
  packed = [
      (k << jnp.int32(pos_bits)) | p
      for k, p in zip(key_blocks, lin_blocks, strict=True)
  ]
  sorted_packed = all_pairs_sort.vpu_only_all_pairs_sort_multi_block(
      packed, active_rows=active_rows
  )
  order_blocks = [b & jnp.int32(pos_mask) for b in sorted_packed]
  rg_blocks = None
  if emit_row_group:
    rg_blocks = [
        lax.shift_right_arithmetic(b, jnp.int32(pos_bits))
        for b in sorted_packed
    ]
  return order_blocks, rg_blocks


def _sort_all_pairs_multi_block_tpu(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Multi-block VPU all-pairs sort for `128 < N <= 8,192`."""
  lanes = vmem_utils.VREG_LANES
  sublanes_8 = vmem_utils.VREG_SUBLANES
  num_experts = cfg.spec.num_experts
  active_rows = cfg.all_pairs_active_rows
  num_blocks = cfg.all_pairs_num_blocks
  padded_rows = cfg.all_pairs_padded_rows
  pos_bits = (padded_rows - 1).bit_length()
  can_pack = cfg.all_pairs_can_pack
  pad_key = num_experts + 1 if can_pack else vmem_utils.PAD_I32
  need_rg = cfg.spec.need_row_group
  emit_rg_in_kernel = need_rg and can_pack
  fuse_hist = cfg.fuse_histogram
  hist_sublanes = cfg.fused_hist_sublanes
  hist_idx = int(emit_rg_in_kernel)
  keys_padded = (
      _pad_1d_keys(keys, padded_rows, pad_key)
      if cfg.all_pairs_needs_pad
      else keys
  )
  keys_2d = keys_padded.reshape((num_blocks * sublanes_8, lanes))

  def _kernel_multi(keys_ref, order_ref, *rest):
    key_blocks, lin_blocks = _load_all_pairs_blocks(keys_ref[...], cfg)
    order_blocks, rg_blocks = _sort_all_pairs_blocks(
        key_blocks,
        lin_blocks,
        active_rows=active_rows,
        can_pack=can_pack,
        emit_row_group=emit_rg_in_kernel,
        pos_bits=pos_bits,
    )
    order_ref[...] = _concat_blocks(
        order_blocks, single_page=cfg.all_pairs_single_page
    )
    if rg_blocks is not None:
      rest[0][...] = _concat_blocks(
          rg_blocks, single_page=cfg.all_pairs_single_page
      )
    if fuse_hist:
      rest[hist_idx][...] = _all_pairs_multi_block_histogram(key_blocks, cfg)

  tile_shape = (num_blocks * sublanes_8, lanes)
  shapes = [tile_shape]
  if emit_rg_in_kernel:
    shapes.append(tile_shape)
  if fuse_hist:
    shapes.append((hist_sublanes, lanes))
  out_specs, out_shapes = _vmem_out_specs_and_shapes(shapes)

  outputs = pl.pallas_call(
      _kernel_multi,
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=out_specs,
      out_shape=out_shapes,
      name=f"routing_sort_all_pairs_{active_rows}x128",
  )(keys_2d)
  row_group, order, group_sizes = _unpack_all_pairs_outputs(
      outputs, keys, cfg, emit_row_group=emit_rg_in_kernel
  )
  if need_rg and not emit_rg_in_kernel:
    row_group = _clamp_routing_keys(keys, num_experts)[order]
  return row_group, order, group_sizes


def _sort_all_pairs_tpu(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Dispatches `ALL_PAIRS` to single-row (`<= 128`) or multi-block kernel."""
  if cfg.all_pairs_use_single_row:
    return _sort_all_pairs_128_tpu(keys, cfg)
  return _sort_all_pairs_multi_block_tpu(keys, cfg)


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
  """Handles `num_rows <= 1` without invoking the sort planner."""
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
  if spec.is_trivial:
    return _sort_trivial(keys, spec, keys_in_bounds=keys_in_bounds)

  if tpu_info is None:
    tpu_info = plan_lib.get_active_tpu_info()
  resolved_plan = plan_lib.ResolvedRoutingSortPlan.create(
      plan, spec=spec, tpu_info=tpu_info
  )
  cfg = config_lib.RoutingSortConfig.create(
      spec=spec, plan=resolved_plan, tpu_info=tpu_info
  )

  match cfg.plan.sort_backend:
    case plan_lib.RoutingSortBackend.ALL_PAIRS:
      return _sort_all_pairs_tpu(keys, cfg)
    case plan_lib.RoutingSortBackend.XLA:
      return _sort_xla(keys, cfg, keys_in_bounds=keys_in_bounds)
    case _:
      typing.assert_never(cfg.plan.sort_backend)
