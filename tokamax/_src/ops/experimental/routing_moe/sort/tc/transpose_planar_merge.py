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
"""Multi-tile TensorCore merge-exchange transpose-planar sort (`N > 16K`)."""

import functools

import jax
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import sort_util
from tokamax._src.ops.experimental.routing_moe.sort.tc import transpose_planar_util as tp_util


def _write_unpacked_tile(
    tile: jax.Array,
    row_slice: slice | pl.Slice,
    order_ref: hijax.TransformedRef,
    row_group_ref: hijax.TransformedRef | None,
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


def _init_merge_exchange_tiles(
    in_ref: hijax.TransformedRef,
    order_ref: hijax.TransformedRef,
    *,
    cfg: config_lib.RoutingSortConfig,
) -> None:
  """Sanitizes, packs, and sorts each 16K tile in VMEM."""
  tile_rows = cfg.tp_tile_rows
  lanes = cfg.tp_lanes
  tile_lin = (
      lax.broadcasted_iota(jnp.int32, (tile_rows, lanes), 0)
      << jnp.int32(cfg.tp_lane_bits)
  ) | lax.broadcasted_iota(jnp.int32, (tile_rows, lanes), 1)
  sublanes = cfg.tp_sublanes
  tile_elems = cfg.tp_tile_elems

  def _init_tile(t_idx, _):
    tile_slice = pl.ds(t_idx * tile_rows, tile_rows)
    pos = t_idx * jnp.int32(tile_elems) + tile_lin
    packed = tp_util.pack_active_keys(in_ref[tile_slice, :], pos, cfg)
    order_ref[tile_slice, :] = tp_util.tp_sort_16k_tile(
        packed, num_merge_stages=4, has_merge_stages=True, sublanes=sublanes
    )
    return None

  lax.fori_loop(0, cfg.tp_num_tiles, _init_tile, None)


def _run_merge_exchange_stage(
    order_ref: hijax.TransformedRef,
    row_group_ref: hijax.TransformedRef | None,
    stage: tuple[int, int, int, int],
    *,
    unpack_here: bool,
    cfg: config_lib.RoutingSortConfig,
) -> None:
  """Runs one Batcher odd-even merge-exchange stage over sorted 16K tiles."""
  tile_rows = cfg.tp_tile_rows
  sublanes = cfg.tp_sublanes
  pos_bits = cfg.spec.pos_bits
  pos_mask = (1 << pos_bits) - 1
  p_val, d_val, r_val, n_pairs = stage

  def _stage_pair(idx, _):
    i0, i1 = tp_util.merge_exchange_pair_indices(idx, p_val, d_val, r_val)
    slice_a = pl.ds(i0 * tile_rows, tile_rows)
    slice_b = pl.ds(i1 * tile_rows, tile_rows)
    out_a, out_b = tp_util.tp_merge_2x16k_sorted_pair(
        order_ref[slice_a, :], order_ref[slice_b, :], sublanes=sublanes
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


def _tp_merge_exchange_kernel(
    # Inputs.
    in_hbm_ref: hijax.TransformedRef,  # [num_tiles * 128, 128] int32 HBM
    # Outputs.
    order_hbm_ref: hijax.TransformedRef,  # [num_tiles * 128, 128] int32 HBM
    # Optional row_group [num_tiles * 128, 128] int32 HBM.
    *rest_hbm_refs: hijax.TransformedRef,
    # Scratch.
    in_vmem_ref: hijax.TransformedRef,  # [num_tiles * 128, 128] int32 VMEM
    # Matching VMEM tiles for order_hbm_ref and *rest_hbm_refs.
    out_vmem_refs: tuple[hijax.TransformedRef, ...],
    dma_sem: hijax.TransformedRef,  # [] DMA
    cfg: config_lib.RoutingSortConfig,
) -> None:
  """Sorts `num_tiles >= 2` 16K tiles via Batcher odd-even merge-exchange."""
  pltpu.async_copy(in_hbm_ref, in_vmem_ref, dma_sem).wait()
  order_vmem_ref = out_vmem_refs[0]
  row_group_vmem_ref = out_vmem_refs[1] if cfg.spec.need_row_group else None
  _init_merge_exchange_tiles(in_vmem_ref, order_vmem_ref, cfg=cfg)
  stages = cfg.tp_merge_exchange_stages
  for stage in stages[:-1]:
    _run_merge_exchange_stage(
        order_vmem_ref, row_group_vmem_ref, stage, unpack_here=False, cfg=cfg
    )
  _run_merge_exchange_stage(
      order_vmem_ref, row_group_vmem_ref, stages[-1], unpack_here=True, cfg=cfg
  )
  tile_rows = cfg.tp_tile_rows
  pos_bits = cfg.spec.pos_bits
  pos_mask = (1 << pos_bits) - 1
  for t_idx in cfg.tp_untouched_last_stage_tiles:
    row_slice = slice(t_idx * tile_rows, (t_idx + 1) * tile_rows)
    _write_unpacked_tile(
        order_vmem_ref[row_slice, :],
        row_slice,
        order_vmem_ref,
        row_group_vmem_ref,
        pos_mask=pos_mask,
        pos_bits=pos_bits,
    )
  tp_util.copy_outputs_to_hbm(
      out_vmem_refs, (order_hbm_ref, *rest_hbm_refs), dma_sem
  )


def sort_tp_merge_exchange(
    keys: jax.Array,
    *,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Batcher odd-even merge-exchange over `num_tiles >= 2` 16K tiles."""
  num_tiles = cfg.tp_num_tiles
  padded_rows = num_tiles * cfg.tp_tile_elems
  if cfg.tp_me_needs_pad:
    keys_padded = sort_util.pad_1d_keys(keys, padded_rows, 0)
  else:
    keys_padded = keys
  tile_shape = (num_tiles * cfg.tp_tile_rows, cfg.tp_lanes)
  keys_2d = keys_padded.reshape(tile_shape)
  shapes = [tile_shape] * (1 + int(cfg.spec.need_row_group))

  outputs = pl.kernel(
      functools.partial(_tp_merge_exchange_kernel, cfg=cfg),
      out_type=tp_util.default_out_types(shapes),
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      scratch_types={
          "in_vmem_ref": pltpu.VMEM(tile_shape, jnp.int32),
          "out_vmem_refs": tp_util.vmem_scratch_types(shapes),
          "dma_sem": pltpu.SemaphoreType.DMA,
      },
      compiler_params=tp_util.compiler_params(cfg),
      name=f"routing_sort_tp_me_{num_tiles}x16k",
  )(keys_2d)
  return tp_util.unpack_tp_outputs(outputs, keys, cfg)
