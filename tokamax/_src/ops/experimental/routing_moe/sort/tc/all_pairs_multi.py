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
"""Multi-block TensorCore all-pairs sort kernel for `128 < N <= 8,192`."""

from collections.abc import Sequence
import functools

import jax
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import sort_util
from tokamax._src.ops.experimental.routing_moe.sort.tc import all_pairs_util


def _accumulate_histogram(
    key_blocks: Sequence[jax.Array],
    cfg: config_lib.RoutingSortConfig,
) -> jax.Array:
  """Accumulates exact `[0, num_experts)` counts across active rows."""
  sublanes = cfg.all_pairs_sublanes
  hist_acc = jnp.zeros(
      (cfg.fused_hist_sublanes, cfg.all_pairs_lanes), dtype=jnp.int32
  )
  tile_factor = cfg.fused_hist_tile_factor
  for row_idx in range(cfg.all_pairs_active_rows):
    row_8 = all_pairs_util.bcast_row_8x128(
        key_blocks[row_idx // sublanes], row_idx & (sublanes - 1)
    )
    if cfg.fused_hist_needs_tile:
      row_tile = jnp.tile(row_8, (tile_factor, 1))
    else:
      row_tile = row_8
    hist_acc = hist_acc + all_pairs_util.mxu_histogram_row(row_tile, cfg)
  return hist_acc


def _concat_blocks(
    blocks: Sequence[jax.Array], *, single_page: bool
) -> jax.Array:
  """Returns the sole block or concatenates `blocks` along axis 0."""
  return blocks[0] if single_page else jnp.concatenate(blocks, axis=0)


def _load_blocks(
    all_keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[list[jax.Array], list[jax.Array]]:
  """Slices `all_keys` into sanitized `(8, 128)` key and index blocks."""
  sublanes = cfg.all_pairs_sublanes
  lanes = cfg.all_pairs_lanes
  rows_8 = lax.broadcasted_iota(jnp.int32, (sublanes, lanes), 0)
  cols_8 = lax.broadcasted_iota(jnp.int32, (sublanes, lanes), 1)
  base_lin = (rows_8 << jnp.int32(cfg.all_pairs_lane_bits)) | cols_8
  key_blocks = []
  lin_blocks = []
  for blk in range(cfg.all_pairs_num_blocks):
    lin_b = base_lin + jnp.int32(blk * cfg.all_pairs_page_elems)
    raw_b = all_keys[blk * sublanes : (blk + 1) * sublanes, :]
    key_blocks.append(sort_util.clamp_routing_keys(raw_b, cfg.spec.num_experts))
    lin_blocks.append(lin_b)
  return key_blocks, lin_blocks


def _sort_blocks(
    key_blocks: Sequence[jax.Array],
    lin_blocks: Sequence[jax.Array],
    cfg: config_lib.RoutingSortConfig,
) -> tuple[list[jax.Array], list[jax.Array] | None]:
  """Sorts `(8, 128)` blocks via packed or unpacked all-pairs sort."""
  if not cfg.all_pairs_can_pack:
    order_blocks = all_pairs_util.sort_multi_block_vpu(
        key_blocks, cfg, val_blocks=lin_blocks
    )
    return order_blocks, None
  pos_bits = cfg.all_pairs_pos_bits
  pos_mask = (1 << pos_bits) - 1
  packed = [
      (k << jnp.int32(pos_bits)) | p
      for k, p in zip(key_blocks, lin_blocks, strict=True)
  ]
  sorted_packed = all_pairs_util.sort_multi_block_vpu(packed, cfg)
  order_blocks = [b & jnp.int32(pos_mask) for b in sorted_packed]
  rg_blocks = None
  if cfg.all_pairs_emit_row_group_in_kernel:
    rg_blocks = [
        lax.shift_right_arithmetic(b, jnp.int32(pos_bits))
        for b in sorted_packed
    ]
  return order_blocks, rg_blocks


def _all_pairs_multi_kernel(
    # Inputs.
    keys_hbm_ref: hijax.TransformedRef,  # [8 * num_blocks, 128] int32 HBM
    # Outputs.
    order_hbm_ref: hijax.TransformedRef,  # [8 * num_blocks, 128] int32 HBM
    # Optional row_group [8 * num_blocks, 128], group_sizes [sublanes, 128].
    *rest_hbm_refs: hijax.TransformedRef,
    # Scratch.
    keys_vmem_ref: hijax.TransformedRef,  # [8 * num_blocks, 128] int32 VMEM
    # Matching VMEM tiles for order_hbm_ref and *rest_hbm_refs.
    out_vmem_refs: tuple[hijax.TransformedRef, ...],
    dma_sem: hijax.TransformedRef,  # [] DMA
    cfg: config_lib.RoutingSortConfig,
) -> None:
  """Sorts `(8, 128)` blocks in VMEM and optionally accumulates histogram."""
  pltpu.async_copy(keys_hbm_ref, keys_vmem_ref, dma_sem).wait()
  key_blocks, lin_blocks = _load_blocks(keys_vmem_ref[...], cfg)
  order_blocks, rg_blocks = _sort_blocks(key_blocks, lin_blocks, cfg)
  single_page = cfg.all_pairs_single_page
  out_vmem_refs[0][...] = _concat_blocks(order_blocks, single_page=single_page)
  if rg_blocks is not None:
    out_vmem_refs[1][...] = _concat_blocks(rg_blocks, single_page=single_page)
  if cfg.fuse_histogram:
    hist_idx = 1 + int(cfg.all_pairs_emit_row_group_in_kernel)
    out_vmem_refs[hist_idx][...] = _accumulate_histogram(key_blocks, cfg)
  all_pairs_util.copy_outputs_to_hbm(
      out_vmem_refs, (order_hbm_ref, *rest_hbm_refs), dma_sem
  )


def sort_all_pairs_multi(
    keys: jax.Array,
    *,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Multi-block VPU all-pairs sort for `128 < N <= 8,192`."""
  lanes = cfg.all_pairs_lanes
  tile_shape = (cfg.all_pairs_num_blocks * cfg.all_pairs_sublanes, lanes)
  emit_rg_in_kernel = cfg.all_pairs_emit_row_group_in_kernel
  if cfg.all_pairs_needs_pad:
    keys_padded = sort_util.pad_1d_keys(
        keys, cfg.all_pairs_padded_rows, cfg.all_pairs_pad_key
    )
  else:
    keys_padded = keys
  keys_2d = keys_padded.reshape(tile_shape)

  shapes = [tile_shape]
  if emit_rg_in_kernel:
    shapes.append(tile_shape)
  if cfg.fuse_histogram:
    shapes.append((cfg.fused_hist_sublanes, lanes))

  outputs = pl.kernel(
      functools.partial(_all_pairs_multi_kernel, cfg=cfg),
      out_type=all_pairs_util.hbm_out_types(shapes),
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      scratch_types={
          "keys_vmem_ref": pltpu.VMEM(tile_shape, jnp.int32),
          "out_vmem_refs": all_pairs_util.vmem_out_types(shapes),
          "dma_sem": pltpu.SemaphoreType.DMA,
      },
      name=f"routing_sort_all_pairs_{cfg.all_pairs_active_rows}x128",
  )(keys_2d)
  row_group, order, group_sizes = all_pairs_util.unpack_all_pairs_outputs(
      outputs, keys, cfg, emit_row_group=emit_rg_in_kernel
  )
  if cfg.all_pairs_gather_row_group_after_kernel:
    row_group = sort_util.clamp_routing_keys(keys, cfg.spec.num_experts)[order]
  return row_group, order, group_sizes
