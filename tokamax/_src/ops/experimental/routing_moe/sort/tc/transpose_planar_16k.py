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
"""Single `(128, 128)` TensorCore transpose-planar sort kernel (`N <= 16K`)."""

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


def _tp_16k_kernel(
    # Inputs.
    in_hbm_ref: hijax.TransformedRef,  # [active_rows, 128] int32 HBM
    # Outputs.
    order_hbm_ref: hijax.TransformedRef,  # [active_rows, 128] int32 HBM
    # Optional row_group [active_rows, 128] int32 HBM.
    *rest_hbm_refs: hijax.TransformedRef,
    # Scratch.
    in_vmem_ref: hijax.TransformedRef,  # [active_rows, 128] int32 VMEM
    # Matching VMEM tiles for order_hbm_ref and *rest_hbm_refs.
    out_vmem_refs: tuple[hijax.TransformedRef, ...],
    dma_sem: hijax.TransformedRef,  # [] DMA
    cfg: config_lib.RoutingSortConfig,
) -> None:
  """Sorts up to 16,384 packed routing keys inside one `(128, 128)` tile."""
  lanes = cfg.tp_lanes
  active_rows = cfg.tp_active_blocks * cfg.tp_sublanes
  pos_bits = cfg.spec.pos_bits
  pos_mask = (1 << pos_bits) - 1
  pltpu.async_copy(in_hbm_ref, in_vmem_ref, dma_sem).wait()
  pos = (
      lax.broadcasted_iota(jnp.int32, (active_rows, lanes), 0)
      << jnp.int32(cfg.tp_lane_bits)
  ) | lax.broadcasted_iota(jnp.int32, (active_rows, lanes), 1)
  packed_active = tp_util.pack_active_keys(in_vmem_ref[...], pos, cfg)
  if cfg.tp_single_tile_needs_tail_pad:
    pad_tail = jnp.full(
        (cfg.tp_tile_rows - active_rows, lanes),
        cfg.tp_pad_i32,
        dtype=jnp.int32,
    )
    packed_128 = jnp.concatenate([packed_active, pad_tail], axis=0)
  else:
    packed_128 = packed_active
  sorted_packed = tp_util.tp_sort_16k_tile(
      packed_128,
      num_merge_stages=cfg.tp_num_merge_stages,
      has_merge_stages=cfg.tp_has_merge_stages,
      sublanes=cfg.tp_sublanes,
  )[:active_rows, :]
  out_vmem_refs[0][...] = sorted_packed & jnp.int32(pos_mask)
  if cfg.spec.need_row_group:
    out_vmem_refs[1][...] = lax.shift_right_arithmetic(
        sorted_packed, jnp.int32(pos_bits)
    )
  tp_util.copy_outputs_to_hbm(
      out_vmem_refs, (order_hbm_ref, *rest_hbm_refs), dma_sem
  )


def sort_tp_16k(
    keys: jax.Array,
    *,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Single `(128, 128)` VREG transpose-planar sort for `N <= 16,384`."""
  lanes = cfg.tp_lanes
  active_blocks = cfg.tp_active_blocks
  active_rows = active_blocks * cfg.tp_sublanes
  padded_rows = active_blocks * cfg.tp_page_elems
  if cfg.tp_single_tile_needs_pad:
    keys_padded = sort_util.pad_1d_keys(keys, padded_rows, 0)
  else:
    keys_padded = keys
  tile_shape = (active_rows, lanes)
  keys_2d = keys_padded.reshape(tile_shape)
  shapes = [tile_shape] * (1 + int(cfg.spec.need_row_group))

  outputs = pl.kernel(
      functools.partial(_tp_16k_kernel, cfg=cfg),
      out_type=tp_util.default_out_types(shapes),
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      scratch_types={
          "in_vmem_ref": pltpu.VMEM(tile_shape, jnp.int32),
          "out_vmem_refs": tp_util.vmem_scratch_types(shapes),
          "dma_sem": pltpu.SemaphoreType.DMA,
      },
      compiler_params=tp_util.compiler_params(cfg),
      name=f"routing_sort_tp_16k_{active_blocks}k",
  )(keys_2d)
  return tp_util.unpack_tp_outputs(outputs, keys, cfg)
