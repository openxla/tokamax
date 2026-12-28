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
"""Single-row TensorCore all-pairs sort kernel for `N <= 128`."""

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


def _sort_128_packed(
    k_1d: jax.Array,
    pos: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array, jax.Array | None]:
  """Sorts 128 packed `(key << 7) | pos` entries via all-pairs rank sort."""
  lane_bits = cfg.all_pairs_lane_bits
  packed = (k_1d << jnp.int32(lane_bits)) | pos
  precedes = packed[:, None] < packed[None, :]
  ranks = jnp.sum(precedes.astype(jnp.int32), axis=0, dtype=jnp.int32)
  matches = ranks[:, None] == pos[None, :]
  sorted_packed = jnp.sum(
      jnp.where(matches, packed[:, None], jnp.int32(0)),
      axis=0,
      dtype=jnp.int32,
      keepdims=True,
  )
  order = sorted_packed & jnp.int32(cfg.all_pairs_lanes - 1)
  row_group = (
      lax.shift_right_arithmetic(sorted_packed, jnp.int32(lane_bits))
      if cfg.spec.need_row_group
      else None
  )
  return order, row_group


def _sort_128_unpacked(
    k_1d: jax.Array,
    pos: jax.Array,
    cfg: config_lib.RoutingSortConfig,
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
  if cfg.spec.need_row_group:
    row_group = jnp.sum(
        jnp.where(matches, k_1d[:, None], jnp.int32(0)),
        axis=0,
        dtype=jnp.int32,
        keepdims=True,
    )
  return order, row_group


def _all_pairs_128_kernel(
    # Inputs.
    keys_hbm_ref: hijax.TransformedRef,  # [1, 128] int32 HBM
    # Outputs.
    order_hbm_ref: hijax.TransformedRef,  # [1, 128] int32 HBM
    # Optional row_group [1, 128] and group_sizes [hist_sublanes, 128] int32.
    *rest_hbm_refs: hijax.TransformedRef,
    # Scratch.
    keys_vmem_ref: hijax.TransformedRef,  # [1, 128] int32 VMEM
    # Matching VMEM tiles for order_hbm_ref and *rest_hbm_refs.
    out_vmem_refs: tuple[hijax.TransformedRef, ...],
    dma_sem: hijax.TransformedRef,  # [] DMA
    cfg: config_lib.RoutingSortConfig,
) -> None:
  """Sorts one 128-lane row in VMEM and optionally accumulates its histogram."""
  lanes = cfg.all_pairs_lanes
  num_experts = cfg.spec.num_experts
  pltpu.async_copy(keys_hbm_ref, keys_vmem_ref, dma_sem).wait()
  pos = jnp.arange(lanes, dtype=jnp.int32)
  k_1d = sort_util.clamp_routing_keys(
      keys_vmem_ref[...].reshape((lanes,)), num_experts
  )
  sort_fn = _sort_128_packed if cfg.all_pairs_can_pack else _sort_128_unpacked
  order, row_group = sort_fn(k_1d, pos, cfg)
  out_vmem_refs[0][...] = order
  if row_group is not None:
    out_vmem_refs[1][...] = row_group
  if cfg.fuse_histogram:
    keys_tile = jnp.broadcast_to(
        k_1d[None, :], (cfg.fused_hist_sublanes, lanes)
    )
    hist_idx = 1 + int(cfg.spec.need_row_group)
    out_vmem_refs[hist_idx][...] = all_pairs_util.mxu_histogram_row(
        keys_tile, cfg
    )
  all_pairs_util.copy_outputs_to_hbm(
      out_vmem_refs, (order_hbm_ref, *rest_hbm_refs), dma_sem
  )


def sort_all_pairs_128(
    keys: jax.Array,
    *,
    cfg: config_lib.RoutingSortConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Single-row VPU all-pairs sort for `N <= 128`."""
  lanes = cfg.all_pairs_lanes
  need_rg = cfg.spec.need_row_group
  keys_128 = (
      sort_util.pad_1d_keys(keys, lanes, cfg.all_pairs_pad_key)
      if cfg.all_pairs_needs_pad
      else keys
  ).reshape((1, lanes))
  shapes = [(1, lanes)]
  if need_rg:
    shapes.append((1, lanes))
  if cfg.fuse_histogram:
    shapes.append((cfg.fused_hist_sublanes, lanes))

  outputs = pl.kernel(
      functools.partial(_all_pairs_128_kernel, cfg=cfg),
      out_type=all_pairs_util.hbm_out_types(shapes),
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
      scratch_types={
          "keys_vmem_ref": pltpu.VMEM((1, lanes), jnp.int32),
          "out_vmem_refs": all_pairs_util.vmem_out_types(shapes),
          "dma_sem": pltpu.SemaphoreType.DMA,
      },
      name="routing_sort_all_pairs_128",
  )(keys_128)
  return all_pairs_util.unpack_all_pairs_outputs(
      outputs, keys, cfg, emit_row_group=need_rg
  )
