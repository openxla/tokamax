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
"""VMEM <-> VREG loads, stores, and layout transforms for the routing GMM."""

import typing

import jax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm import config
from tokamax._src.ops.experimental.routing_moe.gmm.memory import data_ref


def _load_compact_scale_chunks(
    vmem_ref: hijax.TransformedRef,
    *,
    num_logical_chunks: int,
    num_scale_chunks: int,
    lanes: int,
) -> jax.Array:
  """Loads the trailing `[rows, num_scale_chunks * lanes]` f32 scale chunks."""
  stride = vmem_ref.shape[1]
  words = vmem_ref.bitcast(jnp.uint32).reshape(-1, lanes)
  chunks = [
      pltpu.bitcast(words[num_logical_chunks + i :: stride], jnp.float32)
      for i in range(num_scale_chunks)
  ]
  return jnp.concat(chunks, axis=-1)


def load_x(
    vmem_ref: hijax.TransformedRef,
    *,
    cfg: config.RoutingGmmConfig,
) -> tuple[jax.Array, list[jax.Array] | None]:
  """Loads an input tile from compact VMEM into large-layout VREGs.

  Args:
    vmem_ref: VMEM slot reference for the tile's active rows.
    cfg: Static configuration for the routing GMM kernel.

  Returns:
    A tuple `(act, act_scales)` with `act` in `[rows, tile_k]` large layout
    and static quantization scales `act_scales` (a single-element list holding
    `[rows, scale_cols]` `float8_e8m0fnu` scales for
    `CompactBlockScaledQuantSpec`, or split/broadcast scales for
    `SubchannelQuantSpec`), or None when `cfg.compute.static_quant` is None.
  """
  vmem_ref = pltpu.annotate(vmem_ref, no_hazard_no_deps=True)
  tile_k = cfg.plan.tile_k
  match cfg.compute.static_quant:
    case None:
      return layout_util.load_compact_to_large(vmem_ref, tile_k), None
    case spec_lib.CompactBlockScaledQuantSpec():
      assert cfg.num_k == 1
      scale_cols = cfg.x.spec.quant_col_size
      act = layout_util.load_compact_to_large(vmem_ref, tile_k + scale_cols)
      act_scale = pltpu.bitcast(act[:, tile_k:], jnp.float8_e8m0fnu)
      return act[:, :tile_k], [act_scale]
    case spec_lib.SubchannelQuantSpec() as quant:
      assert cfg.num_k == 1
      act = layout_util.load_compact_to_large(vmem_ref, tile_k)
      # Cast before splitting so packed dtype can share a single lane broadcast.
      raw_scale = _load_compact_scale_chunks(
          vmem_ref,
          num_logical_chunks=cfg.x.spec.num_logical_chunks,
          num_scale_chunks=cfg.x.spec.num_scale_chunks,
          lanes=cfg.tpu_info.num_lanes,
      ).astype(cfg.compute.acc_dtype)
      n_tile = cfg.plan.w_tile_n * (2 if cfg.spec.is_fused_act else 1)
      act_scales = layout_util.split_along_lane(
          raw_scale,
          pl.cdiv(tile_k, quant.block_size),
          is_replicated=quant.is_replicated_scale,
          broadcast_size=min(n_tile, cfg.tpu_info.mxu_column_size),
          lanesize=cfg.tpu_info.num_lanes,
      )
      return act, act_scales
    case _:
      typing.assert_never(cfg.compute.static_quant)


def store_out(vmem_ref: hijax.TransformedRef, value: jax.Array) -> None:
  """Stores `[rows, tile_n]` large-layout output VREGs into compact VMEM."""
  vmem_ref = pltpu.annotate(vmem_ref, no_hazard_no_deps=True)
  layout_util.store_large_to_compact(vmem_ref, value)


def store_quant_out(
    vmem_ref: hijax.TransformedRef,
    value: jax.Array,
    scale: jax.Array,
) -> None:
  """Stores quantized compact chunks and trailing f32 scales into VMEM."""
  packed = pltpu.bitcast(value, jnp.uint32)
  layout_util.store_compact_chunk(
      vmem_ref, 0, packed.shape[0], pltpu.bitcast(scale, jnp.uint32)
  )
  for chunk in range(packed.shape[0]):
    layout_util.store_compact_chunk(vmem_ref, 0, chunk, packed[chunk])


def load_weight(w_ref: data_ref.WeightRef[hijax.TransformedRef]) -> jax.Array:
  """Loads an expert weight tile into VREG, interleaving fused lanes."""
  match w_ref:
    case data_ref.SingleWeightRef(weight=weight):
      return weight[...]
    case data_ref.FusedWeightRef(gate=gate, up=up):
      return layout_util.large_interleave_lane(gate.weight[...], up.weight[...])
    case data_ref.ContiguousFusedWeightRef(weight=weight):
      w_gate, w_up = jnp.split(weight[...], 2, axis=1)
      return layout_util.large_interleave_lane(w_gate, w_up)
    case _:
      typing.assert_never(w_ref)


def _upcast_subchannel_scale(
    scale: jax.Array, matmul_mode: config.MatmulMode
) -> jax.Array:
  """Upcasts subchannel scales to f32 so the gate/up interleave is free.

  Interleaving 128-lane chunks only moves whole vregs in a 32-bit layout.
  Block-scaled scales are returned as is.

  Args:
    scale: Weight scale tile.
    matmul_mode: Matmul mode that consumes the scale.

  Returns:
    The scale.
  """
  match matmul_mode:
    case config.MatmulMode.BLOCK_SCALED:
      return scale
    case (
        config.MatmulMode.UNQUANTIZED
        | config.MatmulMode.QUANTIZED
        | config.MatmulMode.WEIGHT_ONLY_SCALE_AFTER
        | config.MatmulMode.WEIGHT_ONLY_SCALE_BEFORE
    ):
      return scale.astype(jnp.float32)
    case _:
      typing.assert_never(matmul_mode)


def load_weight_scale(
    w_ref: data_ref.WeightRef[hijax.TransformedRef],
    matmul_mode: config.MatmulMode,
) -> jax.Array:
  """Loads expert weight scales into VREG, interleaving fused lanes."""
  match w_ref:
    case data_ref.SingleWeightRef(scale=scale):
      assert scale is not None
      return scale[...]
    case data_ref.FusedWeightRef(gate=gate, up=up):
      assert gate.scale is not None and up.scale is not None
      return layout_util.large_interleave_lane(
          _upcast_subchannel_scale(gate.scale[...], matmul_mode),
          _upcast_subchannel_scale(up.scale[...], matmul_mode),
      )
    case data_ref.ContiguousFusedWeightRef(scale=scale):
      assert scale is not None
      # Split along last axis: subchannel scales are 3D, block scales are 2D.
      s_gate, s_up = jnp.split(
          _upcast_subchannel_scale(scale[...], matmul_mode), 2, axis=-1
      )
      return layout_util.large_interleave_lane(s_gate, s_up)
    case _:
      typing.assert_never(w_ref)


def load_weight_bias(
    w_ref: data_ref.WeightRef[hijax.TransformedRef],
) -> jax.Array:
  """Loads an expert weight bias tile into VREG, interleaving fused lanes."""
  match w_ref:
    case data_ref.SingleWeightRef(bias=bias):
      assert bias is not None
      return bias[...]
    case data_ref.FusedWeightRef(gate=gate, up=up):
      assert gate.bias is not None and up.bias is not None
      return layout_util.large_interleave_lane(gate.bias[...], up.bias[...])
    case data_ref.ContiguousFusedWeightRef(bias=bias):
      assert bias is not None
      b_gate, b_up = jnp.split(bias[...], 2, axis=1)
      return layout_util.large_interleave_lane(b_gate, b_up)
    case _:
      typing.assert_never(w_ref)


def load_weight_global_scale(
    w_ref: data_ref.WeightRef[hijax.TransformedRef],
) -> jax.Array:
  """Loads an expert `[1, out]` global scale tile, interleaving fused lanes."""
  match w_ref:
    case data_ref.SingleWeightRef(global_scale=global_scale):
      assert global_scale is not None
      return global_scale[...]
    case data_ref.FusedWeightRef(gate=gate, up=up):
      assert gate.global_scale is not None and up.global_scale is not None
      return layout_util.large_interleave_lane(
          gate.global_scale[...], up.global_scale[...]
      )
    case data_ref.ContiguousFusedWeightRef(global_scale=global_scale):
      assert global_scale is not None
      g_gate, g_up = jnp.split(global_scale[...], 2, axis=1)
      return layout_util.large_interleave_lane(g_gate, g_up)
    case _:
      typing.assert_never(w_ref)


def store_quant_stash(
    slot_ref: data_ref.QuantStashSlotRef,
    value: jax.Array,
    scale: jax.Array,
    inv_scale: jax.Array,
) -> None:
  """Stashes `value` and its precomputed quantization scales in VMEM."""
  rows, cols = value.shape
  stash_dtype = slot_ref.stash.dtype
  num_chunks, *chunk_shape = map(int, slot_ref.stash.shape)
  total = num_chunks * layout_util.to_large_shape(chunk_shape)[1]
  padded = jnp.pad(value, ((0, 0), (0, total - cols)))
  chunks = jnp.split(padded, num_chunks, axis=-1)
  for chunk, chunk_value in enumerate(chunks):
    layout_util.store_large_to_compact(
        slot_ref.stash.at[chunk, :rows], chunk_value
    )
  slot_ref.scale[:rows] = scale
  packed_inv = pltpu.pack_elementwise(
      [inv_scale, inv_scale], packed_dtype=stash_dtype
  )
  inv_u32_ref = slot_ref.inv_scale.bitcast(jnp.uint32)
  for word in range(slot_ref.ratio):
    inv_u32_ref[pl.ds(word, rows, stride=slot_ref.ratio)] = packed_inv


def load_quant_stash_rows(
    slot_ref: data_ref.QuantStashSlotRef,
    *,
    first_row: int,
    num_rows: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Loads `num_rows` stashed chunks, scales, and reciprocal scales."""
  num_chunks = slot_ref.stash.shape[0]
  lanes = slot_ref.scale.shape[-1]
  stash_dtype = slot_ref.stash.dtype
  stash_rows = pl.ds(slot_ref.ratio * first_row, slot_ref.ratio * num_rows)
  out_packing = slot_ref.ratio * layout_util.get_packing(stash_dtype)
  inv_rows = pl.ds(out_packing * first_row, out_packing * num_rows)
  stash_u32_ref = slot_ref.stash.bitcast(jnp.uint32)

  words = stash_u32_ref.reshape(num_chunks, -1, lanes)
  stashed = pltpu.bitcast(words[:, stash_rows], stash_dtype)
  return (
      stashed,
      slot_ref.scale[pl.ds(first_row, num_rows)],
      slot_ref.inv_scale[inv_rows],
  )


def load_out_acc(acc_ref: hijax.TransformedRef, num_rows: int) -> jax.Array:
  """Loads the partial output sum for `num_rows` active rows from VMEM."""
  return acc_ref[:num_rows]


def store_out_acc(acc_ref: hijax.TransformedRef, value: jax.Array) -> None:
  """Stores the partial output sum `value` for its active rows into VMEM."""
  acc_ref[: value.shape[0]] = value
