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
    and split/broadcast static quantization scales `act_scales`, or None when
    `cfg.compute.static_quant` is None.
  """
  vmem_ref = pltpu.annotate(vmem_ref, no_hazard_no_deps=True)
  act = layout_util.load_compact_to_large(vmem_ref, cfg.plan.tile_k)
  if cfg.compute.static_quant is None:
    return act, None
  assert cfg.num_k == 1
  quant = cfg.x.spec.quant
  assert isinstance(quant, spec_lib.SubchannelQuantSpec)
  raw_scale = _load_compact_scale_chunks(
      vmem_ref,
      num_logical_chunks=cfg.x.spec.num_logical_chunks,
      num_scale_chunks=cfg.x.spec.num_scale_chunks,
      lanes=cfg.tpu_info.num_lanes,
  )
  n_tile = cfg.plan.w_tile_n * (2 if cfg.spec.is_fused_act else 1)
  num_split = pl.cdiv(cfg.plan.tile_k, quant.block_size)
  act_scales = layout_util.split_along_lane(
      raw_scale,
      num_split,
      is_replicated=quant.is_replicated_scale,
      broadcast_size=min(n_tile, cfg.tpu_info.mxu_column_size),
      lanesize=cfg.tpu_info.num_lanes,
  )
  return act, act_scales


def store_out(vmem_ref: hijax.TransformedRef, value: jax.Array) -> None:
  """Stores `[rows, tile_n]` large-layout output VREGs into compact VMEM."""
  vmem_ref = pltpu.annotate(vmem_ref, no_hazard_no_deps=True)
  layout_util.store_large_to_compact(vmem_ref, value)


def store_quant_out_scale(
    vmem_ref: hijax.TransformedRef,
    scale: jax.Array,
    *,
    num_chunks: int,
) -> None:
  """Stores per-lane f32 quantization scales into the trailing scale chunk."""
  layout_util.store_compact_chunk(
      vmem_ref, 0, num_chunks, pltpu.bitcast(scale, jnp.uint32)
  )


def store_quant_out_chunk(
    vmem_ref: hijax.TransformedRef,
    first_row: int,
    chunk: int,
    value: jax.Array,
) -> None:
  """Stores one quantized compact chunk starting at `first_row` into VMEM."""
  layout_util.store_compact_chunk(
      vmem_ref, first_row, chunk, pltpu.bitcast(value, jnp.uint32)
  )


def store_quant_out_even_chunk(
    vmem_ref: hijax.TransformedRef,
    chunk: int,
    lo_q: jax.Array,
    hi_q: jax.Array,
) -> None:
  """Repacks row-paired quantized 1-byte words into even and odd compact rows.

  Args:
    vmem_ref: Compact `[even_rows, stride, 4, lanes]` destination VMEM ref.
    chunk: Logical chunk index within each compact row.
    lo_q: Quantized bytes where word `k` holds `[c0[2k], c1[2k], c0[2k+1],
      c1[2k+1]]`.
    hi_q: Quantized bytes where word `k` holds `[c2[2k], c3[2k], c2[2k+1],
      c3[2k+1]]`.
  """
  stride, _, lanes = map(int, vmem_ref.shape[1:])
  lo_words = pltpu.bitcast(lo_q, jnp.uint32)
  hi_words = pltpu.bitcast(hi_q, jnp.uint32)
  words = vmem_ref.bitcast(jnp.uint32).reshape(-1, lanes)
  words[chunk :: stride * 2] = pltpu.pack_elementwise(
      [lo_words, hi_words], packed_dtype=jnp.uint16
  )
  words[chunk + stride :: stride * 2] = pltpu.pack_elementwise(
      [
          jnp.bitwise_right_shift(lo_words, 16),
          jnp.bitwise_right_shift(hi_words, 16),
      ],
      packed_dtype=jnp.uint16,
  )


def interleave_u32_as_bf16(
    scratch_ref: hijax.TransformedRef,
    even: jax.Array,
    odd: jax.Array,
) -> jax.Array:
  """Interleaves `even` and `odd` u32 rows in `scratch_ref` and loads bf16."""
  scratch_ref[0::2] = even
  scratch_ref[1::2] = odd
  return pltpu.bitcast(scratch_ref[...], jnp.bfloat16)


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
      raise TypeError(f"Unsupported weight ref: {type(w_ref)}")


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
  if matmul_mode != config.MatmulMode.BLOCK_SCALED:
    return scale.astype(jnp.float32)
  return scale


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
      raise TypeError(f"Unsupported weight ref: {type(w_ref)}")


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
      raise TypeError(f"Unsupported weight ref: {type(w_ref)}")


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
      raise TypeError(f"Unsupported weight ref: {type(w_ref)}")


def load_out_acc(acc_ref: hijax.TransformedRef, num_rows: int) -> jax.Array:
  """Loads the partial output sum for `num_rows` active rows from VMEM."""
  return acc_ref[:num_rows]


def store_out_acc(acc_ref: hijax.TransformedRef, value: jax.Array) -> None:
  """Stores the partial output sum `value` for its active rows into VMEM."""
  acc_ref[: value.shape[0]] = value
