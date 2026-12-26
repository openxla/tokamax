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
"""Tokamax sharded PyTorch TPU builder for Pallas Mosaic TPU Routing MoE."""

import dataclasses
import functools
import json
import math
import pathlib
import threading
from typing import Any

import jax
import pydantic
from tokamax._src.ops.experimental.routing_moe.adaptor import pallas_mosaic_tpu as jax_pallas_mosaic_tpu
from tokamax.experimental.torch_tpu.ops import torch_utils
import torch
import torch_tpu  # pylint: disable=unused-import

Config = jax_pallas_mosaic_tpu.Config
RoutingMoePartitionSpecs = jax_pallas_mosaic_tpu.RoutingMoePartitionSpecs
get_partition_specs = jax_pallas_mosaic_tpu.get_partition_specs

_CONFIG_ADAPTER = pydantic.TypeAdapter(Config)
_REGISTERED_OPS_BY_NAME: dict[str, "ShardedRoutingMoeOp"] = {}
_REGISTRATION_LOCK = threading.Lock()


def _validate_scales(
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    *,
    scale_ndim: int | None,
    tp_axis: str | None,
    w2_scale_per_channel: bool,
) -> None:
  """Validates weight scale tensors against registration-time PartitionSpecs."""
  if scale_ndim is None:
    if w1_scale is not None or w2_scale is not None:
      raise ValueError(
          "Op was built with scale_ndim=None (unquantized), but scale tensors"
          " were passed."
      )
    return
  if w1_scale is None or w2_scale is None:
    raise ValueError(
        f"Op was built with scale_ndim={scale_ndim}, so both w1_scale and"
        " w2_scale must be provided."
    )
  if w1_scale.ndim != scale_ndim or w2_scale.ndim != scale_ndim:
    raise ValueError(
        f"Expected {scale_ndim}D w1_scale/w2_scale matching scale_ndim,"
        f" got {w1_scale.ndim}D and {w2_scale.ndim}D."
    )
  if (
      scale_ndim == 4
      and tp_axis is not None
      and w2_scale_per_channel
      and w2_scale.shape[1] != 1
  ):
    raise ValueError(
        f"w2_scale.shape[1]={w2_scale.shape[1]} must be 1 when"
        f" w2_scale_per_channel=True on tp_axis={tp_axis!r}."
    )


def _prepare_ep_shard_idx(
    ep_shard_idx: torch.Tensor | None,
    *,
    ep_axis: str | None,
) -> torch.Tensor | None:
  """Normalizes and validates `ep_shard_idx` for torch_tpu SPMD execution."""
  if ep_axis is None and ep_shard_idx is not None:
    raise ValueError("ep_shard_idx requires ep_axis to be set.")
  if ep_axis is not None and ep_shard_idx is None:
    raise ValueError(
        "ep_shard_idx is required when ep_axis is set under torch_tpu"
        " (lax.axis_index is not supported by torch_tpu SPMD lowering)."
    )
  if ep_shard_idx is None:
    return None
  if (
      ep_shard_idx.dtype.is_floating_point
      or ep_shard_idx.dtype.is_complex
      or ep_shard_idx.dtype == torch.bool
  ):
    raise ValueError(
        f"ep_shard_idx must have an integer dtype, got {ep_shard_idx.dtype}."
    )
  ep_shard_idx = ep_shard_idx.to(torch.int32)
  if ep_shard_idx.ndim == 0:
    ep_shard_idx = ep_shard_idx.reshape(1)
  if ep_shard_idx.shape != (1,):
    raise ValueError(
        "ep_shard_idx must be a local scalar or shape (1,) tensor per rank,"
        f" got shape {tuple(ep_shard_idx.shape)}."
    )
  return ep_shard_idx


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class ShardedRoutingMoeOp:
  """Registered sharded Routing MoE custom op callable on PyTorch tensors."""

  op: Any
  jax_op_name: str
  partition_specs: RoutingMoePartitionSpecs
  ep_axis: str | None
  tp_axis: str | None
  scale_ndim: int | None
  w2_scale_per_channel: bool

  def __call__(
      self,
      hidden_states: torch.Tensor,
      topk_weights: torch.Tensor,
      topk_indices: torch.Tensor,
      w1: torch.Tensor,
      w2: torch.Tensor,
      w1_scale: torch.Tensor | None = None,
      w2_scale: torch.Tensor | None = None,
      w1_bias: torch.Tensor | None = None,
      w2_bias: torch.Tensor | None = None,
      ep_shard_idx: torch.Tensor | None = None,
  ) -> torch.Tensor:
    _validate_scales(
        w1_scale,
        w2_scale,
        scale_ndim=self.scale_ndim,
        tp_axis=self.tp_axis,
        w2_scale_per_channel=self.w2_scale_per_channel,
    )
    ep_shard_idx = _prepare_ep_shard_idx(ep_shard_idx, ep_axis=self.ep_axis)
    return self.op(
        hidden_states,
        topk_weights,
        topk_indices.to(torch.int32),
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        ep_shard_idx,
    )


def _op_cache_extra(
    *,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    use_sp: bool,
    reduce_output: bool,
    scale_ndim: int | None,
    w2_scale_per_channel: bool,
    config: Config,
) -> str:
  """Serializes registration-time parameters into a deterministic cache key."""
  device_ids = (
      [int(d.id) for d in mesh.devices.flat]
      if isinstance(mesh, jax.sharding.Mesh)
      else []
  )
  abstract_device_obj = mesh.abstract_mesh.abstract_device
  abstract_device = (
      None if abstract_device_obj is None else str(abstract_device_obj)
  )
  payload = dict(
      axis_names=list(mesh.axis_names),
      axis_sizes=list(mesh.axis_sizes),
      axis_types=[t.name for t in mesh.axis_types],
      device_ids=device_ids,
      abstract_device=abstract_device,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      activation=activation,
      use_sp=use_sp,
      reduce_output=reduce_output,
      scale_ndim=scale_ndim,
      w2_scale_per_channel=w2_scale_per_channel,
      config=_CONFIG_ADAPTER.dump_python(config, mode="json"),
  )
  return json.dumps(payload, sort_keys=True)


@functools.cache
def _build_routing_moe_cached(
    *,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    use_sp: bool,
    reduce_output: bool,
    scale_ndim: int | None,
    w2_scale_per_channel: bool,
    config: Config,
) -> ShardedRoutingMoeOp:
  """Registers and caches a `ShardedRoutingMoeOp` for normalized args."""
  specs = get_partition_specs(
      mesh=mesh,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      use_sp=use_sp,
      reduce_output=reduce_output,
      activation=activation,
      scale_ndim=scale_ndim,
      w2_scale_per_channel=w2_scale_per_channel,
      config=config,
  )
  moe_op = jax_pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe()

  def _routing_moe_jax(
      hidden_states: jax.Array,
      topk_weights: jax.Array,
      topk_indices: jax.Array,
      w1: jax.Array,
      w2: jax.Array,
      w1_scale: jax.Array | None,
      w2_scale: jax.Array | None,
      w1_bias: jax.Array | None,
      w2_bias: jax.Array | None,
      ep_shard_idx: jax.Array | None,
  ) -> jax.Array:
    out, _ = moe_op._fwd(  # pylint: disable=protected-access
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_indices=topk_indices,
        w1=w1,
        w2=w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        mesh=mesh,
        activation=activation,
        tp_axis=tp_axis,
        ep_axis=ep_axis,
        use_sp=use_sp,
        reduce_output=reduce_output,
        ep_shard_idx=ep_shard_idx,
        config=config,
    )
    return out

  routing_moe_root = pathlib.Path(jax_pallas_mosaic_tpu.__file__).parents[1]
  extra = _op_cache_extra(
      mesh=mesh,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      activation=activation,
      use_sp=use_sp,
      reduce_output=reduce_output,
      scale_ndim=scale_ndim,
      w2_scale_per_channel=w2_scale_per_channel,
      config=config,
  )
  op_name = torch_utils.hashed_op_name(
      "tokamax::pallas_mosaic_tpu_routing_moe",
      pathlib.Path(__file__),
      routing_moe_root,
      extra=extra,
  )
  output_token_multiplier = (
      math.prod(mesh.shape[ax] for ax in (ep_axis, tp_axis) if ax is not None)
      if use_sp and not reduce_output
      else 1
  )

  def _fake_impl(
      hidden_states: torch.Tensor,
      *_inputs: torch.Tensor | None,
  ) -> torch.Tensor:
    return hidden_states.new_empty(
        (hidden_states.shape[0] * output_token_multiplier,)
        + hidden_states.shape[1:],
        dtype=torch.bfloat16,
    )

  with _REGISTRATION_LOCK:
    if (cached := _REGISTERED_OPS_BY_NAME.get(op_name)) is not None:
      return cached
    registered_op = torch.tpu.pallas.jax_op(
        op_name,
        _routing_moe_jax,
        mesh=mesh,
        input_partition_specs=specs.input_specs,
        output_partition_specs=specs.output_specs,
    )
    registered_op.register_fake(_fake_impl)
    sharded_op = ShardedRoutingMoeOp(
        op=registered_op,
        jax_op_name=op_name,
        partition_specs=specs,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        scale_ndim=scale_ndim,
        w2_scale_per_channel=w2_scale_per_channel,
    )
    _REGISTERED_OPS_BY_NAME[op_name] = sharded_op
    return sharded_op


def build_routing_moe(
    *,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    ep_axis: str | None = None,
    tp_axis: str | None = None,
    activation: str = "silu",
    use_sp: bool = False,
    reduce_output: bool = True,
    scale_ndim: int | None = None,
    w2_scale_per_channel: bool = False,
    config: Config | None = None,
) -> ShardedRoutingMoeOp:
  """Builds and caches a sharded PyTorch TPU custom op for Routing MoE.

  Args:
    mesh: Device mesh (or `AbstractMesh` for export/tracing) over serving ranks.
    ep_axis: Expert parallelism mesh axis name, or `None` if unsharded on EP.
    tp_axis: Tensor parallelism mesh axis name, or `None` if unsharded on TP.
    activation: Gated activation between gate/up and down projections.
    use_sp: Whether token activations and routing metadata are sequence-sharded.
    reduce_output: Whether the kernel reduces partial outputs across devices.
    scale_ndim: Weight scale rank (`3` for block-scaled, `4` for subchannel, or
      `None` for unquantized weights).
    w2_scale_per_channel: Set `True` when 4D `w2_scale` has a single block
      shared across TP shards (`num_blocks == 1`).
    config: Optional `Config` overriding `RoutingMoEPlan` / `RoutingGmmPlan`
      fields; `None` delegates to built-in heuristics.

  Returns:
    A cached `ShardedRoutingMoeOp` callable on PyTorch tensors.
  """
  return _build_routing_moe_cached(
      mesh=mesh,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      activation=activation,
      use_sp=use_sp,
      reduce_output=reduce_output,
      scale_ndim=scale_ndim,
      w2_scale_per_channel=w2_scale_per_channel,
      config=Config() if config is None else config,
  )
