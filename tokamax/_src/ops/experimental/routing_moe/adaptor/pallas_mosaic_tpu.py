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
"""Pallas Mosaic TPU implementation of the Routing MoE op."""

import dataclasses
import itertools
import math
from typing import Annotated, ClassVar
import jax
import jax.numpy as jnp
from jaxtyping import Array
from jaxtyping import Float
from jaxtyping import Int
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.routing_moe.adaptor import base
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import config as moe_config_lib
from tokamax._src.ops.experimental.routing_moe.layer import modular
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib
from typing_extensions import override


def _validate_dtype_name(value: jax.typing.DTypeLike) -> str:
  try:
    return jnp.dtype(value).name
  except TypeError as e:
    raise ValueError(f"Invalid dtype: {value!r}") from e


type _DTypeName = Annotated[
    jax.typing.DTypeLike,
    pydantic.PlainValidator(_validate_dtype_name),
]


def _to_activation_format(
    dtype: jax.typing.DTypeLike | None,
) -> out_format.ActivationFormat | None:
  if dtype is None:
    return None
  resolved = jnp.dtype(dtype)
  quant = (
      out_format.auto_quant if jax.dtypes.itemsize_bits(resolved) <= 8 else None
  )
  return out_format.ActivationFormat(dtype=resolved, quant=quant)


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Autotuning parameters for the routing MoE implementation.

  Fields mirror `RoutingMoEPlan` and `RoutingGmmPlan` execution overrides.
  """

  remote_scatter: bool | None = None
  gather_dtype: _DTypeName | None = None
  scatter_dtype: _DTypeName | None = None
  quant_gather_min_global_tokens: pydantic.NonNegativeInt | None = None
  tile_m: pydantic.PositiveInt | None = None
  tile_k: pydantic.PositiveInt | None = None
  tile_k2: pydantic.PositiveInt | None = None
  tile_n: pydantic.PositiveInt | None = None
  bucket_base: pydantic.PositiveInt | None = None
  num_xo_buffers: pydantic.PositiveInt | None = None
  num_w_buffers: pydantic.PositiveInt | None = None
  num_stash_buffers: pydantic.PositiveInt | None = None
  acc_dtype: _DTypeName | None = None
  matmul_dtype: _DTypeName | None = None
  w2_matmul_dtype: _DTypeName | None = None
  x_quant_block_size: pydantic.PositiveInt | None = None
  stash_dtype: _DTypeName | None = None
  fuse_up_and_down: bool | None = None
  vmem_limit_bytes: pydantic.PositiveInt | None = None
  live_group_walk: bool | None = None
  smem_indices: bool | None = None
  weight_lookahead: bool | None = None
  prefetched_x: bool | None = None
  vmem_usage_fraction: (
      Annotated[float, pydantic.Field(gt=0.0, le=1.0)] | None
  ) = None
  max_num_w_buffers: pydantic.PositiveInt | None = None
  max_num_xo_buffers: pydantic.PositiveInt | None = None
  max_tile_m: pydantic.PositiveInt | None = None
  max_num_buckets: pydantic.PositiveInt | None = None
  dma_floor_divisor: pydantic.PositiveInt | None = None


def _build_moe_plan(config: Config) -> moe_plan_lib.RoutingMoEPlan:
  """Maps a Pydantic `Config` into a `RoutingMoEPlan`."""
  gmm_plan = gmm_plan_lib.RoutingGmmPlan(
      tile_m=config.tile_m,
      tile_k=config.tile_k,
      tile_k2=config.tile_k2,
      tile_n=config.tile_n,
      bucket_base=config.bucket_base,
      num_xo_buffers=config.num_xo_buffers,
      num_w_buffers=config.num_w_buffers,
      num_stash_buffers=config.num_stash_buffers,
      acc_dtype=config.acc_dtype,
      matmul_dtype=config.matmul_dtype,
      w2_matmul_dtype=config.w2_matmul_dtype,
      x_quant_block_size=config.x_quant_block_size,
      stash_dtype=config.stash_dtype,
      fuse_up_and_down=config.fuse_up_and_down,
      vmem_limit_bytes=config.vmem_limit_bytes,
      live_group_walk=config.live_group_walk,
      smem_indices=config.smem_indices,
      weight_lookahead=config.weight_lookahead,
      prefetched_x=config.prefetched_x,
      vmem_usage_fraction=config.vmem_usage_fraction,
      max_num_w_buffers=config.max_num_w_buffers,
      max_num_xo_buffers=config.max_num_xo_buffers,
      max_tile_m=config.max_tile_m,
      max_num_buckets=config.max_num_buckets,
      dma_floor_divisor=config.dma_floor_divisor,
  )
  return moe_plan_lib.RoutingMoEPlan(
      remote_scatter=config.remote_scatter,
      gather_format=_to_activation_format(config.gather_dtype),
      scatter_format=_to_activation_format(config.scatter_dtype),
      gmm_plan=gmm_plan,
      quant_gather_min_global_tokens=config.quant_gather_min_global_tokens,
  )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class RoutingMoePartitionSpecs:
  """Input and output `PartitionSpec`s for sharded `routing_moe` tensors."""

  hidden_states: jax.sharding.PartitionSpec
  topk_weights: jax.sharding.PartitionSpec
  topk_indices: jax.sharding.PartitionSpec
  w1: jax.sharding.PartitionSpec
  w2: jax.sharding.PartitionSpec
  w1_scale: jax.sharding.PartitionSpec
  w2_scale: jax.sharding.PartitionSpec
  w1_bias: jax.sharding.PartitionSpec
  w2_bias: jax.sharding.PartitionSpec
  ep_shard_idx: jax.sharding.PartitionSpec
  output: jax.sharding.PartitionSpec

  @property
  def input_specs(self) -> tuple[jax.sharding.PartitionSpec, ...]:
    """Positional input `PartitionSpec` tuple matching `_fwd` tensor args."""
    return (
        self.hidden_states,
        self.topk_weights,
        self.topk_indices,
        self.w1,
        self.w2,
        self.w1_scale,
        self.w2_scale,
        self.w1_bias,
        self.w2_bias,
        self.ep_shard_idx,
    )

  @property
  def output_specs(self) -> tuple[jax.sharding.PartitionSpec, ...]:
    """Output `PartitionSpec` tuple matching `_fwd` output."""
    return (self.output,)


def _representative_weight_specs(
    scale_ndim: int | None,
    *,
    ep_size: int,
    tp_size: int,
    w2_scale_per_channel: bool,
) -> tuple[tensor_spec.WeightSpec, tensor_spec.WeightSpec]:
  """Returns dummy weight specs sufficient to resolve scale `PartitionSpec`s."""
  if w2_scale_per_channel and scale_ndim != 4:
    raise ValueError("w2_scale_per_channel=True requires scale_ndim=4.")
  inter = 2 * tp_size
  match scale_ndim:
    case None:
      w_dtype = jnp.dtype(jnp.bfloat16)
      w1_quant = None
      w2_quant = None
    case 3:
      w_dtype = jnp.dtype(jnp.float8_e4m3fn)
      w1_quant = tensor_spec.BlockScaledQuantSpec(scale_rows=1)
      w2_quant = tensor_spec.BlockScaledQuantSpec(scale_rows=tp_size)
    case 4:
      w_dtype = jnp.dtype(jnp.float8_e4m3fn)
      w1_quant = tensor_spec.SubchannelQuantSpec(
          block_size=2,
          is_replicated_scale=False,
          scale_dtype=jnp.dtype(jnp.float32),
      )
      w2_quant = tensor_spec.SubchannelQuantSpec(
          block_size=inter if w2_scale_per_channel else 1,
          is_replicated_scale=False,
          scale_dtype=jnp.dtype(jnp.float32),
      )
    case _:
      raise ValueError(
          f"Unsupported scale_ndim={scale_ndim}; expected None, 3, or 4."
      )
  w1_spec = tensor_spec.WeightSpec(
      group_size=ep_size,
      in_size=2,
      out_size=2 * inter,
      dtype=w_dtype,
      quant=w1_quant,
      has_bias=False,
      has_global_scale=False,
      fused_gate_up=True,
  )
  w2_spec = tensor_spec.WeightSpec(
      group_size=ep_size,
      in_size=inter,
      out_size=2,
      dtype=w_dtype,
      quant=w2_quant,
      has_bias=False,
      has_global_scale=False,
      fused_gate_up=False,
  )
  return w1_spec, w2_spec


def get_partition_specs(
    *,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    ep_axis: tensor_spec.AxisSpec = None,
    tp_axis: tensor_spec.AxisSpec = None,
    use_sp: bool = False,
    reduce_output: bool = True,
    activation: str = "silu",
    scale_ndim: int | None = None,
    w2_scale_per_channel: bool = False,
    config: Config | None = None,
) -> RoutingMoePartitionSpecs:
  """Resolves input and output `PartitionSpec`s for sharded execution."""
  ep_axes = tensor_spec.normalize_axis(ep_axis)
  tp_axes = tensor_spec.normalize_axis(tp_axis)
  ep_size = math.prod(mesh.shape[ax] for ax in ep_axes if ax in mesh.shape)
  tp_size = math.prod(mesh.shape[ax] for ax in tp_axes if ax in mesh.shape)
  x_spec = tensor_spec.ActivationSpec(
      row_size=ep_size * tp_size,
      col_size=2,
      dtype=jnp.dtype(jnp.bfloat16),
      quant=None,
  )
  w1_spec, w2_spec = _representative_weight_specs(
      scale_ndim,
      ep_size=ep_size,
      tp_size=tp_size,
      w2_scale_per_channel=w2_scale_per_channel,
  )
  moe_spec = moe_spec_lib.RoutingMoESpec.create(
      x=x_spec,
      topk=1,
      w1=w1_spec,
      w2=w2_spec,
      activation=activation,
      mesh=mesh,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      use_sp=use_sp,
      reduce_output=reduce_output,
  )
  moe_plan = _build_moe_plan(Config() if config is None else config)
  resolved_plan = moe_plan_lib.ResolvedMoEPlan.create(moe_plan, spec=moe_spec)
  _ = moe_config_lib.RoutingMoEConfig(spec=moe_spec, plan=resolved_plan)
  return RoutingMoePartitionSpecs(
      hidden_states=moe_spec.act_pspec,
      topk_weights=moe_spec.act_pspec,
      topk_indices=moe_spec.act_pspec,
      w1=moe_spec.w1_pspec,
      w2=moe_spec.w2_pspec,
      w1_scale=moe_spec.w1_scale_pspec,
      w2_scale=moe_spec.w2_scale_pspec,
      w1_bias=moe_spec.w1_bias_pspec,
      w2_bias=moe_spec.w2_bias_pspec,
      ep_shard_idx=moe_spec.ep_shard_idx_pspec,
      output=moe_spec.out_pspec,
  )


class PallasMosaicTpuRoutingMoe(base.RoutingMoe[Config]):
  """Mosaic TPU implementation for routing MoE."""

  config_cls: ClassVar[type[Config]] = Config

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      hidden_states: Float[Array, "T H"],
      topk_weights: Float[Array, "T K"],
      topk_indices: Int[Array, "T K"],
      w1: Array,
      w2: Array,
      w1_scale: Array | None = None,
      w2_scale: Array | None = None,
      w1_bias: Array | None = None,
      w2_bias: Array | None = None,
      mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
      activation: str = "silu",
      tp_axis: tensor_spec.AxisSpec = None,
      ep_axis: tensor_spec.AxisSpec = None,
      use_sp: bool = False,
      reduce_output: bool = True,
      ep_shard_idx: Int[Array, "S"] | None = None,
      *,
      return_residuals: bool = False,
      config: Config | None = None,
  ) -> tuple[jax.Array, None]:
    del return_residuals
    if ep_shard_idx is not None and not tensor_spec.normalize_axis(ep_axis):
      raise ValueError("ep_shard_idx requires ep_axis to be set.")
    if config is None:
      config = Config()
    if not isinstance(mesh, (jax.sharding.Mesh, jax.sharding.AbstractMesh)):
      raise NotImplementedError("Routing MoE requires a device mesh.")

    # TODO: Tighten `ExtendedTpuInfo.is_dtype_supported` to also gate
    # pre-v5 FP8 and unsupported FP8 variants (currently only rejects
    # `float4_e2m1fn` on pre-v7).
    out = modular.routing_moe(
        hidden_states=hidden_states,
        topk_weights=topk_weights.astype(jnp.float32),
        topk_indices=topk_indices.astype(jnp.int32),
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
        plan=_build_moe_plan(config),
        ep_shard_idx=(
            None if ep_shard_idx is None else ep_shard_idx.astype(jnp.int32)
        ),
    )
    return out, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    del ba
    return Config()

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    tile_m_candidates = (64, 128, 256)
    buffer_candidates = ((3, 2), (3, 3), (4, 2), (4, 3))
    args = ba.arguments
    allow_remote_scatter = (
        bool(tensor_spec.normalize_axis(args.get("ep_axis")))
        and not tensor_spec.normalize_axis(args.get("tp_axis"))
        and args.get("reduce_output", True)
    )
    remote_scatter_candidates = (
        (False, True) if allow_remote_scatter else (False,)
    )
    return {
        Config(
            remote_scatter=remote_scatter,
            tile_m=tile_m,
            num_xo_buffers=num_xo_buffers,
            num_w_buffers=num_w_buffers,
        )
        for tile_m, (
            num_xo_buffers,
            num_w_buffers,
        ), remote_scatter in itertools.product(
            tile_m_candidates,
            buffer_candidates,
            remote_scatter_candidates,
        )
    }

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "tpu"
