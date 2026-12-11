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
"""CPU-only AOT compilation tests measuring routing_gmm VMEM estimate error."""

from collections.abc import Sequence
import dataclasses
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import hijax
from jax.experimental import topologies
from jax.extend import core as jax_core
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import config as gmm_config
from tokamax._src.ops.experimental.routing_moe.gmm import kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()

_WeightTuple = tuple[jax.Array, jax.Array | None, jax.Array | None]


def _with_sharding(tree, mesh: sharding.Mesh, spec: sharding.PartitionSpec):
  """Attaches `NamedSharding(mesh, spec)` to every `ShapeDtypeStruct` leaf."""
  named = sharding.NamedSharding(mesh, spec)
  return jax.tree.map(
      lambda s: jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=named), tree
  )


def _vmem_estimate_for_config(cfg: gmm_config.RoutingGmmConfig) -> int:
  """Returns `plan._vmem_estimate` in bytes for a single resolved `cfg`."""
  plan = cfg.plan
  out_quant = None
  if cfg.out.spec.quant is not None:
    out_quant = out_format_lib.ResolvedLaneStrided(
        block_col_size=out_format_lib.tile_size
    )
  # pylint: disable-next=protected-access  # Testing private VMEM estimator.
  return gmm_plan._vmem_estimate(
      x=cfg.spec.x,
      w=cfg.spec.w,
      w2=cfg.spec.w2,
      is_fused_act=cfg.spec.is_fused_act,
      matmul_dtype=plan.matmul_dtype,
      w2_matmul_dtype=plan.w2_matmul_dtype,
      acc_dtype=plan.acc_dtype,
      out_dtype=cfg.out.spec.dtype,
      out_quant=out_quant,
      tile_m=plan.tile_m,
      tile_k=plan.tile_k,
      tile_k2=plan.tile_k2,
      tile_n=plan.tile_n,
      num_xo_buffers=plan.num_xo_buffers,
      num_w_buffers=plan.num_w_buffers,
      num_stash_buffers=plan.num_stash_buffers,
      stash_dtype=plan.stash_dtype,
      tpu_info=cfg.tpu_info,
  )


def _resolve_config(
    *,
    gmm_spec: gmm_spec_lib.RoutingGmmSpec,
    out_format: out_format_lib.ActivationFormatLike | None,
    custom_plan: gmm_plan.RoutingGmmPlan | None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> gmm_config.RoutingGmmConfig:
  """Resolves the single `RoutingGmmConfig` that `routing_gmm` compiles."""
  resolved_out = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=gmm_plan.inter_dtype(gmm_spec.x),
      default_quant=out_format_lib.ResolvedLaneStrided(
          block_col_size=out_format_lib.tile_size
      ),
  )
  resolved_plan = gmm_plan.ResolvedGmmPlan.create(
      custom_plan, spec=gmm_spec, out_format=resolved_out, tpu_info=tpu_info
  )
  return gmm_config.RoutingGmmConfig.create(
      spec=gmm_spec,
      out_format=resolved_out,
      plan=resolved_plan,
      tpu_info=tpu_info,
  )


def _weight_spec(
    w: _WeightTuple, *, ep: int, fused_gate_up: bool = False
) -> tensor_spec.WeightSpec:
  """Derives the per-shard `WeightSpec` from global weight structs."""

  def _local(s: jax.Array | None) -> jax.ShapeDtypeStruct | None:
    if s is None:
      return None
    return jax.ShapeDtypeStruct((s.shape[0] // ep, *s.shape[1:]), s.dtype)

  weight, scale, bias = w
  return jax.eval_shape(
      lambda q, s, b: arg.SingleWeightWrapper.create(
          q, s, b, fused_gate_up=fused_gate_up
      ),
      _local(weight),
      _local(scale),
      _local(bias),
  ).spec


def _make_abstract_x(
    row_size: int,
    col_size: int,
    x_format: out_format_lib.ActivationFormat | None,
    mesh: sharding.Mesh,
) -> arg.ActivationWrapper[jax.ShapeDtypeStruct]:
  """Builds a replicated compact abstract activation for `x_format`."""
  resolved_format = out_format_lib.ResolvedActivationFormat.create(
      x_format,
      default_dtype=jnp.bfloat16,
      default_quant=out_format_lib.ResolvedSubchannel(
          block_size=out_format_lib.tile_size
      ),
  )
  x_spec = tensor_spec.ActivationSpec(
      row_size=row_size,
      col_size=col_size,
      dtype=resolved_format.dtype,
      quant=out_format_lib.to_quant_spec(
          resolved_format.quant, tile_col_size=col_size
      ),
  )
  x_data = _with_sharding(
      jax.ShapeDtypeStruct(x_spec.physical_compact_shape, x_spec.dtype),
      mesh,
      sharding.PartitionSpec(),
  )
  return arg.ActivationWrapper(data=x_data, scale=None, spec=x_spec)


def _make_abstract_weights_and_routing(
    case: helper_cases.Case, *, mesh: sharding.Mesh
) -> tuple[_WeightTuple, _WeightTuple, helper_inputs.Routing]:
  """Builds abstract sharded `(w1, w2, routing)` for `case`."""
  local_shape = dataclasses.replace(
      case.shape, intermediate_size=case.local_intermediate_size
  )
  moe_in = helper_inputs.MoEInputs.generate_abstract(
      local_shape, case.num_tokens, quantize=True
  )
  ep_spec = sharding.PartitionSpec(helper_cases.EP_AXIS)
  w1 = _with_sharding(
      (moe_in.w1, moe_in.w1_scale, moe_in.w1_bias), mesh, ep_spec
  )
  w2 = _with_sharding(
      (moe_in.w2, moe_in.w2_scale, moe_in.w2_bias), mesh, ep_spec
  )
  routing = _with_sharding(
      helper_inputs.Routing.make_abstract(
          case.num_tokens,
          local_shape.top_k,
          local_shape.num_experts,
          num_local_experts=case.num_local_experts,
      ),
      mesh,
      sharding.PartitionSpec(),
  )
  return w1, w2, routing


class RoutingGmmAotVmemTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    helper_hlo.skip_unless_supported(self)

  def _make_mesh(self, ep: int, topology: str) -> sharding.Mesh:
    topo = topologies.get_topology_desc(topology, platform="tpu")
    return helper_inputs.make_mesh(
        helper_cases.MoESharding(ep=ep), devices=topo.devices
    )

  def _check_single_kernel(
      self,
      case: helper_cases.Case,
      *,
      mesh: sharding.Mesh,
      x: arg.ActivationWrapper[jax.ShapeDtypeStruct],
      w: _WeightTuple,
      w2: _WeightTuple | None,
      routing: helper_inputs.Routing,
      fused_gate_up: bool,
      fuse_act: str | None,
      gather: bool,
      scatter: bool,
      remote_scatter: bool,
      out_format: out_format_lib.ActivationFormat | None,
      custom_plan: gmm_plan.RoutingGmmPlan | None,
      max_underestimate: float,
      max_overestimate: float,
  ) -> None:
    """AOT-compiles one `routing_gmm` kernel and validates its VMEM estimate."""
    ep = case.sharding.ep
    remote_axis = (helper_cases.EP_AXIS,) if remote_scatter else None
    gather_spec = None
    if gather:
      gather_spec = tensor_spec.RoutingSpec(
          num_indices=case.num_rows, remote_axis=None
      )
    scatter_spec = None
    if scatter:
      scatter_spec = tensor_spec.RoutingSpec(
          num_indices=case.num_rows, remote_axis=remote_axis
      )
    gmm_spec = gmm_spec_lib.RoutingGmmSpec(
        x=x.spec,
        w=_weight_spec(w, ep=ep, fused_gate_up=fused_gate_up),
        w2=None if w2 is None else _weight_spec(w2, ep=ep),
        gather=gather_spec,
        scatter=scatter_spec,
        num_global_groups=case.shape.num_experts,
        fuse_act=fuse_act,
        size_ep=ep if remote_scatter else 1,
        size_row_group=case.num_rows,
    )

    replicated = sharding.PartitionSpec()
    ep_spec = sharding.PartitionSpec(helper_cases.EP_AXIS)

    with jax.set_mesh(mesh):
      cfg = _resolve_config(
          gmm_spec=gmm_spec,
          out_format=out_format,
          custom_plan=custom_plan,
          tpu_info=extended_tpu_info.get_extended_tpu_info(),
      )

      def _run(x_in, w_in, w2_in, routing_in, offset_in):
        w_wrap = arg.SingleWeightWrapper.create(
            *w_in, fused_gate_up=fused_gate_up
        )
        w2_wrap = None
        if w2_in is not None:
          w2_wrap = arg.SingleWeightWrapper.create(*w2_in)
        gather_wrap = routing_in.gather if gather else None
        scatter_wrap = None
        if scatter:
          scatter_wrap = arg.RoutingWrapper.create(
              routing_in.sorted_to_flat, remote_axis=remote_axis
          )
        return kernel.routing_gmm(
            x_in,
            w_wrap,
            routing_in.group_sizes,
            w2=w2_wrap,
            row_group=routing_in.row_group,
            group_offset=offset_in,
            gather=gather_wrap,
            scatter=scatter_wrap,
            fuse_act=fuse_act,
            out_format=out_format,
            custom_plan=custom_plan,
        ).data

      def _sharded_run(x_in, w_in, w2_in, routing_in):
        group_offset = jnp.arange(
            0, case.shape.num_experts, case.num_local_experts
        )
        return jax.shard_map(
            _run,
            mesh=mesh,
            in_specs=(replicated, ep_spec, ep_spec, replicated, ep_spec),
            out_specs=ep_spec,
            check_vma=False,
        )(x_in, w_in, w2_in, routing_in, group_offset)

      compiled = jax.jit(_sharded_run).lower(x, w, w2, routing).compile()

    vmem_bytes_tuple = helper_hlo.extract_tpu_custom_call_vmem_bytes(
        helper_hlo.hlo_modules(compiled)
    )
    self.assertLen(vmem_bytes_tuple, 1)
    hlo_name, measured_bytes = vmem_bytes_tuple[0]

    self.assertStartsWith(hlo_name, cfg.kernel_name)
    estimated_bytes = _vmem_estimate_for_config(cfg)
    self.assertBetween(
        estimated_bytes,
        measured_bytes * (1 - max_underestimate),
        measured_bytes * (1 + max_overestimate),
        msg=f"{cfg.kernel_name}: est={estimated_bytes} meas={measured_bytes}",
    )

  def _check_unfused(
      self,
      case: helper_cases.Case,
      topology: str,
      *,
      gather: bool = True,
      scatter: bool = True,
      remote_scatter: bool = False,
      in_format: out_format_lib.ActivationFormat | None = None,
      out_format: out_format_lib.ActivationFormat | None = None,
      custom_plan: gmm_plan.RoutingGmmPlan | None = None,
      max_underestimate: float = 0.10,
      max_overestimate: float = 0.10,
  ) -> None:
    """Checks VMEM estimates for unfused gate/up and down `routing_gmm`."""
    if (
        in_format is not None
        and in_format.quant is not None
        and (case.shape.w_dtype is None or case.shape.w_block_scaled)
    ):
      self.skipTest("Pre-quantized x requires subchannel-quantized weights.")
    helper_util.skip_unless_supported(
        self, min_devices=case.sharding.ep, topology=topology, case=case
    )
    mesh = self._make_mesh(case.sharding.ep, topology)
    w1, w2, routing = _make_abstract_weights_and_routing(case, mesh=mesh)
    x_gate = _make_abstract_x(
        case.num_tokens if gather else case.num_rows,
        case.shape.hidden_size,
        in_format,
        mesh,
    )
    self._check_single_kernel(
        case,
        mesh=mesh,
        x=x_gate,
        w=w1,
        w2=None,
        routing=routing,
        fused_gate_up=True,
        fuse_act=case.shape.activation,
        gather=gather,
        scatter=False,
        remote_scatter=False,
        out_format=None,
        custom_plan=custom_plan,
        max_underestimate=max_underestimate,
        max_overestimate=max_overestimate,
    )
    x_down = _make_abstract_x(
        case.num_rows, case.local_intermediate_size, None, mesh
    )
    self._check_single_kernel(
        case,
        mesh=mesh,
        x=x_down,
        w=w2,
        w2=None,
        routing=routing,
        fused_gate_up=False,
        fuse_act=None,
        gather=False,
        scatter=scatter,
        remote_scatter=remote_scatter,
        out_format=out_format,
        custom_plan=custom_plan,
        max_underestimate=max_underestimate,
        max_overestimate=max_overestimate,
    )

  def _check_fused(
      self,
      case: helper_cases.Case,
      topology: str,
      *,
      gather: bool = True,
      scatter: bool = True,
      remote_scatter: bool = False,
      in_format: out_format_lib.ActivationFormat | None = None,
      out_format: out_format_lib.ActivationFormat | None = None,
      custom_plan: gmm_plan.RoutingGmmPlan | None = None,
      max_underestimate: float = 0.10,
      max_overestimate: float = 0.10,
  ) -> None:
    """Checks VMEM estimate for fused gate/up + down `routing_gmm`."""
    if (
        in_format is not None
        and in_format.quant is not None
        and (case.shape.w_dtype is None or case.shape.w_block_scaled)
    ):
      self.skipTest("Pre-quantized x requires subchannel-quantized weights.")
    helper_util.skip_unless_supported(
        self, min_devices=case.sharding.ep, topology=topology, case=case
    )
    mesh = self._make_mesh(case.sharding.ep, topology)
    w1, w2, routing = _make_abstract_weights_and_routing(case, mesh=mesh)
    x = _make_abstract_x(
        case.num_tokens if gather else case.num_rows,
        case.shape.hidden_size,
        in_format,
        mesh,
    )
    fused_plan = dataclasses.replace(
        custom_plan or gmm_plan.RoutingGmmPlan(), fuse_up_and_down=True
    )
    self._check_single_kernel(
        case,
        mesh=mesh,
        x=x,
        w=w1,
        w2=w2,
        routing=routing,
        fused_gate_up=True,
        fuse_act=case.shape.activation,
        gather=gather,
        scatter=scatter,
        remote_scatter=remote_scatter,
        out_format=out_format,
        custom_plan=fused_plan,
        max_underestimate=max_underestimate,
        max_overestimate=max_overestimate,
    )

  @parameterized.product(
      case=[
          helper_cases.BASIC_256,
          helper_cases.DECODE_16,
          helper_cases.PREFILL_8K,
          helper_cases.DECODE_64_EP8,
          helper_cases.Case("qwen_235_512", helper_shapes.QWEN_235, 512),
          helper_cases.Case(
              "qwen_235_512_ep8",
              helper_shapes.QWEN_235,
              512,
              helper_cases.MoESharding(ep=8),
          ),
          helper_cases.Case(
              "qwen_35_397b_4096", helper_shapes.QWEN_35_397B, 4096
          ),
          helper_cases.Case(
              "glm_5_3_256_ep8",
              helper_shapes.GLM_5_3,
              256,
              helper_cases.MoESharding(ep=8),
          ),
          helper_cases.Case("gpt_oss_120_64", helper_shapes.GPT_OSS_120, 64),
      ],
      in_format=[
          None,
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.Subchannel()
          ),
      ],
      out_format=[
          None,
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
          ),
      ],
      remote_scatter=[False, True],
      topology=["tpu7x=2x2x1"],
  )
  def test_unfused(
      self,
      case: helper_cases.Case,
      in_format: out_format_lib.ActivationFormat | None,
      out_format: out_format_lib.ActivationFormat | None,
      remote_scatter: bool,
      topology: str,
  ):
    self._check_unfused(
        case,
        topology,
        in_format=in_format,
        out_format=out_format,
        remote_scatter=remote_scatter,
    )

  @parameterized.product(
      case=[
          helper_cases.BASIC_256,
          helper_cases.Case(
              "qwen_35_397b_4096", helper_shapes.QWEN_35_397B, 4096
          ),
          helper_cases.Case(
              "mistral_3_large_2048", helper_shapes.MISTRAL_3_LARGE, 2048
          ),
      ],
      in_format=[
          None,
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.Subchannel()
          ),
      ],
      topology=["tpu7x=2x2x1"],
  )
  def test_unfused_direct(
      self,
      case: helper_cases.Case,
      in_format: out_format_lib.ActivationFormat | None,
      topology: str,
  ):
    self._check_unfused(
        case, topology, gather=False, scatter=False, in_format=in_format
    )

  @parameterized.product(
      case=[
          helper_cases.BASIC_256,
          helper_cases.DECODE_16,
          helper_cases.PREFILL_8K,
          helper_cases.DECODE_64_EP8,
          helper_cases.Case(
              "qwen_235_512_tp2",
              helper_shapes.QWEN_235,
              512,
              helper_cases.MoESharding(tp=2),
          ),
          helper_cases.Case(
              "qwen_235_512_ep8",
              helper_shapes.QWEN_235,
              512,
              helper_cases.MoESharding(ep=8),
          ),
          helper_cases.Case("qwen_35_397b_8", helper_shapes.QWEN_35_397B, 8),
          helper_cases.Case(
              "qwen_35_397b_4096", helper_shapes.QWEN_35_397B, 4096
          ),
          helper_cases.Case(
              "glm_5_3_256_ep8",
              helper_shapes.GLM_5_3,
              256,
              helper_cases.MoESharding(ep=8),
          ),
          helper_cases.Case(
              "gpt_oss_120_64_tp2",
              helper_shapes.GPT_OSS_120,
              64,
              helper_cases.MoESharding(tp=2),
          ),
      ],
      in_format=[
          None,
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.Subchannel()
          ),
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format_lib.Subchannel(block_size=512),
          ),
      ],
      out_format=[
          None,
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
          ),
      ],
      remote_scatter=[False, True],
      topology=["tpu7x=2x2x1"],
  )
  def test_fused(
      self,
      case: helper_cases.Case,
      in_format: out_format_lib.ActivationFormat | None,
      out_format: out_format_lib.ActivationFormat | None,
      remote_scatter: bool,
      topology: str,
  ):
    self._check_fused(
        case,
        topology,
        in_format=in_format,
        out_format=out_format,
        remote_scatter=remote_scatter,
    )

  @parameterized.product(
      case=[
          helper_cases.BASIC_256,
          helper_cases.Case(
              "qwen_35_397b_4096", helper_shapes.QWEN_35_397B, 4096
          ),
      ],
      in_format=[
          None,
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.Subchannel()
          ),
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format_lib.Subchannel(block_size=512),
          ),
      ],
      topology=["tpu7x=2x2x1"],
  )
  def test_fused_acc_f32(
      self,
      case: helper_cases.Case,
      in_format: out_format_lib.ActivationFormat | None,
      topology: str,
  ):
    self._check_fused(
        case,
        topology,
        in_format=in_format,
        custom_plan=gmm_plan.RoutingGmmPlan(acc_dtype=jnp.float32),
    )

  @parameterized.product(
      case=[
          helper_cases.Case("glm_5_3_256", helper_shapes.GLM_5_3, 256),
          helper_cases.Case(
              "glm_5_3_256_ep8",
              helper_shapes.GLM_5_3,
              256,
              helper_cases.MoESharding(ep=8),
          ),
          helper_cases.Case(
              "basic_fp8_b64_256_ep8",
              dataclasses.replace(
                  helper_shapes.BASIC,
                  name="basic_fp8_b64",
                  w_dtype=jnp.dtype(jnp.float8_e4m3fn),
                  w_quant_block_size=64,
              ),
              256,
              helper_cases.MoESharding(ep=8),
          ),
      ],
      remote_scatter=[False, True],
      topology=["tpu7x=2x2x1"],
  )
  def test_weight_only_unfused(
      self, case: helper_cases.Case, remote_scatter: bool, topology: str
  ):
    self._check_unfused(
        case,
        topology,
        remote_scatter=remote_scatter,
        custom_plan=gmm_plan.RoutingGmmPlan(matmul_dtype=jnp.bfloat16),
        max_overestimate=0.30,
    )

  @parameterized.product(
      case=[
          helper_cases.Case(
              "basic_block_scaled_256_ep4",
              dataclasses.replace(
                  helper_shapes.BASIC,
                  name="basic_block_scaled",
                  hidden_size=2048,
                  w_dtype=jnp.dtype(jnp.float8_e4m3fn),
                  w_block_scaled=True,
              ),
              256,
              helper_cases.MoESharding(ep=4),
          ),
          helper_cases.Case(
              "basic_block_scaled_bias_256_ep4",
              dataclasses.replace(
                  helper_shapes.BASIC,
                  name="basic_block_scaled_bias",
                  hidden_size=2048,
                  w_dtype=jnp.dtype(jnp.float8_e4m3fn),
                  w_block_scaled=True,
                  has_bias=True,
              ),
              256,
              helper_cases.MoESharding(ep=4),
          ),
      ],
      out_format=[
          None,
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
          ),
      ],
      remote_scatter=[False, True],
  )
  def test_block_scaled_unfused(
      self,
      case: helper_cases.Case,
      out_format: out_format_lib.ActivationFormat | None,
      remote_scatter: bool,
  ):
    self._check_unfused(
        case,
        topology="tpu8t=2x2x1",
        out_format=out_format,
        remote_scatter=remote_scatter,
    )

  @parameterized.product(
      case=[
          helper_cases.Case(
              "basic_block_scaled_256_ep4",
              dataclasses.replace(
                  helper_shapes.BASIC,
                  name="basic_block_scaled",
                  hidden_size=2048,
                  w_dtype=jnp.dtype(jnp.float8_e4m3fn),
                  w_block_scaled=True,
              ),
              256,
              helper_cases.MoESharding(ep=4),
          ),
          helper_cases.Case(
              "basic_block_scaled_bias_256_ep4",
              dataclasses.replace(
                  helper_shapes.BASIC,
                  name="basic_block_scaled_bias",
                  hidden_size=2048,
                  w_dtype=jnp.dtype(jnp.float8_e4m3fn),
                  w_block_scaled=True,
                  has_bias=True,
              ),
              256,
              helper_cases.MoESharding(ep=4),
          ),
      ],
      out_format=[
          None,
          out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
          ),
      ],
      remote_scatter=[False, True],
  )
  def test_block_scaled_fused(
      self,
      case: helper_cases.Case,
      out_format: out_format_lib.ActivationFormat | None,
      remote_scatter: bool,
  ):
    self._check_fused(
        case,
        topology="tpu8t=2x2x1",
        out_format=out_format,
        remote_scatter=remote_scatter,
    )

  @parameterized.product(
      tile_n=[512, 1024],
      remote_scatter=[False, True],
  )
  def test_n_tiled_quantized_scatter(
      self,
      tile_n: int,
      remote_scatter: bool,
  ):
    case = helper_cases.Case(
        "n_tiled_quant_scatter",
        dataclasses.replace(
            helper_shapes.BASIC,
            name="n_tiled_quant_scatter",
            hidden_size=2048,
            intermediate_size=2048,
        ),
        256,
        helper_cases.MoESharding(ep=4 if remote_scatter else 1),
    )
    self._check_unfused(
        case,
        topology="tpu7x=2x2x1",
        out_format=out_format_lib.ActivationFormat(
            dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
        ),
        remote_scatter=remote_scatter,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_n=tile_n),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="direct_io",
          gather=False,
          scatter=False,
          prefetched_x=False,
          out_format=None,
          expected_nonzero=frozenset(),
      ),
      dict(
          testcase_name="gather_only",
          gather=True,
          scatter=False,
          prefetched_x=False,
          out_format=None,
          expected_nonzero=frozenset(
              {"get", "dma_dst_loop", "dma_dst_outside_loop"}
          ),
      ),
      dict(
          testcase_name="gather_and_scatter",
          gather=True,
          scatter=True,
          prefetched_x=False,
          out_format=None,
          expected_nonzero=frozenset({
              "get",
              "dma_dst_loop",
              "dma_dst_outside_loop",
              "dma_src_loop",
          }),
      ),
      dict(
          testcase_name="prefetched_x_vmem",
          gather=True,
          scatter=False,
          prefetched_x=True,
          out_format=None,
          expected_nonzero=frozenset(),
      ),
      dict(
          testcase_name="prefetched_x_and_scatter",
          gather=True,
          scatter=True,
          prefetched_x=True,
          out_format=None,
          expected_nonzero=frozenset({"dma_src_loop"}),
      ),
      dict(
          testcase_name="gather_and_quant_scatter",
          gather=True,
          scatter=True,
          prefetched_x=False,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
          ),
          expected_nonzero=frozenset(
              {"get", "dma_dst_loop", "dma_dst_outside_loop"}
          ),
      ),
  )
  def test_no_hazard_no_deps_annotations(
      self,
      *,
      gather: bool,
      scatter: bool,
      prefetched_x: bool,
      out_format: out_format_lib.ActivationFormat | None,
      expected_nonzero: frozenset[str],
  ):
    helper_util.skip_unless_supported(
        self, min_devices=1, topology="tpu7x=1x1x1"
    )
    mesh = self._make_mesh(ep=1, topology="tpu7x=1x1x1")
    rows = 256
    cols = 512
    x_spec = tensor_spec.ActivationSpec(
        row_size=rows, col_size=cols, dtype=jnp.bfloat16.dtype, quant=None
    )
    x_data = jax.ShapeDtypeStruct(x_spec.physical_compact_shape, x_spec.dtype)
    w_data = jax.ShapeDtypeStruct((2, cols, cols), jnp.bfloat16)
    group_sizes = jax.ShapeDtypeStruct((2,), jnp.int32)
    indices = jax.ShapeDtypeStruct((rows,), jnp.int32)
    plan = gmm_plan.RoutingGmmPlan(prefetched_x=prefetched_x)

    def _trace_fn(x_arr, w_arr, gs_arr, idx_arr):
      return kernel.routing_gmm(
          arg.ActivationWrapper(data=x_arr, scale=None, spec=x_spec),
          arg.SingleWeightWrapper.create(w_arr),
          gs_arr,
          gather=arg.RoutingWrapper.create(idx_arr) if gather else None,
          scatter=arg.RoutingWrapper.create(idx_arr) if scatter else None,
          out_format=out_format,
          custom_plan=plan,
      ).data

    with jax.set_mesh(mesh):
      closed = jax.make_jaxpr(_trace_fn)(x_data, w_data, group_sizes, indices)
    counts = _collect_no_hazard_sites(closed.jaxpr)
    actual_nonzero = frozenset(k for k, v in counts.items() if v > 0)
    self.assertEqual(actual_nonzero, expected_nonzero, msg=f"counts={counts}")


def _has_no_hazard_no_deps(transforms: Sequence[Any]) -> bool:
  """Returns whether `transforms` attaches `no_hazard_no_deps=True`."""
  return any(
      type(t).__name__ == "AccessAssumptionTransform"
      and t.assumption.no_hazard_no_deps
      for t in transforms
  )


def _has_ref_no_hazard(ref: Any) -> bool:
  """Returns whether `ref` is a `TransformedRef` with `no_hazard_no_deps`."""
  return isinstance(ref, hijax.TransformedRef) and _has_no_hazard_no_deps(
      ref.transforms
  )


def _record_eqn_no_hazard(
    eqn: jax_core.JaxprEqn,
    counts: dict[str, int],
    *,
    in_while: bool,
) -> None:
  """Records `no_hazard_no_deps=True` sites on `eqn` into `counts`."""
  name = eqn.primitive.name
  if name in ("get", "swap"):
    tree = eqn.params["tree"]
    transforms = jax.tree_util.tree_unflatten(tree, [None] * tree.num_leaves)
    if _has_no_hazard_no_deps(transforms):
      counts[name] += 1
    return
  if name != "dma_start":
    return
  tree = eqn.params["tree"]
  dma_args = jax.tree_util.tree_unflatten(tree, [None] * tree.num_leaves)
  suffix = "loop" if in_while else "outside_loop"
  if _has_ref_no_hazard(dma_args[0]):
    counts[f"dma_src_{suffix}"] += 1
  if _has_ref_no_hazard(dma_args[1]):
    counts[f"dma_dst_{suffix}"] += 1


def _walk_no_hazard_sites(
    jaxpr: jax_core.Jaxpr, counts: dict[str, int], *, in_while: bool
) -> None:
  """Recursively accumulates `no_hazard_no_deps=True` sites into `counts`."""
  for eqn in jaxpr.eqns:
    _record_eqn_no_hazard(eqn, counts, in_while=in_while)
    next_in_while = in_while or eqn.primitive.name in ("while", "emit_pipeline")
    for sub in jax_core.jaxprs_in_params(eqn.params):
      _walk_no_hazard_sites(sub, counts, in_while=next_in_while)


def _collect_no_hazard_sites(jaxpr: jax_core.Jaxpr) -> dict[str, int]:
  """Counts `no_hazard_no_deps=True` sites by primitive and loop position."""
  counts = {
      "get": 0,
      "swap": 0,
      "dma_src_loop": 0,
      "dma_dst_loop": 0,
      "dma_src_outside_loop": 0,
      "dma_dst_outside_loop": 0,
  }
  _walk_no_hazard_sites(jaxpr, counts, in_while=False)
  return counts


if __name__ == "__main__":
  absltest.main()
