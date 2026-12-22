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

from collections.abc import Iterator
from collections.abc import Sequence
import dataclasses
import itertools
import re
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import topologies
import jax.extend.core as jax_core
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
_CORE_KERNEL_SCOPE_RE = re.compile(r"bm\d+_(?:first_last|first|mid|last)")
_DYNAMIC_CONTROL_FLOW_PRIMITIVES = frozenset({"cond", "while", "scan"})


def _core_kernel_scope(eqn: jax_core.JaxprEqn) -> str | None:
  """Returns the `_core_kernel` scope segment on `eqn`, if any."""
  for seg in str(eqn.source_info.name_stack).split("/"):
    if _CORE_KERNEL_SCOPE_RE.fullmatch(seg):
      return seg
  return None


def _iter_scoped_eqns(
    jaxpr: jax_core.Jaxpr, active_scope: str | None = None
) -> Iterator[tuple[str | None, jax_core.JaxprEqn]]:
  """Yields `(active_scope, eqn)` for every equation in `jaxpr`."""
  for eqn in jaxpr.eqns:
    scope = active_scope or _core_kernel_scope(eqn)
    yield scope, eqn
    for sub in jax_core.jaxprs_in_params(eqn.params):
      yield from _iter_scoped_eqns(sub, scope)


def _find_core_kernel_control_flow(
    jaxpr: jax_core.Jaxpr,
) -> tuple[set[str], list[tuple[str, str]]]:
  """Scans `jaxpr` for dynamic control flow inside `_core_kernel` scopes."""
  seen_scopes: set[str] = set()
  violations: list[tuple[str, str]] = []
  for scope, eqn in _iter_scoped_eqns(jaxpr):
    if scope is None:
      continue
    seen_scopes.add(scope)
    if eqn.primitive.name in _DYNAMIC_CONTROL_FLOW_PRIMITIVES:
      violations.append((scope, eqn.primitive.name))
  return seen_scopes, violations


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

  def _compile_single_kernel(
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
  ) -> tuple[gmm_config.RoutingGmmConfig, jax.stages.Compiled]:
    """AOT-compiles one `routing_gmm` call and returns `(cfg, compiled)`."""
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
    return cfg, compiled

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
    cfg, compiled = self._compile_single_kernel(
        case,
        mesh=mesh,
        x=x,
        w=w,
        w2=w2,
        routing=routing,
        fused_gate_up=fused_gate_up,
        fuse_act=fuse_act,
        gather=gather,
        scatter=scatter,
        remote_scatter=remote_scatter,
        out_format=out_format,
        custom_plan=custom_plan,
    )

    vmem_bytes_tuple = helper_hlo.extract_tpu_custom_call_vmem_bytes(
        helper_hlo.hlo_modules(compiled)
    )
    self.assertLen(vmem_bytes_tuple, 2)
    meta_calls = [
        (name, nbytes)
        for name, nbytes in vmem_bytes_tuple
        if name.startswith(cfg.metadata_kernel_name)
    ]
    gmm_calls = [
        (name, nbytes)
        for name, nbytes in vmem_bytes_tuple
        if name.startswith(cfg.kernel_name)
    ]
    self.assertLen(meta_calls, 1, msg=f"Calls: {vmem_bytes_tuple}")
    self.assertLen(gmm_calls, 1, msg=f"Calls: {vmem_bytes_tuple}")
    self.assertEqual(meta_calls[0][1], 0)
    _, measured_bytes = gmm_calls[0]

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

  def _compile_for_hlo(
      self,
      case: helper_cases.Case,
      *,
      topology: str = "tpu7x=2x2x1",
      gather: bool = True,
      scatter: bool = True,
      custom_plan: gmm_plan.RoutingGmmPlan | None = None,
  ) -> tuple[gmm_config.RoutingGmmConfig, jax.stages.Compiled]:
    """AOT-compiles a `routing_gmm` call and returns `(cfg, compiled)`."""
    mesh = self._make_mesh(case.sharding.ep, topology)
    w1, w2, routing = _make_abstract_weights_and_routing(case, mesh=mesh)
    x = _make_abstract_x(
        case.num_tokens if gather else case.num_rows,
        case.shape.hidden_size,
        None,
        mesh,
    )
    return self._compile_single_kernel(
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
        remote_scatter=False,
        out_format=None,
        custom_plan=custom_plan,
    )

  def _find_meta_and_gmm_calls(
      self,
      modules: Sequence[Any],
      cfg: gmm_config.RoutingGmmConfig,
  ) -> tuple[Any, Any]:
    custom_calls = helper_hlo.tpu_custom_calls(modules)
    meta_calls = [
        inst
        for inst in custom_calls
        if inst.name.startswith(cfg.metadata_kernel_name)
    ]
    gmm_calls = [
        inst for inst in custom_calls if inst.name.startswith(cfg.kernel_name)
    ]
    self.assertLen(meta_calls, 1)
    self.assertLen(gmm_calls, 1)
    return meta_calls[0], gmm_calls[0]

  def _assert_tile_operands_in_smem(
      self, meta_inst: Any, gmm_inst: Any
  ) -> None:
    # All 4 MetadataRef outputs must pass directly via GTE in SMEM without
    # round-tripping through HBM copies.
    seen_indices: set[int] = set()
    for idx, operand in enumerate(gmm_inst.operands()[:4]):
      op_str = operand.to_string()
      self.assertEqual(
          operand.opcode.name,
          "kGetTupleElement",
          msg=(
              f"Metadata output {idx} did not pass directly to routing_gmm:\n"
              f"meta={meta_inst.to_string()}\n"
              f"operand={op_str}\n"
              f"gmm={gmm_inst.to_string()}"
          ),
      )
      self.assertEqual(operand.operands()[0], meta_inst)
      rhs = op_str.split(" = ", maxsplit=1)[1]
      out_shape = rhs.split(" get-tuple-element(", maxsplit=1)[0]
      self.assertIn("S(4)", out_shape, msg=f"Expected SMEM S(4): {op_str}")
      idx_match = re.search(r"index=(\d+)", op_str)
      self.assertIsNotNone(idx_match, msg=op_str)
      seen_indices.add(int(idx_match.group(1)))
    self.assertEqual(seen_indices, {0, 1, 2, 3})

  def _assert_metadata_vmem(
      self,
      modules: Sequence[Any],
      cfg: gmm_config.RoutingGmmConfig,
      meta_inst: Any,
      *,
      allow_small_used_vmem: bool = False,
  ) -> None:
    # Metadata kernel uses 0 VMEM on normal shapes and caps scoped VMEM to at
    # most one int32 VREG tile per metadata input so XLA MSA never evicts
    # prefetched VMEM buffers across it.
    used_vmem = dict(helper_hlo.extract_tpu_custom_call_vmem_bytes(modules))
    scoped_vmem = dict(
        helper_hlo.extract_tpu_custom_call_scoped_vmem_bytes(modules)
    )
    num_inputs = 3 if cfg.plan.live_group_walk else 2
    max_scoped = (
        num_inputs
        * cfg.tpu_info.num_sublanes
        * cfg.tpu_info.num_lanes
        * jnp.dtype(jnp.int32).itemsize
    )
    if allow_small_used_vmem:
      self.assertLessEqual(used_vmem[meta_inst.name], max_scoped)
    else:
      self.assertEqual(used_vmem[meta_inst.name], 0)
    self.assertLessEqual(scoped_vmem[meta_inst.name], max_scoped)

  def _assert_prefetched_x_flows_from_metadata(
      self,
      meta_inst: Any,
      gmm_inst: Any,
      *,
      live_group_walk: bool,
      allow_small_used_vmem: bool = False,
  ) -> None:
    # When prefetched_x=True, `group_sizes` (and `row_group`) enter in VMEM
    # (`S(1)`, or `S(6)` kNone for 1-element inputs staged in scoped VMEM) while
    # `x` enters from HBM and flows directly into `routing_gmm` via GTE in VMEM
    # (`S(1)`), with no MSA HBM->VMEM copy between them.
    operands = meta_inst.operands()
    expected_spaces = ("S(1)", "S(6)") if allow_small_used_vmem else ("S(1)",)
    checked_inputs = [("group_sizes", 0)]
    if live_group_walk:
      checked_inputs.append(("row_group", 2))
    for label, op_idx in checked_inputs:
      shape_str = helper_hlo.output_shape(operands[op_idx])
      self.assertTrue(
          any(space in shape_str for space in expected_spaces),
          msg=(
              f"Expected {expected_spaces} {label} input, got:"
              f" {operands[op_idx].to_string()}"
          ),
      )
    x_in = operands[-1]
    self.assertNotRegex(
        helper_hlo.output_shape(x_in),
        r"S\((?!0\))\d+\)",
        msg=f"Expected HBM x input to metadata kernel, got: {x_in.to_string()}",
    )
    x_producer = x_in
    while x_producer.opcode.name in ("kBitcast", "kGetTupleElement"):
      x_producer = x_producer.operands()[0]
    self.assertNotIn(
        x_producer.opcode.name,
        ("kCopyDone", "kCopy"),
        msg=f"Unexpected MSA copy feeding metadata x: {x_producer.to_string()}",
    )
    x_operand = gmm_inst.operands()[4]
    op_str = x_operand.to_string()
    self.assertEqual(
        x_operand.opcode.name,
        "kGetTupleElement",
        msg=(
            "Prefetched x did not pass directly from metadata kernel:\n"
            f"meta={meta_inst.to_string()}\n"
            f"operand={op_str}\n"
            f"gmm={gmm_inst.to_string()}"
        ),
    )
    self.assertEqual(x_operand.operands()[0], meta_inst)
    self.assertIn(
        "S(1)",
        helper_hlo.output_shape(x_operand),
        msg=f"Expected VMEM S(1): {op_str}",
    )
    self.assertRegex(op_str, r"\bindex=4\b")

  def _assert_metadata_flows_in_smem(
      self,
      cfg: gmm_config.RoutingGmmConfig,
      compiled: jax.stages.Compiled,
      *,
      expected_meta_operands: int,
      allow_small_used_vmem: bool = False,
  ) -> None:
    """Asserts metadata kernel uses minimal VMEM and passes SMEM to GMM."""
    modules = helper_hlo.hlo_modules(compiled)
    meta_inst, gmm_inst = self._find_meta_and_gmm_calls(modules, cfg)
    self._assert_tile_operands_in_smem(meta_inst, gmm_inst)
    if cfg.plan.prefetched_x:
      self._assert_prefetched_x_flows_from_metadata(
          meta_inst,
          gmm_inst,
          live_group_walk=cfg.plan.live_group_walk,
          allow_small_used_vmem=allow_small_used_vmem,
      )
    self.assertLen(
        meta_inst.operands(),
        expected_meta_operands,
        msg=meta_inst.to_string(),
    )
    self._assert_metadata_vmem(
        modules, cfg, meta_inst, allow_small_used_vmem=allow_small_used_vmem
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="live_group_walk_prefetched_x",
          live_group_walk=True,
          prefetched_x=True,
      ),
      dict(
          testcase_name="sorted_walk_prefetched_x",
          live_group_walk=False,
          prefetched_x=True,
      ),
      dict(
          testcase_name="live_group_walk_streaming_x",
          live_group_walk=True,
          prefetched_x=False,
      ),
      dict(
          testcase_name="sorted_walk_streaming_x",
          live_group_walk=False,
          prefetched_x=False,
      ),
  )
  def test_metadata_helper_stays_in_smem_without_hbm_copy(
      self, live_group_walk: bool, prefetched_x: bool
  ):
    case = helper_cases.DECODE_16
    helper_util.skip_unless_supported(
        self, min_devices=case.sharding.ep, topology="tpu7x=2x2x1", case=case
    )
    cfg, compiled = self._compile_for_hlo(
        case,
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=True,
            live_group_walk=live_group_walk,
            prefetched_x=prefetched_x,
        ),
    )
    self.assertEqual(cfg.plan.prefetched_x, prefetched_x)
    expected_operands = (3 if live_group_walk else 2) + int(prefetched_x)
    self._assert_metadata_flows_in_smem(
        cfg, compiled, expected_meta_operands=expected_operands
    )

  def test_metadata_helper_megacore_v5p_aot(self):
    if jax.default_backend() not in ("cpu", "tpu"):
      self.skipTest("TPU AOT compilation requires CPU or TPU backend.")
    case = helper_cases.DECODE_16
    cfg, compiled = self._compile_for_hlo(
        case,
        topology="v5p=2x2x1",
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=True, live_group_walk=True
        ),
    )
    self.assertEqual(cfg.tpu_info.num_cores, 2)
    self.assertFalse(cfg.plan.prefetched_x)
    self._assert_metadata_flows_in_smem(cfg, compiled, expected_meta_operands=3)

  @parameterized.named_parameters(
      dict(testcase_name="sorted_walk", live_group_walk=False),
      dict(testcase_name="live_group_walk", live_group_walk=True),
  )
  def test_metadata_helper_single_expert_prefetched_x_v6e_aot(
      self, live_group_walk: bool
  ):
    if jax.default_backend() not in ("cpu", "tpu"):
      self.skipTest("TPU AOT compilation requires CPU or TPU backend.")
    shape = helper_shapes.MoEShape(
        "single_expert",
        num_experts=1,
        top_k=1,
        hidden_size=512,
        intermediate_size=256,
    )
    case = helper_cases.Case("single_expert_1", shape, num_tokens=1)
    cfg, compiled = self._compile_for_hlo(
        case,
        topology="v6e=1x1",
        custom_plan=gmm_plan.RoutingGmmPlan(
            fuse_up_and_down=True,
            live_group_walk=live_group_walk,
            prefetched_x=True,
        ),
    )
    self.assertTrue(cfg.plan.prefetched_x)
    self._assert_metadata_flows_in_smem(
        cfg,
        compiled,
        expected_meta_operands=4 if live_group_walk else 3,
        allow_small_used_vmem=True,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="gather_and_scatter_50k",
          num_tokens=50000,
          scatter=True,
          tile_m=None,
      ),
      dict(
          testcase_name="gather_only_120k",
          num_tokens=120000,
          scatter=False,
          tile_m=256,
      ),
  )
  def test_separate_smem_lifetimes_high_token_live_walk_aot(
      self, num_tokens: int, scatter: bool, tile_m: int | None
  ):
    case = helper_cases.Case(
        f"high_tok_{num_tokens}",
        dataclasses.replace(helper_shapes.BASIC, top_k=1, num_experts=512),
        num_tokens,
        helper_cases.MoESharding(ep=4),
    )
    helper_util.skip_unless_supported(
        self, min_devices=case.sharding.ep, topology="tpu7x=2x2x1", case=case
    )
    cfg, compiled = self._compile_for_hlo(
        case,
        scatter=scatter,
        custom_plan=gmm_plan.RoutingGmmPlan(
            tile_m=tile_m, fuse_up_and_down=True, live_group_walk=True
        ),
    )
    self.assertTrue(cfg.plan.live_group_walk)
    self.assertTrue(cfg.plan.smem_indices)
    meta_allocs = gmm_plan.metadata_smem_estimate(cfg.spec, cfg.plan)
    gmm_allocs = gmm_plan.smem_estimate(cfg.spec, cfg.plan)
    self.assertGreater(
        sum((meta_allocs | gmm_allocs).values()), cfg.tpu_info.smem_budget_bytes
    )
    self._assert_metadata_flows_in_smem(cfg, compiled, expected_meta_operands=3)

  def test_unfused_w2_reuses_single_metadata_kernel_via_cse(self):
    case = helper_cases.DECODE_16
    helper_util.skip_unless_supported(
        self, min_devices=case.sharding.ep, topology="tpu7x=2x2x1", case=case
    )
    cfg, compiled = self._compile_for_hlo(
        case,
        custom_plan=gmm_plan.RoutingGmmPlan(
            tile_m=8,
            fuse_up_and_down=False,
            live_group_walk=True,
            prefetched_x=False,
        ),
    )
    modules = helper_hlo.hlo_modules(compiled)
    custom_calls = helper_hlo.tpu_custom_calls(modules)
    meta_calls = [
        inst
        for inst in custom_calls
        if inst.name.startswith("routing_gmm_metadata-")
    ]
    gmm_calls = [
        inst for inst in custom_calls if inst.name.startswith("routing_gmm-")
    ]
    self.assertLen(
        meta_calls, 1, msg=f"meta_calls={[m.name for m in meta_calls]}"
    )
    self.assertLen(gmm_calls, 2)
    for gmm_inst in gmm_calls:
      self._assert_tile_operands_in_smem(meta_calls[0], gmm_inst)
    self._assert_metadata_vmem(modules, cfg, meta_calls[0])


class CoreKernelBranchlessTest(parameterized.TestCase):
  """Verifies `_core_kernel` traces contain no dynamic control flow."""

  def test_scanner_catches_cond_inside_core_kernel_scope(self):
    def _bad(x: jax.Array, pred: jax.Array) -> jax.Array:
      with jax.named_scope("bm128_first_last"):
        return jax.lax.cond(pred, lambda a: a + 1.0, lambda a: a - 1.0, x)

    closed = jax.make_jaxpr(_bad)(
        jax.ShapeDtypeStruct((8,), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.bool_),
    )
    seen, violations = _find_core_kernel_control_flow(closed.jaxpr)
    self.assertEqual(seen, {"bm128_first_last"})
    self.assertEqual(violations, [("bm128_first_last", "cond")])

  @parameterized.named_parameters(
      dict(
          testcase_name="local_unquantized",
          ep=1,
          topology="tpu7x=1x1x1",
          fused=False,
          remote_scatter=False,
          out_format=None,
          custom_plan=None,
      ),
      dict(
          testcase_name="local_prefetched_x",
          ep=1,
          topology="tpu7x=1x1x1",
          fused=False,
          remote_scatter=False,
          out_format=None,
          custom_plan=gmm_plan.RoutingGmmPlan(prefetched_x=True),
      ),
      dict(
          testcase_name="local_streamed_indices",
          ep=1,
          topology="tpu7x=1x1x1",
          fused=False,
          remote_scatter=False,
          out_format=None,
          custom_plan=gmm_plan.RoutingGmmPlan(smem_indices=False),
      ),
      dict(
          testcase_name="remote_fp8_fused_k2_2",
          ep=4,
          topology="tpu7x=2x2x1",
          fused=True,
          remote_scatter=True,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
          ),
          custom_plan=gmm_plan.RoutingGmmPlan(
              fuse_up_and_down=True, tile_k2=512
          ),
      ),
      dict(
          testcase_name="remote_fp8_fused_k2_3",
          ep=4,
          topology="tpu7x=2x2x1",
          fused=True,
          remote_scatter=True,
          out_format=out_format_lib.ActivationFormat(
              dtype=jnp.float8_e4m3fn, quant=out_format_lib.LaneStrided()
          ),
          custom_plan=gmm_plan.RoutingGmmPlan(
              fuse_up_and_down=True, tile_k2=256
          ),
      ),
  )
  def test_core_kernel_has_no_dynamic_control_flow(
      self,
      ep: int,
      topology: str,
      fused: bool,
      remote_scatter: bool,
      out_format: out_format_lib.ActivationFormat | None,
      custom_plan: gmm_plan.RoutingGmmPlan | None,
  ):
    case = helper_cases.Case(
        "branchless_check",
        dataclasses.replace(
            helper_shapes.BASIC,
            name="branchless_check",
            hidden_size=2048,
            intermediate_size=1024 if fused else 2048,
        ),
        256,
        helper_cases.MoESharding(ep=ep),
    )
    helper_util.skip_unless_supported(
        self, min_devices=ep, topology=topology, case=case
    )
    topo = topologies.get_topology_desc(topology, platform="tpu")
    mesh = helper_inputs.make_mesh(
        helper_cases.MoESharding(ep=ep), devices=topo.devices
    )
    w1, w2, routing = _make_abstract_weights_and_routing(case, mesh=mesh)
    x = _make_abstract_x(case.num_tokens, case.shape.hidden_size, None, mesh)
    remote_axis = (helper_cases.EP_AXIS,) if remote_scatter else None
    replicated = sharding.PartitionSpec()
    ep_spec = sharding.PartitionSpec(helper_cases.EP_AXIS)

    with jax.set_mesh(mesh):
      gmm_spec = gmm_spec_lib.RoutingGmmSpec(
          x=x.spec,
          w=_weight_spec(w1, ep=ep, fused_gate_up=True),
          w2=_weight_spec(w2, ep=ep) if fused else None,
          gather=tensor_spec.RoutingSpec(
              num_indices=case.num_rows, remote_axis=None
          ),
          scatter=tensor_spec.RoutingSpec(
              num_indices=case.num_rows, remote_axis=remote_axis
          ),
          num_global_groups=case.shape.num_experts,
          fuse_act=case.shape.activation,
          size_ep=ep if remote_scatter else 1,
          size_row_group=case.num_rows,
      )
      cfg = _resolve_config(
          gmm_spec=gmm_spec,
          out_format=out_format,
          custom_plan=custom_plan,
          tpu_info=extended_tpu_info.get_extended_tpu_info(),
      )

      def _run(x_in, w_in, w2_in, routing_in, offset_in):
        w_wrap = arg.SingleWeightWrapper.create(*w_in, fused_gate_up=True)
        w2_wrap = None if w2_in is None else arg.SingleWeightWrapper.create(
            *w2_in
        )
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
            gather=routing_in.gather,
            scatter=scatter_wrap,
            fuse_act=case.shape.activation,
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

      closed = jax.make_jaxpr(_sharded_run)(
          x, w1, w2 if fused else None, routing
      )

    suffixes = (
        ("first_last",)
        if cfg.num_k2 == 1
        else ("first", "last") if cfg.num_k2 == 2 else ("first", "mid", "last")
    )
    expected_scopes = {
        f"bm{bm}_{s}"
        for bm, s in itertools.product(cfg.plan.bucket_rows, suffixes)
    }
    seen_scopes, violations = _find_core_kernel_control_flow(closed.jaxpr)
    self.assertEqual(seen_scopes, expected_scopes)
    self.assertEmpty(violations)


if __name__ == "__main__":
  absltest.main()
