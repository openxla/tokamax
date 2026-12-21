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
"""Production-shape numerics and benchmarks for routing_gmm."""

import dataclasses

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.gmm import kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.test.gmm import gmm_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

P = sharding.PartitionSpec
NamedSharding = sharding.NamedSharding

jax.config.parse_flags_with_absl()


_PROD_CASES_BY_NAME = {c.name: c for c in helper_cases.PROD_CASES}
# One decode and one prefill fp8 sub-channel case per model, which pre-quantized
# x needs, including tp8 shardings.
_PREQUANT_PROD_CASES = tuple(
    _PROD_CASES_BY_NAME[name]
    for name in (
        "qwen_38_flash_next_8_ep1_tp4",
        "qwen_38_flash_next_16384_ep1_tp4",
        "qwen_35_397b_8_ep8_tp1",
        "qwen_35_397b_8192_ep1_tp8",
        "qwen_coder_480b_64_ep8_tp1_load1.67x",
        "qwen_coder_480b_8192_ep1_tp8_load1.67x",
        "mistral_3_large_32768_ep1_tp8_load1.67x",
        "glm_5_3_8_ep8_tp1",
    )
)


def _resolved_plan(
    x: arg.ActivationWrapper[jax.Array],
    w: arg.SingleWeightWrapper[jax.Array],
    w2: arg.SingleWeightWrapper[jax.Array],
    routing: helper_inputs.Routing,
) -> gmm_plan.ResolvedGmmPlan:
  """Resolves the default plan `routing_gmm` picks for these inputs."""
  spec = gmm_spec_lib.RoutingGmmSpec(
      x=x.spec,
      w=w.spec,
      w2=w2.spec,
      gather=routing.gather.spec,
      scatter=routing.scatter.spec,
      num_global_groups=routing.group_sizes.size,
      fuse_act="silu",
      size_ep=1,
      size_row_group=routing.row_group.size,
      rotation=None,
      w2_rotation=None,
  )
  resolved_out_format = out_format.ResolvedActivationFormat.create(
      None,
      default_dtype=gmm_plan.inter_dtype(x.spec),
      default_quant=out_format.ResolvedLaneStrided(
          block_col_size=out_format.tile_size
      ),
  )
  return gmm_plan.ResolvedGmmPlan.create(
      None,
      spec=spec,
      out_format=resolved_out_format,
      tpu_info=extended_tpu_info.get_extended_tpu_info(),
  )


class RoutingGmmProdTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  def _check_and_log(
      self,
      fused: helper_util.Timed,
      gmm_only: helper_util.Timed,
      unfused: helper_util.Timed,
      *,
      rows: jax.Array | np.ndarray,
  ) -> None:
    """Checks `fused` numerics against `unfused` and logs latencies."""
    fused_out, fused_us = fused.profile()
    unfused_out, unfused_us = unfused.profile(trace=False)
    actual = gmm_test_lib.to_large_layout(fused_out)[rows]
    expected = gmm_test_lib.to_large_layout(unfused_out)[rows]
    rtol = 5e-2
    atol = max(8e-2, rtol * float(jnp.abs(expected).max()))
    helper_assert.assert_close(actual, expected, rtol=rtol, atol=atol)
    logging.info("gmm_only: %.1f us", gmm_only.profile(trace=False)[1])
    logging.info("unfused: %.1f us", unfused_us)
    logging.info("fused: %.1f us", fused_us)

  @parameterized.product(case_spec=helper_cases.PROD_CASES)
  def test_gather_gmm(self, case_spec: helper_cases.Case):
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing
    # The kernel runs shard 0.
    helper_util.log_expert_load(
        case_spec.name, routing.group_sizes, ep=case_spec.sharding.ep
    )
    self._check_and_log(
        fused=helper_util.Timed.create(
            kernel.routing_gmm,
            case.x_compact,
            case.w1,
            gather=routing.gather,
            fuse_act="silu",
            **routing.kernel_kwargs,
        ),
        gmm_only=helper_util.Timed.create(
            helper_reference.reference_routing_gmm,
            case.x_sorted_compact,
            case.w1,
            routing.group_sizes,
            fuse_act="silu",
        ),
        unfused=helper_util.Timed.create(
            helper_reference.reference_routing_gmm,
            case.x_compact,
            case.w1,
            routing.group_sizes,
            gather=routing.gather,
            fuse_act="silu",
        ),
        rows=routing.sorted_rows,
    )

  @parameterized.product(case_spec=helper_cases.PROD_CASES)
  def test_gmm_scatter(self, case_spec: helper_cases.Case):
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing
    # The kernel runs shard 0.
    helper_util.log_expert_load(
        case_spec.name, routing.group_sizes, ep=case_spec.sharding.ep
    )
    self._check_and_log(
        fused=helper_util.Timed.create(
            kernel.routing_gmm,
            case.x_sorted_compact,
            case.w1,
            scatter=routing.scatter,
            **routing.kernel_kwargs,
        ),
        gmm_only=helper_util.Timed.create(
            helper_reference.reference_routing_gmm,
            case.x_sorted_compact,
            case.w1,
            routing.group_sizes,
        ),
        unfused=helper_util.Timed.create(
            helper_reference.reference_routing_gmm,
            case.x_sorted_compact,
            case.w1,
            routing.group_sizes,
            scatter=routing.scatter,
        ),
        rows=routing.scattered_rows,
    )

  @parameterized.product(case_spec=_PREQUANT_PROD_CASES)
  def test_prequantized_x_gather_gmm_gmm_scatter(
      self, case_spec: helper_cases.Case
  ):
    """Times fused gather-gmm-gmm-scatter on bf16 vs per-row pre-quantized x."""
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing
    kwargs = dict(
        w2=case.w2,
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    bf16_x = helper_util.Timed.create(
        kernel.routing_gmm, case.x_compact, case.w1, **kwargs
    )
    x_format = out_format.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format.Subchannel(block_size=out_format.tile_size),
    )
    prequant_x = helper_util.Timed.create(
        kernel.routing_gmm,
        helper_reference.reference_input_pack(case.x, x_format),
        case.w1,
        **kwargs,
    )
    rows = routing.scattered_rows
    out, prequant_x_us = prequant_x.profile()
    actual = np.asarray(gmm_test_lib.to_large_layout(out)[rows], np.float32)
    out, bf16_x_us = bf16_x.profile()
    expected = np.asarray(gmm_test_lib.to_large_layout(out)[rows], np.float32)
    # Per-row fp8 x differs from the default x quantization, so only check
    # that the results stay close.
    rel_diff = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    self.assertLess(rel_diff, 0.1)
    logging.info("bf16_x: %.1f us", bf16_x_us)
    logging.info("prequant_x: %.1f us", prequant_x_us)

  @parameterized.product(case_spec=helper_cases.PROD_CASES)
  def test_gather_gmm_gmm_scatter(self, case_spec: helper_cases.Case):
    """Times gather, gate/up, down, and scatter in one call."""
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing
    helper_util.log_expert_load(
        case_spec.name, routing.group_sizes, ep=case_spec.sharding.ep
    )
    self._check_and_log(
        fused=helper_util.Timed.create(
            kernel.routing_gmm,
            case.x_compact,
            case.w1,
            w2=case.w2,
            gather=routing.gather,
            scatter=routing.scatter,
            fuse_act="silu",
            **routing.kernel_kwargs,
        ),
        gmm_only=helper_util.Timed.create(
            helper_reference.reference_routing_gmm,
            case.x_sorted_compact,
            case.w1,
            routing.group_sizes,
            w2=case.w2,
            fuse_act="silu",
        ),
        unfused=helper_util.Timed.create(
            helper_reference.reference_routing_gmm,
            case.x_compact,
            case.w1,
            routing.group_sizes,
            w2=case.w2,
            gather=routing.gather,
            scatter=routing.scatter,
            fuse_act="silu",
        ),
        rows=routing.scattered_rows,
    )

  @parameterized.product(
      case_offset=[
          (helper_cases.DECODE_1, 0),
          (helper_cases.DECODE_16, 0),
          (helper_cases.DECODE_1_EP8, 128),
          (helper_cases.DECODE_64_EP8, 128),
      ],
  )
  def test_live_group_walk(self, case_offset: tuple[helper_cases.Case, int]):
    """Times the metadata walk over all groups against only the live ones.

    Run after changing the metadata to check for regressions at decode.
    """
    case_spec, group_offset = case_offset
    case = gmm_test_lib.GmmCase.make_case(case_spec, group_offset=group_offset)
    routing = case.routing
    calls = {
        "gather": (
            case.x_compact,
            routing.sorted_rows,
            dict(gather=routing.gather, fuse_act="silu"),
        ),
        "scatter": (
            case.x_sorted_compact,
            routing.scattered_rows,
            dict(scatter=routing.scatter),
        ),
    }
    for name, (x, written, kwargs) in calls.items():
      timed = {}
      outs = {}
      latency = {}
      for live_group_walk in (False, True):
        timed[live_group_walk] = helper_util.Timed.create(
            kernel.routing_gmm,
            x,
            case.w1,
            custom_plan=gmm_plan.RoutingGmmPlan(
                live_group_walk=live_group_walk
            ),
            **kwargs,
            **routing.kernel_kwargs,
        )
        out, latency[live_group_walk] = timed[live_group_walk].profile()
        outs[live_group_walk] = gmm_test_lib.to_large_layout(out)[written]
      helper_assert.assert_bit_exact(outs[True], outs[False])
      logging.info(
          "%s %s: all groups %.1f us, live groups %.1f us",
          case_spec.name,
          name,
          latency[False],
          latency[True],
      )
      # At one token the walk over 512 local groups is a large share of the
      # kernel (about 3 us of 20-25 us). With more tokens the matmul dominates,
      # and with 64 groups the gap is within noise, so those only log. The
      # check uses the median of several runs rather than the profiled one.
      if case_spec.num_local_experts >= 512 and case_spec.num_tokens == 1:
        self.assertLess(timed[True].latency_us(), timed[False].latency_us())

  @parameterized.product(num_tokens=[1, 8, 64])
  def test_e4m3_scale_vs_f32_scale(self, num_tokens: int):
    """Times NVFP4 weights with e4m3 + global scales vs folded f32 scales."""
    shape = dataclasses.replace(
        helper_shapes.QWEN_35_397B, w_dtype=None, has_shared_expert=False
    )
    case_name = f"qwen_35_397b_nvfp4_{num_tokens}"
    case_spec = helper_cases.Case(case_name, shape, num_tokens)
    helper_util.check_gmm_supported(
        case_spec, w_dtype=jnp.float4_e2m1fn, weight_only=True
    )
    case = gmm_test_lib.GmmCase.make_case(case_spec)
    routing = case.routing

    def nvfp4(
        w: arg.SingleWeightWrapper[jax.Array], fused_gate_up: bool
    ) -> tuple[arg.SingleWeightWrapper[jax.Array], ...]:
      q, scale, global_scale = helper_inputs.nvfp4_quantize(w.weight)
      folded = scale.astype(jnp.float32).reshape(
          scale.shape[0], -1, 1, scale.shape[-1]
      ) * global_scale[:, None]
      f32_scale = arg.SingleWeightWrapper.create(
          q, folded, fused_gate_up=fused_gate_up
      )
      e4m3_scale = arg.SingleWeightWrapper.create(
          q, scale, global_scale=global_scale, fused_gate_up=fused_gate_up
      )
      return f32_scale, e4m3_scale

    w1_f32, w1_e4m3 = nvfp4(case.w1, True)
    w2_f32, w2_e4m3 = nvfp4(case.w2, False)
    kwargs = dict(
        gather=routing.gather,
        scatter=routing.scatter,
        fuse_act="silu",
        **routing.kernel_kwargs,
    )
    f32_scale = helper_util.Timed.create(
        kernel.routing_gmm, case.x_compact, w1_f32, w2=w2_f32, **kwargs
    )
    e4m3_scale = helper_util.Timed.create(
        kernel.routing_gmm, case.x_compact, w1_e4m3, w2=w2_e4m3, **kwargs
    )
    rows = routing.scattered_rows
    expected, _ = f32_scale.profile()
    actual, _ = e4m3_scale.profile()
    helper_assert.assert_close(
        gmm_test_lib.to_large_layout(actual)[rows],
        gmm_test_lib.to_large_layout(expected)[rows],
        rtol=5e-2,
        atol=5e-2,
    )
    # Medians of several runs, not the single profiled run.
    f32_us, e4m3_us = f32_scale.latency_us(), e4m3_scale.latency_us()
    logging.info(
        "%s: f32 scale %.1f us, e4m3 + global scale %.1f us (%.3fx)",
        case_name,
        f32_us,
        e4m3_us,
        e4m3_us / f32_us,
    )

    # Now use the same plan for both: the f32 run's resolved plan.
    f32_plan = _resolved_plan(case.x_compact, w1_f32, w2_f32, routing)
    e4m3_plan = _resolved_plan(case.x_compact, w1_e4m3, w2_e4m3, routing)
    logging.info("%s: f32 plan %s", case_name, f32_plan)
    logging.info("%s: e4m3 plan %s", case_name, e4m3_plan)
    pinned = gmm_plan.RoutingGmmPlan(**{
        f.name: getattr(f32_plan, f.name)
        for f in dataclasses.fields(gmm_plan.RoutingGmmPlan)
        if hasattr(f32_plan, f.name)
    })
    e4m3_pinned = helper_util.Timed.create(
        kernel.routing_gmm,
        case.x_compact,
        w1_e4m3,
        w2=w2_e4m3,
        custom_plan=pinned,
        **kwargs,
    )
    e4m3_pinned.profile()
    e4m3_pinned_us = e4m3_pinned.latency_us()
    logging.info(
        "%s: pinned plan: f32 scale %.1f us, e4m3 + global scale %.1f us"
        " (%.3fx)",
        case_name,
        f32_us,
        e4m3_pinned_us,
        e4m3_pinned_us / f32_us,
    )


class RemoteRoutingGmmProdTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self, min_devices=4)
    super().setUp()

  @parameterized.product(
      num_tokens=[1280, 2560, 5120, 10240],
      out_dtype=[None, jnp.float8_e4m3fn],
  )
  def test_remote_vs_local_scatter(
      self, num_tokens: int, out_dtype: jax.typing.DTypeLike | None
  ):
    shape = helper_shapes.REMOTE_SCATTER
    topk = shape.top_k
    moe_sharding = helper_cases.MoESharding(ep=4)
    mesh = helper_inputs.make_mesh(moe_sharding)
    topk_per_shard = topk // moe_sharding.ep
    case = gmm_test_lib.GmmCase.make_case(
        helper_cases.Case("remote", shape, num_tokens),
        balanced_ep=moe_sharding.ep,
    )
    token = case.routing.sorted_to_flat // topk
    k = case.routing.sorted_to_flat % topk
    local_scatter_indices = token * topk_per_shard + k % topk_per_shard
    # Shard w up front so the timed functions do not reshard it.
    w = jax.device_put(
        case.w1.weight, NamedSharding(mesh, P(helper_cases.EP_AXIS))
    )
    args = (case.x_sorted_compact, w, case.routing.group_sizes)
    local = helper_util.Timed.create(
        gmm_test_lib.sharded_gmm_unpermute,
        *args,
        local_scatter_indices,
        mesh=mesh,
        topk=topk,
        remote_scatter=False,
        all_to_all=True,
        out_dtype=out_dtype,
    )
    local_kernel = helper_util.Timed.create(
        gmm_test_lib.sharded_gmm_unpermute,
        *args,
        local_scatter_indices,
        mesh=mesh,
        topk=topk,
        remote_scatter=False,
        all_to_all=False,
        out_dtype=out_dtype,
    )
    remote = helper_util.Timed.create(
        gmm_test_lib.sharded_gmm_unpermute,
        *args,
        case.routing.sorted_to_flat,
        mesh=mesh,
        remote_scatter=True,
        out_dtype=out_dtype,
    )
    remote_out, remote_us = remote.profile()
    local_out, local_us = local.profile()
    # Bytes, not values: an fp8 scale chunk is f32 bits, some of them fp8 NaNs.
    helper_assert.assert_bit_exact(remote_out, local_out)
    kernel_us = local_kernel.profile(trace=False)[1]
    logging.info(
        "tokens=%d out=%s: local_total=%.0f us, local_kernel=%.0f us,"
        " local_a2a=%.0f us, remote=%.0f us (%.2fx)",
        num_tokens,
        jnp.dtype(out_dtype or jnp.bfloat16).name,
        local_us,
        kernel_us,
        local_us - kernel_us,
        remote_us,
        remote_us / local_us,
    )


if __name__ == "__main__":
  absltest.main()
