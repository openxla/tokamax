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
"""TPU microbenchmarks and E2E MoE experiments for TC routing sort."""

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.route import kernel as route_kernel
from tokamax._src.ops.experimental.routing_moe.route import plan as route_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util
from tokamax._src.ops.experimental.routing_moe.test.layer import moe_test_lib

jax.config.parse_flags_with_absl()


class RouteProdTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.named_parameters(
      dict(
          testcase_name="qwen35_ep8",
          num_experts=512,
          local_experts=64,
          topk=10,
          tile_m=16,
      ),
      dict(
          testcase_name="qwen35_tp8",
          num_experts=512,
          local_experts=512,
          topk=10,
          tile_m=16,
      ),
      dict(
          testcase_name="glm53_ep8",
          num_experts=256,
          local_experts=32,
          topk=8,
          tile_m=16,
      ),
      dict(
          testcase_name="qwen235_ep8",
          num_experts=128,
          local_experts=16,
          topk=8,
          tile_m=16,
      ),
  )
  def test_benchmark_route_sort_sweep(
      self,
      num_experts: int,
      local_experts: int,
      topk: int,
      tile_m: int,
  ):
    """Sweeps token counts comparing TC_SMEM vs XLA sort+one_hot on TPU."""
    token_counts = (1, 2, 4, 8, 12, 16, 32, 64, 128, 256, 512, 1024, 2048)
    group_offset = jnp.asarray([0], dtype=jnp.int32)
    rows_out = []
    for num_tokens in token_counts:
      gating = helper_inputs.random_gating(
          jax.random.key(num_tokens), num_tokens, num_experts
      )
      _, topk_indices = helper_inputs.top_k(gating, topk)

      xla_plan = route_plan_lib.RoutePlan(method=route_plan_lib.RouteMethod.XLA)
      tc_smem_plan = route_plan_lib.RoutePlan(
          method=route_plan_lib.RouteMethod.TC_SMEM
      )

      xla_timed = helper_util.Timed.create(
          route_kernel.routing_sort,
          topk_indices,
          num_global_groups=num_experts,
          size_local_groups=local_experts,
          tile_m=tile_m,
          group_offset=group_offset,
          plan=xla_plan,
      )
      tc_smem_timed = helper_util.Timed.create(
          route_kernel.routing_sort,
          topk_indices,
          num_global_groups=num_experts,
          size_local_groups=local_experts,
          tile_m=tile_m,
          group_offset=group_offset,
          plan=tc_smem_plan,
      )
      xla_res = xla_timed.fn(xla_timed.args)
      tc_res = tc_smem_timed.fn(tc_smem_timed.args)
      self.assertIsNotNone(tc_res.tile_metadata)
      assert tc_res.tile_metadata is not None
      num_gm = int(np.asarray(tc_res.tile_metadata.num_gm)[0])
      local_rows = int(
          np.asarray(tc_res.tile_metadata.gm_id_to_num_rows)[:num_gm].sum()
      )
      np.testing.assert_array_equal(
          np.asarray(tc_res.gather.indices)[:local_rows],
          np.asarray(xla_res.gather.indices)[:local_rows],
      )
      np.testing.assert_array_equal(
          np.asarray(tc_res.scatter.indices)[:local_rows],
          np.asarray(xla_res.scatter.indices)[:local_rows],
      )
      xla_us = xla_timed.latency_us()
      tc_smem_us = tc_smem_timed.latency_us()
      rows_out.append(
          f"T={num_tokens:4d} (R={num_tokens * topk:5d}): "
          f"XLA={xla_us:6.2f}us | TC_SMEM={tc_smem_us:6.2f}us "
          f"({xla_us / tc_smem_us:4.2f}x)"
      )
      if num_tokens in (4, 64, 512):
        tc_smem_timed.trace()
        xla_timed.trace()
    logging.info(
        "ROUTE_SWEEP E=%d local=%d k=%d tm=%d:\n%s",
        num_experts,
        local_experts,
        topk,
        tile_m,
        "\n".join(rows_out),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="qwen35_ep8_decode",
          shape=helper_shapes.QWEN_35_397B,
          sharding=helper_cases.MoESharding(ep=8),
          token_counts=(4, 8, 16, 32, 64, 256),
          use_sp=False,
          remote_scatter=False,
      ),
      dict(
          testcase_name="qwen35_ep8_decode_remote",
          shape=helper_shapes.QWEN_35_397B,
          sharding=helper_cases.MoESharding(ep=8),
          token_counts=(8, 32, 64, 256),
          use_sp=True,
          remote_scatter=True,
      ),
      dict(
          testcase_name="qwen38_ep4_decode",
          shape=helper_shapes.QWEN_38_FLASH_NEXT,
          sharding=helper_cases.MoESharding(ep=4),
          token_counts=(4, 8, 12, 32, 64),
          use_sp=False,
          remote_scatter=False,
      ),
      dict(
          testcase_name="qwen38_tp4_decode",
          shape=helper_shapes.QWEN_38_FLASH_NEXT,
          sharding=helper_cases.MoESharding(tp=4),
          token_counts=(4, 8, 12, 32),
          use_sp=False,
          remote_scatter=False,
      ),
      dict(
          testcase_name="glm53_ep8_decode",
          shape=helper_shapes.GLM_5_3,
          sharding=helper_cases.MoESharding(ep=8),
          token_counts=(8, 32, 64, 256),
          use_sp=False,
          remote_scatter=False,
      ),
      dict(
          testcase_name="qwen38_ep4_skew4x",
          shape=helper_shapes.QWEN_38_FLASH_NEXT,
          sharding=helper_cases.MoESharding(ep=4),
          token_counts=(8, 32, 64),
          use_sp=False,
          remote_scatter=False,
          max_to_mean_load=4.0,
      ),
  )
  def test_benchmark_e2e_moe_layer(
      self,
      shape: helper_shapes.MoEShape,
      sharding: helper_cases.MoESharding,
      token_counts: tuple[int, ...],
      use_sp: bool,
      remote_scatter: bool,
      max_to_mean_load: float = 1.0,
  ):
    """Compares full modular routing_moe latency: TC_SMEM vs XLA on TPU."""
    helper_util.skip_unless_supported(self, min_devices=sharding.num_cores)
    layout = moe_test_lib.WeightLayout(sharding, use_sp=use_sp)
    moe_plan_xla = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        route_plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.XLA
        ),
    )
    moe_plan_tc = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        route_plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
    )
    results = []
    for num_tokens in token_counts:
      case = helper_cases.Case(
          f"{shape.name}_{num_tokens}",
          shape,
          num_tokens,
          sharding=sharding,
          max_to_mean_load=max_to_mean_load,
      )
      moe_case = moe_test_lib.MoECase.make_case(case, layout, plan=moe_plan_tc)
      out_xla = moe_case.run("modular", plan=moe_plan_xla)
      out_tc = moe_case.run("modular", plan=moe_plan_tc)
      moe_case.assert_close(out_tc, plan=moe_plan_tc)
      np.testing.assert_array_equal(np.asarray(out_tc), np.asarray(out_xla))

      xla_timed = helper_util.Timed.create(
          moe_case.run, "modular", plan=moe_plan_xla
      )
      tc_timed = helper_util.Timed.create(
          moe_case.run, "modular", plan=moe_plan_tc
      )
      xla_us = xla_timed.latency_us()
      tc_us = tc_timed.latency_us()
      diff_us = xla_us - tc_us
      pct = 100.0 * diff_us / xla_us
      results.append(
          f"T={num_tokens:4d} (R={num_tokens * shape.top_k:5d}): "
          f"XLA={xla_us:7.2f}us | TC={tc_us:7.2f}us | "
          f"delta={diff_us:+6.2f}us ({pct:+5.2f}%)"
      )
      logging.info("E2E_TRACE %s T=%d XLA", shape.name, num_tokens)
      xla_timed.trace()
      logging.info("E2E_TRACE %s T=%d TC", shape.name, num_tokens)
      tc_timed.trace()
    logging.info(
        "E2E_MOE %s ep=%d tp=%d sp=%s remote=%s load=%.1fx:\n%s",
        shape.name,
        sharding.ep,
        sharding.tp,
        use_sp,
        remote_scatter,
        max_to_mean_load,
        "\n".join(results),
    )


if __name__ == "__main__":
  absltest.main()
