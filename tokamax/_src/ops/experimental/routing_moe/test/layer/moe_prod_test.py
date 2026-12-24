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
"""Production-shape numerics and XProf traces for the MoE layer."""

import itertools

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import plan as collective_plan_lib
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util
from tokamax._src.ops.experimental.routing_moe.test.layer import moe_test_base
from tokamax._src.ops.experimental.routing_moe.test.layer import moe_test_lib

jax.config.parse_flags_with_absl()

_NON_SHARED_EXPERT_CASES = tuple(
    c for c in helper_cases.PROD_CASES if not c.shape.has_shared_expert
)
_SHARED_EXPERT_CASES = tuple(
    c for c in helper_cases.PROD_CASES if c.shape.has_shared_expert
)
_AUTO_QUANT_GATHER_CONFIGS = (
    (helper_shapes.QWEN_35_397B, helper_cases.MoESharding(ep=8), True),
    (helper_shapes.QWEN_35_397B, helper_cases.MoESharding(ep=8), False),
    (helper_shapes.QWEN_35_397B, helper_cases.MoESharding(ep=4, tp=2), False),
    (helper_shapes.QWEN_35_397B, helper_cases.MoESharding(tp=8), False),
    (helper_shapes.QWEN_35_397B, helper_cases.MoESharding(ep=4), True),
    (helper_shapes.QWEN_35_397B, helper_cases.MoESharding(ep=2), True),
    (helper_shapes.GLM_5_3, helper_cases.MoESharding(ep=8), True),
    (helper_shapes.GLM_5_3, helper_cases.MoESharding(ep=8), False),
)
_AUTO_QUANT_GATHER_CASES = tuple(
    dict(
        testcase_name=(
            f"_{shape.name}_{num_tokens}_ep{sharding.ep}_tp{sharding.tp}"
            f"_{'remote' if remote_scatter else 'local'}"
        ),
        shape=shape,
        num_tokens=num_tokens,
        sharding=sharding,
        remote_scatter=remote_scatter,
    )
    for (shape, sharding, remote_scatter), num_tokens in itertools.product(
        _AUTO_QUANT_GATHER_CONFIGS, (512, 1024, 2048)
    )
)


class MoEProdTest(moe_test_base.MoETestCase):

  @parameterized.product(
      case=_NON_SHARED_EXPERT_CASES,
      use_sp=[True, False],
  )
  def test_non_shared_expert_model(
      self,
      case: helper_cases.Case,
      use_sp: bool,
  ):
    layout = moe_test_lib.WeightLayout(case.sharding, use_sp=use_sp)
    self.check_case(case, layout, capture_xprof=True)

  @parameterized.product(
      case=_SHARED_EXPERT_CASES,
      use_sp=[True, False],
      remote_scatter=[True, False],
      fold_shared_expert=[True, False],
  )
  def test_shared_expert_model(
      self,
      case: helper_cases.Case,
      use_sp: bool,
      remote_scatter: bool,
      fold_shared_expert: bool,
  ):
    if remote_scatter and case.sharding.ep == 1:
      self.skipTest("remote_scatter is only valid when sharding.ep > 1.")
    if fold_shared_expert and case.sharding.ep > 1:
      self.skipTest("fold_shared_expert is only valid under pure TP.")
    layout = moe_test_lib.WeightLayout(
        case.sharding,
        use_sp=use_sp,
        fold_shared_expert=fold_shared_expert,
    )
    self.check_case(
        case,
        layout,
        reduce_output=remote_scatter,
        capture_xprof=True,
        plan=moe_plan_lib.RoutingMoEPlan(remote_scatter=remote_scatter),
    )

  @parameterized.product(
      num_tokens=[1280, 10240],
      use_sp=[True, False],
      remote_scatter=[False, True],
      scatter_format=[
          None,
          out_format.ActivationFormat(
              dtype=jnp.float8_e4m3fn,
              quant=out_format.auto_quant,
          ),
      ],
  )
  def test_remote_scatter(
      self,
      num_tokens: int,
      use_sp: bool,
      remote_scatter: bool,
      scatter_format: out_format.ActivationFormat | None,
  ):
    case = helper_cases.Case(
        "remote_scatter",
        helper_shapes.REMOTE_SCATTER,
        num_tokens,
        helper_cases.MoESharding(ep=4),
    )
    layout = moe_test_lib.WeightLayout(case.sharding, use_sp=use_sp)
    plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter, scatter_format=scatter_format
    )
    self.check_case(
        case,
        layout,
        capture_xprof=True,
        plan=plan,
    )

  @parameterized.named_parameters(
      ("_qwen235_10240_k2x3_bf16", helper_shapes.QWEN_235, 10240, 512, False),
      ("_qwen235_10240_k2x3_fp8", helper_shapes.QWEN_235, 10240, 512, True),
      ("_glm53_8192_k2x4_fp8", helper_shapes.GLM_5_3, 8192, 512, True),
      ("_glm53_64_k2x2_fp8", helper_shapes.GLM_5_3, 64, None, True),
      ("_glm53_decode4_k2x2_fp8", helper_shapes.GLM_5_3, 4, None, True),
      ("_qwen235_decode16_k2x3_fp8", helper_shapes.QWEN_235, 16, 512, True),
  )
  def test_remote_scatter_k2_tiled(
      self,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      tile_k2: int | None,
      fp8_scatter: bool,
  ):
    """Covers k2-tiled remote scatter across 2-4 slices, FP8, and decode."""
    case = helper_cases.Case(
        f"{shape.name}_{num_tokens}_ep4",
        shape,
        num_tokens,
        helper_cases.MoESharding(ep=4),
    )
    scatter_format = None
    if fp8_scatter:
      scatter_format = out_format.ActivationFormat(
          dtype=jnp.float8_e4m3fn, quant=out_format.auto_quant
      )
    self.check_case(
        case,
        moe_test_lib.WeightLayout(case.sharding, use_sp=True),
        capture_xprof=True,
        plan=moe_plan_lib.RoutingMoEPlan(
            remote_scatter=True,
            scatter_format=scatter_format,
            gmm_plan=gmm_plan_lib.RoutingGmmPlan(tile_k2=tile_k2),
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="_unfused",
          # Unfused GMM requires local_intermediate_size % 256 == 0
          # (QWEN_35_397B has intermediate_size=1024).
          case=helper_cases.Case(
              "qwen_35_397b_8_ep4",
              helper_shapes.QWEN_35_397B,
              8,
              helper_cases.MoESharding(ep=4),
          ),
          gmm_plan=gmm_plan_lib.RoutingGmmPlan(fuse_up_and_down=False),
      ),
      dict(
          testcase_name="_tm32_b3",
          case=helper_cases.QWEN_38_FLASH_NEXT_8,
          gmm_plan=gmm_plan_lib.RoutingGmmPlan(tile_m=32, num_w_buffers=3),
      ),
  )
  def test_gmm_plan(
      self,
      *,
      case: helper_cases.Case,
      gmm_plan: gmm_plan_lib.RoutingGmmPlan,
  ):
    """Runs a production case with gmm plans other than the default one."""
    self.check_case(
        case,
        reduce_output=False,
        capture_xprof=True,
        plan=moe_plan_lib.RoutingMoEPlan(gmm_plan=gmm_plan),
    )

  @parameterized.product(
      num_tokens=(8, 8192),
      padded_ratio=(0.25, 0.5, 0.75),
  )
  def test_padded_qwen35_ep8(self, num_tokens: int, padded_ratio: float):
    """Checks padded single-layer Qwen3.5 397B EP=8 numerics and latency."""
    case = helper_cases.Case(
        f"qwen_35_397b_{num_tokens}_ep8",
        helper_shapes.QWEN_35_397B,
        num_tokens,
        helper_cases.MoESharding(ep=8),
    )
    helper_util.skip_unless_supported(self, min_devices=case.sharding.num_cores)
    layout = moe_test_lib.WeightLayout(case.sharding, use_sp=True)
    plan = moe_plan_lib.RoutingMoEPlan(remote_scatter=True)
    moe_case = moe_test_lib.MoECase.make_case(case, layout, plan=plan)
    actual, latency_us = moe_case.profile(
        self.mode,
        reduce_output=True,
        plan=plan,
        padded_ratio=padded_ratio,
        trace=True,
    )
    moe_case.assert_close(actual, plan=plan, padded_ratio=padded_ratio)
    logging.info(
        "PADDED_MOE %s (pad=%.0f%%): %.1f us",
        case.name,
        padded_ratio * 100.0,
        latency_us,
    )

  @parameterized.named_parameters(*_AUTO_QUANT_GATHER_CASES)
  def test_auto_quant_gather(
      self,
      *,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      sharding: helper_cases.MoESharding,
      remote_scatter: bool,
  ):
    """Checks SP=on numerics and latency across the auto FP8 gather cutoff."""
    case = helper_cases.Case(
        f"{shape.name}_{num_tokens}_ep{sharding.ep}_tp{sharding.tp}",
        shape,
        num_tokens,
        sharding,
    )
    helper_util.skip_unless_supported(self, min_devices=case.sharding.num_cores)
    layout = moe_test_lib.WeightLayout(case.sharding, use_sp=True)
    plan = moe_plan_lib.RoutingMoEPlan(remote_scatter=remote_scatter)
    moe_case = moe_test_lib.MoECase.make_case(case, layout, plan=plan)
    actual, latency_us = moe_case.profile(
        self.mode,
        reduce_output=True,
        plan=plan,
        trace=True,
    )
    moe_case.assert_close(actual, plan=plan)
    logging.info(
        "AUTO_QUANT_GATHER %s (out=%s): %.2f us",
        case.name,
        "remote" if remote_scatter else "local",
        latency_us,
    )

  @parameterized.named_parameters(
      ("basic_256_ep4", helper_shapes.BASIC, 256, 4),
      ("qwen35_64_ep8", helper_shapes.QWEN_35_397B, 64, 8),
      ("qwen35_2048_ep8", helper_shapes.QWEN_35_397B, 2048, 8),
  )
  def test_input_collective_all2all(
      self, shape: helper_shapes.MoEShape, num_tokens: int, ep: int
  ):
    """Checks non-phased ALL2ALL MoE numerics and captures an XProf trace."""
    # TODO: Remove once minimum JAX >= 0.12.1.
    if jax.__version_info__ < (0, 12, 1):
      self.skipTest(f"ALL2ALL requires JAX >= 0.12.1 (got {jax.__version__}).")
    case = helper_cases.Case(
        f"{shape.name}_{num_tokens}_ep{ep}_a2a",
        shape,
        num_tokens,
        helper_cases.MoESharding(ep=ep),
    )
    layout = moe_test_lib.WeightLayout(case.sharding, use_sp=True)
    a2a_plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=True,
        collective_plan=collective_plan_lib.InputCollectivePlan(
            mode=collective_plan_lib.InputCollectiveMode.ALL2ALL
        ),
    )
    ag_plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=True,
        collective_plan=collective_plan_lib.InputCollectivePlan(
            mode=collective_plan_lib.InputCollectiveMode.XLA_ALL_GATHER
        ),
    )
    moe_case = self.check_case(
        case,
        layout,
        reduce_output=True,
        capture_xprof=True,
        plan=a2a_plan,
    )
    _, a2a_us = moe_case.profile(
        self.mode, reduce_output=True, plan=a2a_plan, trace=False
    )
    _, ag_us = moe_case.profile(
        self.mode, reduce_output=True, plan=ag_plan, trace=False
    )
    logging.info(
        "ALL2ALL_MOE %s: ag=%.2f us | a2a=%.2f us (%+.1f%%)",
        case.name,
        ag_us,
        a2a_us,
        100.0 * (a2a_us - ag_us) / ag_us,
    )


if __name__ == "__main__":
  absltest.main()
