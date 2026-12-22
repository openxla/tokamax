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
"""Shared test base classes for the MoE layer entries."""

import contextlib
import dataclasses

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util
from tokamax._src.ops.experimental.routing_moe.test.layer import moe_test_lib

_UNIT_SHARDINGS = (
    helper_cases.MoESharding(ep=2),
    helper_cases.MoESharding(tp=2),
    helper_cases.MoESharding(ep=2, tp=2),
)
_FP8_GATHER_FORMAT = out_format.ActivationFormat(
    dtype=jnp.float8_e4m3fn,
    quant=out_format.auto_quant,
)
_FP8_SCATTER_FORMAT = out_format.ActivationFormat(
    dtype=jnp.float8_e4m3fn,
    quant=out_format.auto_quant,
)


class MoETestCase(parameterized.TestCase):
  """Base test case for verifying MoE layer execution against XLA reference."""

  mode: moe_test_lib.Mode = "modular"

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  def check_case(
      self,
      case: helper_cases.Case,
      layout: moe_test_lib.WeightLayout | None = None,
      *,
      reduce_output: bool = True,
      capture_xprof: bool = False,
      plan: moe_plan_lib.RoutingMoEPlan | None = None,
      padded_ratio: float = 0.0,
      padded_prefix: bool = False,
      poison_padded: bool = False,
  ) -> moe_test_lib.MoECase:
    """Checks that the execution mode matches numerics on `case`."""
    sharding = case.sharding if layout is None else layout.sharding
    helper_util.skip_unless_supported(self, min_devices=sharding.num_cores)
    moe_case = moe_test_lib.MoECase.make_case(case, layout, plan=plan)
    if capture_xprof:
      _, topk_indices = helper_reference.compute_topk(
          moe_case.raw,
          case.shape,
          padded_ratio=padded_ratio,
          padded_prefix=padded_prefix,
      )
      routing = helper_inputs.Routing.make_routing(
          topk_indices, case.shape.num_experts
      )
      helper_util.log_expert_load(
          case.name, routing.group_sizes, ep=sharding.ep
      )
    # The numerics check uses the same run as the XProf trace.
    xprof = (
        helper_util.XprofTrace() if capture_xprof else contextlib.nullcontext()
    )
    with xprof:
      actual = moe_case.run(
          self.mode,
          reduce_output=reduce_output,
          plan=plan,
          padded_ratio=padded_ratio,
          padded_prefix=padded_prefix,
          poison_padded=poison_padded,
      )
    moe_case.assert_close(
        actual,
        plan=plan,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
    )
    return moe_case

  def check_matches_reference(
      self,
      shape: helper_shapes.MoEShape,
      layout: moe_test_lib.WeightLayout = moe_test_lib.WeightLayout(),
      *,
      num_tokens: int = 256,
      reduce_output: bool = True,
      plan: moe_plan_lib.RoutingMoEPlan | None = None,
      padded_ratio: float = 0.0,
      padded_prefix: bool = False,
      poison_padded: bool = False,
  ) -> moe_test_lib.MoECase:
    """Checks that the execution mode matches numerics on `shape`."""
    return self.check_case(
        helper_cases.Case(shape.name, shape, num_tokens),
        layout,
        reduce_output=reduce_output,
        plan=plan,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
        poison_padded=poison_padded,
    )


class MoEUnitTest(MoETestCase):
  """Unit tests for one MoE layer execution mode against the XLA reference."""

  @parameterized.product(case=helper_cases.UNIT_CASES)
  def test_unit_cases(self, case: helper_cases.Case):
    self.check_case(case)

  @parameterized.product(renormalize=[True, False])
  def test_basic(self, renormalize: bool):
    shape = dataclasses.replace(helper_shapes.BASIC, renormalize=renormalize)
    self.check_matches_reference(shape)

  @parameterized.product(
      use_sp=[True, False],
      remote_scatter=[True, False],
      w_dtype=[None, jnp.float8_e4m3fn],
  )
  def test_hybrid(
      self,
      use_sp: bool,
      remote_scatter: bool,
      w_dtype: jax.typing.DTypeLike | None,
  ):
    """Checks hybrid EP+TP execution across SP, scatter, and quantization."""
    dtype = None if w_dtype is None else jnp.dtype(w_dtype)
    shape = dataclasses.replace(helper_shapes.BASIC, w_dtype=dtype)
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2, tp=2), use_sp=use_sp
    )
    plan = moe_plan_lib.RoutingMoEPlan(remote_scatter=remote_scatter)
    self.check_matches_reference(shape, layout, plan=plan)

  @parameterized.product(
      use_sp=[True, False],
      scatter_format=[None, _FP8_SCATTER_FORMAT],
  )
  def test_remote_scatter(
      self, use_sp: bool, scatter_format: out_format.ActivationFormat | None
  ):
    """Checks EP remote scatter across SP and scatter quantization."""
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2), use_sp=use_sp
    )
    plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=True, scatter_format=scatter_format
    )
    self.check_matches_reference(helper_shapes.BASIC, layout, plan=plan)

  @parameterized.product(
      remote_scatter=[False, True],
      w_dtype=[None, jnp.float8_e4m3fn],
  )
  def test_sp_weight_prefetch(
      self,
      remote_scatter: bool,
      w_dtype: jax.typing.DTypeLike | None,
  ):
    """Checks auto-enabled weight prefetch across SP all-gather."""
    dtype = None if w_dtype is None else jnp.dtype(w_dtype)
    shape = dataclasses.replace(helper_shapes.BASIC, w_dtype=dtype)
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2), use_sp=True
    )
    plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        gather_format=_FP8_GATHER_FORMAT if dtype is not None else None,
    )
    self.check_matches_reference(shape, layout, num_tokens=512, plan=plan)

  @parameterized.product(sharding=_UNIT_SHARDINGS, use_sp=[True, False])
  def test_fp8_gather(self, sharding: helper_cases.MoESharding, use_sp: bool):
    shape = dataclasses.replace(
        helper_shapes.BASIC, w_dtype=jnp.dtype(jnp.float8_e4m3fn)
    )
    layout = moe_test_lib.WeightLayout(sharding, use_sp=use_sp)
    plan = moe_plan_lib.RoutingMoEPlan(gather_format=_FP8_GATHER_FORMAT)
    self.check_matches_reference(shape, layout, plan=plan)

  @parameterized.product(sharding=_UNIT_SHARDINGS, use_sp=[True, False])
  def test_fp8_scatter(self, sharding: helper_cases.MoESharding, use_sp: bool):
    layout = moe_test_lib.WeightLayout(sharding, use_sp=use_sp)
    plan = moe_plan_lib.RoutingMoEPlan(scatter_format=_FP8_SCATTER_FORMAT)
    self.check_matches_reference(helper_shapes.BASIC, layout, plan=plan)

  @parameterized.product(sharding=_UNIT_SHARDINGS, use_sp=[True, False])
  def test_unreduced_output(
      self, sharding: helper_cases.MoESharding, use_sp: bool
  ):
    layout = moe_test_lib.WeightLayout(sharding, use_sp=use_sp)
    self.check_matches_reference(
        helper_shapes.BASIC, layout, reduce_output=False
    )

  @parameterized.product(
      sharding=_UNIT_SHARDINGS,
      use_sp=[True, False],
      reduce_output=[True, False],
  )
  def test_shared_expert(
      self,
      sharding: helper_cases.MoESharding,
      use_sp: bool,
      reduce_output: bool,
  ):
    """Checks the shared expert, replicated under SP and TP-sharded otherwise."""
    shape = dataclasses.replace(helper_shapes.BASIC, has_shared_expert=True)
    layout = moe_test_lib.WeightLayout(sharding, use_sp=use_sp)
    self.check_matches_reference(shape, layout, reduce_output=reduce_output)

  @parameterized.product(use_sp=[True, False])
  def test_shared_expert_remote_scatter(self, use_sp: bool):
    """Checks the shared expert combined with EP remote scatter."""
    shape = dataclasses.replace(helper_shapes.BASIC, has_shared_expert=True)
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2), use_sp=use_sp
    )
    plan = moe_plan_lib.RoutingMoEPlan(remote_scatter=True)
    self.check_matches_reference(shape, layout, plan=plan)

  def test_unreduced_output_with_remote_scatter_raises(self):
    with self.assertRaisesRegex(
        ValueError, "remote_scatter cannot be True when reduce_output is False"
    ):
      self.check_matches_reference(
          helper_shapes.BASIC,
          moe_test_lib.WeightLayout(helper_cases.MoESharding(ep=2)),
          reduce_output=False,
          plan=moe_plan_lib.RoutingMoEPlan(remote_scatter=True),
      )

  def test_remote_scatter_without_ep_raises(self):
    with self.assertRaisesRegex(ValueError, "remote_scatter requires ep_axis"):
      self.check_matches_reference(
          helper_shapes.BASIC,
          plan=moe_plan_lib.RoutingMoEPlan(remote_scatter=True),
      )

  @parameterized.product(activation=["silu", "swigluoai"])
  def test_activation(self, activation: str):
    shape = dataclasses.replace(helper_shapes.BASIC, activation=activation)
    self.check_matches_reference(shape)

  @parameterized.product(
      w_dtype=[jnp.int8, jnp.int4, jnp.float8_e5m2, jnp.float4_e2m1fn],
  )
  def test_sub_channel_quantization(self, w_dtype: jax.typing.DTypeLike):
    """Test weight sub-channel quantization."""
    shape = dataclasses.replace(
        helper_shapes.BASIC,
        w_dtype=jnp.dtype(w_dtype),
        w_quant_block_size=256,
    )
    self.check_matches_reference(shape)

  @parameterized.product(
      w_dtype=[jnp.int4, jnp.float4_e2m1fn],
      case_cfg=[
          # tp=2 pads 640->768 (384/shard) -> derives 384/shard (2 blocks).
          (640, helper_cases.MoESharding(tp=2), 2),
          # Unsharded 768 -> gcd(768, 512)=256 -> derives 256/shard (3 blocks).
          (768, helper_cases.MoESharding(), 3),
      ],
  )
  def test_sub_channel_quantization_resolved_w2_block_size(
      self,
      w_dtype: jax.typing.DTypeLike,
      case_cfg: tuple[int, helper_cases.MoESharding, int],
  ):
    """Checks TPU execution when `w2` derives its quantization block size."""
    intermediate_size, sharding, expected_w2_blocks = case_cfg
    shape = dataclasses.replace(
        helper_shapes.BASIC,
        intermediate_size=intermediate_size,
        w_dtype=jnp.dtype(w_dtype),
        w_quant_block_size=512,
        has_shared_expert=sharding.tp > 1,
    )
    layout = moe_test_lib.WeightLayout(sharding)
    moe_case = self.check_matches_reference(shape, layout)
    self.assertIsNotNone(moe_case.raw.w2_scale)
    self.assertEqual(moe_case.raw.w2_scale.shape[1], expected_w2_blocks)
    if shape.has_shared_expert:
      self.assertIsNotNone(moe_case.raw.w2_shared_scale)
      self.assertEqual(
          moe_case.raw.w2_shared_scale.shape[1], expected_w2_blocks
      )

  def test_bias(self):
    shape = dataclasses.replace(
        helper_shapes.BASIC, renormalize=False, has_bias=True
    )
    self.check_matches_reference(shape)

  @parameterized.product(sharding=_UNIT_SHARDINGS)
  def test_bias_sharded(self, sharding: helper_cases.MoESharding):
    shape = dataclasses.replace(
        helper_shapes.BASIC, renormalize=False, has_bias=True
    )
    layout = moe_test_lib.WeightLayout(sharding)
    self.check_matches_reference(shape, layout)

  def test_bias_remote_scatter(self):
    shape = dataclasses.replace(
        helper_shapes.BASIC, renormalize=False, has_bias=True
    )
    layout = moe_test_lib.WeightLayout(helper_cases.MoESharding(ep=2))
    plan = moe_plan_lib.RoutingMoEPlan(remote_scatter=True)
    self.check_matches_reference(shape, layout, plan=plan)
