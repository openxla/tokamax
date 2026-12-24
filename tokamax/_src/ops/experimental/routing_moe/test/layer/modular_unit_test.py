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
"""Unit tests for `modular.routing_moe` against the reference MoE."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import plan as collective_plan_lib
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.layer import moe_test_base
from tokamax._src.ops.experimental.routing_moe.test.layer import moe_test_lib

jax.config.parse_flags_with_absl()

_FP8_FORMAT = out_format.ActivationFormat(
    dtype=jnp.float8_e4m3fn,
    quant=out_format.auto_quant,
)


class ModularMoEUnitTest(moe_test_base.MoEUnitTest):
  mode = "modular"

  @parameterized.product(
      use_sp=[True, False],
      remote_scatter=[True, False],
      padding=[(0.5, True), (0.5, False), (1.0, True)],
      fp8=[False, True],
  )
  def test_padded_nan_poisoned(
      self,
      use_sp: bool,
      remote_scatter: bool,
      padding: tuple[float, bool],
      fp8: bool,
  ):
    """NaN-poisoned padded tokens yield zeros and never corrupt active ones."""
    padded_ratio, padded_prefix = padding
    shape = helper_shapes.BASIC
    if fp8:
      shape = dataclasses.replace(shape, w_dtype=jnp.dtype(jnp.float8_e4m3fn))
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2), use_sp=use_sp
    )
    plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        gather_format=_FP8_FORMAT if fp8 else None,
        scatter_format=_FP8_FORMAT if fp8 else None,
    )
    self.check_matches_reference(
        shape,
        layout,
        plan=plan,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
        poison_padded=True,
    )

  @parameterized.product(use_sp=[True, False])
  def test_folded_shared_expert(self, use_sp: bool):
    """Routes to the shared expert as an extra expert via external top-k."""
    shape = dataclasses.replace(helper_shapes.BASIC, has_shared_expert=True)
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(tp=2), use_sp=use_sp, fold_shared_expert=True
    )
    self.check_matches_reference(shape, layout, reduce_output=False)

  def test_folded_shared_expert_with_ep_raises(self):
    shape = dataclasses.replace(helper_shapes.BASIC, has_shared_expert=True)
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2), fold_shared_expert=True
    )
    with self.assertRaisesRegex(
        ValueError,
        "fold_shared_expert requires has_shared_expert and sharding.ep == 1",
    ):
      self.check_matches_reference(shape, layout, reduce_output=False)

  def _skip_unless_all2all_supported(self):
    # TODO: Remove once minimum JAX >= 0.12.1.
    if jax.__version_info__ < (0, 12, 1):
      self.skipTest(f"ALL2ALL requires JAX >= 0.12.1 (got {jax.__version__}).")
    if extended_tpu_info.get_extended_tpu_info().sparse_core is None:
      self.skipTest("ALL2ALL requires SparseCore.")

  @parameterized.product(
      remote_scatter=[False, True],
      fp8=[False, True],
  )
  def test_input_collective_all2all(self, remote_scatter: bool, fp8: bool):
    """Non-phased ALL2ALL input collective matches reference MoE."""
    self._skip_unless_all2all_supported()
    shape = helper_shapes.BASIC
    if fp8:
      shape = dataclasses.replace(shape, w_dtype=jnp.dtype(jnp.float8_e4m3fn))
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=4), use_sp=True
    )
    plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        gather_format=_FP8_FORMAT if fp8 else None,
        scatter_format=_FP8_FORMAT if fp8 else None,
        collective_plan=collective_plan_lib.InputCollectivePlan(
            mode=collective_plan_lib.InputCollectiveMode.ALL2ALL
        ),
    )
    self.check_matches_reference(
        shape,
        layout,
        num_tokens=256,
        reduce_output=remote_scatter,
        plan=plan,
    )

  def test_input_collective_all2all_small_batch(self):
    """Small-batch ALL2ALL (<= 16 rows, prefetched_x=True) matches reference."""
    self._skip_unless_all2all_supported()
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=4), use_sp=True
    )
    plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=True,
        collective_plan=collective_plan_lib.InputCollectivePlan(
            mode=collective_plan_lib.InputCollectiveMode.ALL2ALL
        ),
    )
    self.check_matches_reference(
        helper_shapes.BASIC,
        layout,
        num_tokens=8,
        reduce_output=True,
        plan=plan,
    )


if __name__ == "__main__":
  absltest.main()
