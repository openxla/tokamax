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

  @parameterized.product(
      use_sp=[True, False],
      remote_scatter=[True, False],
      token_chunk_size=[64, 96],
  )
  def test_token_chunking(
      self,
      use_sp: bool,
      remote_scatter: bool,
      token_chunk_size: int,
  ):
    """Chunked execution matches reference for both even and tail chunks."""
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2), use_sp=use_sp
    )
    plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        token_chunk_size=token_chunk_size,
    )
    self.check_matches_reference(
        helper_shapes.BASIC,
        layout,
        num_tokens=256,
        plan=plan,
    )

  def test_token_chunking_edge_cases(self):
    """Covers hybrid EP+TP bias, non-SP unreduced, oversized chunk, and pad."""
    shape_with_bias = dataclasses.replace(helper_shapes.BASIC, has_bias=True)
    hybrid_layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2, tp=2), use_sp=True
    )
    self.check_matches_reference(
        shape_with_bias,
        hybrid_layout,
        num_tokens=256,
        plan=moe_plan_lib.RoutingMoEPlan(token_chunk_size=64),
        padded_ratio=0.5,
    )
    ep_layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2), use_sp=False
    )
    self.check_matches_reference(
        helper_shapes.BASIC,
        ep_layout,
        num_tokens=256,
        reduce_output=False,
        plan=moe_plan_lib.RoutingMoEPlan(token_chunk_size=96),
    )
    self.check_matches_reference(
        helper_shapes.BASIC,
        ep_layout,
        num_tokens=256,
        plan=moe_plan_lib.RoutingMoEPlan(token_chunk_size=512),
    )

  @parameterized.parameters(False, True)
  def test_token_chunking_fp8(self, remote_scatter: bool):
    """Chunked SP execution matches reference with subchannel FP8 weights."""
    shape = dataclasses.replace(
        helper_shapes.BASIC,
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w_quant_block_size=512,
    )
    layout = moe_test_lib.WeightLayout(
        helper_cases.MoESharding(ep=2), use_sp=True
    )
    plan = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        gather_format=_FP8_FORMAT,
        scatter_format=_FP8_FORMAT if remote_scatter else None,
        token_chunk_size=64,
    )
    self.check_matches_reference(
        shape,
        layout,
        num_tokens=256,
        plan=plan,
    )


if __name__ == "__main__":
  absltest.main()
