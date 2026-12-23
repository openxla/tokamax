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
"""Unit tests for RoutingMoEConfig."""

import dataclasses
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from jax import sharding
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.layer import config as moe_config
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as moe_spec_lib


def _make_config(
    *,
    ep_axis: tensor_spec.AxisSpec = "ep",
    tp_axis: tensor_spec.AxisSpec = "tp",
    use_sp: bool = False,
    reduce_output: bool = True,
    remote_scatter: bool = False,
    token_chunk_size: int | None = None,
    mesh_shape: tuple[int, ...] | None = None,
    axis_names: tuple[str, ...] = ("ep", "tp"),
    num_tokens: int = 16,
) -> moe_config.RoutingMoEConfig:
  if mesh_shape is None:
    mesh_shape = (2,) * len(axis_names)
  mesh = sharding.AbstractMesh(mesh_shape, axis_names)
  spec = moe_spec_lib.RoutingMoESpec.create(
      x=tensor_spec.ActivationSpec(
          row_size=num_tokens,
          col_size=512,
          dtype=jnp.dtype(jnp.bfloat16),
          quant=None,
      ),
      topk=2,
      w1=tensor_spec.WeightSpec(
          group_size=4,
          in_size=512,
          out_size=256,
          dtype=jnp.dtype(jnp.bfloat16),
          quant=None,
          has_bias=False,
          has_global_scale=False,
          fused_gate_up=True,
      ),
      w2=tensor_spec.WeightSpec(
          group_size=4,
          in_size=128,
          out_size=512,
          dtype=jnp.dtype(jnp.bfloat16),
          quant=None,
          has_bias=False,
          has_global_scale=False,
          fused_gate_up=False,
      ),
      activation="silu",
      mesh=mesh,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      use_sp=use_sp,
      reduce_output=reduce_output,
  )
  resolved = moe_plan.ResolvedMoEPlan.create(
      moe_plan.RoutingMoEPlan(
          remote_scatter=remote_scatter,
          token_chunk_size=token_chunk_size,
      ),
      spec=spec,
  )
  return moe_config.RoutingMoEConfig(spec=spec, plan=resolved)


class RoutingMoEConfigTest(parameterized.TestCase):

  def test_multi_axis_interleaved_output_collective(self):
    cfg = _make_config(
        ep_axis=("ep0", "ep1"),
        tp_axis=("tp0", "tp1"),
        mesh_shape=(2, 2, 2, 2),
        axis_names=("tp0", "ep0", "tp1", "ep1"),
        use_sp=True,
    )
    self.assertEqual(
        cfg.output_collective, moe_config.OutputCollective.REDUCE_SCATTER
    )

  def test_remote_scatter_allows_tuple_ep_and_size_one_tp(self):
    cfg = _make_config(
        ep_axis=("ep0", "ep1"),
        tp_axis=("tp",),
        mesh_shape=(2, 2, 1),
        axis_names=("ep0", "ep1", "tp"),
        use_sp=True,
        remote_scatter=True,
    )
    self.assertEqual(cfg.output_collective, moe_config.OutputCollective.NONE)

  def test_output_collective_modes(self):
    self.assertEqual(
        _make_config(use_sp=False, reduce_output=True).output_collective,
        moe_config.OutputCollective.ALL_REDUCE,
    )
    self.assertEqual(
        _make_config(use_sp=True, reduce_output=True).output_collective,
        moe_config.OutputCollective.REDUCE_SCATTER,
    )
    self.assertEqual(
        _make_config(use_sp=False, reduce_output=False).output_collective,
        moe_config.OutputCollective.NONE,
    )
    self.assertEqual(
        _make_config(
            tp_axis=None, use_sp=False, remote_scatter=True
        ).output_collective,
        moe_config.OutputCollective.ALL_GATHER,
    )
    self.assertEqual(
        _make_config(
            tp_axis=None, use_sp=True, remote_scatter=True
        ).output_collective,
        moe_config.OutputCollective.NONE,
    )
    self.assertEqual(
        _make_config(
            ep_axis=None, tp_axis=None, use_sp=True, reduce_output=True
        ).output_collective,
        moe_config.OutputCollective.NONE,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="remote_scatter_without_ep",
          spec_updates=dict(ep_axis=()),
          exc=ValueError,
          expected_regex="remote_scatter requires ep_axis",
      ),
      dict(
          testcase_name="remote_scatter_with_tp",
          spec_updates=dict(tp_axis=("tp",)),
          exc=NotImplementedError,
          expected_regex="remote_scatter with hybrid parallelism",
      ),
      dict(
          testcase_name="remote_scatter_without_reduce_output",
          spec_updates=dict(reduce_output=False),
          exc=ValueError,
          expected_regex="remote_scatter cannot be True when reduce_output",
      ),
      dict(
          testcase_name="remote_scatter_tokens_not_divisible_by_ep",
          spec_updates=dict(
              x=tensor_spec.ActivationSpec(
                  row_size=5,
                  col_size=512,
                  dtype=jnp.dtype(jnp.bfloat16),
                  quant=None,
              ),
          ),
          exc=ValueError,
          expected_regex="num_tokens .* must divide evenly across ep_size",
      ),
  )
  def test_replace_validates_in_post_init(
      self,
      spec_updates: dict[str, Any],
      exc: type[Exception],
      expected_regex: str,
  ):
    cfg = _make_config(tp_axis=None, remote_scatter=True)
    with self.assertRaisesRegex(exc, expected_regex):
      dataclasses.replace(
          cfg, spec=dataclasses.replace(cfg.spec, **spec_updates)
      )

  def test_token_chunk_size_validation(self):
    cfg = _make_config(use_sp=True, token_chunk_size=8)
    self.assertEqual(cfg.plan.token_chunk_size, 8)
    self.assertEqual(
        _make_config(
            use_sp=False, reduce_output=False, token_chunk_size=64
        ).plan.token_chunk_size,
        64,
    )
    with self.assertRaisesRegex(
        ValueError, "token_chunk_size requires reduce_output=True"
    ):
      _make_config(use_sp=True, reduce_output=False, token_chunk_size=8)
    with self.assertRaisesRegex(
        ValueError, "token_chunk_size requires reduce_output=True"
    ):
      dataclasses.replace(
          cfg, spec=dataclasses.replace(cfg.spec, reduce_output=False)
      )
    with self.assertRaisesRegex(ValueError, "must be divisible by SP shard"):
      _make_config(use_sp=True, token_chunk_size=6)
    with self.assertRaisesRegex(ValueError, "must be divisible by EP shard"):
      _make_config(
          tp_axis=None,
          use_sp=False,
          remote_scatter=True,
          token_chunk_size=3,
      )


if __name__ == "__main__":
  absltest.main()
