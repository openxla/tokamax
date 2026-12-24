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
"""Production-shape numerics and XProf benchmarks for collect_inputs."""

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import mesh_utils
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective import kernel as collective_kernel
from tokamax._src.ops.experimental.routing_moe.collective import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.test.collective import collective_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()


def _collect_inputs_sharded(
    x_sharded: jax.Array,
    topk_indices: jax.Array,
    *,
    local_spec: spec_lib.ActivationSpec,
    mesh: sharding.Mesh,
    num_local_experts: int,
    plan: plan_lib.InputCollectivePlan,
) -> tuple[jax.Array, jax.Array]:
  """Runs collect_inputs across mesh under shard_map."""
  pspec = sharding.PartitionSpec(helper_cases.EP_AXIS)
  unsharded = sharding.PartitionSpec()
  is_all_gather = plan.mode == plan_lib.InputCollectiveMode.XLA_ALL_GATHER

  def _local(x_s: jax.Array, idx_s: jax.Array) -> tuple[jax.Array, jax.Array]:
    x_wrap = arg.ActivationWrapper(data=x_s, scale=None, spec=local_spec)
    out_x, out_idx, _ = collective_kernel.collect_inputs(
        x_wrap,
        idx_s,
        ep_axis=helper_cases.EP_AXIS,
        num_local_experts=num_local_experts,
        plan=plan,
    )
    return (out_x.data if is_all_gather else out_x.data[None]), out_idx

  out_x_spec = unsharded if is_all_gather else pspec
  return jax.shard_map(
      _local,
      mesh=mesh,
      in_specs=(pspec, pspec),
      out_specs=(out_x_spec, unsharded),
      check_vma=False,
  )(x_sharded, topk_indices)


class CollectiveProdTest(parameterized.TestCase):

  def setUp(self):
    # TODO: Remove once minimum JAX >= 0.12.1.
    if jax.__version_info__ < (0, 12, 1):
      self.skipTest(f"ALL2ALL requires JAX >= 0.12.1 (got {jax.__version__}).")
    helper_util.skip_unless_supported(self, min_devices=2)
    super().setUp()

  @parameterized.product(
      local_batch=[
          2,
          4,
          8,
          16,
          32,
          64,
          128,
          256,
          512,
          1024,
          13,
          33,
          63,
          97,
          125,
          188,
          257,
          513,
          1025,
      ],
      dtype=[jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn],
  )
  def test_input_collective(
      self, local_batch: int, dtype: jax.typing.DTypeLike
  ):
    ep = jax.device_count()
    dim_size, topk, num_local_experts = 4096, 8, 32
    global_batch = ep * local_batch
    mesh = sharding.Mesh(
        mesh_utils.create_device_mesh((ep,)),
        axis_names=(helper_cases.EP_AXIS,),
    )
    ep_sharding = sharding.NamedSharding(
        mesh, sharding.PartitionSpec(helper_cases.EP_AXIS)
    )
    local_spec = collective_test_lib.make_local_spec(
        local_batch, dim_size, dtype
    )
    kx, ki = jax.random.split(jax.random.key(0))
    x_sharded = jax.jit(
        lambda: collective_test_lib.make_global_compact(
            kx, ep=ep, local_spec=local_spec
        ),
        out_shardings=ep_sharding,
    )()
    topk_indices = jax.jit(
        lambda: jax.random.randint(
            ki, (global_batch, topk), 0, ep * num_local_experts, dtype=jnp.int32
        ),
        out_shardings=ep_sharding,
    )()

    ag = helper_util.Timed.create(
        _collect_inputs_sharded,
        x_sharded,
        topk_indices,
        local_spec=local_spec,
        mesh=mesh,
        num_local_experts=num_local_experts,
        plan=plan_lib.InputCollectivePlan(
            mode=plan_lib.InputCollectiveMode.XLA_ALL_GATHER
        ),
    )
    a2a = helper_util.Timed.create(
        _collect_inputs_sharded,
        x_sharded,
        topk_indices,
        local_spec=local_spec,
        mesh=mesh,
        num_local_experts=num_local_experts,
        plan=plan_lib.InputCollectivePlan(
            mode=plan_lib.InputCollectiveMode.ALL2ALL
        ),
    )
    (a2a_x, a2a_idx), a2a_us = a2a.profile()
    (ag_x, ag_idx), ag_us = ag.profile(trace=False)
    helper_assert.assert_bit_exact(ag_x, x_sharded)
    helper_assert.assert_bit_exact(ag_idx, topk_indices)
    helper_assert.assert_bit_exact(a2a_idx, topk_indices)
    collective_test_lib.assert_routed_rows_bit_exact(
        a2a_x, ag_x, topk_indices, num_local_experts=num_local_experts
    )
    logging.info(
        "ep=%d topk=%d dtype=%s global_batch=%4d local_batch=%4d dim=%4d |"
        " ag=%.2f us | a2a=%.2f us (%+.1f%%)",
        ep,
        topk,
        jnp.dtype(dtype).name,
        global_batch,
        local_batch,
        dim_size,
        ag_us,
        a2a_us,
        100.0 * (a2a_us - ag_us) / ag_us,
    )


if __name__ == "__main__":
  absltest.main()
