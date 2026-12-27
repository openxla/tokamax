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
"""Entry point and dispatcher for MoE sequence-parallel input collectives."""

import typing

import jax
from tokamax._src.ops.experimental.routing_moe.collective import config as config_lib
from tokamax._src.ops.experimental.routing_moe.collective import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.collective import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.collective import xla_allgather
from tokamax._src.ops.experimental.routing_moe.collective.sc import async_all2all as sc_async_all2all
from tokamax._src.ops.experimental.routing_moe.collective.tc import async_allgather as tc_async_allgather
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec


@jax.jit(
    static_argnames=(
        "ep_axis",
        "tp_axis",
        "num_local_experts",
        "plan",
    )
)
def collect_inputs(
    x_compact: arg.ActivationWrapper[jax.Array],
    topk_indices: jax.Array,  # [local_rows, topk]
    topk_weights: jax.Array | None = None,  # [local_rows, topk]
    *,
    ep_axis: tensor_spec.AxisSpec,
    tp_axis: tensor_spec.AxisSpec = None,
    num_local_experts: int | None = None,
    plan: plan_lib.InputCollectivePlan | None = None,
) -> tuple[arg.ActivationWrapper[jax.Array], jax.Array, jax.Array | None]:
  """Dispatches input activations on SparseCore and routing tensors on TC.

  Args:
    x_compact: Local shard activations in compact layout with inline scales.
    topk_indices: Integer routing indices [local_rows, topk].
    topk_weights: Optional routing weights [local_rows, topk] to all-gather
      alongside topk_indices.
    ep_axis: Expert-parallelism mesh axis name(s).
    tp_axis: Optional tensor-parallelism mesh axis name(s).
    num_local_experts: Number of local experts per shard.
    plan: Optional user overrides for the activation collective mode.

  Returns:
    (x_compact, topk_indices, topk_weights) sent across (ep_axis, tp_axis).
    topk_weights is None if omitted on input.
  """
  # Step 1: Build problem spec.
  spec = spec_lib.InputCollectiveSpec.create(
      x=x_compact,
      topk_indices=topk_indices,
      topk_weights=topk_weights,
      ep_axis=ep_axis,
      tp_axis=tp_axis,
      num_local_experts=num_local_experts,
  )
  # Step 2: Resolve plan and assemble config.
  tpu_info = extended_tpu_info.get_extended_tpu_info()
  resolved_plan = plan_lib.ResolvedInputCollectivePlan.create(
      plan, spec=spec, tpu_info=tpu_info
  )
  cfg = config_lib.InputCollectiveConfig.create(
      spec=spec, plan=resolved_plan, tpu_info=tpu_info
  )
  # No point in performing collective when axis size is 1.
  if cfg.skip_collective:
    return x_compact, topk_indices, topk_weights

  # Step 3: Dispatch input activation collective on XLA, SC, or CAE.
  match cfg.plan.mode:
    case plan_lib.InputCollectiveMode.XLA_ALL_GATHER:
      x_out = xla_allgather.all_gather_activation(x_compact, cfg=cfg)
    case plan_lib.InputCollectiveMode.SC_ALL2ALL:
      x_out = sc_async_all2all.all2all_activation(
          x_compact, topk_indices, cfg=cfg
      )
    case plan_lib.InputCollectiveMode.CAE_ALL2ALL:
      raise NotImplementedError("CAE_ALL2ALL is not yet implemented.")
    case _:
      typing.assert_never(cfg.plan.mode)

  # Step 4: All-gather routing tensors on TensorCore.
  if topk_weights is None:
    (topk_indices,) = tc_async_allgather.all_gather_tensors(
        (topk_indices,), cfg=cfg
    )
  else:
    topk_indices, topk_weights = tc_async_allgather.all_gather_tensors(
        (topk_indices, topk_weights), cfg=cfg
    )
  return x_out, topk_indices, topk_weights
