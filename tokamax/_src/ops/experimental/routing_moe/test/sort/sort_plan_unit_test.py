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
"""Unit tests for RoutingSortPlan and hardware-derived thresholds."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


def _spec(
    num_rows: int, num_experts: int = 512, need_row_group: bool = True
) -> spec_lib.RoutingSortSpec:
  return spec_lib.RoutingSortSpec.create(
      num_rows=num_rows,
      num_experts=num_experts,
      in_dtype=jnp.int32,
      need_row_group=need_row_group,
  )


class RoutingSortPlanTest(parameterized.TestCase):

  def test_resolve_without_tpu_info(self):
    resolved = plan_lib.ResolvedRoutingSortPlan.create(
        None, spec=_spec(512), tpu_info=None
    )
    self.assertEqual(resolved.sort_backend, plan_lib.RoutingSortBackend.XLA)
    self.assertEqual(
        resolved.histogram_backend, plan_lib.RoutingHistogramBackend.ONE_HOT
    )
    self.assertEqual(plan_lib.fused_mxu_max_experts(None), 1024)

  @parameterized.named_parameters(
      (
          "7x_single_row_uses_xla",
          pltpu.ChipVersion.TPU_7X,
          1,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
      ),
      (
          "7x_two_rows_uses_all_pairs_fused",
          pltpu.ChipVersion.TPU_7X,
          2,
          512,
          plan_lib.RoutingSortBackend.ALL_PAIRS,
          plan_lib.RoutingHistogramBackend.FUSED_MXU,
      ),
      (
          "7x_at_all_pairs_max_uses_all_pairs_fused",
          pltpu.ChipVersion.TPU_7X,
          2048,
          512,
          plan_lib.RoutingSortBackend.ALL_PAIRS,
          plan_lib.RoutingHistogramBackend.FUSED_MXU,
      ),
      (
          "7x_at_all_pairs_max_e1024_uses_fused",
          pltpu.ChipVersion.TPU_7X,
          2048,
          1024,
          plan_lib.RoutingSortBackend.ALL_PAIRS,
          plan_lib.RoutingHistogramBackend.FUSED_MXU,
      ),
      (
          "7x_at_all_pairs_max_large_e_uses_one_hot",
          pltpu.ChipVersion.TPU_7X,
          2048,
          1025,
          plan_lib.RoutingSortBackend.ALL_PAIRS,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
      ),
      (
          "7x_above_all_pairs_uses_xla_one_hot",
          pltpu.ChipVersion.TPU_7X,
          2049,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
      ),
      (
          "8t_at_vreg_e2048_uses_all_pairs_fused",
          pltpu.ChipVersion.TPU_8T,
          2048,
          2048,
          plan_lib.RoutingSortBackend.ALL_PAIRS,
          plan_lib.RoutingHistogramBackend.FUSED_MXU,
      ),
      (
          "8t_at_vreg_e2049_uses_one_hot",
          pltpu.ChipVersion.TPU_8T,
          2048,
          2049,
          plan_lib.RoutingSortBackend.ALL_PAIRS,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
      ),
      (
          "8t_above_all_pairs_uses_xla_one_hot",
          pltpu.ChipVersion.TPU_8T,
          2049,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
      ),
      (
          "v6e_large_uses_xla_one_hot",
          pltpu.ChipVersion.TPU_V6E,
          131_072,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
      ),
  )
  def test_resolve_defaults(
      self,
      chip: pltpu.ChipVersion,
      num_rows: int,
      num_experts: int,
      expected_sort: plan_lib.RoutingSortBackend,
      expected_hist: plan_lib.RoutingHistogramBackend,
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    resolved = plan_lib.ResolvedRoutingSortPlan.create(
        None, spec=_spec(num_rows, num_experts), tpu_info=info
    )
    self.assertEqual(resolved.sort_backend, expected_sort)
    self.assertEqual(resolved.histogram_backend, expected_hist)

  def test_all_pairs_explicit_capacity_and_fused_validation(self):
    info_7x = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    info_8t = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8T
    )
    self.assertEqual(plan_lib.all_pairs_max_elems(info_7x), 2048)
    self.assertEqual(plan_lib.all_pairs_max_elems(info_8t), 2048)
    self.assertEqual(plan_lib.all_pairs_capacity_elems(), 8192)
    self.assertEqual(plan_lib.fused_mxu_max_experts(info_7x), 1024)
    self.assertEqual(plan_lib.fused_mxu_max_experts(info_8t), 2048)

    # Explicit XLA + ONE_HOT override works inside all-pairs range.
    override = plan_lib.ResolvedRoutingSortPlan.create(
        plan_lib.RoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.XLA,
            histogram_backend=plan_lib.RoutingHistogramBackend.ONE_HOT,
        ),
        spec=_spec(128, 512),
        tpu_info=info_7x,
    )
    self.assertEqual(override.sort_backend, plan_lib.RoutingSortBackend.XLA)
    self.assertEqual(
        override.histogram_backend, plan_lib.RoutingHistogramBackend.ONE_HOT
    )

    # Explicit ALL_PAIRS scales up to 8K above the 2-page heuristic cap.
    explicit_8k = plan_lib.ResolvedRoutingSortPlan.create(
        plan_lib.RoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.ALL_PAIRS
        ),
        spec=_spec(8192, 512),
        tpu_info=info_7x,
    )
    self.assertEqual(
        explicit_8k.sort_backend, plan_lib.RoutingSortBackend.ALL_PAIRS
    )
    self.assertEqual(
        explicit_8k.histogram_backend,
        plan_lib.RoutingHistogramBackend.FUSED_MXU,
    )

    with self.assertRaisesRegex(ValueError, "ALL_PAIRS supports N <= 8192"):
      plan_lib.ResolvedRoutingSortPlan.create(
          plan_lib.RoutingSortPlan(
              sort_backend=plan_lib.RoutingSortBackend.ALL_PAIRS
          ),
          spec=_spec(8193, 512),
          tpu_info=info_7x,
      )
    with self.assertRaisesRegex(ValueError, "FUSED_MXU histogram requires"):
      plan_lib.ResolvedRoutingSortPlan.create(
          plan_lib.RoutingSortPlan(
              sort_backend=plan_lib.RoutingSortBackend.XLA,
              histogram_backend=plan_lib.RoutingHistogramBackend.FUSED_MXU,
          ),
          spec=_spec(128, 512),
          tpu_info=info_7x,
      )
    with self.assertRaisesRegex(
        ValueError, "FUSED_MXU supports num_experts <= 1024"
    ):
      plan_lib.ResolvedRoutingSortPlan.create(
          plan_lib.RoutingSortPlan(
              sort_backend=plan_lib.RoutingSortBackend.ALL_PAIRS,
              histogram_backend=plan_lib.RoutingHistogramBackend.FUSED_MXU,
          ),
          spec=_spec(128, 1025),
          tpu_info=info_7x,
      )

  def test_non_128_lanes_falls_back_and_rejects_explicit(self):
    base = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    narrow = extended_tpu_info.ExtendedTpuInfo(
        dataclasses.replace(base, num_lanes=64)
    )
    resolved = plan_lib.ResolvedRoutingSortPlan.create(
        None, spec=_spec(128, 64), tpu_info=narrow
    )
    self.assertEqual(resolved.sort_backend, plan_lib.RoutingSortBackend.XLA)
    self.assertEqual(
        resolved.histogram_backend, plan_lib.RoutingHistogramBackend.ONE_HOT
    )
    with self.assertRaisesRegex(ValueError, "ALL_PAIRS requires 128 lanes"):
      plan_lib.ResolvedRoutingSortPlan.create(
          plan_lib.RoutingSortPlan(
              sort_backend=plan_lib.RoutingSortBackend.ALL_PAIRS
          ),
          spec=_spec(128, 64),
          tpu_info=narrow,
      )


if __name__ == "__main__":
  absltest.main()
