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

  @parameterized.named_parameters(
      ("v5e", pltpu.ChipVersion.TPU_V5E, None, None),
      ("v5p", pltpu.ChipVersion.TPU_V5P, 8, 262_144),
      ("v6e", pltpu.ChipVersion.TPU_V6E, 8, 262_144),
      ("tpu_7", pltpu.ChipVersion.TPU_7, 16, 131_072),
      ("tpu_7x", pltpu.ChipVersion.TPU_7X, 16, 131_072),
      ("tpu_8i", pltpu.ChipVersion.TPU_8I, None, None),
      ("tpu_8t", pltpu.ChipVersion.TPU_8T, 16, 131_072),
  )
  def test_hardware_derived_thresholds(
      self,
      chip: pltpu.ChipVersion,
      expected_sc_lanes: int | None,
      expected_sc_min: int | None,
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    self.assertEqual(
        plan_lib.dedicated_sparsecore_lanes(info), expected_sc_lanes
    )
    self.assertEqual(plan_lib.sparsecore_sort_min_elems(info), expected_sc_min)
    self.assertEqual(plan_lib.one_hot_max_elems(info), 2 * info.vreg_elems)
    self.assertEqual(plan_lib.one_hot_max_experts(info), 32)
    self.assertEqual(plan_lib.max_exact_f32_count(), 1 << 24)

  def test_single_full_sparsecore_eligible(self):
    base = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    self.assertIsNotNone(base.sparse_core)
    assert base.sparse_core is not None
    sc = base.sparse_core
    one_sc = extended_tpu_info.ExtendedTpuInfo(
        dataclasses.replace(
            base, sparse_core=dataclasses.replace(sc, num_cores=1)
        )
    )
    self.assertEqual(plan_lib.dedicated_sparsecore_lanes(one_sc), 16)
    self.assertEqual(plan_lib.sparsecore_sort_min_elems(one_sc), 131_072)
    zero_sc = extended_tpu_info.ExtendedTpuInfo(
        dataclasses.replace(
            base, sparse_core=dataclasses.replace(sc, num_cores=0)
        )
    )
    self.assertIsNone(plan_lib.dedicated_sparsecore_lanes(zero_sc))
    self.assertIsNone(plan_lib.sparsecore_sort_min_elems(zero_sc))

  def test_resolve_without_tpu_info(self):
    resolved = plan_lib.ResolvedRoutingSortPlan.create(
        None, spec=_spec(524_288), tpu_info=None
    )
    self.assertEqual(resolved.sort_backend, plan_lib.RoutingSortBackend.XLA)
    self.assertEqual(
        resolved.histogram_backend, plan_lib.RoutingHistogramBackend.ONE_HOT
    )
    self.assertEqual(resolved.sc_pad_alignment, 1)

  @parameterized.named_parameters(
      (
          "7x_below_sc_min",
          pltpu.ChipVersion.TPU_7X,
          131_071,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.FACTORED_MXU,
          16,
      ),
      (
          "7x_at_sc_min",
          pltpu.ChipVersion.TPU_7X,
          131_072,
          512,
          plan_lib.RoutingSortBackend.SPARSECORE_ALIGNED,
          plan_lib.RoutingHistogramBackend.FACTORED_MXU,
          16,
      ),
      (
          "v6e_below_sc_min",
          pltpu.ChipVersion.TPU_V6E,
          131_072,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.FACTORED_MXU,
          8,
      ),
      (
          "v6e_at_sc_min",
          pltpu.ChipVersion.TPU_V6E,
          262_144,
          512,
          plan_lib.RoutingSortBackend.SPARSECORE_ALIGNED,
          plan_lib.RoutingHistogramBackend.FACTORED_MXU,
          8,
      ),
      (
          "v5e_no_sc",
          pltpu.ChipVersion.TPU_V5E,
          524_288,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.FACTORED_MXU,
          1,
      ),
      (
          "7x_at_mxu_min_uses_one_hot",
          pltpu.ChipVersion.TPU_7X,
          2048,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
          16,
      ),
      (
          "7x_above_mxu_min_uses_factored_mxu",
          pltpu.ChipVersion.TPU_7X,
          2049,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.FACTORED_MXU,
          16,
      ),
      (
          "8t_at_mxu_min_uses_one_hot",
          pltpu.ChipVersion.TPU_8T,
          4096,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
          16,
      ),
      (
          "8t_above_mxu_min_uses_factored_mxu",
          pltpu.ChipVersion.TPU_8T,
          4097,
          512,
          plan_lib.RoutingSortBackend.XLA,
          plan_lib.RoutingHistogramBackend.FACTORED_MXU,
          16,
      ),
      (
          "7x_small_experts_uses_one_hot",
          pltpu.ChipVersion.TPU_7X,
          163_840,
          32,
          plan_lib.RoutingSortBackend.SPARSECORE_ALIGNED,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
          16,
      ),
      (
          "7x_above_f32_exact_uses_one_hot",
          pltpu.ChipVersion.TPU_7X,
          (1 << 24) + 1,
          512,
          plan_lib.RoutingSortBackend.SPARSECORE_ALIGNED,
          plan_lib.RoutingHistogramBackend.ONE_HOT,
          16,
      ),
  )
  def test_resolve_defaults(
      self,
      chip: pltpu.ChipVersion,
      num_rows: int,
      num_experts: int,
      expected_sort: plan_lib.RoutingSortBackend,
      expected_hist: plan_lib.RoutingHistogramBackend,
      expected_align: int,
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    resolved = plan_lib.ResolvedRoutingSortPlan.create(
        None, spec=_spec(num_rows, num_experts), tpu_info=info
    )
    self.assertEqual(resolved.sort_backend, expected_sort)
    self.assertEqual(resolved.histogram_backend, expected_hist)
    self.assertEqual(resolved.sc_pad_alignment, expected_align)

  def test_factored_mxu_above_exact_f32_raises(self):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)
    mxu_plan = plan_lib.RoutingSortPlan(
        histogram_backend=plan_lib.RoutingHistogramBackend.FACTORED_MXU
    )
    max_exact = plan_lib.max_exact_f32_count()
    for tpu_info in (info, None):
      with self.assertRaisesRegex(ValueError, "FACTORED_MXU supports num_rows"):
        plan_lib.ResolvedRoutingSortPlan.create(
            mxu_plan, spec=_spec(max_exact + 1, 512), tpu_info=tpu_info
        )
    at_limit = plan_lib.ResolvedRoutingSortPlan.create(
        mxu_plan, spec=_spec(max_exact, 512), tpu_info=info
    )
    self.assertEqual(
        at_limit.histogram_backend,
        plan_lib.RoutingHistogramBackend.FACTORED_MXU,
    )

  def test_explicit_overrides_and_invalid_alignment(self):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)
    resolved = plan_lib.ResolvedRoutingSortPlan.create(
        plan_lib.RoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.XLA,
            histogram_backend=plan_lib.RoutingHistogramBackend.ONE_HOT,
            sc_pad_alignment=32,
        ),
        spec=_spec(262_144, 512),
        tpu_info=info,
    )
    self.assertEqual(resolved.sort_backend, plan_lib.RoutingSortBackend.XLA)
    self.assertEqual(
        resolved.histogram_backend, plan_lib.RoutingHistogramBackend.ONE_HOT
    )
    self.assertEqual(resolved.sc_pad_alignment, 32)

    for bad_align in (0, -8):
      with self.assertRaisesRegex(
          ValueError, "sc_pad_alignment .* must be positive"
      ):
        plan_lib.RoutingSortPlan(sc_pad_alignment=bad_align)
      with self.assertRaisesRegex(
          ValueError, "sc_pad_alignment .* must be positive"
      ):
        plan_lib.ResolvedRoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.XLA,
            histogram_backend=plan_lib.RoutingHistogramBackend.ONE_HOT,
            sc_pad_alignment=bad_align,
        )


if __name__ == "__main__":
  absltest.main()
