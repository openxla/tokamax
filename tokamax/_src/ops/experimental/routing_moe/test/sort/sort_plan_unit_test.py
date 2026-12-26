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
    self.assertEqual(plan_lib.transpose_planar_min_elems(info), 2048)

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
        None, spec=_spec(40_960), tpu_info=None
    )
    self.assertEqual(resolved.sort_backend, plan_lib.RoutingSortBackend.XLA)
    self.assertEqual(
        resolved.histogram_backend, plan_lib.RoutingHistogramBackend.ONE_HOT
    )
    self.assertIsNone(resolved.vmem_limit_bytes)

  @parameterized.named_parameters(
      ("7x_at_floor_uses_xla", pltpu.ChipVersion.TPU_7X, 2048, "xla"),
      (
          "7x_above_floor_uses_tp",
          pltpu.ChipVersion.TPU_7X,
          2049,
          "transpose_planar",
      ),
      (
          "7x_below_sc_min_uses_tp",
          pltpu.ChipVersion.TPU_7X,
          131_071,
          "transpose_planar",
      ),
      ("7x_at_sc_min_uses_xla", pltpu.ChipVersion.TPU_7X, 131_072, "xla"),
      ("8t_at_floor_uses_xla", pltpu.ChipVersion.TPU_8T, 2048, "xla"),
      (
          "8t_above_floor_uses_tp",
          pltpu.ChipVersion.TPU_8T,
          2049,
          "transpose_planar",
      ),
      ("8t_at_sc_min_uses_xla", pltpu.ChipVersion.TPU_8T, 131_072, "xla"),
      (
          "v6e_below_sc_min_uses_tp",
          pltpu.ChipVersion.TPU_V6E,
          131_072,
          "transpose_planar",
      ),
      ("v6e_at_sc_min_uses_xla", pltpu.ChipVersion.TPU_V6E, 262_144, "xla"),
      (
          "v5e_no_sc_scales_past_256k",
          pltpu.ChipVersion.TPU_V5E,
          524_288,
          "transpose_planar",
      ),
  )
  def test_resolve_defaults(
      self,
      chip: pltpu.ChipVersion,
      num_rows: int,
      expected_sort: str,
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    resolved = plan_lib.ResolvedRoutingSortPlan.create(
        None, spec=_spec(num_rows), tpu_info=info
    )
    self.assertEqual(
        resolved.sort_backend, plan_lib.RoutingSortBackend(expected_sort)
    )
    self.assertEqual(
        resolved.histogram_backend, plan_lib.RoutingHistogramBackend.ONE_HOT
    )

  @parameterized.named_parameters(
      ("sub_page_no_rg", 512, False, 73_728),
      ("sub_page_rg", 512, True, 77_824),
      ("tile_boundary_no_rg", 16_384, False, 196_608),
      ("tile_boundary_rg", 16_384, True, 262_144),
      ("above_tile_no_rg", 16_385, False, 393_216),
      ("above_tile_rg", 16_385, True, 524_288),
      ("multi_tile_40960_rg", 40_960, True, 720_896),
  )
  def test_transpose_planar_vmem_bytes(
      self,
      num_rows: int,
      need_row_group: bool,
      expected_bytes: int,
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)
    self.assertEqual(
        plan_lib.transpose_planar_vmem_bytes(
            num_rows, tpu_info=info, need_row_group=need_row_group
        ),
        expected_bytes,
    )
    self.assertTrue(
        plan_lib.fits_transpose_planar_vmem(
            num_rows,
            tpu_info=info,
            need_row_group=need_row_group,
            vmem_limit_bytes=expected_bytes,
            vmem_usage_fraction=1.0,
        )
    )
    self.assertFalse(
        plan_lib.fits_transpose_planar_vmem(
            num_rows,
            tpu_info=info,
            need_row_group=need_row_group,
            vmem_limit_bytes=expected_bytes - 1,
            vmem_usage_fraction=1.0,
        )
    )
    self.assertTrue(
        plan_lib.fits_transpose_planar_vmem(
            num_rows,
            tpu_info=info,
            need_row_group=need_row_group,
            vmem_limit_bytes=4 * expected_bytes,
        )
    )
    self.assertFalse(
        plan_lib.fits_transpose_planar_vmem(
            num_rows,
            tpu_info=info,
            need_row_group=need_row_group,
            vmem_limit_bytes=4 * expected_bytes - 1,
        )
    )

  def test_transpose_planar_vmem_budget_and_packability(self):
    info_7x = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    info_v5e = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_V5E
    )
    # Explicit TRANSPOSE_PLANAR is allowed at or below the default 2,048 floor.
    small_tp = plan_lib.ResolvedRoutingSortPlan.create(
        plan_lib.RoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR
        ),
        spec=_spec(512, 64),
        tpu_info=info_7x,
    )
    self.assertEqual(
        small_tp.sort_backend, plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR
    )
    self.assertEqual(small_tp.vmem_limit_bytes, info_7x.vmem_budget_bytes)

    # Oversized vmem_limit_bytes clamps to the chip budget.
    oversized = plan_lib.ResolvedRoutingSortPlan.create(
        plan_lib.RoutingSortPlan(vmem_limit_bytes=1 << 40),
        spec=_spec(40_960, 512),
        tpu_info=info_7x,
    )
    self.assertEqual(oversized.vmem_limit_bytes, info_7x.vmem_budget_bytes)

    # Exact VMEM budget fits; 1 byte below falls back to XLA and rejects TP.
    exact_bytes = 720_896
    exact_auto = plan_lib.ResolvedRoutingSortPlan.create(
        plan_lib.RoutingSortPlan(
            vmem_limit_bytes=exact_bytes, vmem_usage_fraction=1.0
        ),
        spec=_spec(40_960, 512),
        tpu_info=info_7x,
    )
    self.assertEqual(
        exact_auto.sort_backend, plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR
    )
    tight_auto = plan_lib.ResolvedRoutingSortPlan.create(
        plan_lib.RoutingSortPlan(
            vmem_limit_bytes=exact_bytes - 1, vmem_usage_fraction=1.0
        ),
        spec=_spec(40_960, 512),
        tpu_info=info_7x,
    )
    self.assertEqual(tight_auto.sort_backend, plan_lib.RoutingSortBackend.XLA)
    with self.assertRaisesRegex(ValueError, "exceeds VMEM budget"):
      plan_lib.ResolvedRoutingSortPlan.create(
          plan_lib.RoutingSortPlan(
              sort_backend=plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR,
              vmem_limit_bytes=exact_bytes - 1,
              vmem_usage_fraction=1.0,
          ),
          spec=_spec(40_960, 512),
          tpu_info=info_7x,
      )

    # Unpackable (N, E) falls back to XLA and rejects explicit TP.
    unpackable_auto = plan_lib.ResolvedRoutingSortPlan.create(
        None, spec=_spec(262_144, 600_000), tpu_info=info_v5e
    )
    self.assertEqual(
        unpackable_auto.sort_backend, plan_lib.RoutingSortBackend.XLA
    )
    with self.assertRaisesRegex(ValueError, "cannot pack"):
      plan_lib.ResolvedRoutingSortPlan.create(
          plan_lib.RoutingSortPlan(
              sort_backend=plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR
          ),
          spec=_spec(262_144, 600_000),
          tpu_info=info_v5e,
      )

    for bad_frac in (0.0, -0.1, 1.5):
      with self.assertRaisesRegex(ValueError, "vmem_usage_fraction"):
        plan_lib.ResolvedRoutingSortPlan.create(
            plan_lib.RoutingSortPlan(vmem_usage_fraction=bad_frac),
            spec=_spec(40_960),
            tpu_info=info_7x,
        )
    for bad_limit in (0, -64):
      with self.assertRaisesRegex(ValueError, "vmem_limit_bytes"):
        plan_lib.ResolvedRoutingSortPlan.create(
            plan_lib.RoutingSortPlan(vmem_limit_bytes=bad_limit),
            spec=_spec(40_960),
            tpu_info=info_7x,
        )
      with self.assertRaisesRegex(ValueError, "vmem_limit_bytes"):
        plan_lib.ResolvedRoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.XLA,
            histogram_backend=plan_lib.RoutingHistogramBackend.ONE_HOT,
            vmem_limit_bytes=bad_limit,
        )

  def test_non_128_lanes_falls_back_and_rejects_explicit(self):
    base = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    narrow = extended_tpu_info.ExtendedTpuInfo(
        dataclasses.replace(base, num_lanes=64)
    )
    resolved = plan_lib.ResolvedRoutingSortPlan.create(
        None, spec=_spec(4096, 64), tpu_info=narrow
    )
    self.assertEqual(resolved.sort_backend, plan_lib.RoutingSortBackend.XLA)
    with self.assertRaisesRegex(
        ValueError, "TRANSPOSE_PLANAR requires 128 lanes"
    ):
      plan_lib.ResolvedRoutingSortPlan.create(
          plan_lib.RoutingSortPlan(
              sort_backend=plan_lib.RoutingSortBackend.TRANSPOSE_PLANAR
          ),
          spec=_spec(4096, 64),
          tpu_info=narrow,
      )


if __name__ == "__main__":
  absltest.main()
