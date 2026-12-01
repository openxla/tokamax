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
"""CPU unit tests for routing specs, planner heuristics, and metadata API."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as gmm_kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.layer import modular
from tokamax._src.ops.experimental.routing_moe.route import kernel as route_kernel


def _tpu7x_info() -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(
      pltpu.ChipVersion.TPU_7X, num_cores=1
  )


def _make_gmm_spec(
    *, num_rows: int = 80, precomputed_metadata: bool = True
) -> gmm_spec_lib.RoutingGmmSpec:
  x = spec_lib.ActivationSpec(
      row_size=8, col_size=512, dtype=jnp.dtype(jnp.bfloat16), quant=None
  )
  w = spec_lib.WeightSpec(
      group_size=16,
      in_size=512,
      out_size=1024,
      dtype=jnp.dtype(jnp.bfloat16),
      quant=None,
      has_bias=False,
      fused_gate_up=True,
  )
  routing = spec_lib.RoutingSpec(
      num_indices=num_rows, remote_axis=None, pad_size=0
  )
  return gmm_spec_lib.RoutingGmmSpec(
      x=x,
      w=w,
      w2=None,
      gather=routing,
      scatter=routing,
      num_global_groups=64,
      fuse_act="silu",
      size_ep=1,
      size_row_group=0 if precomputed_metadata else num_rows,
      precomputed_metadata=precomputed_metadata,
  )


class RoutePlanUnitTest(parameterized.TestCase):

  def test_route_plan_validation(self):
    with self.assertRaisesRegex(ValueError, "pad_size"):
      route_kernel.RoutePlan(pad_size=-1)
    with self.assertRaisesRegex(ValueError, "max_tc_rows"):
      route_kernel.RoutePlan(max_tc_rows=0)

  @parameterized.named_parameters(
      dict(testcase_name="empty", plan=None, num_rows=0, expected=False),
      dict(testcase_name="at_cutoff", plan=None, num_rows=512, expected=True),
      dict(
          testcase_name="above_cutoff", plan=None, num_rows=513, expected=False
      ),
      dict(
          testcase_name="custom_cutoff",
          plan=route_kernel.RoutePlan(max_tc_rows=1024),
          num_rows=1024,
          expected=True,
      ),
      dict(
          testcase_name="forced_tc",
          plan=route_kernel.RoutePlan(method=route_kernel.RouteMethod.TC_SMEM),
          num_rows=4096,
          expected=True,
      ),
      dict(
          testcase_name="forced_xla",
          plan=route_kernel.RoutePlan(method=route_kernel.RouteMethod.XLA),
          num_rows=40,
          expected=False,
      ),
  )
  def test_uses_precomputed_metadata(
      self,
      plan: route_kernel.RoutePlan | None,
      num_rows: int,
      expected: bool,
  ):
    self.assertEqual(
        route_kernel.uses_precomputed_metadata(plan, num_rows=num_rows),
        expected,
    )

  def test_resolved_route_plan_cutoff_and_smem_budget(self):
    tpu_info = _tpu7x_info()
    small = spec_lib.TileMetadataSpec(
        num_rows=512, num_global_groups=512, size_local_groups=64, tile_m=8
    )
    resolved_small = route_kernel.ResolvedRoutePlan.create(
        None, metadata_spec=small, tpu_info=tpu_info
    )
    self.assertEqual(resolved_small.method, route_kernel.RouteMethod.TC_SMEM)
    self.assertTrue(resolved_small.smem_indices)
    self.assertEqual(resolved_small.pad_size, 0)

    large = spec_lib.TileMetadataSpec(
        num_rows=513, num_global_groups=512, size_local_groups=64, tile_m=8
    )
    resolved_large = route_kernel.ResolvedRoutePlan.create(
        None, metadata_spec=large, tpu_info=tpu_info
    )
    self.assertEqual(resolved_large.method, route_kernel.RouteMethod.XLA)

    huge = spec_lib.TileMetadataSpec(
        num_rows=200_000, num_global_groups=512, size_local_groups=64, tile_m=8
    )
    with self.assertRaisesRegex(ValueError, "exceeds SMEM budget"):
      route_kernel.ResolvedRoutePlan.create(
          route_kernel.RoutePlan(method=route_kernel.RouteMethod.TC_SMEM),
          metadata_spec=huge,
          tpu_info=tpu_info,
      )

  def test_tile_metadata_spec_and_wrapper_validation(self):
    with self.assertRaisesRegex(ValueError, "num_rows"):
      spec_lib.TileMetadataSpec(
          num_rows=-1, num_global_groups=64, size_local_groups=16, tile_m=8
      )
    with self.assertRaisesRegex(ValueError, "size_local_groups"):
      spec_lib.TileMetadataSpec(
          num_rows=16, num_global_groups=64, size_local_groups=0, tile_m=8
      )
    with self.assertRaisesRegex(ValueError, "num_global_groups"):
      spec_lib.TileMetadataSpec(
          num_rows=16, num_global_groups=8, size_local_groups=16, tile_m=8
      )
    with self.assertRaisesRegex(ValueError, "tile_m"):
      spec_lib.TileMetadataSpec(
          num_rows=16, num_global_groups=64, size_local_groups=16, tile_m=0
      )

    meta = arg.TileMetadataWrapper.create(
        gm_id_to_group_id=jnp.zeros((21,), dtype=jnp.int32),
        gm_id_to_m_offset=jnp.zeros((21,), dtype=jnp.int32),
        gm_id_to_num_rows=jnp.zeros((21,), dtype=jnp.int32),
        num_gm=jnp.zeros((1,), dtype=jnp.int32),
        num_rows=40,
        num_global_groups=64,
        size_local_groups=16,
        tile_m=8,
    )
    self.assertEqual(meta.spec.max_num_gm, 21)

    with self.assertRaisesRegex(ValueError, "shape"):
      arg.TileMetadataWrapper.create(
          gm_id_to_group_id=jnp.zeros((20,), dtype=jnp.int32),
          gm_id_to_m_offset=jnp.zeros((21,), dtype=jnp.int32),
          gm_id_to_num_rows=jnp.zeros((21,), dtype=jnp.int32),
          num_gm=jnp.zeros((1,), dtype=jnp.int32),
          num_rows=40,
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
      )
    with self.assertRaisesRegex(ValueError, "num_gm"):
      arg.TileMetadataWrapper.create(
          gm_id_to_group_id=jnp.zeros((21,), dtype=jnp.int32),
          gm_id_to_m_offset=jnp.zeros((21,), dtype=jnp.int32),
          gm_id_to_num_rows=jnp.zeros((21,), dtype=jnp.int32),
          num_gm=jnp.zeros((2,), dtype=jnp.int32),
          num_rows=40,
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
      )

  def test_routing_spec_pad_size(self):
    wrapped = arg.RoutingWrapper.create(
        jnp.zeros((168,), dtype=jnp.int32), pad_size=128
    )
    self.assertEqual(wrapped.spec.num_indices, 40)
    self.assertEqual(wrapped.spec.pad_size, 128)
    self.assertEqual(wrapped.spec.physical_num_indices, 168)
    with self.assertRaisesRegex(ValueError, "pad_size"):
      spec_lib.RoutingSpec(num_indices=40, remote_axis=None, pad_size=-1)
    with self.assertRaisesRegex(ValueError, "num_indices"):
      arg.RoutingWrapper.create(jnp.zeros((8,), dtype=jnp.int32), pad_size=16)

  def test_routing_sort_input_validation(self):
    with self.assertRaisesRegex(ValueError, "2D topk_indices"):
      route_kernel.routing_sort(
          jnp.zeros((8,), dtype=jnp.int32),
          num_global_groups=16,
          size_local_groups=4,
          tile_m=8,
      )
    with self.assertRaisesRegex(ValueError, "topk must be positive"):
      route_kernel.routing_sort(
          jnp.zeros((4, 0), dtype=jnp.int32),
          num_global_groups=16,
          size_local_groups=4,
          tile_m=8,
      )

  def test_gmm_plan_precomputed_metadata_disables_walk_and_shrinks_smem(self):
    tpu_info = _tpu7x_info()
    out_fmt = out_format_lib.ResolvedActivationFormat(
        dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    pre_spec = _make_gmm_spec(precomputed_metadata=True)
    xla_spec = _make_gmm_spec(precomputed_metadata=False)

    pre_plan = gmm_plan_lib.ResolvedGmmPlan.create(
        None, spec=pre_spec, out_format=out_fmt, tpu_info=tpu_info
    )
    self.assertFalse(pre_plan.live_group_walk)
    with self.assertRaisesRegex(ValueError, "live_group_walk"):
      gmm_plan_lib.ResolvedGmmPlan.create(
          gmm_plan_lib.RoutingGmmPlan(live_group_walk=True),
          spec=pre_spec,
          out_format=out_fmt,
          tpu_info=tpu_info,
      )

    xla_plan = gmm_plan_lib.ResolvedGmmPlan.create(
        None, spec=xla_spec, out_format=out_fmt, tpu_info=tpu_info
    )
    pre_smem = gmm_plan_lib.smem_estimate(pre_spec, pre_plan)
    xla_smem = gmm_plan_lib.smem_estimate(xla_spec, xla_plan)
    self.assertNotIn("group_sizes", pre_smem)
    self.assertNotIn("group_offset", pre_smem)
    self.assertNotIn("row_group", pre_smem)
    self.assertIn("group_sizes", xla_smem)
    self.assertLess(sum(pre_smem.values()), sum(xla_smem.values()))

  def test_validate_metadata_source_and_smem_index_alignment(self):
    meta = arg.TileMetadataWrapper.create(
        gm_id_to_group_id=jnp.zeros((21,), dtype=jnp.int32),
        gm_id_to_m_offset=jnp.zeros((21,), dtype=jnp.int32),
        gm_id_to_num_rows=jnp.zeros((21,), dtype=jnp.int32),
        num_gm=jnp.zeros((1,), dtype=jnp.int32),
        num_rows=40,
        num_global_groups=64,
        size_local_groups=16,
        tile_m=8,
    )
    gs = jnp.zeros((64,), dtype=jnp.int32)
    # pylint: disable=protected-access  # Unit testing private validators.
    self.assertEqual(
        gmm_kernel._validate_metadata_source(None, None, None, meta), 64
    )
    with self.assertRaisesRegex(ValueError, "must be None"):
      gmm_kernel._validate_metadata_source(gs, None, None, meta)
    with self.assertRaisesRegex(ValueError, "Either group_sizes"):
      gmm_kernel._validate_metadata_source(None, None, None, None)

    aligned = modular._align_gmm_smem_indices(
        route_kernel.RoutePlan(smem_indices=False), None
    )
    self.assertIsNotNone(aligned)
    assert aligned is not None
    self.assertFalse(aligned.smem_indices)
    with self.assertRaisesRegex(ValueError, "conflicts"):
      modular._align_gmm_smem_indices(
          route_kernel.RoutePlan(smem_indices=False),
          gmm_plan_lib.RoutingGmmPlan(smem_indices=True),
      )
    # pylint: enable=protected-access

  def test_validate_precomputed_metadata_rejects_mismatches(self):
    tpu_info = _tpu7x_info()
    spec = _make_gmm_spec(num_rows=40, precomputed_metadata=True)
    out_fmt = out_format_lib.ResolvedActivationFormat(
        dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    plan = gmm_plan_lib.ResolvedGmmPlan.create(
        None, spec=spec, out_format=out_fmt, tpu_info=tpu_info
    )
    cfg = gmm_kernel.config.RoutingGmmConfig.create(
        spec=spec, out_format=out_fmt, plan=plan, tpu_info=tpu_info
    )

    def _make_meta(
        *,
        num_rows: int = 40,
        size_local_groups: int = 16,
        tile_m: int = plan.tile_m,
    ) -> arg.TileMetadataWrapper:
      max_num_gm = spec_lib.TileMetadataSpec(
          num_rows=num_rows,
          num_global_groups=64,
          size_local_groups=size_local_groups,
          tile_m=tile_m,
      ).max_num_gm
      zeros = jnp.zeros((max_num_gm,), dtype=jnp.int32)
      return arg.TileMetadataWrapper.create(
          gm_id_to_group_id=zeros,
          gm_id_to_m_offset=zeros,
          gm_id_to_num_rows=zeros,
          num_gm=jnp.zeros((1,), dtype=jnp.int32),
          num_rows=num_rows,
          num_global_groups=64,
          size_local_groups=size_local_groups,
          tile_m=tile_m,
      )

    # pylint: disable=protected-access  # Unit testing private validator.
    with self.assertRaisesRegex(ValueError, "tile_m"):
      gmm_kernel._validate_precomputed_metadata(
          _make_meta(tile_m=plan.tile_m * 2), cfg
      )
    with self.assertRaisesRegex(ValueError, "size_local_groups"):
      gmm_kernel._validate_precomputed_metadata(
          _make_meta(size_local_groups=8), cfg
      )
    with self.assertRaisesRegex(ValueError, "num_rows"):
      gmm_kernel._validate_precomputed_metadata(_make_meta(num_rows=32), cfg)
    # pylint: enable=protected-access

  def test_resolve_route_params_auto_selection_and_fallbacks(self):
    tpu_info = _tpu7x_info()
    out_fmt = out_format_lib.ResolvedActivationFormat(
        dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    x_spec = spec_lib.ActivationSpec(
        row_size=8, col_size=512, dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    w1_spec = spec_lib.WeightSpec(
        group_size=16,
        in_size=512,
        out_size=1024,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
        has_bias=False,
        fused_gate_up=True,
    )
    w2_spec = spec_lib.WeightSpec(
        group_size=16,
        in_size=512,
        out_size=512,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
        has_bias=False,
        fused_gate_up=False,
    )
    cfg = mock.MagicMock(
        plan=mock.MagicMock(route_plan=route_kernel.RoutePlan()),
        activation="silu",
        gmm_out_format=out_fmt,
    )
    with mock.patch.object(
        extended_tpu_info.ExtendedTpuInfo, "current", return_value=tpu_info
    ):
      # pylint: disable=protected-access  # Unit testing private resolver.
      tile_m, eff_plan, _ = modular._resolve_route_params(
          x_spec=x_spec,
          w1_spec=w1_spec,
          w2_spec=w2_spec,
          num_rows=80,
          global_num_experts=64,
          remote_axis=None,
          cfg=cfg,
          gmm_plan=None,
      )
      self.assertGreater(tile_m, 1)
      self.assertIsNone(eff_plan.method)

      fallbacks: tuple[tuple[int, gmm_plan_lib.RoutingGmmPlan | None], ...] = (
          (600, None),
          (80, gmm_plan_lib.RoutingGmmPlan(live_group_walk=True)),
          (80, gmm_plan_lib.RoutingGmmPlan(fuse_up_and_down=False)),
      )
      for fb_rows, fb_gmm_plan in fallbacks:
        fb_tile_m, fb_plan, _ = modular._resolve_route_params(
            x_spec=x_spec,
            w1_spec=w1_spec,
            w2_spec=w2_spec,
            num_rows=fb_rows,
            global_num_experts=64,
            remote_axis=None,
            cfg=cfg,
            gmm_plan=fb_gmm_plan,
        )
        self.assertEqual(fb_tile_m, 1)
        self.assertEqual(fb_plan.method, route_kernel.RouteMethod.XLA)
      # pylint: enable=protected-access


if __name__ == "__main__":
  absltest.main()
