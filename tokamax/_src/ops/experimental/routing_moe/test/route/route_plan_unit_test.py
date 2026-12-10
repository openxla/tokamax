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
"""CPU unit and AOT tests for routing specs, planner heuristics, and metadata."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm import config as gmm_config_lib
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as gmm_kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.layer import plan as layer_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import spec as layer_spec_lib
from tokamax._src.ops.experimental.routing_moe.route import config as route_config_lib
from tokamax._src.ops.experimental.routing_moe.route import kernel as route_kernel
from tokamax._src.ops.experimental.routing_moe.route import plan as route_plan_lib
from tokamax._src.ops.experimental.routing_moe.route import spec as route_spec_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_reference


def _tpu7x_info() -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(
      pltpu.ChipVersion.TPU_7X, num_cores=1
  )


def _make_route_spec(
    *,
    num_tokens: int = 8,
    topk: int = 10,
    num_global_groups: int = 64,
    size_local_groups: int = 16,
    tile_m: int = 8,
) -> route_spec_lib.RouteSpec:
  return route_spec_lib.RouteSpec.create(
      num_tokens=num_tokens,
      topk=topk,
      num_global_groups=num_global_groups,
      size_local_groups=size_local_groups,
      tile_m=tile_m,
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
  routing = spec_lib.RoutingSpec(num_indices=num_rows, remote_axis=None)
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

  def _make_tpu_aot_context(
      self, topology: str = "tpu7x=1x1x1"
  ) -> tuple[sharding.SingleDeviceSharding, sharding.AbstractMesh]:
    """Skips unsupported backends and returns sharding/mesh for AOT tests."""
    helper_hlo.skip_unless_supported(self)
    backend = jax.default_backend()
    if backend not in ("cpu", "tpu"):
      self.skipTest(
          f"TPU AOT compilation is not supported on {backend} backend."
      )
    topo = topologies.get_topology_desc(topology, platform="tpu")
    device = topo.devices[0]
    return (
        sharding.SingleDeviceSharding(device),
        sharding.AbstractMesh((), (), abstract_device=device),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="empty",
          plan=None,
          num_tokens=0,
          topk=8,
          expected=route_plan_lib.RouteMethod.XLA,
      ),
      dict(
          testcase_name="at_cutoff",
          plan=None,
          num_tokens=64,
          topk=8,
          expected=route_plan_lib.RouteMethod.TC_SMEM,
      ),
      dict(
          testcase_name="above_cutoff",
          plan=None,
          num_tokens=513,
          topk=1,
          expected=route_plan_lib.RouteMethod.XLA,
      ),
      dict(
          testcase_name="custom_max_rows_allows_larger",
          plan=route_plan_lib.RoutePlan(max_tc_smem_rows=1024),
          num_tokens=100,
          topk=8,
          expected=route_plan_lib.RouteMethod.TC_SMEM,
      ),
      dict(
          testcase_name="custom_max_rows_disables_smaller",
          plan=route_plan_lib.RoutePlan(max_tc_smem_rows=32),
          num_tokens=8,
          topk=8,
          expected=route_plan_lib.RouteMethod.XLA,
      ),
      dict(
          testcase_name="forced_tc",
          plan=route_plan_lib.RoutePlan(
              method=route_plan_lib.RouteMethod.TC_SMEM
          ),
          num_tokens=512,
          topk=8,
          expected=route_plan_lib.RouteMethod.TC_SMEM,
      ),
      dict(
          testcase_name="forced_tc_empty",
          plan=route_plan_lib.RoutePlan(
              method=route_plan_lib.RouteMethod.TC_SMEM
          ),
          num_tokens=0,
          topk=8,
          expected=route_plan_lib.RouteMethod.XLA,
      ),
      dict(
          testcase_name="forced_xla",
          plan=route_plan_lib.RoutePlan(method=route_plan_lib.RouteMethod.XLA),
          num_tokens=5,
          topk=8,
          expected=route_plan_lib.RouteMethod.XLA,
      ),
  )
  def test_resolved_route_plan(
      self,
      plan: route_plan_lib.RoutePlan | None,
      num_tokens: int,
      topk: int,
      expected: route_plan_lib.RouteMethod,
  ):
    spec = _make_route_spec(num_tokens=num_tokens, topk=topk)
    resolved = route_plan_lib.ResolvedRoutePlan.create(
        plan, spec=spec, tpu_info=_tpu7x_info()
    )
    self.assertEqual(resolved.method, expected)

  def test_route_plan_overrides_and_smem_budget(self):
    tpu_info = _tpu7x_info()
    small_spec = _make_route_spec(num_tokens=16, topk=8, size_local_groups=32)
    overridden = route_plan_lib.ResolvedRoutePlan.create(
        route_plan_lib.RoutePlan(num_banks=2, use_bitmask=True),
        spec=small_spec,
        tpu_info=tpu_info,
    )
    self.assertEqual(overridden.num_banks, 2)
    self.assertTrue(overridden.use_bitmask)

    with self.assertRaisesRegex(ValueError, "num_banks"):
      route_plan_lib.RoutePlan(num_banks=0)
    with self.assertRaisesRegex(ValueError, "max_tc_smem_rows"):
      route_plan_lib.RoutePlan(max_tc_smem_rows=-1)

    # Large local expert count pushes SMEM scratch past tpu7x smem_budget_bytes.
    huge_spec = _make_route_spec(
        num_tokens=32,
        topk=8,
        num_global_groups=32768,
        size_local_groups=32768,
        tile_m=16,
    )
    est = route_plan_lib.smem_estimate(
        huge_spec, num_banks=1, use_bitmask=True
    )
    self.assertGreater(sum(est.values()), tpu_info.smem_budget_bytes)

    auto_resolved = route_plan_lib.ResolvedRoutePlan.create(
        None, spec=huge_spec, tpu_info=tpu_info
    )
    self.assertEqual(auto_resolved.method, route_plan_lib.RouteMethod.XLA)

    with self.assertRaisesRegex(ValueError, "exceeding the budget"):
      route_plan_lib.ResolvedRoutePlan.create(
          route_plan_lib.RoutePlan(method=route_plan_lib.RouteMethod.TC_SMEM),
          spec=huge_spec,
          tpu_info=tpu_info,
      )

    with self.assertRaisesRegex(ValueError, "exceeding the budget"):
      route_config_lib.RouteConfig(
          spec=huge_spec,
          plan=route_plan_lib.ResolvedRoutePlan(
              method=route_plan_lib.RouteMethod.TC_SMEM,
              num_banks=1,
              use_bitmask=True,
          ),
          tpu_info=tpu_info,
      )
    with self.assertRaisesRegex(ValueError, "num_rows > 0"):
      route_config_lib.RouteConfig(
          spec=_make_route_spec(num_tokens=0),
          plan=route_plan_lib.ResolvedRoutePlan(
              method=route_plan_lib.RouteMethod.TC_SMEM,
              num_banks=1,
              use_bitmask=False,
          ),
          tpu_info=tpu_info,
      )

  def test_route_spec_validation_applies_on_xla_path(self):
    with self.assertRaisesRegex(ValueError, "num_tokens"):
      _make_route_spec(num_tokens=-1)
    with self.assertRaisesRegex(ValueError, "remote_axis"):
      route_spec_lib.RouteSpec(
          num_tokens=8,
          topk=4,
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
          remote_axis=(),
      )
    with self.assertRaisesRegex(ValueError, "topk"):
      _make_route_spec(topk=0)
    with self.assertRaisesRegex(ValueError, "size_local_groups"):
      _make_route_spec(size_local_groups=0)
    with self.assertRaisesRegex(ValueError, "num_global_groups"):
      _make_route_spec(num_global_groups=8, size_local_groups=16)
    with self.assertRaisesRegex(ValueError, "tile_m"):
      _make_route_spec(tile_m=0)

    xla_plan = route_plan_lib.RoutePlan(method=route_plan_lib.RouteMethod.XLA)
    with self.assertRaisesRegex(ValueError, "tile_m"):
      route_kernel.routing_sort(
          jnp.zeros((8, 4), dtype=jnp.int32),
          num_global_groups=64,
          size_local_groups=16,
          tile_m=0,
          plan=xla_plan,
      )
    with self.assertRaisesRegex(ValueError, "size_local_groups"):
      route_kernel.routing_sort(
          jnp.zeros((8, 4), dtype=jnp.int32),
          num_global_groups=64,
          size_local_groups=0,
          tile_m=8,
          plan=xla_plan,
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
    self.assertIn("group_sizes", xla_smem)
    self.assertLess(sum(pre_smem.values()), sum(xla_smem.values()))

  def test_routing_gmm_rejects_ambiguous_metadata_source(self):
    x_spec = spec_lib.ActivationSpec(
        row_size=8, col_size=512, dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    x = arg.ActivationWrapper(
        data=jnp.zeros(x_spec.physical_compact_shape, dtype=jnp.bfloat16),
        scale=None,
        spec=x_spec,
    )
    w = arg.SingleWeightWrapper.create(
        jnp.zeros((16, 512, 1024), dtype=jnp.bfloat16), fused_gate_up=True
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
    gs = jnp.zeros((64,), dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "must be None"):
      gmm_kernel.routing_gmm(
          x=x, w=w, group_sizes=gs, precomputed_metadata=meta
      )
    with self.assertRaisesRegex(ValueError, "Either group_sizes"):
      gmm_kernel.routing_gmm(x=x, w=w)

  def test_tile_metadata_spec_and_wrapper_validation(self):
    with self.assertRaisesRegex(ValueError, "num_rows"):
      spec_lib.TileMetadataSpec(
          num_rows=-1, num_global_groups=64, size_local_groups=16, tile_m=8
      )
    with self.assertRaisesRegex(ValueError, "size_local_groups"):
      spec_lib.TileMetadataSpec(
          num_rows=40, num_global_groups=64, size_local_groups=0, tile_m=8
      )
    with self.assertRaisesRegex(ValueError, "num_global_groups"):
      spec_lib.TileMetadataSpec(
          num_rows=40, num_global_groups=8, size_local_groups=16, tile_m=8
      )
    with self.assertRaisesRegex(ValueError, "tile_m"):
      spec_lib.TileMetadataSpec(
          num_rows=40, num_global_groups=64, size_local_groups=16, tile_m=0
      )

    valid_len = 16 + 5
    good = jnp.zeros((valid_len,), dtype=jnp.int32)
    good_num_gm = jnp.zeros((1,), dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "gm_id_to_group_id"):
      arg.TileMetadataWrapper.create(
          gm_id_to_group_id=jnp.zeros((valid_len - 1,), dtype=jnp.int32),
          gm_id_to_m_offset=good,
          gm_id_to_num_rows=good,
          num_gm=good_num_gm,
          num_rows=40,
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
      )
    with self.assertRaisesRegex(ValueError, "gm_id_to_m_offset"):
      arg.TileMetadataWrapper.create(
          gm_id_to_group_id=good,
          gm_id_to_m_offset=jnp.zeros((valid_len,), dtype=jnp.float32),
          gm_id_to_num_rows=good,
          num_gm=good_num_gm,
          num_rows=40,
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
      )
    with self.assertRaisesRegex(ValueError, "num_gm"):
      arg.TileMetadataWrapper.create(
          gm_id_to_group_id=good,
          gm_id_to_m_offset=good,
          gm_id_to_num_rows=good,
          num_gm=jnp.zeros((2,), dtype=jnp.int32),
          num_rows=40,
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
      )

  def test_routing_sort_input_validation(self):
    with self.assertRaisesRegex(ValueError, "Expected 2D"):
      route_kernel.routing_sort(
          jnp.zeros((8,), dtype=jnp.int32),
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
      )
    with self.assertRaisesRegex(ValueError, "topk must be positive"):
      route_kernel.routing_sort(
          jnp.zeros((8, 0), dtype=jnp.int32),
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
      )
    with self.assertRaisesRegex(ValueError, "single element"):
      route_kernel.routing_sort(
          jnp.zeros((8, 4), dtype=jnp.int32),
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
          group_offset=jnp.zeros((0,), dtype=jnp.int32),
      )
    with self.assertRaisesRegex(ValueError, "single element"):
      route_kernel.routing_sort(
          jnp.zeros((8, 4), dtype=jnp.int32),
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
          group_offset=jnp.zeros((2,), dtype=jnp.int32),
      )

  def test_routing_sort_accepts_scalar_group_offset_aot(self):
    tpu_sharding, abstract_mesh = self._make_tpu_aot_context("tpu7x=1x1x1")
    with sharding.use_abstract_mesh(abstract_mesh):
      route_kernel.routing_sort.lower(
          jax.ShapeDtypeStruct((8, 4), jnp.int32, sharding=tpu_sharding),
          num_global_groups=64,
          size_local_groups=16,
          tile_m=8,
          group_offset=jax.ShapeDtypeStruct(
              (), jnp.int32, sharding=tpu_sharding
          ),
          plan=route_plan_lib.RoutePlan(
              method=route_plan_lib.RouteMethod.TC_SMEM
          ),
      )

  def test_validate_precomputed_metadata_mismatches_via_routing_gmm(self):
    tpu_sharding, abstract_mesh = self._make_tpu_aot_context("tpu7x=1x1x1")
    x_spec = spec_lib.ActivationSpec(
        row_size=8, col_size=512, dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    x = arg.ActivationWrapper(
        data=jax.ShapeDtypeStruct(
            x_spec.physical_compact_shape, jnp.bfloat16, sharding=tpu_sharding
        ),
        scale=None,
        spec=x_spec,
    )
    w = arg.SingleWeightWrapper(
        weight=jax.ShapeDtypeStruct(
            (16, 512, 1024), jnp.bfloat16, sharding=tpu_sharding
        ),
        scale=None,
        bias=None,
        spec=spec_lib.WeightSpec(
            group_size=16,
            in_size=512,
            out_size=1024,
            dtype=jnp.dtype(jnp.bfloat16),
            quant=None,
            has_bias=False,
            fused_gate_up=True,
        ),
    )
    routing_spec = spec_lib.RoutingSpec(num_indices=80, remote_axis=None)
    routing = arg.RoutingWrapper(
        indices=jax.ShapeDtypeStruct((80,), jnp.int32, sharding=tpu_sharding),
        spec=routing_spec,
    )
    resolved = gmm_kernel.resolve_plan(
        x_spec=x_spec,
        w_spec=w.spec,
        w2_spec=None,
        gather_spec=routing_spec,
        scatter_spec=routing_spec,
        num_global_groups=64,
        fuse_act="silu",
        precomputed_metadata=True,
        tpu_info=_tpu7x_info(),
    )

    def _make_meta(*, tile_m: int, local: int, num_rows: int):
      meta_spec = spec_lib.TileMetadataSpec(
          num_rows=num_rows,
          num_global_groups=64,
          size_local_groups=local,
          tile_m=tile_m,
      )
      z = jax.ShapeDtypeStruct(
          (meta_spec.max_num_gm,), jnp.int32, sharding=tpu_sharding
      )
      return arg.TileMetadataWrapper(
          gm_id_to_group_id=z,
          gm_id_to_m_offset=z,
          gm_id_to_num_rows=z,
          num_gm=jax.ShapeDtypeStruct((1,), jnp.int32, sharding=tpu_sharding),
          spec=meta_spec,
      )

    with sharding.use_abstract_mesh(abstract_mesh):
      gmm_kernel.routing_gmm.lower(
          x=x,
          w=w,
          gather=routing,
          scatter=routing,
          fuse_act="silu",
          precomputed_metadata=_make_meta(
              tile_m=resolved.tile_m, local=16, num_rows=80
          ),
      )
      with self.assertRaisesRegex(ValueError, "tile_m"):
        gmm_kernel.routing_gmm.lower(
            x=x,
            w=w,
            gather=routing,
            scatter=routing,
            fuse_act="silu",
            precomputed_metadata=_make_meta(
                tile_m=resolved.tile_m + 8, local=16, num_rows=80
            ),
        )
      with self.assertRaisesRegex(ValueError, "size_local_groups"):
        gmm_kernel.routing_gmm.lower(
            x=x,
            w=w,
            gather=routing,
            scatter=routing,
            fuse_act="silu",
            precomputed_metadata=_make_meta(
                tile_m=resolved.tile_m, local=32, num_rows=80
            ),
        )
      with self.assertRaisesRegex(ValueError, "num_rows"):
        gmm_kernel.routing_gmm.lower(
            x=x,
            w=w,
            gather=routing,
            scatter=routing,
            fuse_act="silu",
            precomputed_metadata=_make_meta(
                tile_m=resolved.tile_m, local=16, num_rows=40
            ),
        )

  def test_resolve_route_params_fallbacks_and_errors(self):
    tpu_info = _tpu7x_info()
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

    def _make_moe_inputs(
        *,
        num_tokens: int,
        topk: int,
        route_plan: route_plan_lib.RoutePlan,
        gmm_plan: gmm_plan_lib.RoutingGmmPlan | None = None,
    ):
      x_spec = spec_lib.ActivationSpec(
          row_size=num_tokens,
          col_size=512,
          dtype=jnp.dtype(jnp.bfloat16),
          quant=None,
      )
      bf16_fmt = out_format_lib.ResolvedActivationFormat(
          dtype=jnp.dtype(jnp.bfloat16), quant=None
      )
      moe_spec = layer_spec_lib.RoutingMoESpec.create(
          x=x_spec,
          topk=topk,
          w1=w1_spec,
          w2=w2_spec,
          activation="silu",
          mesh=sharding.AbstractMesh((1,), ("ep",)),
          ep_axis=None,
          tp_axis=None,
          use_sp=False,
          reduce_output=False,
      )
      moe_plan = layer_plan_lib.ResolvedMoEPlan(
          remote_scatter=False,
          gather_format=bf16_fmt,
          scatter_format=bf16_fmt,
          gmm_plan=gmm_plan,
          pack_plan=None,
          combine_plan=None,
          route_plan=route_plan,
      )
      return x_spec, moe_spec, moe_plan

    x_large, spec_large, plan_large = _make_moe_inputs(
        num_tokens=513, topk=1, route_plan=route_plan_lib.RoutePlan()
    )
    _, above_plan = layer_plan_lib.resolve_route_params(
        x_spec=x_large,
        w1_spec=w1_spec,
        w2_spec=w2_spec,
        spec=spec_large,
        plan=plan_large,
        tpu_info=tpu_info,
    )
    self.assertEqual(above_plan.method, route_plan_lib.RouteMethod.XLA)

    x_small, spec_small, plan_live = _make_moe_inputs(
        num_tokens=8,
        topk=10,
        route_plan=route_plan_lib.RoutePlan(),
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(live_group_walk=True),
    )
    _, live_plan = layer_plan_lib.resolve_route_params(
        x_spec=x_small,
        w1_spec=w1_spec,
        w2_spec=w2_spec,
        spec=spec_small,
        plan=plan_live,
        tpu_info=tpu_info,
    )
    self.assertEqual(live_plan.method, route_plan_lib.RouteMethod.XLA)

    _, _, plan_hbm = _make_moe_inputs(
        num_tokens=8,
        topk=10,
        route_plan=route_plan_lib.RoutePlan(),
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(smem_indices=False),
    )
    _, hbm_idx_plan = layer_plan_lib.resolve_route_params(
        x_spec=x_small,
        w1_spec=w1_spec,
        w2_spec=w2_spec,
        spec=spec_small,
        plan=plan_hbm,
        tpu_info=tpu_info,
    )
    self.assertEqual(hbm_idx_plan.method, route_plan_lib.RouteMethod.XLA)

    _, _, plan_forced_hbm = _make_moe_inputs(
        num_tokens=8,
        topk=10,
        route_plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(smem_indices=False),
    )
    with self.assertRaisesRegex(ValueError, "smem_indices=True"):
      layer_plan_lib.resolve_route_params(
          x_spec=x_small,
          w1_spec=w1_spec,
          w2_spec=w2_spec,
          spec=spec_small,
          plan=plan_forced_hbm,
          tpu_info=tpu_info,
      )

    _, _, plan_default = _make_moe_inputs(
        num_tokens=8, topk=10, route_plan=route_plan_lib.RoutePlan()
    )
    tile_m, default_plan = layer_plan_lib.resolve_route_params(
        x_spec=x_small,
        w1_spec=w1_spec,
        w2_spec=w2_spec,
        spec=spec_small,
        plan=plan_default,
        tpu_info=tpu_info,
    )
    self.assertEqual(default_plan.method, route_plan_lib.RouteMethod.TC_SMEM)
    self.assertGreater(tile_m, 0)

  def test_resolve_plan_unfused_respects_tighter_w2_vmem(self):
    # w2 has FP8 output quantization (adding stash buffers and wide N), so
    # w1 grows to tile_m=256 while w2 only fits tile_m=128 under 18 MiB VMEM.
    tpu_info = _tpu7x_info()
    x_spec = spec_lib.ActivationSpec(
        row_size=512, col_size=4096, dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    w1_spec = spec_lib.WeightSpec(
        group_size=2,
        in_size=4096,
        out_size=1024,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
        has_bias=False,
        fused_gate_up=True,
    )
    w2_spec = spec_lib.WeightSpec(
        group_size=2,
        in_size=512,
        out_size=4096,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
        has_bias=False,
        fused_gate_up=False,
    )
    routing = spec_lib.RoutingSpec(num_indices=512, remote_axis=None)
    fp8_out = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    vmem_limit = 18 * 1024 * 1024
    unfused = gmm_plan_lib.RoutingGmmPlan(
        fuse_up_and_down=False,
        prefetched_x=False,
        vmem_limit_bytes=vmem_limit,
    )
    def _resolve_proj(
        *,
        proj_x_spec: spec_lib.ActivationSpec,
        proj_w_spec: spec_lib.WeightSpec,
        proj_w2_spec: spec_lib.WeightSpec | None = None,
        gather: spec_lib.RoutingSpec | None = None,
        scatter: spec_lib.RoutingSpec | None = None,
        fuse_act: str | None = None,
        out_format: out_format_lib.ActivationFormat | None = None,
        custom_plan: gmm_plan_lib.RoutingGmmPlan,
    ) -> gmm_plan_lib.ResolvedGmmPlan:
      return gmm_kernel.resolve_plan(
          x_spec=proj_x_spec,
          w_spec=proj_w_spec,
          w2_spec=proj_w2_spec,
          gather_spec=gather,
          scatter_spec=scatter,
          num_global_groups=2,
          fuse_act=fuse_act,
          out_format=out_format,
          custom_plan=custom_plan,
          precomputed_metadata=True,
          tpu_info=tpu_info,
      )

    w1_only = _resolve_proj(
        proj_x_spec=x_spec,
        proj_w_spec=w1_spec,
        gather=routing,
        fuse_act="silu",
        custom_plan=unfused,
    )
    inter_spec = spec_lib.ActivationSpec(
        row_size=512, col_size=512, dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    w2_only = _resolve_proj(
        proj_x_spec=inter_spec,
        proj_w_spec=w2_spec,
        scatter=routing,
        out_format=fp8_out,
        custom_plan=unfused,
    )
    shared = _resolve_proj(
        proj_x_spec=x_spec,
        proj_w_spec=w1_spec,
        proj_w2_spec=w2_spec,
        gather=routing,
        scatter=routing,
        fuse_act="silu",
        out_format=fp8_out,
        custom_plan=unfused,
    )
    self.assertLess(w2_only.tile_m, w1_only.tile_m)
    self.assertEqual(shared.tile_m, w2_only.tile_m)
    # Pinning w2 to w1's larger tile_m forces N-tiling under the VMEM cap;
    # pinning both to `shared.tile_m` keeps w2 untiled along N.
    w2_bad_plan = _resolve_proj(
        proj_x_spec=inter_spec,
        proj_w_spec=w2_spec,
        scatter=routing,
        out_format=fp8_out,
        custom_plan=gmm_plan_lib.RoutingGmmPlan(
            tile_m=w1_only.tile_m,
            prefetched_x=False,
            vmem_limit_bytes=vmem_limit,
        ),
    )
    w2_spec_gmm = gmm_spec_lib.RoutingGmmSpec(
        x=inter_spec,
        w=w2_spec,
        w2=None,
        gather=None,
        scatter=routing,
        num_global_groups=2,
        fuse_act=None,
        size_ep=1,
        size_row_group=0,
        precomputed_metadata=True,
    )
    resolved_fp8_out = out_format_lib.ResolvedActivationFormat.create(
        fp8_out,
        default_dtype=jnp.dtype(jnp.bfloat16),
        default_quant=out_format_lib.ResolvedLaneStrided(
            block_col_size=out_format_lib.tile_size
        ),
    )
    self.assertLess(w2_bad_plan.tile_n, w2_spec.out_size)
    pinned = gmm_plan_lib.RoutingGmmPlan(
        tile_m=shared.tile_m,
        prefetched_x=False,
        vmem_limit_bytes=vmem_limit,
    )
    w1_pinned = _resolve_proj(
        proj_x_spec=x_spec,
        proj_w_spec=w1_spec,
        gather=routing,
        fuse_act="silu",
        custom_plan=pinned,
    )
    w2_pinned = _resolve_proj(
        proj_x_spec=inter_spec,
        proj_w_spec=w2_spec,
        scatter=routing,
        out_format=fp8_out,
        custom_plan=pinned,
    )
    self.assertEqual(w1_pinned.tile_m, shared.tile_m)
    self.assertEqual(w2_pinned.tile_n, w2_spec.out_size)
    gmm_config_lib.RoutingGmmConfig.create(
        spec=w2_spec_gmm,
        out_format=resolved_fp8_out,
        plan=w2_pinned,
        tpu_info=tpu_info,
    )

  def test_resolve_plan_unfused_one_sided_routing_keeps_smem_indices(self):
    tpu_info = _tpu7x_info()
    x_spec = spec_lib.ActivationSpec(
        row_size=64, col_size=1024, dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    w1_spec = spec_lib.WeightSpec(
        group_size=4,
        in_size=1024,
        out_size=2048,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
        has_bias=False,
        fused_gate_up=True,
    )
    w2_spec = spec_lib.WeightSpec(
        group_size=4,
        in_size=1024,
        out_size=1024,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
        has_bias=False,
        fused_gate_up=False,
    )
    routing = spec_lib.RoutingSpec(num_indices=64, remote_axis=None)
    unfused = gmm_plan_lib.RoutingGmmPlan(fuse_up_and_down=False)

    gather_only = gmm_kernel.resolve_plan(
        x_spec=x_spec,
        w_spec=w1_spec,
        w2_spec=w2_spec,
        gather_spec=routing,
        scatter_spec=None,
        num_global_groups=4,
        fuse_act="silu",
        custom_plan=unfused,
        precomputed_metadata=True,
        tpu_info=tpu_info,
    )
    scatter_only = gmm_kernel.resolve_plan(
        x_spec=x_spec,
        w_spec=w1_spec,
        w2_spec=w2_spec,
        gather_spec=None,
        scatter_spec=routing,
        num_global_groups=4,
        fuse_act="silu",
        custom_plan=unfused,
        precomputed_metadata=True,
        tpu_info=tpu_info,
    )
    neither = gmm_kernel.resolve_plan(
        x_spec=x_spec,
        w_spec=w1_spec,
        w2_spec=w2_spec,
        gather_spec=None,
        scatter_spec=None,
        num_global_groups=4,
        fuse_act="silu",
        custom_plan=unfused,
        precomputed_metadata=True,
        tpu_info=tpu_info,
    )
    self.assertTrue(gather_only.smem_indices)
    self.assertTrue(scatter_only.smem_indices)
    self.assertFalse(neither.smem_indices)

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu7x_single_bank_no_bitmask",
          topology="tpu7x=1x1x1",
          num_tokens=4,
          topk=8,
          num_experts=64,
          local_experts=32,
          tile_m=16,
      ),
      dict(
          testcase_name="tpu7x_multibank_small_q_tokens_no_bitmask",
          topology="tpu7x=1x1x1",
          num_tokens=8,
          topk=10,
          num_experts=256,
          local_experts=32,
          tile_m=16,
      ),
      dict(
          testcase_name="tpu7x_multibank_chunked_prefix_direct",
          topology="tpu7x=1x1x1",
          num_tokens=32,
          topk=10,
          num_experts=512,
          local_experts=128,
          tile_m=128,
      ),
      dict(
          testcase_name="tpu7x_bitmask_512",
          topology="tpu7x=1x1x1",
          num_tokens=16,
          topk=10,
          num_experts=512,
          local_experts=512,
          tile_m=16,
      ),
      dict(
          testcase_name="v5p_megacore_2_cores",
          topology="v5p=2x2x1",
          num_tokens=8,
          topk=8,
          num_experts=64,
          local_experts=16,
          tile_m=16,
      ),
  )
  def test_routing_sort_tc_smem_compiles_aot(
      self,
      *,
      topology: str,
      num_tokens: int,
      topk: int,
      num_experts: int,
      local_experts: int,
      tile_m: int,
  ):
    """Verifies TC_SMEM compiles cleanly across bank/bitmask/megacore modes."""
    tpu_sharding, abstract_mesh = self._make_tpu_aot_context(topology)
    with sharding.use_abstract_mesh(abstract_mesh):
      tpu_info = extended_tpu_info.get_extended_tpu_info()
      if topology.startswith("v5p"):
        self.assertEqual(tpu_info.num_cores, 2)
      compiled = route_kernel.routing_sort.lower(
          jax.ShapeDtypeStruct(
              (num_tokens, topk), jnp.int32, sharding=tpu_sharding
          ),
          num_global_groups=num_experts,
          size_local_groups=local_experts,
          tile_m=tile_m,
          group_offset=jax.ShapeDtypeStruct(
              (1,), jnp.int32, sharding=tpu_sharding
          ),
          plan=route_plan_lib.RoutePlan(
              method=route_plan_lib.RouteMethod.TC_SMEM
          ),
      ).compile()
      hlo_text = compiled.as_text()
      if hlo_text is None:
        self.fail("Expected compiled HLO text.")
      self.assertIn("routing_sort_tc_smem", hlo_text)

  def test_routing_sort_to_gmm_megacore_aot(self):
    """Verifies 2-core Megacore SMEM handoff from routing_sort to routing_gmm."""
    tpu_sharding, abstract_mesh = self._make_tpu_aot_context("v5p=2x2x1")
    num_tokens, topk, num_experts, local_experts = 8, 8, 64, 16
    hidden, inter = 512, 512
    x_spec = spec_lib.ActivationSpec(
        row_size=num_tokens,
        col_size=hidden,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
    )
    w_spec = spec_lib.WeightSpec(
        group_size=local_experts,
        in_size=hidden,
        out_size=2 * inter,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
        has_bias=False,
        fused_gate_up=True,
    )
    w2_spec = spec_lib.WeightSpec(
        group_size=local_experts,
        in_size=inter,
        out_size=hidden,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
        has_bias=False,
        fused_gate_up=False,
    )
    x_in = arg.ActivationWrapper(
        data=jax.ShapeDtypeStruct(
            x_spec.physical_compact_shape, jnp.bfloat16, sharding=tpu_sharding
        ),
        scale=None,
        spec=x_spec,
    )
    w1_in = arg.SingleWeightWrapper(
        weight=jax.ShapeDtypeStruct(
            (local_experts, hidden, 2 * inter),
            jnp.bfloat16,
            sharding=tpu_sharding,
        ),
        scale=None,
        bias=None,
        spec=w_spec,
    )
    w2_in = arg.SingleWeightWrapper(
        weight=jax.ShapeDtypeStruct(
            (local_experts, inter, hidden), jnp.bfloat16, sharding=tpu_sharding
        ),
        scale=None,
        bias=None,
        spec=w2_spec,
    )
    topk_in = jax.ShapeDtypeStruct(
        (num_tokens, topk), jnp.int32, sharding=tpu_sharding
    )
    offset_in = jax.ShapeDtypeStruct((1,), jnp.int32, sharding=tpu_sharding)

    with sharding.use_abstract_mesh(abstract_mesh):
      tpu_info = extended_tpu_info.get_extended_tpu_info()
      self.assertEqual(tpu_info.num_cores, 2)
      num_rows = num_tokens * topk
      routing_spec = spec_lib.RoutingSpec(
          num_indices=num_rows, remote_axis=None
      )
      gmm_plan = gmm_plan_lib.RoutingGmmPlan(prefetched_x=False)
      resolved_gmm = gmm_kernel.resolve_plan(
          x_spec=x_spec,
          w_spec=w_spec,
          w2_spec=w2_spec,
          gather_spec=routing_spec,
          scatter_spec=routing_spec,
          num_global_groups=num_experts,
          fuse_act="silu",
          custom_plan=gmm_plan,
          precomputed_metadata=True,
          tpu_info=tpu_info,
      )
      self.assertTrue(resolved_gmm.smem_indices)

      @jax.jit
      def _run(x, w1, w2, topk_indices, group_offset):
        routing = route_kernel.routing_sort(
            topk_indices,
            num_global_groups=num_experts,
            size_local_groups=local_experts,
            tile_m=resolved_gmm.tile_m,
            group_offset=group_offset,
            plan=route_plan_lib.RoutePlan(
                method=route_plan_lib.RouteMethod.TC_SMEM
            ),
        )
        return gmm_kernel.routing_gmm(
            x,
            w1,
            w2=w2,
            gather=routing.gather,
            scatter=routing.scatter,
            fuse_act="silu",
            custom_plan=gmm_plan,
            precomputed_metadata=routing.tile_metadata,
        )

      compiled = _run.lower(x_in, w1_in, w2_in, topk_in, offset_in).compile()
      hlo_text = compiled.as_text()
      if hlo_text is None:
        self.fail("Expected compiled HLO text.")
      self.assertIn("routing_sort_tc_smem", hlo_text)
      self.assertIn("routing_gmm", hlo_text)

  @parameterized.named_parameters(
      dict(testcase_name="active_shard", group_offset=0, empty_shard=False),
      dict(
          testcase_name="empty_shard_zero_gm",
          group_offset=4,
          empty_shard=True,
      ),
  )
  def test_reference_routing_gmm_precomputed_metadata(
      self, *, group_offset: int, empty_shard: bool
  ):
    num_tokens, topk, num_experts, local_experts, tile_m = 4, 2, 8, 4, 4
    k, inter = 256, 256
    key = jax.random.key(42)
    k1, k2 = jax.random.split(key)
    x_large = jax.random.normal(k1, (num_tokens, k), dtype=jnp.bfloat16)
    x_spec = spec_lib.ActivationSpec(
        row_size=num_tokens,
        col_size=k,
        dtype=jnp.dtype(jnp.bfloat16),
        quant=None,
    )
    x_compact = arg.ActivationWrapper(
        data=x_large.reshape(x_spec.physical_compact_shape),
        scale=None,
        spec=x_spec,
    )
    w_arr = (
        jax.random.normal(k2, (local_experts, k, 2 * inter), dtype=jnp.bfloat16)
        * 0.05
    )
    w = arg.SingleWeightWrapper.create(w_arr, fused_gate_up=True)

    # Route all rows to experts 0..3 so group_offset=4 exercises num_gm == 0.
    topk_np = np.array([[0, 2], [1, 2], [2, 3], [0, 1]], dtype=np.int32)
    flat = topk_np.reshape(-1)
    order = np.argsort(flat, kind="stable")
    sorted_flat = flat[order]
    group_sizes = jnp.asarray(
        np.bincount(sorted_flat, minlength=num_experts), dtype=jnp.int32
    )
    gather = arg.RoutingWrapper.create(jnp.asarray(order // topk, jnp.int32))
    scatter = arg.RoutingWrapper.create(jnp.asarray(order, jnp.int32))
    offset_arr = jnp.asarray([group_offset], dtype=jnp.int32)

    ref_gs = helper_reference.reference_routing_gmm(
        x=x_compact,
        w=w,
        group_sizes=group_sizes,
        group_offset=offset_arr,
        gather=gather,
        scatter=scatter,
        fuse_act="silu",
    )

    meta_spec = spec_lib.TileMetadataSpec(
        num_rows=num_tokens * topk,
        num_global_groups=num_experts,
        size_local_groups=local_experts,
        tile_m=tile_m,
    )
    max_num_gm = meta_spec.max_num_gm
    gm_group = np.zeros((max_num_gm,), dtype=np.int32)
    gm_offset = np.zeros((max_num_gm,), dtype=np.int32)
    gm_rows = np.zeros((max_num_gm,), dtype=np.int32)
    if empty_shard:
      num_gm = 0
      local_gather = arg.RoutingWrapper.create(
          jnp.zeros((num_tokens * topk,), dtype=jnp.int32)
      )
      local_scatter = arg.RoutingWrapper.create(
          jnp.zeros((num_tokens * topk,), dtype=jnp.int32)
      )
    else:
      num_gm = 0
      pos = 0
      for g in range(local_experts):
        c = int(np.sum(sorted_flat == group_offset + g))
        if c > 0:
          gm_group[num_gm] = g
          gm_offset[num_gm] = pos
          gm_rows[num_gm] = c
          num_gm += 1
          pos += c
      local_gather = gather
      local_scatter = scatter

    meta = arg.TileMetadataWrapper.create(
        gm_id_to_group_id=jnp.asarray(gm_group),
        gm_id_to_m_offset=jnp.asarray(gm_offset),
        gm_id_to_num_rows=jnp.asarray(gm_rows),
        num_gm=jnp.asarray([num_gm], dtype=jnp.int32),
        num_rows=num_tokens * topk,
        num_global_groups=num_experts,
        size_local_groups=local_experts,
        tile_m=tile_m,
    )
    ref_meta = helper_reference.reference_routing_gmm(
        x=x_compact,
        w=w,
        gather=local_gather,
        scatter=local_scatter,
        fuse_act="silu",
        precomputed_metadata=meta,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_meta.data), np.asarray(ref_gs.data)
    )


if __name__ == "__main__":
  absltest.main()
