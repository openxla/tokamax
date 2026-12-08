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
from tokamax._src.ops.experimental.routing_moe.gmm import config as gmm_config_lib
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as gmm_kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.layer import config as layer_config_lib
from tokamax._src.ops.experimental.routing_moe.layer import modular
from tokamax._src.ops.experimental.routing_moe.layer import plan as layer_plan_lib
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

  @parameterized.named_parameters(
      dict(
          testcase_name="empty",
          plan=None,
          num_rows=0,
          expected=route_kernel.RouteMethod.XLA,
      ),
      dict(
          testcase_name="at_cutoff",
          plan=None,
          num_rows=512,
          expected=route_kernel.RouteMethod.TC_SMEM,
      ),
      dict(
          testcase_name="above_cutoff",
          plan=None,
          num_rows=513,
          expected=route_kernel.RouteMethod.XLA,
      ),
      dict(
          testcase_name="forced_tc",
          plan=route_kernel.RoutePlan(method=route_kernel.RouteMethod.TC_SMEM),
          num_rows=4096,
          expected=route_kernel.RouteMethod.TC_SMEM,
      ),
      dict(
          testcase_name="forced_tc_empty",
          plan=route_kernel.RoutePlan(method=route_kernel.RouteMethod.TC_SMEM),
          num_rows=0,
          expected=route_kernel.RouteMethod.XLA,
      ),
      dict(
          testcase_name="forced_xla",
          plan=route_kernel.RoutePlan(method=route_kernel.RouteMethod.XLA),
          num_rows=40,
          expected=route_kernel.RouteMethod.XLA,
      ),
  )
  def test_resolved_route_plan(
      self,
      plan: route_kernel.RoutePlan | None,
      num_rows: int,
      expected: route_kernel.RouteMethod,
  ):
    self.assertEqual(
        route_kernel.ResolvedRoutePlan.create(plan, num_rows=num_rows).method,
        expected,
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

  def test_validate_precomputed_metadata_mismatches(self):
    tpu_info = _tpu7x_info()
    spec = _make_gmm_spec(num_rows=80, precomputed_metadata=True)
    out_fmt = out_format_lib.ResolvedActivationFormat(
        dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    resolved = gmm_plan_lib.ResolvedGmmPlan.create(
        None, spec=spec, out_format=out_fmt, tpu_info=tpu_info
    )
    cfg = gmm_config_lib.RoutingGmmConfig.create(
        spec=spec, out_format=out_fmt, plan=resolved, tpu_info=tpu_info
    )

    def _make_meta(*, tile_m: int, local: int, num_rows: int):
      n = local + (num_rows + tile_m - 1) // tile_m
      z = jnp.zeros((n,), dtype=jnp.int32)
      return arg.TileMetadataWrapper.create(
          gm_id_to_group_id=z,
          gm_id_to_m_offset=z,
          gm_id_to_num_rows=z,
          num_gm=jnp.zeros((1,), dtype=jnp.int32),
          num_rows=num_rows,
          num_global_groups=64,
          size_local_groups=local,
          tile_m=tile_m,
      )

    # pylint: disable-next=protected-access  # Testing private validator.
    validate = gmm_kernel._validate_precomputed_metadata
    validate(_make_meta(tile_m=resolved.tile_m, local=16, num_rows=80), cfg)
    with self.assertRaisesRegex(ValueError, "tile_m"):
      validate(
          _make_meta(tile_m=resolved.tile_m + 8, local=16, num_rows=80), cfg
      )
    with self.assertRaisesRegex(ValueError, "size_local_groups"):
      validate(_make_meta(tile_m=resolved.tile_m, local=32, num_rows=80), cfg)
    with self.assertRaisesRegex(ValueError, "num_rows"):
      validate(_make_meta(tile_m=resolved.tile_m, local=16, num_rows=40), cfg)

  def test_resolve_route_params_fallbacks_and_errors(self):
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

    def _make_moe_cfg(
        route_plan: route_kernel.RoutePlan,
        gmm_plan: gmm_plan_lib.RoutingGmmPlan | None = None,
    ):
      bf16_fmt = out_format_lib.ResolvedActivationFormat(
          dtype=jnp.dtype(jnp.bfloat16), quant=None
      )
      return layer_config_lib.RoutingMoEConfig(
          tp_axis=None,
          ep_axis=None,
          use_sp=False,
          reduce_output=False,
          activation="silu",
          plan=layer_plan_lib.ResolvedMoEPlan(
              remote_scatter=False,
              gather_format=bf16_fmt,
              scatter_format=bf16_fmt,
              gmm_plan=gmm_plan,
              pack_plan=None,
              combine_plan=None,
              route_plan=route_plan,
          ),
          w1_scale_shape=None,
          w2_scale_shape=None,
      )

    # pylint: disable-next=protected-access  # Testing private planner helper.
    resolve_params = modular._resolve_route_params
    with mock.patch.object(
        extended_tpu_info, "get_extended_tpu_info", return_value=_tpu7x_info()
    ):
      _, above_plan = resolve_params(
          x_spec=x_spec,
          w1_spec=w1_spec,
          w2_spec=w2_spec,
          num_rows=513,
          global_num_experts=64,
          remote_axis=None,
          cfg=_make_moe_cfg(route_kernel.RoutePlan()),
      )
      self.assertEqual(above_plan.method, route_kernel.RouteMethod.XLA)

      _, live_plan = resolve_params(
          x_spec=x_spec,
          w1_spec=w1_spec,
          w2_spec=w2_spec,
          num_rows=80,
          global_num_experts=64,
          remote_axis=None,
          cfg=_make_moe_cfg(
              route_kernel.RoutePlan(),
              gmm_plan_lib.RoutingGmmPlan(live_group_walk=True),
          ),
      )
      self.assertEqual(live_plan.method, route_kernel.RouteMethod.XLA)

      _, hbm_idx_plan = resolve_params(
          x_spec=x_spec,
          w1_spec=w1_spec,
          w2_spec=w2_spec,
          num_rows=80,
          global_num_experts=64,
          remote_axis=None,
          cfg=_make_moe_cfg(
              route_kernel.RoutePlan(),
              gmm_plan_lib.RoutingGmmPlan(smem_indices=False),
          ),
      )
      self.assertEqual(hbm_idx_plan.method, route_kernel.RouteMethod.XLA)

      with self.assertRaisesRegex(ValueError, "smem_indices=True"):
        resolve_params(
            x_spec=x_spec,
            w1_spec=w1_spec,
            w2_spec=w2_spec,
            num_rows=80,
            global_num_experts=64,
            remote_axis=None,
            cfg=_make_moe_cfg(
                route_kernel.RoutePlan(method=route_kernel.RouteMethod.TC_SMEM),
                gmm_plan_lib.RoutingGmmPlan(smem_indices=False),
            ),
        )

      tile_m, default_plan = resolve_params(
          x_spec=x_spec,
          w1_spec=w1_spec,
          w2_spec=w2_spec,
          num_rows=80,
          global_num_experts=64,
          remote_axis=None,
          cfg=_make_moe_cfg(route_kernel.RoutePlan()),
      )
      self.assertIsNone(default_plan.method)
      self.assertGreater(tile_m, 0)

  def test_resolve_plan_unfused_respects_tighter_w2_vmem(self):
    # w2 has FP8 output quantization (adding stash buffers and wide N), so
    # w1 grows to tile_m=256 while w2 only fits tile_m=128 under 18 MiB VMEM.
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
    with mock.patch.object(
        extended_tpu_info, "get_extended_tpu_info", return_value=_tpu7x_info()
    ):
      w1_only = gmm_kernel.resolve_plan(
          x_spec=x_spec,
          w_spec=w1_spec,
          w2_spec=None,
          gather_spec=routing,
          scatter_spec=None,
          num_global_groups=2,
          fuse_act="silu",
          out_format=None,
          custom_plan=unfused,
          precomputed_metadata=True,
      )
      inter_spec = spec_lib.ActivationSpec(
          row_size=512, col_size=512, dtype=jnp.dtype(jnp.bfloat16), quant=None
      )
      w2_only = gmm_kernel.resolve_plan(
          x_spec=inter_spec,
          w_spec=w2_spec,
          w2_spec=None,
          gather_spec=None,
          scatter_spec=routing,
          num_global_groups=2,
          fuse_act=None,
          out_format=fp8_out,
          custom_plan=unfused,
          precomputed_metadata=True,
      )
      shared = gmm_kernel.resolve_plan(
          x_spec=x_spec,
          w_spec=w1_spec,
          w2_spec=w2_spec,
          gather_spec=routing,
          scatter_spec=routing,
          num_global_groups=2,
          fuse_act="silu",
          out_format=fp8_out,
          custom_plan=unfused,
          precomputed_metadata=True,
      )
      self.assertLess(w2_only.tile_m, w1_only.tile_m)
      self.assertEqual(shared.tile_m, w2_only.tile_m)
      # Pinning w2 to w1's larger tile_m forces N-tiling under the VMEM cap;
      # pinning both to `shared.tile_m` keeps w2 untiled along N.
      w2_bad_plan = gmm_kernel.resolve_plan(
          x_spec=inter_spec,
          w_spec=w2_spec,
          w2_spec=None,
          gather_spec=None,
          scatter_spec=routing,
          num_global_groups=2,
          fuse_act=None,
          out_format=fp8_out,
          custom_plan=gmm_plan_lib.RoutingGmmPlan(
              tile_m=w1_only.tile_m,
              prefetched_x=False,
              vmem_limit_bytes=vmem_limit,
          ),
          precomputed_metadata=True,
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
      w1_pinned = gmm_kernel.resolve_plan(
          x_spec=x_spec,
          w_spec=w1_spec,
          w2_spec=None,
          gather_spec=routing,
          scatter_spec=None,
          num_global_groups=2,
          fuse_act="silu",
          out_format=None,
          custom_plan=pinned,
          precomputed_metadata=True,
      )
      w2_pinned = gmm_kernel.resolve_plan(
          x_spec=inter_spec,
          w_spec=w2_spec,
          w2_spec=None,
          gather_spec=None,
          scatter_spec=routing,
          num_global_groups=2,
          fuse_act=None,
          out_format=fp8_out,
          custom_plan=pinned,
          precomputed_metadata=True,
      )
      self.assertEqual(w1_pinned.tile_m, shared.tile_m)
      self.assertEqual(w2_pinned.tile_n, w2_spec.out_size)
      gmm_config_lib.RoutingGmmConfig.create(
          spec=w2_spec_gmm,
          out_format=resolved_fp8_out,
          plan=w2_pinned,
          tpu_info=_tpu7x_info(),
      )


if __name__ == "__main__":
  absltest.main()
