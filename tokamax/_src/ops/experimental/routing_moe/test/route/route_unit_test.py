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
"""Unit tests for the modular TC routing sort and tile-metadata subkernel."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as gmm_kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.pack import kernel as pack_kernel
from tokamax._src.ops.experimental.routing_moe.route import kernel as route_kernel
from tokamax._src.ops.experimental.routing_moe.route import plan as route_plan_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util
from tokamax._src.ops.experimental.routing_moe.test.layer import moe_test_lib

jax.config.parse_flags_with_absl()


def _numpy_expected_local_routing(
    topk_indices: np.ndarray,
    *,
    group_offset: int,
    size_local_groups: int,
    tile_m: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Computes expected local `(gather_idx, scatter_idx, tiles[num_gm, 3])`."""
  num_tokens, topk = topk_indices.shape
  flat = topk_indices.reshape(-1)
  local_mask = (flat >= group_offset) & (
      flat < group_offset + size_local_groups
  )
  local_flat_pos = np.nonzero(local_mask)[0].astype(np.int32)
  local_experts = (flat[local_flat_pos] - group_offset).astype(np.int32)
  order = np.argsort(local_experts, kind="stable")
  sorted_experts = local_experts[order]
  scatter_idx = local_flat_pos[order]
  gather_idx = (scatter_idx // topk).astype(np.int32)

  tiles = []
  offset = 0
  for g in range(size_local_groups):
    count = int(np.sum(sorted_experts == g))
    end = offset + count
    for pos in range(offset, end, tile_m):
      tiles.append((g, pos, min(end - pos, tile_m)))
    offset = end
  tiles_arr = np.asarray(tiles, dtype=np.int32).reshape(-1, 3)
  assert len(gather_idx) <= num_tokens * topk
  return gather_idx, scatter_idx, tiles_arr


class RouteUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.parameters(
      (1, 10, 512, 64, 0, 8),
      (4, 10, 512, 64, 128, 8),
      (8, 10, 512, 512, 0, 8),
      (32, 10, 512, 512, 0, 16),
      (4, 8, 600, 544, 32, 8),
      (32, 10, 600, 544, 32, 16),
      (16, 10, 512, 64, 448, 16),
      (32, 8, 128, 32, 0, 128),
      (64, 8, 128, 16, 32, 16),
      (128, 8, 256, 32, 0, 32),
      (256, 4, 128, 128, 0, 16),
      (512, 10, 512, 64, 64, 64),
      (17, 10, 128, 32, 32, 8),
      (19, 10, 128, 32, 0, 16),
      (9, 1, 16, 4, 4, 8),
      (9, 20, 64, 16, 16, 8),
      (3, 1, 16, 4, 12, 8),
      (7, 20, 64, 16, 16, 8),
  )
  def test_tc_smem_matches_numpy(
      self,
      num_tokens: int,
      topk: int,
      num_experts: int,
      size_local: int,
      group_offset: int,
      tile_m: int,
  ):
    rng = np.random.default_rng(seed=num_tokens * 31 + group_offset)
    topk_np = rng.integers(
        0, num_experts, size=(num_tokens, topk), dtype=np.int32
    )
    plan = route_plan_lib.RoutePlan(method=route_plan_lib.RouteMethod.TC_SMEM)
    res = route_kernel.routing_sort(
        jnp.asarray(topk_np),
        num_global_groups=num_experts,
        size_local_groups=size_local,
        tile_m=tile_m,
        group_offset=jnp.asarray([group_offset], dtype=jnp.int32),
        plan=plan,
    )
    if res.tile_metadata is None:
      self.fail("Expected tile_metadata from TC_SMEM routing_sort.")

    exp_gather, exp_scatter, exp_tiles = _numpy_expected_local_routing(
        topk_np,
        group_offset=group_offset,
        size_local_groups=size_local,
        tile_m=tile_m,
    )
    num_local = len(exp_gather)
    num_gm = int(np.asarray(res.tile_metadata.num_gm)[0])
    actual_tiles = np.stack(
        [
            np.asarray(res.tile_metadata.gm_id_to_group_id)[:num_gm],
            np.asarray(res.tile_metadata.gm_id_to_m_offset)[:num_gm],
            np.asarray(res.tile_metadata.gm_id_to_num_rows)[:num_gm],
        ],
        axis=-1,
    )
    np.testing.assert_array_equal(actual_tiles, exp_tiles)
    np.testing.assert_array_equal(
        np.asarray(res.gather.indices)[:num_local], exp_gather
    )
    np.testing.assert_array_equal(
        np.asarray(res.scatter.indices)[:num_local], exp_scatter
    )
    # Verify sink slot is zeroed.
    sink = res.tile_metadata.spec.max_num_gm - 1
    self.assertEqual(int(res.tile_metadata.gm_id_to_group_id[sink]), 0)
    self.assertEqual(int(res.tile_metadata.gm_id_to_m_offset[sink]), 0)
    self.assertEqual(int(res.tile_metadata.gm_id_to_num_rows[sink]), 0)
    # Verify trailing safety zeros.
    buf_len = res.gather.spec.num_indices
    tail_end = min(num_local + tile_m, buf_len)
    np.testing.assert_array_equal(
        np.asarray(res.gather.indices)[num_local:tail_end], 0
    )
    np.testing.assert_array_equal(
        np.asarray(res.scatter.indices)[num_local:tail_end], 0
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="empty_shard", experts=[0, 1, 2, 3], offset=8, local=4
      ),
      dict(testcase_name="all_one_expert", experts=[5] * 40, offset=4, local=4),
      dict(
          testcase_name="non_div4_local",
          experts=[0, 2, 2, 4, 6],
          offset=1,
          local=5,
      ),
      dict(
          testcase_name="oob_unsharded",
          experts=[-1, 0, 3, 16, 100],
          offset=0,
          local=16,
      ),
      dict(
          testcase_name="multibank_oob_and_empty",
          experts=[-1, 12, 13, 14, 15, 16, 99, 12, 13, -5],
          offset=0,
          local=4,
      ),
  )
  def test_edge_distributions(
      self, experts: list[int], offset: int, local: int
  ):
    topk_np = np.asarray(experts, dtype=np.int32).reshape(-1, 1)
    res = route_kernel.routing_sort(
        jnp.asarray(topk_np),
        num_global_groups=16,
        size_local_groups=local,
        tile_m=8,
        group_offset=jnp.asarray([offset], dtype=jnp.int32),
        plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
    )
    if res.tile_metadata is None:
      self.fail("Expected tile_metadata from TC_SMEM routing_sort.")
    exp_gather, exp_scatter, exp_tiles = _numpy_expected_local_routing(
        topk_np, group_offset=offset, size_local_groups=local, tile_m=8
    )
    num_local = len(exp_gather)
    num_gm = int(np.asarray(res.tile_metadata.num_gm)[0])
    actual_tiles = np.stack(
        [
            np.asarray(res.tile_metadata.gm_id_to_group_id)[:num_gm],
            np.asarray(res.tile_metadata.gm_id_to_m_offset)[:num_gm],
            np.asarray(res.tile_metadata.gm_id_to_num_rows)[:num_gm],
        ],
        axis=-1,
    )
    np.testing.assert_array_equal(actual_tiles, exp_tiles)
    np.testing.assert_array_equal(
        np.asarray(res.gather.indices)[:num_local], exp_gather
    )
    np.testing.assert_array_equal(
        np.asarray(res.scatter.indices)[:num_local], exp_scatter
    )
    buf_len = res.gather.spec.num_indices
    tail_end = min(num_local + 8, buf_len)
    np.testing.assert_array_equal(
        np.asarray(res.gather.indices)[num_local:tail_end], 0
    )
    np.testing.assert_array_equal(
        np.asarray(res.scatter.indices)[num_local:tail_end], 0
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="bitmask_512_shared_expert",
          num_experts=512,
          local=512,
          offset=0,
          hot_expert=0,
          num_tokens=20,
          topk=2,
      ),
      dict(
          testcase_name="bitmask_gt512_dynamic_words",
          num_experts=600,
          local=544,
          offset=32,
          hot_expert=572,
          num_tokens=20,
          topk=2,
      ),
      dict(
          testcase_name="bitmask_512_multibank_rebuild",
          num_experts=512,
          local=512,
          offset=0,
          hot_expert=7,
          num_tokens=130,
          topk=10,
      ),
  )
  def test_bitmask_multi_tile_rebuild(
      self,
      num_experts: int,
      local: int,
      offset: int,
      hot_expert: int,
      num_tokens: int,
      topk: int,
  ):
    rng = np.random.default_rng(seed=local + hot_expert)
    second_col = rng.integers(
        0, num_experts, size=(num_tokens, topk - 1), dtype=np.int32
    )
    hot_col = np.full((num_tokens, 1), hot_expert, dtype=np.int32)
    topk_np = np.concatenate([hot_col, second_col], axis=1)
    tile_m = 8
    res = route_kernel.routing_sort(
        jnp.asarray(topk_np),
        num_global_groups=num_experts,
        size_local_groups=local,
        tile_m=tile_m,
        group_offset=jnp.asarray([offset], dtype=jnp.int32),
        plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
    )
    if res.tile_metadata is None:
      self.fail("Expected tile_metadata from TC_SMEM routing_sort.")
    exp_gather, exp_scatter, exp_tiles = _numpy_expected_local_routing(
        topk_np, group_offset=offset, size_local_groups=local, tile_m=tile_m
    )
    num_gm = int(np.asarray(res.tile_metadata.num_gm)[0])
    actual_tiles = np.stack(
        [
            np.asarray(res.tile_metadata.gm_id_to_group_id)[:num_gm],
            np.asarray(res.tile_metadata.gm_id_to_m_offset)[:num_gm],
            np.asarray(res.tile_metadata.gm_id_to_num_rows)[:num_gm],
        ],
        axis=-1,
    )
    np.testing.assert_array_equal(actual_tiles, exp_tiles)
    np.testing.assert_array_equal(
        np.asarray(res.gather.indices)[: len(exp_gather)], exp_gather
    )
    np.testing.assert_array_equal(
        np.asarray(res.scatter.indices)[: len(exp_scatter)], exp_scatter
    )

  def test_empty_tokens(self):
    res = route_kernel.routing_sort(
        jnp.zeros((0, 8), dtype=jnp.int32),
        num_global_groups=64,
        size_local_groups=16,
        tile_m=8,
        plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
    )
    self.assertIsNone(res.tile_metadata)
    self.assertIsNotNone(res.group_sizes)
    np.testing.assert_array_equal(
        np.asarray(res.group_sizes), np.zeros((64,), dtype=jnp.int32)
    )
    self.assertEqual(res.gather.indices.shape, (0,))
    self.assertEqual(res.scatter.indices.shape, (0,))

  @parameterized.product(
      num_tokens=[1, 8, 32, 128],
      group_offset=[0, 16],
      fuse_up_and_down=[True, False],
  )
  def test_gmm_precomputed_metadata_matches_group_sizes(
      self,
      num_tokens: int,
      group_offset: int,
      fuse_up_and_down: bool,
  ):
    if not fuse_up_and_down and num_tokens not in (8, 32):
      self.skipTest("Cover unfused w1/w2 on representative decode counts.")
    num_experts, local_experts, topk = 64, 16, 4
    k, inter = 512, 512
    key = jax.random.key(num_tokens + group_offset)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = jax.random.normal(k1, (num_tokens, k), dtype=jnp.bfloat16)
    w1 = (
        jax.random.normal(k2, (local_experts, k, 2 * inter), dtype=jnp.bfloat16)
        * 0.05
    )
    w2 = (
        jax.random.normal(k3, (local_experts, inter, k), dtype=jnp.bfloat16)
        * 0.05
    )
    topk_indices = jax.random.randint(
        k4, (num_tokens, topk), 0, num_experts, dtype=jnp.int32
    )
    x_compact = pack_kernel.input_pack(x)
    w1_wrap = arg.SingleWeightWrapper.create(w1, fused_gate_up=True)
    w2_wrap = arg.SingleWeightWrapper.create(w2)
    offset_arr = jnp.asarray([group_offset], dtype=jnp.int32)
    gmm_plan = gmm_plan_lib.RoutingGmmPlan(fuse_up_and_down=fuse_up_and_down)

    # Reference path: XLA sort + in-kernel metadata walk.
    xla_route = route_kernel.routing_sort(
        topk_indices,
        num_global_groups=num_experts,
        size_local_groups=local_experts,
        tile_m=8,
        group_offset=offset_arr,
        plan=route_plan_lib.RoutePlan(method=route_plan_lib.RouteMethod.XLA),
    )
    ref_out = gmm_kernel.routing_gmm(
        x=x_compact,
        w=w1_wrap,
        w2=w2_wrap,
        group_sizes=xla_route.group_sizes,
        row_group=xla_route.row_group,
        group_offset=offset_arr,
        gather=xla_route.gather,
        scatter=xla_route.scatter,
        fuse_act="silu",
        custom_plan=gmm_plan,
    )

    # Precomputed TC_SMEM path.
    resolved_gmm_plan = gmm_kernel.resolve_plan(
        x_spec=x_compact.spec,
        w_spec=w1_wrap.spec,
        w2_spec=w2_wrap.spec,
        gather_spec=xla_route.gather.spec,
        scatter_spec=xla_route.scatter.spec,
        num_global_groups=num_experts,
        fuse_act="silu",
        custom_plan=gmm_plan,
        precomputed_metadata=True,
    )
    tc_route = route_kernel.routing_sort(
        topk_indices,
        num_global_groups=num_experts,
        size_local_groups=local_experts,
        tile_m=resolved_gmm_plan.tile_m,
        group_offset=offset_arr,
        plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
    )
    tc_out = gmm_kernel.routing_gmm(
        x=x_compact,
        w=w1_wrap,
        w2=w2_wrap,
        gather=tc_route.gather,
        scatter=tc_route.scatter,
        fuse_act="silu",
        custom_plan=gmm_plan,
        precomputed_metadata=tc_route.tile_metadata,
    )

    # Compare only rows owned by this EP shard (other rows are untouched).
    flat_exp = np.asarray(topk_indices).reshape(-1)
    owned = (flat_exp >= group_offset) & (
        flat_exp < group_offset + local_experts
    )
    np.testing.assert_array_equal(
        np.asarray(tc_out.data)[owned], np.asarray(ref_out.data)[owned]
    )

  @parameterized.product(
      sharding=[
          helper_cases.MoESharding(ep=2),
          helper_cases.MoESharding(tp=2),
          helper_cases.MoESharding(ep=2, tp=2),
      ],
      num_tokens=[4, 32],
      use_sp=[True, False],
      remote_scatter=[False, True],
  )
  def test_layer_moe_tc_route_matches_xla(
      self,
      sharding: helper_cases.MoESharding,
      num_tokens: int,
      use_sp: bool,
      remote_scatter: bool,
  ):
    if remote_scatter and (sharding.ep == 1 or sharding.tp > 1):
      self.skipTest("remote_scatter requires pure EP.")
    helper_util.skip_unless_supported(self, min_devices=sharding.num_cores)
    case = helper_cases.Case(
        "tc_route_layer", helper_shapes.BASIC, num_tokens, sharding
    )
    layout = moe_test_lib.WeightLayout(sharding, use_sp=use_sp)
    moe_plan_tc = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        route_plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
    )
    moe_plan_xla = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        route_plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.XLA
        ),
    )
    moe_case = moe_test_lib.MoECase.make_case(case, layout, plan=moe_plan_tc)
    out_tc = moe_case.run("modular", plan=moe_plan_tc)
    out_xla = moe_case.run("modular", plan=moe_plan_xla)
    moe_case.assert_close(out_tc, plan=moe_plan_tc)
    np.testing.assert_array_equal(np.asarray(out_tc), np.asarray(out_xla))

  @parameterized.product(
      padding=[(0.5, True), (0.5, False), (1.0, True)],
      remote_scatter=[False, True],
      use_sp=[False, True],
  )
  def test_layer_moe_tc_route_padded_nan_poisoned(
      self,
      padding: tuple[float, bool],
      remote_scatter: bool,
      use_sp: bool,
  ):
    """NaN-poisoned padded tokens never corrupt TC_SMEM outputs."""
    helper_util.skip_unless_supported(self, min_devices=2)
    padded_ratio, padded_prefix = padding
    sharding = helper_cases.MoESharding(ep=2)
    case = helper_cases.Case(
        "tc_route_padded_nan", helper_shapes.BASIC, 16, sharding
    )
    layout = moe_test_lib.WeightLayout(sharding, use_sp=use_sp)
    moe_plan_tc = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        route_plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
    )
    moe_plan_xla = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=remote_scatter,
        route_plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.XLA
        ),
    )
    moe_case = moe_test_lib.MoECase.make_case(case, layout, plan=moe_plan_tc)
    out_tc = moe_case.run(
        "modular",
        plan=moe_plan_tc,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
        poison_padded=True,
    )
    out_xla = moe_case.run(
        "modular",
        plan=moe_plan_xla,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
        poison_padded=True,
    )
    moe_case.assert_close(
        out_tc,
        plan=moe_plan_tc,
        padded_ratio=padded_ratio,
        padded_prefix=padded_prefix,
    )
    np.testing.assert_array_equal(np.asarray(out_tc), np.asarray(out_xla))

  def test_precomputed_metadata_tile_m_mismatch(self):
    num_tokens, num_experts, local_experts, topk = 8, 64, 16, 4
    key = jax.random.key(0)
    k1, k2, k3 = jax.random.split(key, 3)
    x_compact = pack_kernel.input_pack(
        jax.random.normal(k1, (num_tokens, 512), dtype=jnp.bfloat16)
    )
    w1_wrap = arg.SingleWeightWrapper.create(
        jax.random.normal(k2, (local_experts, 512, 1024), dtype=jnp.bfloat16)
        * 0.05,
        fused_gate_up=True,
    )
    topk_indices = jax.random.randint(
        k3, (num_tokens, topk), 0, num_experts, dtype=jnp.int32
    )
    tc_route = route_kernel.routing_sort(
        topk_indices,
        num_global_groups=num_experts,
        size_local_groups=local_experts,
        tile_m=16,
        plan=route_plan_lib.RoutePlan(
            method=route_plan_lib.RouteMethod.TC_SMEM
        ),
    )
    with self.assertRaisesRegex(ValueError, "tile_m"):
      gmm_kernel.routing_gmm(
          x=x_compact,
          w=w1_wrap,
          gather=tc_route.gather,
          scatter=tc_route.scatter,
          fuse_act="silu",
          custom_plan=gmm_plan_lib.RoutingGmmPlan(tile_m=8),
          precomputed_metadata=tc_route.tile_metadata,
      )

  def test_layer_route_fallbacks(self):
    helper_util.skip_unless_supported(self, min_devices=2)
    case = helper_cases.Case(
        "tc_route_fallback",
        helper_shapes.BASIC,
        8,
        helper_cases.MoESharding(ep=2),
    )
    layout = moe_test_lib.WeightLayout(case.sharding, use_sp=False)
    moe_case = moe_test_lib.MoECase.make_case(case, layout)
    for gmm_plan in (
        gmm_plan_lib.RoutingGmmPlan(live_group_walk=True),
        gmm_plan_lib.RoutingGmmPlan(smem_indices=False),
    ):
      out = moe_case.run(
          "modular", plan=moe_plan_lib.RoutingMoEPlan(gmm_plan=gmm_plan)
      )
      moe_case.assert_close(out)
    with self.assertRaisesRegex(ValueError, "smem_indices=True"):
      moe_case.run(
          "modular",
          plan=moe_plan_lib.RoutingMoEPlan(
              gmm_plan=gmm_plan_lib.RoutingGmmPlan(smem_indices=False),
              route_plan=route_plan_lib.RoutePlan(
                  method=route_plan_lib.RouteMethod.TC_SMEM
              ),
          ),
      )


if __name__ == "__main__":
  absltest.main()
