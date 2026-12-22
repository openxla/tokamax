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
"""Unit tests that every metadata walk lays out the same tiles as NumPy."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.test.gmm import gmm_metadata_test_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util

jax.config.parse_flags_with_absl()


class MetadataUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.product(
      routing_case=gmm_metadata_test_lib.ROUTINGS,
      plan=gmm_metadata_test_lib.PLANS,
  )
  def test_walk_matches_numpy(
      self,
      routing_case: gmm_metadata_test_lib.RoutingCase,
      plan: gmm_plan.RoutingGmmPlan,
  ):
    case = routing_case.case
    helper_util.check_gmm_supported(case)
    shape = case.shape
    gating_output = helper_inputs.random_gating(
        jax.random.key(0),
        case.num_tokens,
        shape.num_experts,
        num_skipped=routing_case.num_skipped,
    )
    _, topk_indices = helper_inputs.top_k(gating_output, shape.top_k)
    routing = helper_inputs.Routing.make_routing(
        topk_indices,
        shape.num_experts,
        group_offset=routing_case.group_offset,
        num_local_experts=case.num_local_experts,
    )
    tpu_info = extended_tpu_info.get_extended_tpu_info()
    if plan.live_group_walk and 4 * case.num_rows > tpu_info.smem_budget_bytes:
      # A forced walk whose row_group overflows the SMEM budget is rejected.
      with self.assertRaisesRegex(ValueError, "row_group"):
        gmm_metadata_test_lib.make_gmm_config(
            num_rows=case.num_rows,
            num_global_groups=shape.num_experts,
            num_local_groups=case.num_local_experts,
            size_k=shape.hidden_size,
            size_n=2 * shape.intermediate_size,
            custom_plan=plan,
        )
      return
    cfg = gmm_metadata_test_lib.make_gmm_config(
        num_rows=case.num_rows,
        num_global_groups=shape.num_experts,
        num_local_groups=case.num_local_experts,
        size_k=shape.hidden_size,
        size_n=2 * shape.intermediate_size,
        custom_plan=plan,
    )
    actual = gmm_metadata_test_lib.fill_metadata(routing, cfg)
    expected = gmm_metadata_test_lib.expected_metadata(routing, cfg.plan.tile_m)
    self.assertLess(len(actual), cfg.max_num_gm)
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.named_parameters(
      # 512 global groups and 10 routed rows per token; a shard gets on average
      # rows * local / 512 of them, fewer than its groups iff rows < 512.
      dict(testcase_name="tp_decode", num_tokens=1, num_local_experts=512),
      dict(testcase_name="tp_last", num_tokens=51, num_local_experts=512),
      dict(testcase_name="tp_full", num_tokens=52, num_local_experts=512),
      dict(testcase_name="ep_decode", num_tokens=1, num_local_experts=64),
      dict(testcase_name="ep_mid", num_tokens=16, num_local_experts=64),
      dict(testcase_name="ep_last", num_tokens=51, num_local_experts=64),
      dict(testcase_name="ep_full", num_tokens=52, num_local_experts=64),
  )
  def test_live_group_walk_default(self, num_tokens, num_local_experts):
    # The live walk is chosen while most of the shard's groups are empty, which
    # depends on the global group count, not the shard's.
    num_experts, topk, size_k, size_n = 512, 10, 512, 1024
    rows = num_tokens * topk
    cfg = gmm_metadata_test_lib.make_gmm_config(
        num_rows=rows,
        num_global_groups=num_experts,
        num_local_groups=num_local_experts,
        size_k=size_k,
        size_n=size_n,
    )
    self.assertEqual(cfg.plan.live_group_walk, rows < num_experts)

  @parameterized.product(
      shard_spec=[
          # Non-power-of-two size_out_m=5 with all routed rows before the shard.
          ([0, 1, 1, 2, 3], 4, 4),
          # Power-of-two size_out_m=8 with all routed rows before the shard.
          ([0, 1, 1, 2, 3, 0, 2, 3], 4, 4),
          # Single routed row before the shard.
          ([1], 4, 4),
          # Non-power-of-two size_out_m=5 with all routed rows after the shard.
          ([8, 9, 11, 12, 15], 4, 4),
          # Rows straddling both sides of [4, 8) with zero rows inside [4, 8).
          ([0, 3, 8, 10, 15], 4, 4),
          # Exact boundary hits at group_start=4 and group_end-1=7 (5 rows).
          ([1, 4, 4, 7, 12], 4, 4),
          # Non-power-of-two size_out_m=13 on the final EP shard [12, 16).
          ([0, 2, 3, 5, 7, 9, 11, 12, 12, 13, 15, 15, 15], 12, 4),
          # Unaligned prefix (offset=11, not divisible by 8) and tail groups
          # (num_local=5, not divisible by 4).
          ([0, 1, 3, 5, 8, 9, 10, 11, 12, 12, 15], 11, 5),
      ],
      plan=gmm_metadata_test_lib.PLANS,
  )
  def test_ep_shard_boundaries_match_numpy(
      self,
      shard_spec: tuple[list[int], int, int],
      plan: gmm_plan.RoutingGmmPlan,
  ):
    num_experts = 16
    experts, group_offset, num_local = shard_spec
    topk_indices = jnp.asarray(experts, dtype=jnp.int32).reshape(-1, 1)
    routing = helper_inputs.Routing.make_routing(
        topk_indices,
        num_experts,
        group_offset=group_offset,
        num_local_experts=num_local,
    )
    cfg = gmm_metadata_test_lib.make_gmm_config(
        num_rows=topk_indices.size,
        num_global_groups=num_experts,
        num_local_groups=num_local,
        size_k=512,
        size_n=512,
        custom_plan=plan,
    )
    actual = gmm_metadata_test_lib.fill_metadata(routing, cfg)
    expected = gmm_metadata_test_lib.expected_metadata(routing, cfg.plan.tile_m)
    helper_assert.assert_bit_exact(actual, expected)

  @parameterized.named_parameters(
      dict(testcase_name="four_local_groups", num_local_experts=4),
      # max_num_gm=1, sink_gm_id=0: speculative empty-group write lands on
      # sink_gm_id and relies on post-walk sentinel zeroing.
      dict(
          testcase_name="single_local_group_sink_at_zero", num_local_experts=1
      ),
  )
  def test_empty_routing_falls_back_to_sorted_metadata(
      self, num_local_experts: int
  ):
    routing = helper_inputs.Routing.make_routing(
        jnp.zeros((0, 1), dtype=jnp.int32),
        16,
        group_offset=4,
        num_local_experts=num_local_experts,
    )
    cfg = gmm_metadata_test_lib.make_gmm_config(
        num_rows=0,
        num_global_groups=16,
        num_local_groups=num_local_experts,
        size_k=512,
        size_n=512,
        custom_plan=gmm_plan.RoutingGmmPlan(tile_m=8),
    )
    # Fewer routed rows than groups picks the live walk, but an empty row_group
    # falls back to the sorted walk.
    self.assertFalse(cfg.plan.live_group_walk)
    actual = gmm_metadata_test_lib.fill_metadata(routing, cfg)
    self.assertEqual(actual.shape, (0, 3))

  @parameterized.named_parameters(
      dict(testcase_name="sorted_walk", live_group_walk=False),
      dict(testcase_name="live_walk", live_group_walk=True),
  )
  def test_unrolled_walk_tile_boundaries(self, live_group_walk: bool):
    tile_m = extended_tpu_info.get_extended_tpu_info().num_sublanes
    # Explicit tile_m=num_sublanes ensures multi-tile chunks (> tile_m),
    # exact-tile boundaries (== tile_m), and sink_gm_id saturation are hit.
    cases = [
        # Mixed 0, < tile_m, == tile_m, > 2 * tile_m in one 4-group chunk.
        (
            [0] * 3 + [4] * (2 * tile_m + 3) + [5] * 2 + [6] * tile_m,
            4,
            4,
            False,
        ),
        # All-single-tile chunk hitting exact count == tile_m and count == 0.
        ([4] * tile_m + [5] * 1 + [7] * tile_m, 4, 4, False),
        # Exact sink_gm_id boundary in tail loop: G=2, M=tile_m+2 -> num_gm=3.
        ([0] + [1] * (tile_m + 1), 0, 2, True),
        # Exact sink_gm_id boundary in 4-group chunk: G=4, M=tile_m+4 -> 5.
        ([0] + [1] + [2] + [3] * (tile_m + 1), 0, 4, True),
    ]
    for experts, group_offset, num_local, expect_sink_bound in cases:
      topk_indices = jnp.asarray(experts, dtype=jnp.int32).reshape(-1, 1)
      routing = helper_inputs.Routing.make_routing(
          topk_indices,
          16,
          group_offset=group_offset,
          num_local_experts=num_local,
      )
      cfg = gmm_metadata_test_lib.make_gmm_config(
          num_rows=topk_indices.size,
          num_global_groups=16,
          num_local_groups=num_local,
          size_k=512,
          size_n=512,
          custom_plan=gmm_plan.RoutingGmmPlan(
              tile_m=tile_m, live_group_walk=live_group_walk
          ),
      )
      self.assertEqual(cfg.plan.tile_m, tile_m)
      actual = gmm_metadata_test_lib.fill_metadata(routing, cfg)
      expected = gmm_metadata_test_lib.expected_metadata(routing, tile_m)
      if expect_sink_bound:
        self.assertLen(actual, cfg.sink_gm_id)
      helper_assert.assert_bit_exact(actual, expected)

  @parameterized.named_parameters(
      dict(testcase_name="none_offset", offset=None),
      dict(testcase_name="scalar_uint32_offset", offset=4),
  )
  def test_group_offset_normalization(self, offset: int | None):
    group_offset = 0 if offset is None else offset
    topk_indices = jnp.asarray([0, 1, 4, 4, 7, 12], dtype=jnp.int32).reshape(
        -1, 1
    )
    routing = helper_inputs.Routing.make_routing(
        topk_indices,
        16,
        group_offset=group_offset,
        num_local_experts=4,
    )
    cfg = gmm_metadata_test_lib.make_gmm_config(
        num_rows=topk_indices.size,
        num_global_groups=16,
        num_local_groups=4,
        size_k=512,
        size_n=512,
        custom_plan=gmm_plan.RoutingGmmPlan(live_group_walk=True),
    )
    offset_arg = None if offset is None else jnp.uint32(offset)
    actual = gmm_metadata_test_lib.fill_metadata(
        routing, cfg, group_offset=offset_arg
    )
    expected = gmm_metadata_test_lib.expected_metadata(routing, cfg.plan.tile_m)
    helper_assert.assert_bit_exact(actual, expected)


if __name__ == "__main__":
  absltest.main()
