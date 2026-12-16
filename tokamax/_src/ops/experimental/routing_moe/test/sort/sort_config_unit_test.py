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
"""Unit tests for RoutingSortConfig."""

from absl.testing import absltest
from absl.testing import parameterized
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


def _make_config(
    num_rows: int,
    num_experts: int,
    *,
    chip: pltpu.ChipVersion = pltpu.ChipVersion.TPU_7X,
    plan: plan_lib.RoutingSortPlan | None = None,
) -> config_lib.RoutingSortConfig:
  info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
  spec = spec_lib.RoutingSortSpec.create(
      num_rows=num_rows, num_experts=num_experts, in_dtype=jnp.int32
  )
  resolved = plan_lib.ResolvedRoutingSortPlan.create(
      plan, spec=spec, tpu_info=info
  )
  return config_lib.RoutingSortConfig.create(
      spec=spec, plan=resolved, tpu_info=info
  )


class RoutingSortConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("sub_1k_512", 512, True, 1, 0, 1),
      ("two_blocks_1025", 1025, True, 2, 1, 1),
      ("four_blocks_4096", 4096, True, 4, 2, 1),
      ("full_tile_16384", 16_384, True, 16, 4, 1),
      ("three_tiles_40960", 40_960, False, 40, 6, 3),
      ("twenty_four_tiles_393216", 393_216, False, 384, 9, 24),
  )
  def test_transpose_planar_geometry(
      self,
      num_rows: int,
      expected_single: bool,
      expected_blocks: int,
      expected_stages: int,
      expected_tiles: int,
  ):
    cfg = _make_config(num_rows, 512, chip=pltpu.ChipVersion.TPU_V5E)
    self.assertEqual(cfg.tp_is_single_tile, expected_single)
    self.assertEqual(cfg.tp_active_blocks, expected_blocks)
    self.assertEqual(cfg.tp_num_merge_stages, expected_stages)
    self.assertEqual(cfg.tp_num_tiles, expected_tiles)

  @parameterized.named_parameters(
      ("single_tile", 16_384, 0, ()),
      ("two_tiles", 32_768, 1, ()),
      ("three_tiles", 40_960, 3, (0,)),
      ("four_tiles", 65_536, 3, (0, 3)),
      ("eight_tiles", 131_072, 6, (0, 7)),
  )
  def test_merge_exchange_stages_and_untouched_tiles(
      self,
      num_rows: int,
      expected_stage_count: int,
      expected_untouched: tuple[int, ...],
  ):
    cfg = _make_config(num_rows, 512, chip=pltpu.ChipVersion.TPU_V5E)
    self.assertLen(cfg.tp_merge_exchange_stages, expected_stage_count)
    self.assertEqual(cfg.tp_untouched_last_stage_tiles, expected_untouched)


if __name__ == "__main__":
  absltest.main()
