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
      ("single_row_80", 80, pltpu.ChipVersion.TPU_7X, 1, 1, 128, 8),
      ("single_block_640", 640, pltpu.ChipVersion.TPU_7X, 5, 1, 1024, 8),
      ("two_blocks_1536", 1536, pltpu.ChipVersion.TPU_7X, 12, 2, 2048, 8),
      ("tpu8t_2048", 2048, pltpu.ChipVersion.TPU_8T, 16, 2, 2048, 16),
  )
  def test_all_pairs_geometry(
      self,
      num_rows: int,
      chip: pltpu.ChipVersion,
      expected_active_rows: int,
      expected_blocks: int,
      expected_padded: int,
      expected_hist_sublanes: int,
  ):
    cfg = _make_config(
        num_rows,
        512,
        chip=chip,
        plan=plan_lib.RoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.ALL_PAIRS
        ),
    )
    self.assertEqual(cfg.all_pairs_active_rows, expected_active_rows)
    self.assertEqual(cfg.all_pairs_num_blocks, expected_blocks)
    self.assertEqual(cfg.all_pairs_padded_rows, expected_padded)
    self.assertEqual(cfg.fused_hist_sublanes, expected_hist_sublanes)

  @parameterized.named_parameters(
      ("r512_half", 512, 0, True, False),
      ("r640_full", 640, 1, False, False),
      ("r1024_filled", 1024, 1, False, True),
      ("r1536_trailing", 1536, 1, True, False),
      ("r2048_filled", 2048, 2, False, True),
  )
  def test_all_pairs_block_partition(
      self,
      num_rows: int,
      expected_full_blocks: int,
      expected_trailing_half: bool,
      expected_fills_all: bool,
  ):
    cfg = _make_config(
        num_rows,
        512,
        plan=plan_lib.RoutingSortPlan(
            sort_backend=plan_lib.RoutingSortBackend.ALL_PAIRS
        ),
    )
    self.assertEqual(cfg.all_pairs_num_full_blocks, expected_full_blocks)
    self.assertEqual(
        cfg.all_pairs_has_trailing_half_block, expected_trailing_half
    )
    self.assertEqual(cfg.all_pairs_fills_all_blocks, expected_fills_all)


if __name__ == "__main__":
  absltest.main()
