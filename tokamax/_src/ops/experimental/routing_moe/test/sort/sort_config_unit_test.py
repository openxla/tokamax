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
      ("aligned_7x", 131_072, pltpu.ChipVersion.TPU_7X, 131_072),
      ("unaligned_7x", 131_075, pltpu.ChipVersion.TPU_7X, 131_088),
      ("unaligned_v6e", 262_148, pltpu.ChipVersion.TPU_V6E, 262_152),
      ("v5e_no_pad", 131_075, pltpu.ChipVersion.TPU_V5E, 131_075),
  )
  def test_sc_padded_rows(
      self, num_rows: int, chip: pltpu.ChipVersion, expected: int
  ):
    cfg = _make_config(num_rows, 512, chip=chip)
    self.assertEqual(cfg.sc_padded_rows, expected)

  @parameterized.named_parameters(
      ("e0", 0, 1, 2, 0),
      ("e1", 1, 1, 2, 1),
      ("e2", 2, 1, 2, 1),
      ("e64", 64, 3, 8, 8),
      ("e512", 512, 4, 16, 32),
      ("e513", 513, 5, 32, 17),
      ("e65536_no_7bit_cap", 65_536, 8, 256, 256),
  )
  def test_factored_mxu_dimensions(
      self,
      num_experts: int,
      expected_lo_bits: int,
      expected_lo_size: int,
      expected_hi_size: int,
  ):
    cfg = _make_config(40_960, num_experts)
    self.assertEqual(cfg.factored_mxu_lo_bits, expected_lo_bits)
    self.assertEqual(cfg.factored_mxu_lo_size, expected_lo_size)
    self.assertEqual(cfg.factored_mxu_hi_size, expected_hi_size)


if __name__ == "__main__":
  absltest.main()
