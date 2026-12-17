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
"""Unit tests for the input_pack planner.

The planner only does arithmetic on shapes and TPU info, so these tests run on
CPU against a fixed TPU generation.
"""

import dataclasses
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan
from tokamax._src.ops.experimental.routing_moe.pack import spec as pack_spec_lib


def _tpu_info(
    chip: pltpu.ChipVersion = pltpu.ChipVersion.TPU_7X,
) -> extended_tpu_info.ExtendedTpuInfo:
  return extended_tpu_info.ExtendedTpuInfo.from_chip(chip)


def _make_spec(
    batch_size: int,
    dim_size: int = 4096,
    *,
    in_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    out_format: out_format_lib.ActivationFormat | None = None,
) -> pack_spec_lib.InputPackSpec:
  resolved_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=in_dtype,
      default_quant=out_format_lib.ResolvedSubchannel(
          block_size=out_format_lib.tile_size
      ),
  )
  return pack_spec_lib.InputPackSpec.create(
      batch_size=batch_size,
      dim_size=dim_size,
      in_dtype=in_dtype,
      out_format=resolved_format,
  )


def _resolve(
    batch_size: int,
    dim_size: int = 4096,
    plan: pack_plan.InputPackPlan | None = None,
    *,
    in_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    out_format: out_format_lib.ActivationFormat | None = None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
) -> pack_plan.ResolvedInputPackPlan:
  spec = _make_spec(
      batch_size, dim_size, in_dtype=in_dtype, out_format=out_format
  )
  return pack_plan.ResolvedInputPackPlan.create(
      plan,
      spec=spec,
      tpu_info=_tpu_info() if tpu_info is None else tpu_info,
  )


class TileRowsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="tiny_bf16_below_sublane",
          batch_size=5,
          in_dtype=jnp.bfloat16,
          expected_tile_rows=16,
          expected_num_buffers=1,
      ),
      dict(
          testcase_name="single_sublane_bf16",
          batch_size=16,
          in_dtype=jnp.bfloat16,
          expected_tile_rows=16,
          expected_num_buffers=1,
      ),
      dict(
          testcase_name="two_sublanes_bf16",
          batch_size=32,
          in_dtype=jnp.bfloat16,
          expected_tile_rows=16,
          expected_num_buffers=2,
      ),
      dict(
          testcase_name="exact_gcd_divisor_768_bf16",
          batch_size=768,
          in_dtype=jnp.bfloat16,
          expected_tile_rows=384,
          expected_num_buffers=2,
      ),
      dict(
          testcase_name="prime_sublanes_496_bf16",
          batch_size=496,
          in_dtype=jnp.bfloat16,
          expected_tile_rows=256,
          expected_num_buffers=2,
      ),
      dict(
          testcase_name="large_batch_caps_at_max_tile_rows",
          batch_size=4096,
          in_dtype=jnp.bfloat16,
          expected_tile_rows=512,
          expected_num_buffers=2,
      ),
      dict(
          testcase_name="f32_uses_8_row_sublanes",
          batch_size=16,
          in_dtype=jnp.float32,
          expected_tile_rows=8,
          expected_num_buffers=2,
      ),
      dict(
          testcase_name="fp8_uses_32_row_sublanes",
          batch_size=32,
          in_dtype=jnp.float8_e4m3fn,
          expected_tile_rows=32,
          expected_num_buffers=1,
      ),
      dict(
          testcase_name="fp8_64_double_buffers",
          batch_size=64,
          in_dtype=jnp.float8_e4m3fn,
          expected_tile_rows=32,
          expected_num_buffers=2,
      ),
  )
  def test_default_tile_rows_and_buffers(
      self,
      batch_size: int,
      in_dtype: jax.typing.DTypeLike,
      expected_tile_rows: int,
      expected_num_buffers: int,
  ):
    resolved = _resolve(batch_size, 2048, in_dtype=in_dtype)
    self.assertEqual(resolved.tile_rows, expected_tile_rows)
    self.assertEqual(resolved.num_buffers, expected_num_buffers)

  def test_quantized_bf16_to_fp8_aligns_to_fp8_sublanes(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn, quant=out_format_lib.auto_quant
    )
    resolved = _resolve(32, 2048, in_dtype=jnp.bfloat16, out_format=fmt)
    self.assertEqual(resolved.tile_rows, 32)
    self.assertEqual(resolved.num_buffers, 1)

  def test_explicit_tile_rows_clamps_to_batch_sublanes(self):
    resolved = _resolve(16, 2048, pack_plan.InputPackPlan(tile_rows=512))
    self.assertEqual(resolved.tile_rows, 16)
    self.assertEqual(resolved.num_buffers, 1)

  def test_explicit_tile_rows_preserved_when_within_batch_and_vmem(self):
    resolved = _resolve(512, 2048, pack_plan.InputPackPlan(tile_rows=128))
    self.assertEqual(resolved.tile_rows, 128)
    self.assertEqual(resolved.num_buffers, 2)

  def test_max_tile_rows_caps_heuristic(self):
    resolved = _resolve(4096, 2048, pack_plan.InputPackPlan(max_tile_rows=128))
    self.assertEqual(resolved.tile_rows, 128)


class VmemBudgetTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("tpu_7x", pltpu.ChipVersion.TPU_7X),
      ("tpu_8i", pltpu.ChipVersion.TPU_8I),
      ("tpu_8t", pltpu.ChipVersion.TPU_8T),
  )
  def test_default_vmem_limit_matches_chip_budget(
      self, chip: pltpu.ChipVersion
  ):
    tpu_info = _tpu_info(chip)
    resolved = _resolve(512, 2048, tpu_info=tpu_info)
    self.assertEqual(resolved.vmem_limit_bytes, tpu_info.vmem_budget_bytes)

    oversized = pack_plan.InputPackPlan(
        vmem_limit_bytes=tpu_info.vmem_capacity_bytes
    )
    self.assertEqual(
        _resolve(512, 2048, oversized, tpu_info=tpu_info).vmem_limit_bytes,
        tpu_info.vmem_budget_bytes,
    )

  def test_large_dim_halves_tile_rows_to_fit_vmem(self):
    tpu_info = _tpu_info()
    spec = _make_spec(2048, 32768, in_dtype=jnp.float32)
    resolved = pack_plan.ResolvedInputPackPlan.create(
        None, spec=spec, tpu_info=tpu_info
    )
    self.assertEqual(resolved.tile_rows, 64)
    self.assertLessEqual(
        pack_plan.scratch_vmem_bytes(
            spec,
            tile_rows=resolved.tile_rows,
            num_buffers=resolved.num_buffers,
            tpu_info=tpu_info,
        ),
        int(resolved.vmem_limit_bytes * 0.75),
    )

  def test_custom_vmem_limit_shrinks_tile_rows(self):
    tpu_info = _tpu_info()
    spec = _make_spec(2048, 4096)
    default = pack_plan.ResolvedInputPackPlan.create(
        None, spec=spec, tpu_info=tpu_info
    )
    self.assertEqual(default.tile_rows, 512)
    tight = pack_plan.ResolvedInputPackPlan.create(
        pack_plan.InputPackPlan(vmem_limit_bytes=4 * 1024 * 1024),
        spec=spec,
        tpu_info=tpu_info,
    )
    self.assertEqual(tight.vmem_limit_bytes, 4 * 1024 * 1024)
    self.assertLess(tight.tile_rows, default.tile_rows)
    self.assertLessEqual(
        pack_plan.scratch_vmem_bytes(
            spec,
            tile_rows=tight.tile_rows,
            num_buffers=tight.num_buffers,
            tpu_info=tpu_info,
        ),
        int(tight.vmem_limit_bytes * 0.75),
    )

  def test_impossible_vmem_limit_raises(self):
    with self.assertRaisesRegex(ValueError, "over the limit of"):
      _resolve(
          512,
          4096,
          pack_plan.InputPackPlan(vmem_limit_bytes=1024),
      )


class PlanValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="unaligned_tile_rows",
          plan=pack_plan.InputPackPlan(tile_rows=10),
          regex="must be a positive multiple of sublane_size",
      ),
      dict(
          testcase_name="zero_tile_rows",
          plan=pack_plan.InputPackPlan(tile_rows=0),
          regex="must be a positive multiple of sublane_size",
      ),
      dict(
          testcase_name="zero_num_buffers",
          plan=pack_plan.InputPackPlan(num_buffers=0),
          regex="num_buffers.*must be positive",
      ),
      dict(
          testcase_name="zero_max_tile_rows",
          plan=pack_plan.InputPackPlan(max_tile_rows=0),
          regex="max_tile_rows.*must be positive",
      ),
      dict(
          testcase_name="zero_vmem_usage_fraction",
          plan=pack_plan.InputPackPlan(vmem_usage_fraction=0.0),
          regex="vmem_usage_fraction.*must be in",
      ),
      dict(
          testcase_name="vmem_usage_fraction_over_one",
          plan=pack_plan.InputPackPlan(vmem_usage_fraction=1.5),
          regex="vmem_usage_fraction.*must be in",
      ),
      dict(
          testcase_name="zero_vmem_limit",
          plan=pack_plan.InputPackPlan(vmem_limit_bytes=0),
          regex="vmem_limit_bytes.*must be positive",
      ),
  )
  def test_invalid_plan_raises(
      self, plan: pack_plan.InputPackPlan, regex: str
  ):
    with self.assertRaisesRegex(ValueError, regex):
      _resolve(64, 1024, plan)

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_tile_rows",
          updates=dict(tile_rows=0),
          regex="tile_rows.*must be positive",
      ),
      dict(
          testcase_name="zero_num_buffers",
          updates=dict(num_buffers=0),
          regex="num_buffers.*must be positive",
      ),
      dict(
          testcase_name="zero_vmem_limit_bytes",
          updates=dict(vmem_limit_bytes=0),
          regex="vmem_limit_bytes.*must be positive",
      ),
  )
  def test_resolved_plan_post_init_validates_replace(
      self, updates: dict[str, Any], regex: str
  ):
    resolved = _resolve(64, 1024)
    with self.assertRaisesRegex(ValueError, regex):
      dataclasses.replace(resolved, **updates)

  def test_rotation_aligns_auto_tile_rows_to_128(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    tpu_8t = _tpu_info(pltpu.ChipVersion.TPU_8T)
    rot_128 = dataclasses.replace(_make_spec(128, 1024), rotation="had32")
    self.assertEqual(
        pack_plan.ResolvedInputPackPlan.create(
            None, spec=rot_128, tpu_info=tpu_8t
        ).tile_rows,
        128,
    )
    rot_256 = dataclasses.replace(_make_spec(256, 1024), rotation="had32")
    self.assertEqual(
        pack_plan.ResolvedInputPackPlan.create(
            None, spec=rot_256, tpu_info=tpu_8t
        ).tile_rows,
        128,
    )
    rot_64 = dataclasses.replace(_make_spec(64, 1024), rotation="had32")
    self.assertEqual(
        pack_plan.ResolvedInputPackPlan.create(
            None, spec=rot_64, tpu_info=tpu_8t
        ).tile_rows,
        64,
    )
    rot_512 = dataclasses.replace(_make_spec(512, 1024), rotation="had32")
    self.assertEqual(
        pack_plan.ResolvedInputPackPlan.create(
            None, spec=rot_512, tpu_info=tpu_8t
        ).tile_rows,
        256,
    )
    rot_768 = dataclasses.replace(_make_spec(768, 1024), rotation="had32")
    self.assertEqual(
        pack_plan.ResolvedInputPackPlan.create(
            None, spec=rot_768, tpu_info=tpu_8t
        ).tile_rows,
        384,
    )


if __name__ == "__main__":
  absltest.main()
