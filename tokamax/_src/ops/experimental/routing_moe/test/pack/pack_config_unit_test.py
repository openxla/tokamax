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
"""Unit tests for InputPackConfig."""

import dataclasses

from absl.testing import absltest
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.pack import config as pack_config
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan
from tokamax._src.ops.experimental.routing_moe.pack import spec as pack_spec_lib


def _make_config(
    batch_size: int = 512,
    dim_size: int = 2048,
    plan: pack_plan.InputPackPlan | None = None,
    *,
    in_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    out_format: out_format_lib.ActivationFormat | None = None,
) -> pack_config.InputPackConfig:
  tpu_info = extended_tpu_info.ExtendedTpuInfo.from_chip(
      pltpu.ChipVersion.TPU_7X
  )
  resolved_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=in_dtype,
      default_quant=out_format_lib.ResolvedSubchannel(
          block_size=out_format_lib.tile_size
      ),
  )
  spec = pack_spec_lib.InputPackSpec.create(
      batch_size=batch_size,
      dim_size=dim_size,
      in_dtype=in_dtype,
      out_format=resolved_format,
  )
  resolved_plan = pack_plan.ResolvedInputPackPlan.create(
      plan, spec=spec, tpu_info=tpu_info
  )
  return pack_config.InputPackConfig.create(
      spec=spec, plan=resolved_plan, tpu_info=tpu_info
  )


class InputPackConfigTest(absltest.TestCase):

  def test_config_properties(self):
    cfg = _make_config(512, 2048, pack_plan.InputPackPlan(tile_rows=128))
    self.assertEqual(cfg.num_tiles, 4)
    self.assertEqual(cfg.num_active_buffers, 2)
    self.assertEqual(cfg.kernel_name, "input_pack_b512_d2048_t128")

    # `num_active_buffers` caps at `num_tiles` when `num_buffers > num_tiles`.
    single_tile_cfg = dataclasses.replace(
        cfg, plan=dataclasses.replace(cfg.plan, tile_rows=512, num_buffers=2)
    )
    self.assertEqual(single_tile_cfg.num_tiles, 1)
    self.assertEqual(single_tile_cfg.num_active_buffers, 1)

  def test_quantized_kernel_name(self):
    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=256),
    )
    cfg = _make_config(64, 1024, out_format=fmt)
    self.assertEqual(
        cfg.kernel_name, "input_pack_b64_d1024_t32_qfloat8_e4m3fn_bs256"
    )

  def test_accepts_128_aligned_dim_size(self):
    cfg_bf16 = _make_config(32, 128, in_dtype=jnp.bfloat16)
    self.assertEqual(cfg_bf16.spec.out_spec.padded_col_size, 256)
    self.assertEqual(
        cfg_bf16.spec.out_spec.physical_compact_shape, (32, 1, 2, 128)
    )
    cfg_fp8 = _make_config(32, 256, in_dtype=jnp.float8_e4m3fn)
    self.assertEqual(cfg_fp8.spec.out_spec.padded_col_size, 512)
    self.assertEqual(
        cfg_fp8.spec.out_spec.physical_compact_shape, (32, 1, 4, 128)
    )

  def test_rejects_unaligned_dim_size(self):
    with self.assertRaisesRegex(ValueError, r"must be divisible by num_lanes"):
      _make_config(32, 64, in_dtype=jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, r"must be divisible by num_lanes"):
      _make_config(32, 192, in_dtype=jnp.float8_e4m3fn)

  def test_rejects_unaligned_quant_block_size(self):
    bad_fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=64),
    )
    with self.assertRaisesRegex(NotImplementedError, "multiple of num_lanes"):
      _make_config(64, 1024, out_format=bad_fmt)

  def test_replace_spec_validates_in_post_init(self):
    cfg = _make_config(512, 2048)
    bad_dim_spec = dataclasses.replace(
        cfg.spec,
        dim_size=64,
        out_spec=dataclasses.replace(cfg.spec.out_spec, col_size=64),
    )
    with self.assertRaisesRegex(ValueError, r"must be divisible by num_lanes"):
      dataclasses.replace(cfg, spec=bad_dim_spec)

    fmt = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=256),
    )
    q_cfg = _make_config(64, 1024, out_format=fmt)
    bad_block_spec = pack_spec_lib.InputPackSpec.create(
        batch_size=64,
        dim_size=1024,
        in_dtype=jnp.bfloat16,
        out_format=out_format_lib.ResolvedActivationFormat(
            dtype=jnp.dtype(jnp.float8_e4m3fn),
            quant=out_format_lib.ResolvedSubchannel(block_size=64),
        ),
    )
    with self.assertRaisesRegex(NotImplementedError, "multiple of num_lanes"):
      dataclasses.replace(q_cfg, spec=bad_block_spec)

  def test_rotation_requires_block_scaled_tpu_and_sets_kernel_name(self):
    if not block_scaled.is_available():
      self.skipTest("Block-scaled matmul is not available in this build.")
    rot_spec = pack_spec_lib.InputPackSpec.create(
        batch_size=128,
        dim_size=1024,
        in_dtype=jnp.bfloat16,
        out_format=out_format_lib.ResolvedActivationFormat.create(
            None,
            default_dtype=jnp.bfloat16,
            default_quant=out_format_lib.ResolvedSubchannel(
                block_size=out_format_lib.tile_size
            ),
        ),
        rotation="had32",
    )
    tpu_7x = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    plan_7x = pack_plan.ResolvedInputPackPlan.create(
        None, spec=rot_spec, tpu_info=tpu_7x
    )
    with self.assertRaisesRegex(NotImplementedError, "TPU_8T"):
      pack_config.InputPackConfig.create(
          spec=rot_spec, plan=plan_7x, tpu_info=tpu_7x
      )
    tpu_8t = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_8T
    )
    plan_8t = pack_plan.ResolvedInputPackPlan.create(
        None, spec=rot_spec, tpu_info=tpu_8t
    )
    cfg = pack_config.InputPackConfig.create(
        spec=rot_spec, plan=plan_8t, tpu_info=tpu_8t
    )
    self.assertIn("_rhad32", cfg.kernel_name)


if __name__ == "__main__":
  absltest.main()
