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
"""Unit tests for extended_tpu_info."""

import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info


class ExtendedTpuInfoTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("v5p_overlay_reserve", pltpu.ChipVersion.TPU_V5P, 64 * 1024),
      ("v6e_overlay_reserve", pltpu.ChipVersion.TPU_V6E, 64 * 1024),
      ("tpu_7x_overlay_reserve", pltpu.ChipVersion.TPU_7X, 64 * 1024),
      ("tpu_8i_sc_spmem_reserve", pltpu.ChipVersion.TPU_8I, 2 * 1024 * 1024),
      ("tpu_8t_sc_spmem_reserve", pltpu.ChipVersion.TPU_8T, 8 * 1024 * 1024),
  )
  def test_vmem_budget_reserves_xla_headroom(
      self, chip: pltpu.ChipVersion, expected_reserve: int
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    self.assertEqual(info.vmem_reserved_bytes, expected_reserve)
    self.assertEqual(
        info.vmem_budget_bytes, info.vmem_capacity_bytes - expected_reserve
    )

  def test_vmem_reserve_without_sparse_core_on_gen_ge_8(self):
    raw = dataclasses.replace(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_8I, 1),
        sparse_core=None,
    )
    info = extended_tpu_info.ExtendedTpuInfo(raw)
    self.assertEqual(info.vmem_reserved_bytes, 0)
    self.assertEqual(info.vmem_budget_bytes, info.vmem_capacity_bytes)

  def test_smem_budget_bytes(self):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)
    self.assertEqual(info.smem_budget_bytes, 596_377)

  @parameterized.named_parameters(
      ("v6e", pltpu.ChipVersion.TPU_V6E, False),
      ("tpu_7x", pltpu.ChipVersion.TPU_7X, False),
      ("tpu_8i", pltpu.ChipVersion.TPU_8I, False),
      ("tpu_8t", pltpu.ChipVersion.TPU_8T, True),
  )
  def test_supports_block_scaled(self, chip: pltpu.ChipVersion, expected: bool):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    self.assertEqual(info.supports_block_scaled, expected)

  def test_supports_block_scaled_future_generation(self):
    raw = dataclasses.replace(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1), generation=9
    )
    info = extended_tpu_info.ExtendedTpuInfo(raw)
    self.assertTrue(info.supports_block_scaled)

  @parameterized.named_parameters(
      (
          "v5p_fp4_unsupported",
          pltpu.ChipVersion.TPU_V5P,
          jnp.float4_e2m1fn,
          False,
      ),
      (
          "v6e_fp4_unsupported",
          pltpu.ChipVersion.TPU_V6E,
          jnp.float4_e2m1fn,
          False,
      ),
      (
          "tpu_7x_fp4_supported",
          pltpu.ChipVersion.TPU_7X,
          jnp.float4_e2m1fn,
          True,
      ),
      (
          "tpu_8i_fp4_supported",
          pltpu.ChipVersion.TPU_8I,
          jnp.float4_e2m1fn,
          True,
      ),
      (
          "tpu_8t_fp4_supported",
          pltpu.ChipVersion.TPU_8T,
          jnp.float4_e2m1fn,
          True,
      ),
      ("v6e_fp8_e4m3fn", pltpu.ChipVersion.TPU_V6E, jnp.float8_e4m3fn, True),
      ("v6e_int8", pltpu.ChipVersion.TPU_V6E, jnp.int8, True),
      ("v6e_bf16", pltpu.ChipVersion.TPU_V6E, jnp.bfloat16, True),
  )
  def test_is_dtype_supported(
      self, chip: pltpu.ChipVersion, dtype: jax.typing.DTypeLike, expected: bool
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    self.assertEqual(info.is_dtype_supported(dtype), expected)

  @parameterized.named_parameters(
      (
          "v6e_fp8_fnuz",
          pltpu.ChipVersion.TPU_V6E,
          jnp.float8_e4m3b11fnuz,
          jnp.float8_e4m3b11fnuz,
      ),
      (
          "v6e_fp8_e4m3fn_unsupported",
          pltpu.ChipVersion.TPU_V6E,
          jnp.float8_e4m3fn,
          None,
      ),
      (
          "v6e_fp4_unsupported",
          pltpu.ChipVersion.TPU_V6E,
          jnp.float4_e2m1fn,
          None,
      ),
      ("v6e_int8", pltpu.ChipVersion.TPU_V6E, jnp.int8, jnp.int8),
      (
          "tpu_7x_fp8_e4m3fn",
          pltpu.ChipVersion.TPU_7X,
          jnp.float8_e4m3fn,
          jnp.float8_e4m3fn,
      ),
      (
          "tpu_7x_fp8_e5m2",
          pltpu.ChipVersion.TPU_7X,
          jnp.float8_e5m2,
          jnp.float8_e4m3fn,
      ),
      (
          "tpu_7x_fp4_upcasts",
          pltpu.ChipVersion.TPU_7X,
          jnp.float4_e2m1fn,
          jnp.float8_e4m3fn,
      ),
      ("tpu_7x_int8", pltpu.ChipVersion.TPU_7X, jnp.int8, jnp.int8),
  )
  def test_preferred_quantized_matmul_dtype(
      self,
      chip: pltpu.ChipVersion,
      w_dtype: jax.typing.DTypeLike,
      expected: jax.typing.DTypeLike | None,
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    expected_dtype = None if expected is None else jnp.dtype(expected)
    self.assertEqual(
        info.preferred_quantized_matmul_dtype(w_dtype), expected_dtype
    )

  def test_geometry_properties(self):
    info_7x = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    self.assertEqual(info_7x.num_vmem_banks, 32)
    self.assertEqual(info_7x.word_bytes, 4)
    self.assertEqual(info_7x.sublane_bytes, 512)

  def test_get_sublane_tiling_future_generation(self):
    info_7x = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_7X
    )
    self.assertEqual(info_7x.get_sublane_tiling(jnp.bfloat16), 16)
    raw_gen9 = dataclasses.replace(info_7x.tpu_info, generation=9)
    info_gen9 = extended_tpu_info.ExtendedTpuInfo(raw_gen9)
    self.assertEqual(info_gen9.get_sublane_tiling(jnp.bfloat16), 16)
    self.assertEqual(info_gen9.get_sublane_tiling(jnp.float8_e4m3fn), 32)

  def test_get_extended_tpu_info_with_mesh(self):
    tpu7x = sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    mesh_7x = sharding.AbstractMesh((4,), ("ep",), abstract_device=tpu7x)
    info = extended_tpu_info.get_extended_tpu_info(mesh=mesh_7x)
    self.assertEqual(info.chip_version, pltpu.ChipVersion.TPU_7X)

    # Active abstract mesh without an abstract_device falls back to `mesh`.
    deviceless_mesh = sharding.AbstractMesh((8,), ("ep",))
    with sharding.use_abstract_mesh(deviceless_mesh):
      resolved = extended_tpu_info.get_extended_tpu_info(mesh=mesh_7x)
    self.assertEqual(resolved.chip_version, pltpu.ChipVersion.TPU_7X)

    # Already inside an active abstract mesh with an abstract_device: keeps the
    # active mesh context without raising a mesh-size mismatch error.
    v6e = sharding.AbstractDevice(
        device_kind="TPU v6e", num_cores=1, platform="tpu"
    )
    outer_mesh = sharding.AbstractMesh((8,), ("ep",), abstract_device=v6e)
    with sharding.use_abstract_mesh(outer_mesh):
      nested = extended_tpu_info.get_extended_tpu_info(mesh=mesh_7x)
    self.assertEqual(nested.chip_version, pltpu.ChipVersion.TPU_V6E)

    concrete_mesh = mock.Mock(spec=sharding.Mesh, abstract_mesh=mesh_7x)
    concrete_info = extended_tpu_info.get_extended_tpu_info(mesh=concrete_mesh)
    self.assertEqual(concrete_info.chip_version, pltpu.ChipVersion.TPU_7X)

  @parameterized.named_parameters(
      (
          "tpu_8i_fp8_int4",
          pltpu.ChipVersion.TPU_8I,
          jnp.float8_e4m3fn,
          jnp.int4,
          "fp8_ops_per_second",
      ),
      (
          "tpu_8t_fp8_int4",
          pltpu.ChipVersion.TPU_8T,
          jnp.float8_e4m3fn,
          jnp.int4,
          "fp8_ops_per_second",
      ),
      (
          "tpu_v5p_int8_int8",
          pltpu.ChipVersion.TPU_V5P,
          jnp.int8,
          jnp.int8,
          "int8_ops_per_second",
      ),
      (
          "tpu_v5p_fp8_falls_back_to_bf16",
          pltpu.ChipVersion.TPU_V5P,
          jnp.float8_e4m3fn,
          jnp.float8_e4m3fn,
          "bf16_ops_per_second",
      ),
      (
          "tpu_7x_bf16_fp8",
          pltpu.ChipVersion.TPU_7X,
          jnp.bfloat16,
          jnp.float8_e4m3fn,
          "bf16_ops_per_second",
      ),
      (
          "tpu_8t_int4_int4",
          pltpu.ChipVersion.TPU_8T,
          jnp.int4,
          jnp.int4,
          "int4_ops_per_second",
      ),
      (
          "tpu_8i_int4_falls_back_to_bf16",
          pltpu.ChipVersion.TPU_8I,
          jnp.int4,
          jnp.int4,
          "bf16_ops_per_second",
      ),
  )
  def test_mxu_ops_per_second(
      self,
      chip: pltpu.ChipVersion,
      lhs_dtype: jax.typing.DTypeLike,
      rhs_dtype: jax.typing.DTypeLike,
      expected_attr: str,
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    expected = getattr(info.tpu_info, expected_attr)
    self.assertGreater(expected, 0)
    self.assertEqual(
        info.mxu_ops_per_second(jnp.dtype(lhs_dtype), jnp.dtype(rhs_dtype)),
        expected,
    )


if __name__ == "__main__":
  absltest.main()
