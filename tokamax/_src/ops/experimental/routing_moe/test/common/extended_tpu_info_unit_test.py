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

from collections.abc import Callable
import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info


_ExpectedDtypePairs = tuple[
    tuple[jax.typing.DTypeLike, jax.typing.DTypeLike | None], ...
]

_PRE_V5_EXPECTED: _ExpectedDtypePairs = (
    (jnp.float8_e4m3fn, None),
    (jnp.float8_e4m3b11fnuz, None),
    (jnp.float8_e5m2, None),
    (jnp.float8_e4m3fnuz, None),
    (jnp.float8_e5m2fnuz, None),
    (jnp.float8_e3m4, None),
    *(((jnp.float8_e5m3fnu, None),) if hasattr(jnp, "float8_e5m3fnu") else ()),
    (jnp.float8_e8m0fnu, None),
    (jnp.float4_e2m1fn, None),
    (jnp.int8, None),
    (jnp.uint8, None),
    (jnp.int4, None),
    (jnp.uint4, None),
    (jnp.int16, None),
    (jnp.uint16, None),
    (jnp.int32, None),
    (jnp.uint32, None),
)

_V5_V6_EXPECTED: _ExpectedDtypePairs = (
    (jnp.float8_e4m3fn, None),
    (jnp.float8_e4m3b11fnuz, jnp.float8_e4m3b11fnuz),
    (jnp.float8_e5m2, jnp.float8_e4m3b11fnuz),
    (jnp.float8_e4m3fnuz, None),
    (jnp.float8_e5m2fnuz, None),
    (jnp.float8_e3m4, None),
    *(((jnp.float8_e5m3fnu, None),) if hasattr(jnp, "float8_e5m3fnu") else ()),
    (jnp.float8_e8m0fnu, None),
    (jnp.float4_e2m1fn, None),
    (jnp.int8, jnp.int8),
    (jnp.uint8, jnp.int8),
    (jnp.int4, jnp.int8),
    (jnp.uint4, jnp.int8),
    (jnp.int16, None),
    (jnp.uint16, None),
    (jnp.int32, None),
    (jnp.uint32, None),
)

_V7_V8_EXPECTED: _ExpectedDtypePairs = (
    (jnp.float8_e4m3fn, jnp.float8_e4m3fn),
    (jnp.float8_e4m3b11fnuz, None),
    (jnp.float8_e5m2, jnp.float8_e4m3fn),
    (jnp.float8_e4m3fnuz, None),
    (jnp.float8_e5m2fnuz, None),
    (jnp.float8_e3m4, None),
    *(((jnp.float8_e5m3fnu, None),) if hasattr(jnp, "float8_e5m3fnu") else ()),
    (jnp.float8_e8m0fnu, None),
    (jnp.float4_e2m1fn, jnp.float8_e4m3fn),
    (jnp.int8, None),
    (jnp.uint8, None),
    (jnp.int4, jnp.float8_e4m3fn),
    (jnp.uint4, jnp.float8_e4m3fn),
    (jnp.int16, None),
    (jnp.uint16, None),
    (jnp.int32, None),
    (jnp.uint32, None),
)

if hasattr(jnp, "float8_e5m3fnu"):
  _FITS_IN_FLOAT8_E5M3FNU_CASES = (
      (
          "signed_int4_below_unsigned_fp8_min",
          jnp.int4,
          jnp.float8_e5m3fnu,
          False,
      ),
      ("uint4_in_unsigned_fp8", jnp.uint4, jnp.float8_e5m3fnu, True),
      (
          "fp4_below_unsigned_fp8_min",
          jnp.float4_e2m1fn,
          jnp.float8_e5m3fnu,
          False,
      ),
  )
else:
  _FITS_IN_FLOAT8_E5M3FNU_CASES = ()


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
      ("int4_in_fp8_e4m3fn", jnp.int4, jnp.float8_e4m3fn, True),
      ("uint4_in_fp8_e4m3fn", jnp.uint4, jnp.float8_e4m3fn, True),
      ("int4_in_fp8_fnuz", jnp.int4, jnp.float8_e4m3b11fnuz, True),
      ("uint4_in_fp8_fnuz", jnp.uint4, jnp.float8_e4m3b11fnuz, True),
      ("int4_in_fp8_e5m2", jnp.int4, jnp.float8_e5m2, True),
      ("uint4_not_in_fp8_e5m2", jnp.uint4, jnp.float8_e5m2, False),
      ("int8_not_in_fp8_e4m3fn", jnp.int8, jnp.float8_e4m3fn, False),
      ("uint8_not_in_fp8_e4m3fn", jnp.uint8, jnp.float8_e4m3fn, False),
      ("int16_not_in_fp8_e4m3fn", jnp.int16, jnp.float8_e4m3fn, False),
      ("int32_not_in_fp8_e4m3fn", jnp.int32, jnp.float8_e4m3fn, False),
      ("int8_not_in_fp8_fnuz", jnp.int8, jnp.float8_e4m3b11fnuz, False),
      ("int2_below_e8m0_min", jnp.int2, jnp.float8_e8m0fnu, False),
      ("uint2_not_in_e8m0", jnp.uint2, jnp.float8_e8m0fnu, False),
      ("int4_in_int8", jnp.int4, jnp.int8, True),
      ("uint4_in_int8", jnp.uint4, jnp.int8, True),
      ("int8_in_int8", jnp.int8, jnp.int8, True),
      ("uint8_not_in_int8", jnp.uint8, jnp.int8, False),
      ("int16_not_in_int8", jnp.int16, jnp.int8, False),
      ("int4_not_in_uint8", jnp.int4, jnp.uint8, False),
      ("uint4_in_uint8", jnp.uint4, jnp.uint8, True),
      ("fp4_not_in_int8", jnp.float4_e2m1fn, jnp.int8, False),
      ("fp8_e4m3fn_not_in_int8", jnp.float8_e4m3fn, jnp.int8, False),
      ("fp8_fnuz_not_in_int8", jnp.float8_e4m3b11fnuz, jnp.int8, False),
      ("fp4_in_fp8_e4m3fn", jnp.float4_e2m1fn, jnp.float8_e4m3fn, True),
      ("fp4_in_fp8_e5m2", jnp.float4_e2m1fn, jnp.float8_e5m2, True),
      *_FITS_IN_FLOAT8_E5M3FNU_CASES,
      (
          "fp8_e4m3fn_not_in_fnuz",
          jnp.float8_e4m3fn,
          jnp.float8_e4m3b11fnuz,
          False,
      ),
      (
          "fp8_fnuz_not_in_e4m3fn",
          jnp.float8_e4m3b11fnuz,
          jnp.float8_e4m3fn,
          False,
      ),
      ("fp8_e4m3fn_not_in_e5m2", jnp.float8_e4m3fn, jnp.float8_e5m2, False),
      ("fp8_e5m2_in_e5m2", jnp.float8_e5m2, jnp.float8_e5m2, True),
  )
  def test_fits_in(
      self,
      src: jax.typing.DTypeLike,
      dst: jax.typing.DTypeLike,
      expected: bool,
  ):
    self.assertEqual(
        extended_tpu_info.fits_in(jnp.dtype(src), jnp.dtype(dst)), expected
    )

  @parameterized.named_parameters(
      ("v2", pltpu.ChipVersion.TPU_V2, _PRE_V5_EXPECTED),
      ("v3", pltpu.ChipVersion.TPU_V3, _PRE_V5_EXPECTED),
      ("v4i", pltpu.ChipVersion.TPU_V4I, _PRE_V5_EXPECTED),
      ("v4", pltpu.ChipVersion.TPU_V4, _PRE_V5_EXPECTED),
      ("v5e", pltpu.ChipVersion.TPU_V5E, _V5_V6_EXPECTED),
      ("v5p", pltpu.ChipVersion.TPU_V5P, _V5_V6_EXPECTED),
      ("v6e", pltpu.ChipVersion.TPU_V6E, _V5_V6_EXPECTED),
      ("tpu_7", pltpu.ChipVersion.TPU_7, _V7_V8_EXPECTED),
      ("tpu_7x", pltpu.ChipVersion.TPU_7X, _V7_V8_EXPECTED),
      ("tpu_8i", pltpu.ChipVersion.TPU_8I, _V7_V8_EXPECTED),
      ("tpu_8t", pltpu.ChipVersion.TPU_8T, _V7_V8_EXPECTED),
  )
  def test_preferred_quantized_matmul_dtype(
      self,
      chip: pltpu.ChipVersion,
      expected_by_dtype: _ExpectedDtypePairs,
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    for w_dtype, expected in expected_by_dtype:
      expected_dtype = None if expected is None else jnp.dtype(expected)
      with self.subTest(w_dtype=jnp.dtype(w_dtype).name):
        self.assertEqual(
            info.preferred_quantized_matmul_dtype(w_dtype), expected_dtype
        )

  def test_preferred_quantized_matmul_dtype_e5m2_only_chip(self):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)
    with mock.patch.object(
        extended_tpu_info.ExtendedTpuInfo,
        "is_matmul_supported",
        autospec=True,
        side_effect=lambda _self, lhs, rhs: (
            jnp.dtype(lhs) == jnp.float8_e5m2
            and jnp.dtype(rhs) == jnp.float8_e5m2
        ),
    ):
      self.assertEqual(
          info.preferred_quantized_matmul_dtype(jnp.float8_e5m2),
          jnp.dtype(jnp.float8_e5m2),
      )
      self.assertEqual(
          info.preferred_quantized_matmul_dtype(jnp.float4_e2m1fn),
          jnp.dtype(jnp.float8_e5m2),
      )
      self.assertEqual(
          info.preferred_quantized_matmul_dtype(jnp.int4),
          jnp.dtype(jnp.float8_e5m2),
      )
      self.assertIsNone(info.preferred_quantized_matmul_dtype(jnp.uint4))
      self.assertIsNone(
          info.preferred_quantized_matmul_dtype(jnp.float8_e4m3fn)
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
          lambda t: t.fp8_ops_per_second,
      ),
      (
          "tpu_8t_fp8_int4",
          pltpu.ChipVersion.TPU_8T,
          jnp.float8_e4m3fn,
          jnp.int4,
          lambda t: t.fp8_ops_per_second,
      ),
      (
          "tpu_8t_fp4_fp4",
          pltpu.ChipVersion.TPU_8T,
          jnp.float4_e2m1fn,
          jnp.float4_e2m1fn,
          lambda t: t.int4_ops_per_second,
      ),
      (
          "tpu_v6e_fp4_fp4_falls_back_from_int4",
          pltpu.ChipVersion.TPU_V6E,
          jnp.float4_e2m1fn,
          jnp.float4_e2m1fn,
          lambda t: t.bf16_ops_per_second,
      ),
      (
          "tpu_v5p_fp4_fp4_falls_back_to_bf16",
          pltpu.ChipVersion.TPU_V5P,
          jnp.float4_e2m1fn,
          jnp.float4_e2m1fn,
          lambda t: t.bf16_ops_per_second,
      ),
      (
          "tpu_v5p_int8_int8",
          pltpu.ChipVersion.TPU_V5P,
          jnp.int8,
          jnp.int8,
          lambda t: t.int8_ops_per_second,
      ),
      (
          "tpu_v5p_fp8_falls_back_to_bf16",
          pltpu.ChipVersion.TPU_V5P,
          jnp.float8_e4m3fn,
          jnp.float8_e4m3fn,
          lambda t: t.bf16_ops_per_second,
      ),
      (
          "tpu_7x_bf16_fp8",
          pltpu.ChipVersion.TPU_7X,
          jnp.bfloat16,
          jnp.float8_e4m3fn,
          lambda t: t.bf16_ops_per_second,
      ),
      (
          "tpu_7x_fp4_fp4_uses_fp8_rate",
          pltpu.ChipVersion.TPU_7X,
          jnp.float4_e2m1fn,
          jnp.float4_e2m1fn,
          lambda t: t.fp8_ops_per_second,
      ),
      (
          "tpu_7x_f32_falls_back_to_bf16",
          pltpu.ChipVersion.TPU_7X,
          jnp.float32,
          jnp.float32,
          lambda t: t.bf16_ops_per_second,
      ),
      (
          "tpu_8t_int4_int4",
          pltpu.ChipVersion.TPU_8T,
          jnp.int4,
          jnp.int4,
          lambda t: t.int4_ops_per_second,
      ),
      (
          "tpu_8i_int4_falls_back_to_bf16",
          pltpu.ChipVersion.TPU_8I,
          jnp.int4,
          jnp.int4,
          lambda t: t.bf16_ops_per_second,
      ),
  )
  def test_mxu_ops_per_second(
      self,
      chip: pltpu.ChipVersion,
      lhs_dtype: jax.typing.DTypeLike,
      rhs_dtype: jax.typing.DTypeLike,
      expected_rate: Callable[[pltpu.TpuInfo], int],
  ):
    info = extended_tpu_info.ExtendedTpuInfo.from_chip(chip)
    self.assertEqual(
        info.mem_bw_bytes_per_second(),
        info.tpu_info.mem_bw_bytes_per_second,
    )
    expected = expected_rate(info.tpu_info)
    self.assertGreater(expected, 0)
    self.assertEqual(
        info.mxu_ops_per_second(lhs_dtype, rhs_dtype),
        expected,
    )

  def test_megacore_rates_stay_per_core(self):
    info_1c = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_V5P, num_cores=1
    )
    info_2c = extended_tpu_info.ExtendedTpuInfo.from_chip(
        pltpu.ChipVersion.TPU_V5P, num_cores=2
    )
    self.assertEqual(info_2c.num_cores, 2)
    self.assertEqual(
        info_2c.mem_bw_bytes_per_second(), info_1c.mem_bw_bytes_per_second()
    )
    self.assertEqual(
        info_2c.mxu_ops_per_second(jnp.int8, jnp.int8),
        info_1c.mxu_ops_per_second(jnp.int8, jnp.int8),
    )


if __name__ == "__main__":
  absltest.main()
