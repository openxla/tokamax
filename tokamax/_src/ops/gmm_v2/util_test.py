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
"""CPU unit tests for gmm_v2 block-scaled utilities and LHS scale layouts."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.gmm_v2 import util as gmm_util

jax.config.parse_flags_with_absl()


class GmmV2UtilTest(parameterized.TestCase):

  def test_resolve_block_scaled_lhs_dtype(self):
    # Plain bf16 + FP8 -> FP8.
    self.assertEqual(
        gmm_util.resolve_block_scaled_lhs_dtype(
            jnp.bfloat16, jnp.float8_e4m3fn, None
        ),
        jnp.dtype(jnp.float8_e4m3fn),
    )
    self.assertEqual(
        gmm_util.resolve_block_scaled_lhs_dtype(
            jnp.bfloat16, jnp.float8_e5m2, None
        ),
        jnp.dtype(jnp.float8_e5m2),
    )
    # Plain bf16 + FP4 defaults to FP8 (W4A8), not FP4 (W4A4).
    self.assertEqual(
        gmm_util.resolve_block_scaled_lhs_dtype(
            jnp.bfloat16, jnp.float4_e2m1fn, None
        ),
        jnp.dtype(jnp.float8_e4m3fn),
    )
    # Explicit lhs_quant_dtype=FP4 selects W4A4.
    self.assertEqual(
        gmm_util.resolve_block_scaled_lhs_dtype(
            jnp.bfloat16, jnp.float4_e2m1fn, jnp.float4_e2m1fn
        ),
        jnp.dtype(jnp.float4_e2m1fn),
    )
    # Pre-quantized LHS keeps its own dtype.
    self.assertEqual(
        gmm_util.resolve_block_scaled_lhs_dtype(
            jnp.float4_e2m1fn, jnp.float4_e2m1fn, None
        ),
        jnp.dtype(jnp.float4_e2m1fn),
    )

  def test_make_lhs_scale_layout_requires_explicit_block_scaled_flag(self):
    e8m0_scale = jax.lax.bitcast_convert_type(
        jnp.full((64, 128), 127, dtype=jnp.uint8), jnp.float8_e8m0fnu
    )
    # Without use_block_scaled_matmul=True, e8m0 scale is not routed to
    # BlockScaledLhsScale.
    self.assertIsInstance(
        gmm_util.make_lhs_scale_layout(e8m0_scale, use_block_scaled_matmul=False),
        gmm_util.PerRowLhsScale,
    )
    self.assertIsInstance(
        gmm_util.make_lhs_scale_layout(e8m0_scale, use_block_scaled_matmul=True),
        gmm_util.BlockScaledLhsScale,
    )

  def test_block_scaled_lhs_scale_reshape_matches_sublane_multiple(self):
    layout = gmm_util.BlockScaledLhsScale(
        quant_dtype=jnp.dtype(jnp.float8_e4m3fn)
    )
    scale = jax.lax.bitcast_convert_type(
        jnp.full((128, 128), 127, dtype=jnp.uint8), jnp.float8_e8m0fnu
    )
    with (
        mock.patch.object(block_scaled, "packed_lhs_scale_m_group", return_value=512),
        mock.patch.object(block_scaled, "lhs_scale_vreg_rows", return_value=64),
    ):
      # size_lhs_sublane <= m_group -> 64 rows per block.
      r512 = layout.reshape_hbm(scale, 512)
      assert r512 is not None
      self.assertEqual(r512.shape, (2, 64, 128))
      r128 = layout.reshape_hbm(scale, 128)
      assert r128 is not None
      self.assertEqual(r128.shape, (2, 64, 128))
      # size_lhs_sublane = 2 * m_group -> 128 rows per block.
      r1024 = layout.reshape_hbm(scale, 1024)
      assert r1024 is not None
      self.assertEqual(r1024.shape, (1, 128, 128))
      # Non-multiple > m_group raises ValueError.
      with self.assertRaisesRegex(ValueError, "multiple of 512"):
        layout.reshape_hbm(scale, 768)

  def test_pad_e8m0_axis(self):
    scale = jax.lax.bitcast_convert_type(
        jnp.full((2, 8, 128), 125, dtype=jnp.uint8), jnp.float8_e8m0fnu
    )
    padded = gmm_util.pad_e8m0_axis(scale, axis=1, target_size=16)
    self.assertEqual(padded.shape, (2, 16, 128))
    u8 = jax.lax.bitcast_convert_type(padded, jnp.uint8)
    self.assertTrue(jnp.all(u8[:, :8, :] == 125))
    self.assertTrue(jnp.all(u8[:, 8:, :] == 127))


if __name__ == "__main__":
  absltest.main()
