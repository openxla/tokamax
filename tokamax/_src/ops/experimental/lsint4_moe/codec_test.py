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
"""Unit tests for the 4.50-bpw LSINT4 codec and packer."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.lsint4_moe import codec


class Lsint4CodecTest(parameterized.TestCase):

  def test_validate_offset_lut_bounds(self):
    self.assertEqual(codec.validate_offset_lut(None), codec.DEFAULT_OFFSET_LUT)
    custom = tuple(range(0, 48, 3))
    self.assertEqual(codec.validate_offset_lut(custom), custom)
    with self.assertRaisesRegex(ValueError, "length 16"):
      codec.validate_offset_lut([0] * 15)
    with self.assertRaisesRegex(ValueError, "Unsafe offset_lut"):
      codec.validate_offset_lut([0] * 15 + [48])
    with self.assertRaisesRegex(ValueError, "Unsafe offset_lut"):
      codec.validate_offset_lut([-1] + [0] * 15)

  def test_build_offset_lut_vmem_static_vs_dynamic(self):
    custom = (0, 5, 13, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30, 38)
    lut_static = np.asarray(codec.build_offset_lut_vmem(custom))
    lut_dynamic = np.asarray(
        jax.jit(codec.build_offset_lut_vmem)(jnp.asarray(custom, jnp.int32))
    )
    self.assertEqual(lut_static.shape, (32, 128))
    np.testing.assert_array_equal(lut_dynamic, lut_static)
    # Rows 0:16 carry d[0..15]; rows 16:32 carry fixed signed half-int FP8 bytes.
    np.testing.assert_array_equal(lut_dynamic[:16, 0], np.asarray(custom))
    expected_c = np.asarray(codec.HALF_INT_U4_F8_BYTES_U8, dtype=np.uint8).view(
        np.int8
    )
    np.testing.assert_array_equal(lut_dynamic[16:, 0], expected_c)

  @parameterized.parameters(
      (None, False),
      ((0, 5, 13, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30, 38), True),
  )
  def test_pack_and_dynamic_decode_roundtrip(self, offset_lut, gate_up):
    rng = np.random.default_rng(17)
    e_cnt, k_dim, n_dim = 2, 512, 1024 if gate_up else 512
    w_f32 = rng.standard_normal((e_cnt, k_dim, n_dim), dtype=np.float32) * 0.05
    s_k = rng.uniform(0.5, 2.0, size=(k_dim,)).astype(np.float32)
    enc = codec.encode_lsint4_weights_np(
        w_f32,
        s_k=s_k,
        permute_n_for_down_group=codec.GROUP_SIZE if gate_up else None,
        offset_lut=offset_lut,
    )
    packed = codec.pack_lsint4_weights_u32_np(enc)
    lut_arr = jnp.asarray(
        codec.validate_offset_lut(offset_lut), dtype=jnp.int32
    )
    decoded_f8 = codec.decode_packed_lsint4_jax(
        jnp.asarray(packed),
        k_dim,
        n_dim,
        lut_arr,
        unpermute_gate_up_cols=gate_up,
    )
    np.testing.assert_allclose(
        np.asarray(decoded_f8, dtype=np.float32),
        enc.w_mxu_f32,
        rtol=0.0,
        atol=0.0,
    )


if __name__ == "__main__":
  absltest.main()
