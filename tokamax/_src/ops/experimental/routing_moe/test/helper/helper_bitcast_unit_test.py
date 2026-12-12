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
"""Unit tests for the bit-exact Pallas bitcast kernel on CPU and TPU."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_bitcast

jax.config.parse_flags_with_absl()


class HelperBitcastUnitTest(parameterized.TestCase):

  @parameterized.parameters(
      (8, 2, 4, 128),
      (5, 3, 4, 128),
      (1, 1, 4, 128),
      (8, 2, 3, 4, 128),
      (8, 512),
      (5, 512),
      (3, 5),
      (1, 1),
      (0, 4, 128),
  )
  def test_all_u8_bit_patterns_roundtrip_fp8(self, *shape: int):
    size = int(np.prod(shape))
    raw = (
        (np.arange(size, dtype=np.uint32) % 256).astype(np.uint8).reshape(shape)
    )
    if size > 0:
      raw = raw.copy()
      raw.reshape(-1)[0] = 0xFF
      if size > 1:
        raw.reshape(-1)[1] = 0x7F
    u8_in = jnp.asarray(raw)

    @jax.jit
    def roundtrip(x):
      f8 = helper_bitcast.bitcast(x, jnp.float8_e4m3fn)
      return f8, helper_bitcast.bitcast(f8, jnp.uint8)

    f8, u8_out = roundtrip(u8_in)
    self.assertEqual(f8.dtype, jnp.float8_e4m3fn)
    self.assertEqual(f8.shape, shape)
    helper_assert.assert_bit_exact(f8, raw.view(np.dtype(jnp.float8_e4m3fn)))
    helper_assert.assert_bit_exact(u8_out, raw)

  @parameterized.parameters(
      (jnp.float32, jnp.float8_e4m3fn),
      (jnp.float32, jnp.uint32),
      (jnp.bfloat16, jnp.uint16),
      (jnp.float8_e4m3fn, jnp.int8),
      (jnp.float8_e5m2, jnp.uint8),
  )
  def test_cross_and_same_width_preserves_0xff_scale(
      self, src_dtype: jax.typing.DTypeLike, dst_dtype: jax.typing.DTypeLike
  ):
    src_dtype = jnp.dtype(src_dtype)
    dst_dtype = jnp.dtype(dst_dtype)
    # 3.49 / 448 in f32 contains a 0xFF byte (fp8 -NaN bit pattern).
    f32_scale = np.float32(3.49) / np.float32(448.0)
    self.assertIn(0xFF, np.array([f32_scale], dtype=np.float32).view(np.uint8))

    if src_dtype == jnp.float32:
      src = jnp.full((5, 2, 128), f32_scale, dtype=jnp.float32)
    else:
      raw = np.full((5, 2, 4, 128), 0xFF, dtype=np.uint8)
      src = jnp.asarray(raw.view(np.dtype(src_dtype)))

    @jax.jit
    def roundtrip(x):
      y = helper_bitcast.bitcast(x, dst_dtype)
      return y, helper_bitcast.bitcast(y, src_dtype)

    y, back = roundtrip(src)
    self.assertEqual(y.dtype, dst_dtype)
    helper_assert.assert_bit_exact(back, src)

  @parameterized.parameters((256,), ())
  def test_rank_below_2_raises(self, *shape: int):
    x = jnp.zeros(shape, dtype=jnp.uint8)
    with self.assertRaisesRegex(ValueError, "rank >= 2"):
      helper_bitcast.bitcast(x, jnp.float8_e4m3fn)

  @parameterized.parameters(True, False)
  def test_works_inside_shard_map(self, check_vma: bool):
    num_devices = min(4, jax.device_count())
    mesh = sharding.Mesh(np.array(jax.devices()[:num_devices]), ("ep",))
    raw = np.full((num_devices * 2, 2, 4, 128), 0xFF, dtype=np.uint8)
    x = jnp.asarray(raw)
    pspec = sharding.PartitionSpec("ep")

    @jax.jit
    def fn(arr):
      return jax.shard_map(
          lambda a: helper_bitcast.bitcast(
              helper_bitcast.bitcast(a, jnp.float8_e4m3fn), jnp.uint8
          ),
          mesh=mesh,
          in_specs=pspec,
          out_specs=pspec,
          check_vma=check_vma,
      )(arr)

    out = fn(x)
    helper_assert.assert_bit_exact(out, raw)

  def test_works_on_sharded_array_outside_shard_map(self):
    num_devices = min(4, jax.device_count())
    mesh = sharding.Mesh(np.array(jax.devices()[:num_devices]), ("ep",))
    named = sharding.NamedSharding(mesh, sharding.PartitionSpec("ep"))
    raw = np.full((num_devices * 2, 2, 4, 128), 0xFF, dtype=np.uint8)
    x = jax.device_put(jnp.asarray(raw), named)

    out_eager = helper_bitcast.bitcast(
        helper_bitcast.bitcast(x, jnp.float8_e4m3fn), jnp.uint8
    )
    self.assertEqual(out_eager.sharding, named)
    helper_assert.assert_bit_exact(out_eager, raw)

    bf16 = jax.device_put(jnp.ones((num_devices * 2, 128), jnp.bfloat16), named)
    out_bf16 = helper_bitcast.bitcast(
        helper_bitcast.bitcast(bf16, jnp.uint16), jnp.bfloat16
    )
    self.assertEqual(out_bf16.sharding, named)
    helper_assert.assert_bit_exact(out_bf16, bf16)

  def test_zero_sized_preserves_sharding_and_vma(self):
    num_devices = min(4, jax.device_count())
    mesh = sharding.Mesh(np.array(jax.devices()[:num_devices]), ("ep",))
    pspec = sharding.PartitionSpec("ep")
    named = sharding.NamedSharding(mesh, pspec)
    x = jax.device_put(jnp.zeros((num_devices, 0, 4), dtype=jnp.uint8), named)

    out_sharded = helper_bitcast.bitcast(x, jnp.float8_e4m3fn)
    self.assertEqual(out_sharded.devices(), x.devices())
    self.assertEqual(out_sharded.shape, x.shape)
    self.assertEqual(out_sharded.dtype, jnp.float8_e4m3fn)

    out_vma = jax.jit(
        jax.shard_map(
            lambda a: helper_bitcast.bitcast(a, jnp.float8_e4m3fn),
            mesh=mesh,
            in_specs=pspec,
            out_specs=pspec,
            check_vma=True,
        ),
        out_shardings=named,
    )(x)
    self.assertEqual(out_vma.sharding, named)
    self.assertEqual(out_vma.dtype, jnp.float8_e4m3fn)


if __name__ == "__main__":
  jax.config.update("jax_num_cpu_devices", 4)
  absltest.main()
