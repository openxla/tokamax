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
"""Unit tests for RoutingSortSpec."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


class RoutingSortSpecTest(parameterized.TestCase):

  def test_create_valid(self):
    spec = spec_lib.RoutingSortSpec.create(
        num_rows=1024, num_experts=512, in_dtype=jnp.int32
    )
    self.assertEqual(spec.num_rows, 1024)
    self.assertEqual(spec.num_experts, 512)
    self.assertEqual(spec.in_dtype, jnp.dtype(jnp.int32))
    self.assertTrue(spec.need_row_group)
    self.assertEqual(spec.pos_bits, 10)
    self.assertTrue(spec.can_pack_key_pos())

  def test_create_coerces_dtype_and_need_row_group(self):
    spec = spec_lib.RoutingSortSpec.create(
        num_rows=0, num_experts=0, in_dtype=jnp.uint16, need_row_group=False
    )
    self.assertEqual(spec.in_dtype, jnp.dtype(jnp.uint16))
    self.assertFalse(spec.need_row_group)
    self.assertEqual(spec.pos_bits, 1)

  @parameterized.named_parameters(
      ("zero", 0, 1),
      ("one", 1, 1),
      ("two", 2, 1),
      ("three", 3, 2),
      ("1024", 1024, 10),
      ("1025", 1025, 11),
      ("16384", 16384, 14),
  )
  def test_pos_bits(self, num_rows: int, expected: int):
    spec = spec_lib.RoutingSortSpec.create(
        num_rows=num_rows, num_experts=8, in_dtype=jnp.int32
    )
    self.assertEqual(spec.pos_bits, expected)

  def test_can_pack_key_pos_bounds(self):
    # pos_bits = 10 -> max_packed = ((E + 2) << 10) - 1 < 0x7FFFFFFF = 2^31 - 1
    # holds iff E + 2 < 2^21 = 2_097_152 -> E <= 2_097_149.
    spec_ok = spec_lib.RoutingSortSpec.create(
        num_rows=1024, num_experts=2_097_149, in_dtype=jnp.int32
    )
    spec_overflow = spec_lib.RoutingSortSpec.create(
        num_rows=1024, num_experts=2_097_150, in_dtype=jnp.int32
    )
    self.assertTrue(spec_ok.can_pack_key_pos())
    self.assertFalse(spec_overflow.can_pack_key_pos())
    self.assertFalse(spec_ok.can_pack_key_pos(padded_rows=1025))
    self.assertFalse(spec_ok.can_pack_key_pos(padded_rows=2048))

  @parameterized.named_parameters(
      ("negative_rows", -1, 8, jnp.int32, "num_rows must be non-negative"),
      ("float_dtype", 8, 8, jnp.float32, "integer topk_indices_flat"),
      ("bool_dtype", 8, 8, jnp.bool_, "integer topk_indices_flat"),
      ("negative_experts", 8, -1, jnp.int32, "0 <= num_experts"),
      ("experts_above_i32_max", 8, 1 << 31, jnp.int32, "0 <= num_experts"),
  )
  def test_invalid_spec_raises(
      self,
      num_rows: int,
      num_experts: int,
      dtype: jax.typing.DTypeLike,
      pattern: str,
  ):
    with self.assertRaisesRegex(ValueError, pattern):
      spec_lib.RoutingSortSpec.create(
          num_rows=num_rows, num_experts=num_experts, in_dtype=dtype
      )


if __name__ == "__main__":
  absltest.main()
