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
"""Unit tests for input_pack against the XLA reference."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.pack import kernel
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_util
from tokamax._src.ops.experimental.routing_moe.test.pack import pack_test_lib

jax.config.parse_flags_with_absl()


class InputPackUnitTest(parameterized.TestCase):

  def setUp(self):
    helper_util.skip_unless_supported(self)
    super().setUp()

  @parameterized.product(
      batch_size=[16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096],
      dim_size=[1024, 4096],
      dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_input_pack_sweep_batch_size_and_dtype(
      self,
      batch_size: int,
      dim_size: int,
      dtype: jax.typing.DTypeLike,
  ):
    case = pack_test_lib.PackCase.make_case(
        batch_size, dim_size, dtype=dtype, seed=0
    )
    actual = kernel.input_pack(case.x)
    case.assert_close(actual)

  @parameterized.named_parameters(
      dict(
          testcase_name="custom_tile_size_128_bf16",
          batch_size=512,
          dim_size=2048,
          tile_size=128,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="custom_tile_size_128_f32",
          batch_size=512,
          dim_size=2048,
          tile_size=128,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="large_dim_12288_bf16",
          batch_size=512,
          dim_size=12288,
          tile_size=256,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="large_dim_12288_f32",
          batch_size=512,
          dim_size=12288,
          tile_size=256,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="large_batch_8192_bf16",
          batch_size=8192,
          dim_size=4096,
          tile_size=None,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="large_batch_8192_f32",
          batch_size=8192,
          dim_size=4096,
          tile_size=None,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="non_padded_vmem_stride_dim_256_bf16",
          batch_size=256,
          dim_size=256,
          tile_size=128,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="non_padded_vmem_stride_dim_256_f32",
          batch_size=256,
          dim_size=256,
          tile_size=128,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="remainder_tile_batch_768_tile_512_bf16",
          batch_size=768,
          dim_size=2048,
          tile_size=512,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="remainder_tile_batch_768_tile_512_f32",
          batch_size=768,
          dim_size=2048,
          tile_size=512,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="prime_sublanes_batch_496_auto_bf16",
          batch_size=496,
          dim_size=2048,
          tile_size=None,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="prime_sublanes_batch_496_auto_f32",
          batch_size=496,
          dim_size=2048,
          tile_size=None,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="non_sublane_aligned_batch_10_bf16",
          batch_size=10,
          dim_size=1024,
          tile_size=None,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="non_sublane_aligned_batch_10_f32",
          batch_size=10,
          dim_size=1024,
          tile_size=None,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="non_sublane_aligned_batch_500_bf16",
          batch_size=500,
          dim_size=2048,
          tile_size=256,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="non_sublane_aligned_batch_500_f32",
          batch_size=500,
          dim_size=2048,
          tile_size=256,
          dtype=jnp.float32,
      ),
      # Batches that are not a multiple of `tile_size`: the remaining rows go
      # through the in-kernel tail (no HBM pad/slice), including tails that
      # are not sublane-aligned and tail-only batches.
      dict(
          testcase_name="tail_aligned_1_tile_bf16",
          batch_size=272,
          dim_size=2048,
          tile_size=256,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="tail_aligned_1_tile_f32",
          batch_size=264,
          dim_size=2048,
          tile_size=256,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="tail_aligned_2_tiles_bf16",
          batch_size=528,
          dim_size=2048,
          tile_size=256,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="tail_aligned_4_tiles_f32",
          batch_size=1000,
          dim_size=1024,
          tile_size=224,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="tail_aligned_large_remainder_bf16",
          batch_size=1008,
          dim_size=4096,
          tile_size=256,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="tail_unaligned_3_tiles_bf16",
          batch_size=777,
          dim_size=2048,
          tile_size=256,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="tail_unaligned_3_tiles_f32",
          batch_size=777,
          dim_size=2048,
          tile_size=256,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="tail_unaligned_1_row_bf16",
          batch_size=257,
          dim_size=1024,
          tile_size=128,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="tail_only_batch_3_bf16",
          batch_size=3,
          dim_size=1024,
          tile_size=None,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="tail_only_batch_5_f32",
          batch_size=5,
          dim_size=1024,
          tile_size=None,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="non_pow2_dim_768_bf16",
          batch_size=333,
          dim_size=768,
          tile_size=None,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="non_pow2_dim_1536_f32",
          batch_size=257,
          dim_size=1536,
          tile_size=128,
          dtype=jnp.float32,
      ),
  )
  def test_input_pack_edge_shapes(
      self,
      batch_size: int,
      dim_size: int,
      tile_size: int | None,
      dtype: jax.typing.DTypeLike,
  ):
    case = pack_test_lib.PackCase.make_case(
        batch_size, dim_size, dtype=dtype, seed=1
    )
    actual = kernel.input_pack(
        case.x, plan=pack_plan.InputPackPlan(tile_rows=tile_size)
    )
    case.assert_close(actual)

  @parameterized.product(
      batch_size=[128, 768],
      dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_input_pack_repeated_calls_leave_semaphores_clean(
      self, batch_size: int, dtype: jax.typing.DTypeLike
  ):
    case = pack_test_lib.PackCase.make_case(
        batch_size, 2048, dtype=dtype, seed=7
    )
    for _ in range(2):
      actual = kernel.input_pack(
          case.x, plan=pack_plan.InputPackPlan(tile_rows=256)
      )
      case.assert_close(actual)

  @parameterized.product(
      batch_size=[1, 3, 5, 7, 17, 32, 100, 257, 512, 1000, 1024, 4128],
      dim_size=[512, 2048],
      tile_size=[None, 128],
      dtype=[jnp.int8, jnp.float8_e4m3fn],
  )
  def test_input_pack_8bit_shapes(
      self,
      batch_size: int,
      dim_size: int,
      tile_size: int | None,
      dtype: jax.typing.DTypeLike,
  ):
    # 8-bit inputs may get a 32-row large 2nd-minor HBM tiling when the batch
    # is a multiple of 32, and an 8-row (or smaller) tiling otherwise.
    case = pack_test_lib.PackCase.make_case(
        batch_size, dim_size, dtype=dtype, seed=11
    )
    actual = kernel.input_pack(
        case.x, plan=pack_plan.InputPackPlan(tile_rows=tile_size)
    )
    case.assert_close(actual)

  @parameterized.product(
      batch_size=[8, 16, 32, 64],
      dim_size=[1536, 2048],
      block_size=[128, 256, 512, 1024, 2048],
  )
  def test_input_pack_quantized_block_out(
      self, batch_size: int, dim_size: int, block_size: int
  ):
    out_format = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=block_size),
    )
    case = pack_test_lib.PackCase.make_case(
        batch_size, dim_size, dtype=jnp.bfloat16, out_format=out_format, seed=11
    )

    actual = kernel.input_pack(case.x, out_format)

    num_blocks = (dim_size + block_size - 1) // block_size
    expected_scale_chunks = (num_blocks + 127) // 128
    self.assertEqual(actual.spec.num_scale_chunks, expected_scale_chunks)
    case.assert_close(actual)

  def test_input_pack_quantized_multi_scale_chunks(self):
    # 16896 / 128 = 132 blocks, spanning 2 trailing scale chunks.
    out_format = out_format_lib.ActivationFormat(
        dtype=jnp.float8_e4m3fn,
        quant=out_format_lib.Subchannel(block_size=128),
    )
    case = pack_test_lib.PackCase.make_case(
        32, 16896, dtype=jnp.bfloat16, out_format=out_format, seed=13
    )

    actual = kernel.input_pack(case.x, out_format)

    self.assertEqual(actual.spec.num_scale_chunks, 2)
    case.assert_close(actual)

  @parameterized.product(
      batch_size=[8, 16, 32, 64],
      dim_size=[512, 2048],
  )
  def test_input_pack_quantized_out(self, batch_size: int, dim_size: int):
    case = pack_test_lib.PackCase.make_case(
        batch_size,
        dim_size,
        dtype=jnp.bfloat16,
        out_format=pack_test_lib.QUANT_OUT_FORMAT,
        seed=11,
    )
    actual = kernel.input_pack(case.x, pack_test_lib.QUANT_OUT_FORMAT)
    case.assert_close(actual)

  @parameterized.product(
      batch_size=[5, 100, 257, 1000],
      tile_size=[None, 64],
      dtype=[jnp.bfloat16, jnp.float32],
  )
  def test_input_pack_quantized_out_edge_shapes(
      self,
      batch_size: int,
      tile_size: int | None,
      dtype: jax.typing.DTypeLike,
  ):
    # Ragged and multi-tile batches, plus an all-zero row whose scale is 0.
    x = pack_test_lib.random_input(
        jax.random.key(11), (batch_size, 1024), dtype
    )
    x = x.at[batch_size // 2].set(0)
    # A float32 row maximum of 3.49 gives a scale with a 0xFF byte, which is
    # the fp8 NaN bit pattern.
    x = x.at[1].multiply(0.5).at[1, 0].set(3.49)
    case = pack_test_lib.PackCase(
        x=x, out_format=pack_test_lib.QUANT_OUT_FORMAT
    )

    actual = kernel.input_pack(
        case.x,
        pack_test_lib.QUANT_OUT_FORMAT,
        plan=pack_plan.InputPackPlan(tile_rows=tile_size),
    )

    case.assert_close(actual)


if __name__ == "__main__":
  absltest.main()
