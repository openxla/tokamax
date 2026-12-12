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
"""Unit tests for `vmem_utils` shape padding, key bijections, and shifts."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.sorting import vmem_utils


class VmemUtilsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("n1_nonpow2", 1, False, (8, 128), True, False),
      ("n37_nonpow2", 37, False, (8, 128), True, False),
      ("n128_nonpow2", 128, False, (8, 128), True, False),
      ("n129_nonpow2", 129, False, (8, 128), False, True),
      ("n2230_nonpow2", 2230, False, (24, 128), False, True),
      ("n2230_pow2", 2230, True, (32, 128), False, True),
  )
  def test_pad_and_unpad_1d_shapes(
      self,
      n: int,
      pow2_blocks: bool,
      expected_2d_shape: tuple[int, int],
      expected_single_row: bool,
      expected_global: bool,
  ):
    x = jnp.arange(n, dtype=jnp.int32)
    padded = vmem_utils.pad_to_vmem_2d(x, -1, pow2_blocks=pow2_blocks)
    self.assertEqual(padded.x_2d.shape, expected_2d_shape)
    self.assertEqual(padded.is_single_row_128, expected_single_row)
    self.assertEqual(padded.is_global_sort, expected_global)
    restored = vmem_utils.unpad_from_vmem_2d(padded.x_2d, padded)
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(x))

  def test_pad_and_unpad_8x128_rows(self):
    x = jnp.arange(1024, dtype=jnp.float32).reshape((8, 128))
    padded = vmem_utils.pad_to_vmem_2d(x, dimension=1)
    self.assertEqual(padded.x_2d.shape, (8, 128))
    self.assertFalse(padded.is_global_sort)
    self.assertFalse(padded.is_single_row_128)
    restored = vmem_utils.unpad_from_vmem_2d(padded.x_2d, padded)
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(x))

  @parameterized.parameters(False, True)
  def test_encode_decode_float32_monotonic_order_and_roundtrip(
      self, is_stable: bool
  ):
    neg_zero = jax.lax.bitcast_convert_type(jnp.uint32(0x80000000), jnp.float32)
    pos_nan = jax.lax.bitcast_convert_type(jnp.uint32(0x7FC00000), jnp.float32)
    neg_nan = jax.lax.bitcast_convert_type(jnp.uint32(0xFFC00000), jnp.float32)
    pad_val = vmem_utils.pad_value_for_dtype(jnp.float32)

    # Ordered sequence with interleaved +0.0 before -0.0 and -NaN before +NaN
    # to verify arrival-order preservation in stable mode.
    ordered_vals = jnp.stack([
        jnp.float32(-jnp.inf),
        jnp.float32(-1e30),
        jnp.float32(-1.0),
        jnp.float32(-1e-30),
        jnp.float32(0.0),
        neg_zero,
        jnp.float32(1e-30),
        jnp.float32(1.0),
        jnp.float32(1e30),
        jnp.float32(jnp.inf),
        neg_nan,
        pos_nan,
        pad_val,
    ])
    encoded = np.asarray(
        vmem_utils.encode_sortable_i32(
            ordered_vals, jnp.float32, is_stable=is_stable, base_elem_idx=100
        )
    )
    if is_stable:
      # Every adjacent pair must be strictly increasing in stable mode.
      np.testing.assert_array_less(encoded[:-1], encoded[1:])
    else:
      # Normal/inf values are strictly ordered, NaNs < PAD.
      self.assertLess(encoded[0], encoded[1])
      self.assertLess(encoded[3], min(encoded[4], encoded[5]))
      self.assertLess(max(encoded[4], encoded[5]), encoded[6])
      self.assertLess(encoded[9], encoded[10])
      self.assertEqual(encoded[10], encoded[11])
      self.assertLess(encoded[11], encoded[12])

    decoded = vmem_utils.decode_sortable_i32(
        jnp.asarray(encoded), jnp.float32, is_stable=is_stable
    )
    dec_bits = np.asarray(
        jax.lax.bitcast_convert_type(decoded[:-3], jnp.uint32)
    )
    exp_bits = np.asarray(
        jax.lax.bitcast_convert_type(ordered_vals[:-3], jnp.uint32)
    )
    np.testing.assert_array_equal(dec_bits, exp_bits)
    nan_bits = np.asarray(
        jax.lax.bitcast_convert_type(decoded[-3:-1], jnp.uint32)
    )
    if is_stable:
      np.testing.assert_array_equal(
          nan_bits, np.array([0xFFC00000, 0x7FC00000], dtype=np.uint32)
      )
    else:
      np.testing.assert_array_equal(
          np.isnan(np.asarray(decoded[-3:-1])), np.array([True, True])
      )

  def test_special_f32_detection_and_pad_guards(self):
    raw_u32 = jnp.array(
        [
            0xFF800000,  # -inf (fast)
            0x80000000,  # -0.0 (fast)
            0x00000000,  # +0.0 (fast)
            0x7FC00000,  # +NaN canonical (fast)
            0xFFC00000,  # -NaN canonical (fast)
            0x00000001,  # +subnormal (special)
            0x80400000,  # -subnormal (special)
            0x7FC00001,  # custom NaN (special)
            0x7FFFFFFF,  # PAD_I32 quiet NaN (special when valid)
            0x7FFFFFFF,  # tail pad (masked out)
        ],
        dtype=jnp.uint32,
    )
    x = jax.lax.bitcast_convert_type(raw_u32, jnp.float32)
    valid = jnp.arange(10) < 9
    special = np.asarray(vmem_utils.is_special_f32_stable_bits(x, valid))
    np.testing.assert_array_equal(
        special,
        np.array(
            [False, False, False, False, False, True, True, True, True, False]
        ),
    )

    keys = np.asarray(
        vmem_utils.to_signed_sortable_i32(x, jnp.float32, is_pad=~valid)
    )
    # Valid 0x7FFFFFFF NaN canonicalizes strictly below tail PAD_I32.
    self.assertLess(int(keys[8]), int(keys[9]))
    self.assertEqual(int(keys[9]), vmem_utils.PAD_I32)

    keys_no_pad = np.asarray(
        vmem_utils.to_signed_sortable_i32(x, jnp.float32, is_pad=False)
    )
    self.assertEqual(int(keys_no_pad[8]), int(keys_no_pad[9]))
    self.assertEqual(int(keys_no_pad[9]), 0x7FC00000)

    keys_all_pad = np.asarray(
        vmem_utils.to_signed_sortable_i32(x, jnp.float32, is_pad=True)
    )
    np.testing.assert_array_equal(
        keys_all_pad, np.full((10,), vmem_utils.PAD_I32, dtype=np.int32)
    )
    u32_all_pad = np.asarray(
        vmem_utils.to_sortable_u32_in_i32(x, jnp.float32, is_pad=True)
    )
    np.testing.assert_array_equal(
        u32_all_pad, np.full((10,), -1, dtype=np.int32)
    )

    # Exact fallback sort orders subnormals around ±0.0 and keeps NaN payloads.
    sorted_exact = vmem_utils.exact_fallback_sort(x[:9], is_stable=True)
    expected_u32 = np.array(
        [
            0xFF800000,  # -inf
            0x80400000,  # -subnormal
            0x80000000,  # -0.0 (arrived before +0.0)
            0x00000000,  # +0.0
            0x00000001,  # +subnormal
            0x7FC00000,  # +NaN
            0xFFC00000,  # -NaN
            0x7FC00001,  # +NaN payload
            0x7FFFFFFF,  # PAD_I32 NaN
        ],
        dtype=np.uint32,
    )
    np.testing.assert_array_equal(
        np.asarray(sorted_exact).view(np.uint32), expected_u32
    )

    bf16_u16_np = np.array(
        [0x7FFF, 0xFF81, 0x0001, 0x0000, 0x8000, 0x807F, 0xFF80, 0x7FC0],
        dtype=np.uint16,
    )
    bf16_x = jnp.asarray(bf16_u16_np.view(jnp.bfloat16))
    np.testing.assert_array_equal(
        np.asarray(vmem_utils.bf16_to_u16_bits(bf16_x)), bf16_u16_np
    )
    np.testing.assert_array_equal(
        np.asarray(vmem_utils.u16_to_bf16_bits(jnp.asarray(bf16_u16_np))).view(
            np.uint16
        ),
        bf16_u16_np,
    )
    bf16_rt = vmem_utils.f32_to_bf16_bits(vmem_utils.bf16_to_f32_bits(bf16_x))
    np.testing.assert_array_equal(
        np.asarray(bf16_rt).view(np.uint16), bf16_u16_np
    )
    bf16_sorted = vmem_utils.exact_fallback_sort(bf16_x, is_stable=True)
    np.testing.assert_array_equal(
        np.asarray(bf16_sorted).view(np.uint16),
        np.array(
            [0xFF80, 0x807F, 0x0000, 0x8000, 0x0001, 0x7FFF, 0xFF81, 0x7FC0],
            dtype=np.uint16,
        ),
    )
    # Multi-chunk streaming bf16 roundtrip (> 8192 elements, non-multiple) and
    # `jax.vmap` (`B=4`) over small, exact-page, and multi-block shapes.
    bf16_big_u16 = np.tile(bf16_u16_np, 1251)[:10_005]
    bf16_big = jnp.asarray(bf16_big_u16.view(jnp.bfloat16))
    bf16_big_rt = vmem_utils.f32_to_bf16_bits(
        vmem_utils.bf16_to_f32_bits(bf16_big)
    )
    np.testing.assert_array_equal(
        np.asarray(bf16_big_rt).view(np.uint16), bf16_big_u16
    )
    for n_vmap in (100, 1024, 10_005):
      batched_u16 = np.stack([
          np.roll(np.tile(bf16_u16_np, (n_vmap // 8) + 2)[:n_vmap], b)
          for b in range(4)
      ])
      # Construct on-device from `uint16` so host-to-device `bf16` transfer does
      # not flush subnormals on 2D inputs before the kernel runs.
      batched_bf16 = jax.jit(jax.vmap(vmem_utils.u16_to_bf16_bits))(
          jnp.asarray(batched_u16)
      )
      got_u16 = jax.jit(jax.vmap(vmem_utils.bf16_to_u16_bits))(batched_bf16)
      np.testing.assert_array_equal(np.asarray(got_u16), batched_u16)
      got_f32 = jax.jit(jax.vmap(vmem_utils.bf16_to_f32_bits))(batched_bf16)
      np.testing.assert_array_equal(
          np.asarray(got_f32).view(np.uint32),
          batched_u16.astype(np.uint32) << np.uint32(16),
      )
      got_rt = jax.jit(
          jax.vmap(
              lambda r: vmem_utils.f32_to_bf16_bits(
                  vmem_utils.bf16_to_f32_bits(r)
              )
          )
      )(batched_bf16)
      np.testing.assert_array_equal(
          np.asarray(vmem_utils.bf16_to_u16_bits(got_rt)), batched_u16
      )

    tile = jnp.zeros((32, 128), dtype=jnp.float32).at[17, 5].set(x[5])
    mask_8x128 = vmem_utils.special_f32_mask_8x128_i32(tile)
    self.assertEqual(mask_8x128.shape, (8, 128))
    self.assertTrue(bool(jnp.any(mask_8x128 != 0)))
    with self.assertRaisesRegex(ValueError, "expects shape"):
      vmem_utils.special_f32_mask_8x128_i32(jnp.zeros((4, 128), jnp.float32))
    with self.assertRaisesRegex(ValueError, "1D or \\(rows, 128\\)"):
      vmem_utils.encode_sortable_i32(
          jnp.zeros((4, 64), jnp.float32), jnp.float32, is_stable=True
      )

    bf16_pad = vmem_utils.pad_value_for_dtype(jnp.bfloat16)
    self.assertTrue(bool(jnp.isnan(bf16_pad)))
    if not jax.config.jax_enable_x64:
      with self.assertRaisesRegex(NotImplementedError, "without x64 enabled"):
        vmem_utils.pad_value_for_dtype(jnp.float64)
    with jax.enable_x64():
      self.assertTrue(
          bool(jnp.isnan(vmem_utils.pad_value_for_dtype(jnp.float64)))
      )
    for bad_dtype in (jnp.bool_, jnp.complex64):
      with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
        vmem_utils.pad_value_for_dtype(bad_dtype)
    for bad_dtype in (jnp.bfloat16, jnp.float16, jnp.uint32, jnp.bool_):
      with self.assertRaisesRegex(NotImplementedError, "Unsupported dtype"):
        vmem_utils.validate_vmem_sort_dtype(bad_dtype)

  def test_sortable_u32_in_i32_roundtrip(self):
    vals = jnp.array(
        [-jnp.inf, -3.5, -0.0, 0.0, 2.25, jnp.inf], dtype=jnp.float32
    )
    u32_in_i32 = vmem_utils.to_sortable_u32_in_i32(vals, jnp.float32)
    as_uint32 = np.asarray(u32_in_i32).view(np.uint32)
    np.testing.assert_array_equal(as_uint32, np.sort(as_uint32))
    restored = vmem_utils.from_sortable_u32_in_i32(u32_in_i32, jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(restored).view(np.uint32),
        np.asarray(vals).view(np.uint32),
    )

  @parameterized.parameters(0, 1, 7, 127, 128, 255, 513, 1023)
  def test_rotate_page_1024_matches_roll(self, shift: int):
    page = jnp.arange(1024, dtype=jnp.int32).reshape((8, 128))
    actual = vmem_utils.rotate_page_1024(page, shift)
    expected = jnp.roll(page.reshape(-1), shift).reshape((8, 128))
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

  def test_bcast_row_and_upper_triangular_prefix_sum(self):
    page = jnp.arange(1024, dtype=jnp.int32).reshape((8, 128))
    bcast = vmem_utils.bcast_row_8x128(page, 5)
    for r in range(8):
      np.testing.assert_array_equal(np.asarray(bcast[r]), np.asarray(page[5]))

    ones_row = jnp.ones((8, 128), dtype=jnp.bfloat16)
    prefix = jnp.dot(
        ones_row,
        vmem_utils.upper_triangular_128x128_bf16(),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    expected_row = np.arange(1, 129, dtype=np.int32)
    np.testing.assert_array_equal(np.asarray(prefix[0]), expected_row)

  def test_vpu_column_sum_128x128_matches_jnp_sum(self):
    mat = jax.random.randint(
        jax.random.PRNGKey(0),
        (128, 128),
        minval=-50,
        maxval=50,
        dtype=jnp.int32,
    )
    actual = vmem_utils.vpu_column_sum_128x128(mat)
    expected = jnp.sum(mat, axis=0)
    self.assertEqual(actual.shape, (8, 128))
    for r in range(8):
      np.testing.assert_array_equal(np.asarray(actual[r]), np.asarray(expected))

  @parameterized.named_parameters(
      ("1d_aligned", (128,), -1),
      ("1d_unaligned", (37,), 0),
      ("2d_aligned_axis1", (8, 128), 1),
      ("2d_unaligned_axis0", (3, 5), 0),
  )
  def test_select_vmem_or_exact_fallback(
      self, shape: tuple[int, ...], dimension: int
  ):
    x = jax.random.normal(jax.random.PRNGKey(7), shape, dtype=jnp.float32)
    sentinel = jnp.full_like(x, -999.0)
    zero_flag = jnp.zeros((8, 128), dtype=jnp.int32)
    nonzero_flag = zero_flag.at[3, 17].set(1)

    fn = jax.jit(
        lambda flag, arr, fast: vmem_utils.select_vmem_or_exact_fallback(
            flag, arr, fast, dimension=dimension
        )
    )
    fast_out = fn(zero_flag, x, sentinel)
    np.testing.assert_array_equal(np.asarray(fast_out), np.asarray(sentinel))

    fallback_out = fn(nonzero_flag, x, sentinel)
    expected = vmem_utils.exact_fallback_sort(
        x, dimension=dimension, is_stable=True
    )
    np.testing.assert_array_equal(
        np.asarray(fallback_out).view(np.uint32),
        np.asarray(expected).view(np.uint32),
    )

  @parameterized.parameters(True, False)
  def test_run_vmem_pallas_kernel_with_flag(self, output_in_vmem: bool):
    if jax.default_backend() != "tpu":
      self.skipTest("TPU-only Pallas VMEM kernel test.")

    def _copy_and_flag_kernel(in_ref, out_ref, flag_ref):
      vals = in_ref[...]
      out_ref[...] = vals
      flag_ref[...] = vmem_utils.special_f32_mask_8x128_i32(vals)

    x_2d = jnp.arange(1024, dtype=jnp.float32).reshape((8, 128))
    x_2d = x_2d.at[2, 5].set(
        jax.lax.bitcast_convert_type(jnp.int32(0x00000001), jnp.float32)
    )
    fn = jax.jit(
        lambda arr: vmem_utils.run_vmem_pallas_kernel_with_flag(
            arr,
            _copy_and_flag_kernel,
            name="test_copy_and_flag",
            output_in_vmem=output_in_vmem,
        )
    )
    compiled = fn.lower(x_2d).compile()
    hlo = compiled.as_text() or ""
    if output_in_vmem:
      self.assertRegex(
          hlo,
          r"\(f32\[8,128\]\{[^}]*S\([1-9]\d*\)\},"
          r"\s*s32\[8,128\]\{[^}]*S\([1-9]\d*\)\}\)\s+custom-call",
      )
    out_2d, flag = compiled(x_2d)
    np.testing.assert_array_equal(
        np.asarray(out_2d).view(np.uint32), np.asarray(x_2d).view(np.uint32)
    )
    self.assertTrue(bool(jnp.any(flag != jnp.int32(0))))


if __name__ == "__main__":
  absltest.main()
