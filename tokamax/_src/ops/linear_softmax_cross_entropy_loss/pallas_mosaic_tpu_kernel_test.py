# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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

import dataclasses
import math
from typing import Any, Literal
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import numerics
from tokamax._src.ops.linear_softmax_cross_entropy_loss import pallas_mosaic_tpu
from tokamax._src.ops.linear_softmax_cross_entropy_loss import pallas_mosaic_tpu_kernel as kernel
from tokamax._src.ops.linear_softmax_cross_entropy_loss import reference


def setUpModule() -> None:
  # Initialize the default backend so that every test shard touches the
  # accelerator, including shards that only run host-side heuristic test cases.
  jax.devices()


class FlashLcePallasMosaicTpuKernelTest(parameterized.TestCase):

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  def _assert_allclose(self, actual, expected, atol=1e-4, rtol=1e-4, name=""):
    """Asserts that two arrays are close, printing detailed diagnostic info on failure."""
    abs_err = jnp.abs(actual - expected)
    max_abs_err = float(jnp.max(abs_err))
    max_rel_err = float(jnp.max(abs_err / (jnp.abs(expected) + 1e-7)))
    mismatched = abs_err > (atol + rtol * jnp.abs(expected))
    mismatch_count = int(jnp.sum(mismatched))
    total_elements = actual.size

    diag = ""
    if mismatch_count > 0:
      if actual.ndim == 0:
        first_idx = ()
      else:
        first_idx = tuple(int(x[0]) for x in jnp.where(mismatched))
      diag = (
          f"\n[{name}] NUMERICAL MISMATCH:\n"
          f"  Shape: {actual.shape}, Dtype: {actual.dtype}\n"
          f"  Max Absolute Error: {max_abs_err:.6e}  (tolerance atol={atol})\n"
          f"  Max Relative Error: {max_rel_err:.6e}  (tolerance rtol={rtol})\n"
          f"  Mismatched Elements: {mismatch_count} / {total_elements} "
          f"({100.0 * mismatch_count / total_elements:.2f}%)\n"
          f"  First mismatch at index {first_idx}:\n"
          f"    Actual (Kernel):   {actual[first_idx]}\n"
          f"    Expected (Ref):    {expected[first_idx]}\n"
          f"    Absolute Diff:     {abs_err[first_idx]}\n"
      )

    self.assertEqual(
        mismatch_count,
        0,
        msg=diag
        or f"[{name}] arrays are not close within atol={atol}, rtol={rtol}",
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="fwd_small_size_sum_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_medium_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_large_size_sum_reduction_test",
          b_dim=16384,
          h_dim=4096,
          v_dim=16384,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_small_size_mean_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_medium_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_large_size_mean_reduction_test",
          b_dim=16384,
          h_dim=4096,
          v_dim=16384,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_small_size_none_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_medium_size_none_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_large_size_none_reduction_test",
          b_dim=16384,
          h_dim=4096,
          v_dim=16384,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_v_non_aligned_block_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2560,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_v_non_aligned_block_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2560,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_v_non_aligned_block_size_none_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2560,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_v_non_aligned_multiple_of_128_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2664,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_v_non_aligned_multiple_of_128_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2664,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_v_non_aligned_multiple_of_128_none_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2664,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_h_non_aligned_block_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1152,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_h_non_aligned_block_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1152,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_h_non_aligned_block_size_none_reduction_test",
          b_dim=4096,
          h_dim=1152,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_h_non_aligned_multiple_of_128_sum_reduction_test",
          b_dim=4096,
          h_dim=1288,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_h_non_aligned_multiple_of_128_mean_reduction_test",
          b_dim=4096,
          h_dim=1288,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_h_non_aligned_multiple_of_128_none_reduction_test",
          b_dim=4096,
          h_dim=1288,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_b_non_aligned_block_size_sum_reduction_test",
          b_dim=4352,
          h_dim=1024,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_b_non_aligned_block_size_mean_reduction_test",
          b_dim=4352,
          h_dim=1024,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_b_non_aligned_block_size_none_reduction_test",
          b_dim=4352,
          h_dim=1024,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_b_non_aligned_multiple_of_128_sum_reduction_test",
          b_dim=5136,
          h_dim=1024,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_b_non_aligned_multiple_of_128_mean_reduction_test",
          b_dim=5136,
          h_dim=1024,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_b_non_aligned_multiple_of_128_none_reduction_test",
          b_dim=5136,
          h_dim=1024,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_all_non_aligned_sum_reduction_test",
          b_dim=5136,
          h_dim=1288,
          v_dim=2664,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_all_non_aligned_mean_reduction_test",
          b_dim=5136,
          h_dim=1288,
          v_dim=2664,
          reduction="mean",
      ),
      dict(
          testcase_name="fwd_all_non_aligned_none_reduction_test",
          b_dim=5136,
          h_dim=1288,
          v_dim=2664,
          reduction="none",
      ),
      dict(
          testcase_name="fwd_all_non_aligned_large_sum_reduction_test",
          b_dim=3600,
          h_dim=1200,
          v_dim=10000,
          reduction="sum",
      ),
      dict(
          testcase_name="fwd_bfloat16_sum_reduction_test",
          b_dim=4096,
          h_dim=512,
          v_dim=2048,
          reduction="sum",
          dtype=jnp.bfloat16,
      ),
      dict(
          # h_dim is a multiple of num_sublanes (8) but not of the bf16 sublane
          # tiling (16).
          testcase_name="fwd_bfloat16_h_not_multiple_of_sublane_tiling_test",
          b_dim=4096,
          h_dim=1288,
          v_dim=2048,
          reduction="sum",
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="fwd_float16_mean_reduction_test",
          b_dim=4096,
          h_dim=512,
          v_dim=2048,
          reduction="mean",
          dtype=jnp.float16,
      ),
      dict(
          testcase_name="fwd_float16_none_reduction_test",
          b_dim=4096,
          h_dim=512,
          v_dim=2048,
          reduction="none",
          dtype=jnp.float16,
      ),
  )
  def test_kernel_forward_matches_reference(
      self, b_dim, h_dim, v_dim, reduction, dtype=jnp.float32
  ):
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), dtype)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), dtype)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    config = kernel.get_heuristic_fwd_config(b_dim, h_dim, v_dim)

    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x, labels, w, reduction=reduction
        )
    )
    kernel_loss, kernel_lse = (
        kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
            x,
            labels,
            w,
            reduction=reduction,
            b_block_size=config.b_block_size,
            h_block_size=config.h_block_size,
            v_block_size=config.v_block_size,
        )
    )

    atol = 1e-4 if dtype == jnp.float32 else 5e-2
    rtol = 1e-4 if dtype == jnp.float32 else 5e-2
    self._assert_allclose(
        kernel_loss, ref_loss, atol=atol, rtol=rtol, name="loss"
    )
    self._assert_allclose(kernel_lse, ref_lse, atol=atol, rtol=rtol, name="lse")

  @parameterized.named_parameters(
      dict(
          testcase_name="bwd_small_size_sum_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_medium_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_large_size_sum_reduction_test",
          b_dim=16384,
          h_dim=4096,
          v_dim=16384,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_small_size_mean_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_medium_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_large_size_mean_reduction_test",
          b_dim=16384,
          h_dim=4096,
          v_dim=16384,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_small_size_none_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_medium_size_none_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_large_size_none_reduction_test",
          b_dim=16384,
          h_dim=4096,
          v_dim=16384,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_v_non_aligned_block_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2560,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_v_non_aligned_block_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2560,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_v_non_aligned_block_size_none_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2560,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_v_non_aligned_multiple_of_128_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2664,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_v_non_aligned_multiple_of_128_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2664,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_v_non_aligned_multiple_of_128_none_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=2664,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_h_non_aligned_block_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1152,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_h_non_aligned_block_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1152,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_h_non_aligned_block_size_none_reduction_test",
          b_dim=4096,
          h_dim=1152,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_h_non_aligned_multiple_of_128_sum_reduction_test",
          b_dim=4096,
          h_dim=1288,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_h_non_aligned_multiple_of_128_mean_reduction_test",
          b_dim=4096,
          h_dim=1288,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_h_non_aligned_multiple_of_128_none_reduction_test",
          b_dim=4096,
          h_dim=1288,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_b_non_aligned_block_size_sum_reduction_test",
          b_dim=4352,
          h_dim=1024,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_b_non_aligned_block_size_mean_reduction_test",
          b_dim=4352,
          h_dim=1024,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_b_non_aligned_block_size_none_reduction_test",
          b_dim=4352,
          h_dim=1024,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_b_non_aligned_multiple_of_128_sum_reduction_test",
          b_dim=5136,
          h_dim=1024,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_b_non_aligned_multiple_of_128_mean_reduction_test",
          b_dim=5136,
          h_dim=1024,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_b_non_aligned_multiple_of_128_none_reduction_test",
          b_dim=5136,
          h_dim=1024,
          v_dim=2048,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_all_non_aligned_sum_reduction_test",
          b_dim=5136,
          h_dim=1288,
          v_dim=2664,
          reduction="sum",
      ),
      dict(
          testcase_name="bwd_all_non_aligned_mean_reduction_test",
          b_dim=5136,
          h_dim=1288,
          v_dim=2664,
          reduction="mean",
      ),
      dict(
          testcase_name="bwd_all_non_aligned_none_reduction_test",
          b_dim=5136,
          h_dim=1288,
          v_dim=2664,
          reduction="none",
      ),
      dict(
          testcase_name="bwd_all_non_aligned_large_sum_reduction_test",
          b_dim=3600,
          h_dim=1200,
          v_dim=10000,
          reduction="sum",
      ),
      dict(
          testcase_name=(
              "bwd_all_non_aligned_b4096_h1288_v2664_sum_reduction_test"
          ),
          b_dim=4096,
          h_dim=1288,
          v_dim=2664,
          reduction="sum",
      ),
  )
  def test_kernel_bwd_matches_reference(self, b_dim, h_dim, v_dim, reduction):
    config = kernel.get_heuristic_bwd_config(b_dim, h_dim, v_dim)
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    lse = jax.nn.logsumexp(x @ w, axis=-1)

    dout_shape = (b_dim,) if reduction == "none" else ()
    dout = numerics.random_initialize(
        (jax.ShapeDtypeStruct(dout_shape, jnp.float32),), seed=42
    )[0]
    kernel_grad_x, kernel_grad_w = (
        kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
            dout,
            lse,
            x,
            labels,
            w,
            reduction=reduction,
            b_block_size=config.b_block_size,
            h_block_size=config.h_block_size,
            v_block_size=config.v_block_size,
        )
    )

    ref_grad_x, ref_grad_w = (
        reference.linear_softmax_cross_entropy_loss_bwd_reference(
            dout, lse, x, labels, w, reduction=reduction
        )
    )

    self._assert_allclose(
        kernel_grad_x, ref_grad_x, atol=5e-2, rtol=5e-2, name="grad_x"
    )
    self._assert_allclose(
        kernel_grad_w, ref_grad_w, atol=5e-2, rtol=5e-2, name="grad_w"
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="h_dimension_not_multiple_of_8",
          b_dim=1024,
          h_dim=513,
          v_dim=1024,
      ),  # H dimension is not a multiple of 8
  )
  def test_validation_errors(self, b_dim, h_dim, v_dim):
    config = kernel.get_heuristic_fwd_config(b_dim, h_dim, v_dim)
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    lse = jax.nn.logsumexp(x @ w, axis=-1)

    with self.assertRaises(ValueError):
      kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
          x,
          labels,
          w,
          b_block_size=config.b_block_size,
          h_block_size=config.h_block_size,
          v_block_size=config.v_block_size,
      )

    with self.assertRaises(ValueError):
      kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
          1.0,
          lse,
          x,
          labels,
          w,
          b_block_size=config.b_block_size,
          h_block_size=config.h_block_size,
          v_block_size=config.v_block_size,
      )

  def test_bwd_odd_num_v_blocks_multi_core(self):
    b_dim, h_dim, v_dim = 1024, 512, 2560
    b_block_size, h_block_size, v_block_size = 1024, 512, 1024
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    lse = jax.nn.logsumexp(x @ w, axis=-1)
    dout = numerics.random_initialize(
        (jax.ShapeDtypeStruct((), jnp.float32),), seed=42
    )[0]

    kernel_grad_x, kernel_grad_w = (
        kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
            dout,
            lse,
            x,
            labels,
            w,
            reduction="sum",
            b_block_size=b_block_size,
            h_block_size=h_block_size,
            v_block_size=v_block_size,
        )
    )
    self.assertEqual(kernel_grad_x.shape, (b_dim, h_dim))
    self.assertEqual(kernel_grad_w.shape, (h_dim, v_dim))

    ref_grad_x, ref_grad_w = (
        reference.linear_softmax_cross_entropy_loss_bwd_reference(
            dout, lse, x, labels, w, reduction="sum"
        )
    )
    self._assert_allclose(
        kernel_grad_x, ref_grad_x, atol=5e-2, rtol=5e-2, name="grad_x"
    )
    self._assert_allclose(
        kernel_grad_w, ref_grad_w, atol=5e-2, rtol=5e-2, name="grad_w"
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="b1024_h520_v2048",
          b_dim=1024,
          h_dim=520,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
      ),
      dict(
          testcase_name="b1024_h640_v2048",
          b_dim=1024,
          h_dim=640,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
      ),
      dict(
          testcase_name="b2048_h520_v2048",
          b_dim=2048,
          h_dim=520,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
      ),
      dict(
          testcase_name="b1024_h1024_v2048",
          b_dim=1024,
          h_dim=1024,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
      ),
      dict(
          testcase_name="b1024_h520_v2049",
          b_dim=1024,
          h_dim=520,
          v_dim=2049,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
      ),
  )
  def test_kernel_bwd_explicit_block_sizes_matches_reference(
      self,
      b_dim: int,
      h_dim: int,
      v_dim: int,
      b_block_size: int,
      h_block_size: int,
      v_block_size: int,
  ):
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    lse = jax.nn.logsumexp(x @ w, axis=-1)
    dout = numerics.random_initialize(
        (jax.ShapeDtypeStruct((), jnp.float32),), seed=42
    )[0]

    ref_grad_x, ref_grad_w = (
        reference.linear_softmax_cross_entropy_loss_bwd_reference(
            dout, lse, x, labels, w, reduction="sum"
        )
    )

    for i in range(3):
      kernel_grad_x, kernel_grad_w = (
          kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
              dout,
              lse,
              x,
              labels,
              w,
              reduction="sum",
              b_block_size=b_block_size,
              h_block_size=h_block_size,
              v_block_size=v_block_size,
          )
      )
      self._assert_allclose(
          kernel_grad_x,
          ref_grad_x,
          atol=5e-2,
          rtol=5e-2,
          name=f"grad_x_run_{i}",
      )
      self._assert_allclose(
          kernel_grad_w,
          ref_grad_w,
          atol=5e-2,
          rtol=5e-2,
          name=f"grad_w_run_{i}",
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="both_b_and_h_revisits",
          b_dim=2048,
          h_dim=1024,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
      ),
      dict(
          testcase_name="non_aligned_heuristic_blocks",
          b_dim=5136,
          h_dim=1288,
          v_dim=2664,
          b_block_size=None,
          h_block_size=None,
          v_block_size=None,
      ),
      dict(
          testcase_name="odd_num_v_blocks_multi_core",
          b_dim=1024,
          h_dim=512,
          v_dim=2560,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
      ),
  )
  def test_kernel_bwd_single_buffered_matches_reference(
      self,
      b_dim: int,
      h_dim: int,
      v_dim: int,
      b_block_size: int | None,
      h_block_size: int | None,
      v_block_size: int | None,
  ) -> None:
    if b_block_size is None or h_block_size is None or v_block_size is None:
      config = kernel.get_heuristic_bwd_config(b_dim, h_dim, v_dim)
      b_block_size = config.b_block_size
      h_block_size = config.h_block_size
      v_block_size = config.v_block_size

    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    lse = jax.nn.logsumexp(x @ w, axis=-1)
    dout = numerics.random_initialize(
        (jax.ShapeDtypeStruct((), jnp.float32),), seed=42
    )[0]

    ref_grad_x, ref_grad_w = (
        reference.linear_softmax_cross_entropy_loss_bwd_reference(
            dout, lse, x, labels, w, reduction="sum"
        )
    )

    kernel_grad_x, kernel_grad_w = (
        kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
            dout,
            lse,
            x,
            labels,
            w,
            reduction="sum",
            b_block_size=b_block_size,
            h_block_size=h_block_size,
            v_block_size=v_block_size,
            buffer_count=1,
        )
    )

    self._assert_allclose(
        kernel_grad_x, ref_grad_x, atol=5e-2, rtol=5e-2, name="grad_x"
    )
    self._assert_allclose(
        kernel_grad_w, ref_grad_w, atol=5e-2, rtol=5e-2, name="grad_w"
    )

  @parameterized.named_parameters(
      dict(testcase_name="sum", reduction="sum"),
      dict(testcase_name="mean", reduction="mean"),
      dict(testcase_name="none", reduction="none"),
  )
  def test_fwd_split_v_odd_num_v_blocks(
      self, reduction: Literal["sum", "mean", "none"]
  ) -> None:
    """Tests forward split_v_across_cores with padded odd num_v_blocks."""
    # b_dim=2560 (3 B blocks of 1024 -> odd on 2-core chips -> triggers
    # split_v_across_cores=True) and v_dim=2664 (3 V blocks of 1024 -> padded
    # to 4 on 2-core chips, with non-aligned B and V tails).
    b_dim, h_dim, v_dim = 2560, 256, 2664
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x, labels, w, reduction=reduction
        )
    )
    kernel_loss, kernel_lse = (
        kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
            x,
            labels,
            w,
            reduction=reduction,
            b_block_size=1024,
            h_block_size=256,
            v_block_size=1024,
        )
    )
    self._assert_allclose(
        kernel_loss, ref_loss, atol=1e-4, rtol=1e-4, name="loss"
    )
    self._assert_allclose(kernel_lse, ref_lse, atol=1e-4, rtol=1e-4, name="lse")

    # Also execute on CPU under 2-core TPU interpret mode so that
    # split_v_across_cores=True and num_v_blocks_padded=4 > num_v_blocks=3 are
    # verified even when physical TPU targets have num_cores == 1.
    cpu_device = jax.devices("cpu")[0]
    x_cpu, labels_cpu, w_cpu = jax.device_put((x, labels, w), cpu_device)
    abstract_mesh_2c = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU v5p", 2, "tpu"),
    )
    captured_kernel_kwargs: list[dict[str, Any]] = []
    orig_pl_kernel = kernel.pl.kernel

    def recording_pl_kernel(*args: Any, **kwargs: Any) -> Any:
      captured_kernel_kwargs.append(kwargs)
      return orig_pl_kernel(*args, **kwargs)

    # `thread_map` inside Mosaic TPU interpret mode runs simulated core bodies
    # on `io_callback` / `ThreadPoolExecutor` worker threads that do not inherit
    # the thread-local `jax.default_device` context manager. Pin the process
    # default device to CPU (and reset interpret state) for the interpreted call
    # so worker threads never lower `jit__run` to the physical TPU and deadlock
    # host-transfer callbacks across consecutive cases in one process.
    prev_default_device = jax.config.jax_default_device
    pltpu.reset_tpu_interpret_mode_state()
    jax.config.update("jax_default_device", cpu_device)
    try:
      with jax.default_device(cpu_device):
        ref_loss_cpu, ref_lse_cpu = (
            reference.linear_softmax_cross_entropy_loss_fwd_reference(
                x_cpu, labels_cpu, w_cpu, reduction=reduction
            )
        )
      with (
          jax.default_device(cpu_device),
          jax.sharding.use_abstract_mesh(abstract_mesh_2c),
          mock.patch.object(
              kernel.pltpu,
              "with_memory_space_constraint",
              side_effect=lambda arr, memory_space: arr,
          ),
          mock.patch.object(
              kernel.pl, "kernel", side_effect=recording_pl_kernel
          ),
          # `BoundedSlice` aligns the non-multiple-of-128 vocab tail (2664 ->
          # 2688) to TPU's 128-lane tile width; match padded hardware HBM reads.
          pltpu.force_tpu_interpret_mode(
              pltpu.InterpretParams(out_of_bounds_reads="uninitialized")
          ),
      ):
        interp_loss, interp_lse = jax.block_until_ready(
            kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
                x_cpu,
                labels_cpu,
                w_cpu,
                reduction=reduction,
                b_block_size=1024,
                h_block_size=256,
                v_block_size=1024,
            )
        )
    finally:
      jax.config.update("jax_default_device", prev_default_device)
      pltpu.reset_tpu_interpret_mode_state()
    interp_loss, interp_lse, ref_loss_cpu, ref_lse_cpu = jax.device_put(
        (interp_loss, interp_lse, ref_loss_cpu, ref_lse_cpu), ref_loss.device
    )
    self.assertLen(captured_kernel_kwargs, 1)
    self.assertEqual(captured_kernel_kwargs[0]["mesh"].num_cores, 2)
    self.assertEqual(
        [out.shape for out in captured_kernel_kwargs[0]["out_type"]],
        [(2, b_dim), (2, b_dim)],
    )
    self._assert_allclose(
        interp_loss, ref_loss_cpu, atol=1e-4, rtol=1e-4, name="interp_loss"
    )
    self._assert_allclose(
        interp_lse, ref_lse_cpu, atol=1e-4, rtol=1e-4, name="interp_lse"
    )

  @parameterized.named_parameters(
      dict(testcase_name="zero_none", nv=0, reduction="none"),
      dict(testcase_name="zero_mean", nv=0, reduction="mean"),
      dict(testcase_name="straddle_mean", nv=1500, reduction="mean"),
      dict(testcase_name="tail_none", nv=2100, reduction="none"),
  )
  def test_fwd_split_v_num_valid_rows_2c(
      self, nv: int, reduction: Literal["sum", "mean", "none"]
  ) -> None:
    """Tests 2-core forward split_v lowering and host reduction with nv."""
    # Mosaic TPU interpret mode does not support SMEM memory-space constraints
    # on `pl.kernel` inputs, so verify 2-core Mosaic lowering via AbstractMesh
    # and verify the host-side 2-core reduction and `valid_b` masking directly.
    b_dim, h_dim, v_dim = 2300, 256, 2100
    abstract_mesh_2c = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU v5p", 2, "tpu"),
    )
    captured_kernel_kwargs: list[dict[str, Any]] = []
    orig_pl_kernel = kernel.pl.kernel

    def recording_pl_kernel(*args: Any, **kwargs: Any) -> Any:
      captured_kernel_kwargs.append(kwargs)
      return orig_pl_kernel(*args, **kwargs)

    x_spec = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels_spec = jax.ShapeDtypeStruct((b_dim,), jnp.int32)
    w_spec = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    nv_spec = jax.ShapeDtypeStruct((1,), jnp.int32)
    with (
        jax.sharding.use_abstract_mesh(abstract_mesh_2c),
        mock.patch.object(
            kernel.pl,
            "kernel",
            side_effect=recording_pl_kernel,
            autospec=True,
        ),
    ):
      lowered = jax.jit(
          lambda xv, lab, wv, nvv: (
              kernel.linear_softmax_cross_entropy_loss_forward_pallas_kernel(
                  xv,
                  lab,
                  wv,
                  reduction=reduction,
                  h_dim=h_dim,
                  v_dim=v_dim,
                  preferred_element_type=jnp.dtype(jnp.float32),
                  b_block_size=1024,
                  h_block_size=256,
                  v_block_size=1024,
                  num_valid_rows=nvv,
              )
          )
      ).lower(x_spec, labels_spec, w_spec, nv_spec)
    self.assertLen(captured_kernel_kwargs, 1)
    self.assertEqual(captured_kernel_kwargs[0]["mesh"].num_cores, 2)
    self.assertEqual(
        [out.shape for out in captured_kernel_kwargs[0]["out_type"]],
        [(2, b_dim), (2, b_dim)],
    )
    self.assertIn("tpu_custom_call", lowered.as_text())

    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    x, labels, w = numerics.random_initialize(
        (x_spec, labels_shape, w_spec), seed=42
    )
    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x, labels, w, reduction=reduction, num_valid_rows=jnp.int32(nv)
        )
    )
    logits = x @ w
    valid = jnp.arange(b_dim, dtype=jnp.int32) < nv
    v_split = 2048  # 2 V blocks of 1024 on core 0, remainder on core 1.
    lse_c0 = jnp.where(
        valid, jax.scipy.special.logsumexp(logits[:, :v_split], axis=-1), 0.0
    )
    lse_c1 = jnp.where(
        valid, jax.scipy.special.logsumexp(logits[:, v_split:], axis=-1), 0.0
    )
    row_arange = jnp.arange(b_dim)
    tgt_logit = logits[row_arange, labels]
    neg_tgt_c0 = jnp.where(valid & (labels < v_split), -tgt_logit, 0.0)
    neg_tgt_c1 = jnp.where(valid & (labels >= v_split), -tgt_logit, 0.0)
    per_core_outputs = (
        jnp.stack([neg_tgt_c0, neg_tgt_c1], axis=0),
        jnp.stack([lse_c0, lse_c1], axis=0),
    )

    def fake_pl_kernel(*args: Any, **kwargs: Any) -> Any:
      del args, kwargs
      return lambda fn: (lambda *kargs: per_core_outputs)

    with (
        mock.patch.object(
            kernel.pltpu,
            "get_tpu_info",
            return_value=pltpu.get_tpu_info_for_chip(
                pltpu.ChipVersion.TPU_V5P, 2
            ),
            autospec=True,
        ),
        mock.patch.object(
            kernel.pl, "kernel", side_effect=fake_pl_kernel, autospec=True
        ),
    ):
      out_loss, out_lse = (
          kernel.linear_softmax_cross_entropy_loss_forward_pallas_kernel(
              x,
              labels,
              w,
              reduction=reduction,
              h_dim=h_dim,
              v_dim=v_dim,
              preferred_element_type=jnp.dtype(jnp.float32),
              b_block_size=1024,
              h_block_size=256,
              v_block_size=1024,
              num_valid_rows=jnp.array([nv], dtype=jnp.int32),
          )
      )
    self.assertTrue(bool(jnp.all(out_lse[nv:] == 0.0)))
    if reduction == "none":
      self.assertTrue(bool(jnp.all(out_loss[nv:] == 0.0)))
    self._assert_allclose(
        out_loss, ref_loss, atol=1e-4, rtol=1e-4, name="split_v_nv_loss"
    )
    self._assert_allclose(
        out_lse, ref_lse, atol=1e-4, rtol=1e-4, name="split_v_nv_lse"
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="aligned_sum", b_dim=2048, v_dim=2048, reduction="sum"
      ),
      dict(
          testcase_name="aligned_mean", b_dim=2048, v_dim=2048, reduction="mean"
      ),
      dict(
          testcase_name="aligned_none", b_dim=2048, v_dim=2048, reduction="none"
      ),
      dict(testcase_name="padded_sum", b_dim=2560, v_dim=2664, reduction="sum"),
      dict(
          testcase_name="padded_mean", b_dim=2560, v_dim=2664, reduction="mean"
      ),
      dict(
          testcase_name="padded_none", b_dim=2560, v_dim=2664, reduction="none"
      ),
  )
  def test_bwd_single_w_h1_multi_b_blocks(
      self, b_dim: int, v_dim: int, reduction: Literal["sum", "mean", "none"]
  ) -> None:
    """Tests backward with num_h_blocks=1 (single_w_h1 on Gen7+) and num_b>1."""
    h_dim = 256
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    lse = jax.nn.logsumexp(x @ w, axis=-1)
    dout_shape = (b_dim,) if reduction == "none" else ()
    dout = numerics.random_initialize(
        (jax.ShapeDtypeStruct(dout_shape, jnp.float32),), seed=42
    )[0]
    kernel_grad_x, kernel_grad_w = (
        kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
            dout,
            lse,
            x,
            labels,
            w,
            reduction=reduction,
            b_block_size=1024,
            h_block_size=256,
            v_block_size=1024,
        )
    )
    ref_grad_x, ref_grad_w = (
        reference.linear_softmax_cross_entropy_loss_bwd_reference(
            dout, lse, x, labels, w, reduction=reduction
        )
    )
    self._assert_allclose(
        kernel_grad_x, ref_grad_x, atol=5e-2, rtol=5e-2, name="grad_x"
    )
    self._assert_allclose(
        kernel_grad_w, ref_grad_w, atol=5e-2, rtol=5e-2, name="grad_w"
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="sum_h1", h_dim=256, h_block_size=256, reduction="sum"
      ),
      dict(
          testcase_name="mean_h1", h_dim=256, h_block_size=256, reduction="mean"
      ),
      dict(
          testcase_name="none_h1", h_dim=256, h_block_size=256, reduction="none"
      ),
      dict(
          testcase_name="sum_multi_h",
          h_dim=512,
          h_block_size=128,
          reduction="sum",
      ),
      dict(
          testcase_name="none_multi_h",
          h_dim=512,
          h_block_size=128,
          reduction="none",
      ),
  )
  def test_bwd_non_finite_dout_oob_batch_masking(
      self,
      h_dim: int,
      h_block_size: int,
      reduction: Literal["sum", "mean", "none"],
  ) -> None:
    """Verifies non-finite dout does not leak NaNs from OOB batch rows."""
    b_dim, v_dim = 1152, 1024  # rem_b = 128 for b_block_size=1024
    x = jnp.ones((b_dim, h_dim), dtype=jnp.float32)
    w = jnp.zeros((h_dim, v_dim), dtype=jnp.float32)
    labels = jnp.zeros((b_dim,), dtype=jnp.int32)
    lse = jnp.full((b_dim,), math.log(v_dim), dtype=jnp.float32)
    if reduction == "none":
      dout = jnp.full((b_dim,), jnp.inf, dtype=jnp.float32)
    else:
      dout = jnp.asarray(jnp.inf, dtype=jnp.float32)

    _, kernel_grad_w = (
        kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
            dout,
            lse,
            x,
            labels,
            w,
            reduction=reduction,
            b_block_size=1024,
            h_block_size=h_block_size,
            v_block_size=512,
        )
    )
    self.assertFalse(bool(jnp.any(jnp.isnan(kernel_grad_w))))
    self.assertTrue(bool(jnp.all(kernel_grad_w[:, 0] == -jnp.inf)))
    self.assertTrue(bool(jnp.all(kernel_grad_w[:, 1:] == jnp.inf)))

  @parameterized.named_parameters(
      dict(
          testcase_name="small_sum_f32",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="sum",
          dtype=jnp.float32,
          buffer_count=(2, 2),
      ),
      dict(
          testcase_name="medium_mean_bf16",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="mean",
          dtype=jnp.bfloat16,
          buffer_count=(2, 2),
      ),
      dict(
          testcase_name="unaligned_none_f32",
          b_dim=2300,
          h_dim=520,
          v_dim=2664,
          reduction="none",
          dtype=jnp.float32,
          buffer_count=(2, 2),
      ),
      dict(
          testcase_name="single_w_h1_multi_v_odd_bf16",
          b_dim=1024,
          h_dim=512,
          v_dim=2500,
          reduction="mean",
          dtype=jnp.bfloat16,
          buffer_count=(2, 2),
          block_sizes=(1024, 512, 512),
      ),
      dict(
          testcase_name="single_buffered_bf16",
          b_dim=2048,
          h_dim=1024,
          v_dim=2560,
          reduction="sum",
          dtype=jnp.bfloat16,
          buffer_count=1,
      ),
  )
  def test_kernel_bwd_skip_w_grad_matches_full(
      self,
      b_dim,
      h_dim,
      v_dim,
      reduction,
      dtype,
      buffer_count,
      block_sizes=None,
  ):
    if block_sizes is None:
      config = kernel.get_heuristic_bwd_config(
          b_dim,
          h_dim,
          v_dim,
          dtype=dtype,
          buffer_count=buffer_count,
          compute_w_grad=False,
      )
      bt, ht, vt = (
          config.b_block_size,
          config.h_block_size,
          config.v_block_size,
      )
      full_config = kernel.get_heuristic_bwd_config(
          b_dim, h_dim, v_dim, dtype=dtype, buffer_count=buffer_count
      )
      full_bt, full_ht, full_vt = (
          full_config.b_block_size,
          full_config.h_block_size,
          full_config.v_block_size,
      )
    else:
      bt, ht, vt = block_sizes
      full_bt, full_ht, full_vt = block_sizes
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), dtype)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), dtype)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    lse = jax.nn.logsumexp(
        x.astype(jnp.float32) @ w.astype(jnp.float32), axis=-1
    )
    dout_shape = (b_dim,) if reduction == "none" else ()
    dout = numerics.random_initialize(
        (jax.ShapeDtypeStruct(dout_shape, jnp.float32),), seed=42
    )[0]

    dx_only, dw_only = (
        kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
            dout,
            lse,
            x,
            labels,
            w,
            reduction=reduction,
            b_block_size=bt,
            h_block_size=ht,
            v_block_size=vt,
            buffer_count=buffer_count,
            compute_w_grad=False,
        )
    )
    self.assertIsInstance(dx_only, jax.Array)
    self.assertEqual(dx_only.shape, (b_dim, h_dim))
    self.assertIsNone(dw_only)

    dx_full, _ = kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
        dout,
        lse,
        x,
        labels,
        w,
        reduction=reduction,
        b_block_size=full_bt,
        h_block_size=full_ht,
        v_block_size=full_vt,
        buffer_count=buffer_count,
    )
    self._assert_allclose(dx_only, dx_full, atol=1e-4, rtol=1e-4, name="dx")

    ref_dx, _ = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        dout,
        lse,
        x.astype(jnp.float32),
        labels,
        w.astype(jnp.float32),
        reduction=reduction,
    )
    self._assert_allclose(
        dx_only, ref_dx, atol=5e-2, rtol=5e-2, name="dx_vs_ref"
    )

  def test_resolve_tpu_precision(self):
    self.assertEqual(
        kernel._resolve_tpu_precision(None), jax.lax.Precision.DEFAULT
    )
    self.assertEqual(
        kernel._resolve_tpu_precision(jax.lax.DotAlgorithmPreset.DEFAULT),
        jax.lax.Precision.DEFAULT,
    )
    self.assertEqual(
        kernel._resolve_tpu_precision(jax.lax.DotAlgorithmPreset.BF16_BF16_F32),
        jax.lax.Precision.DEFAULT,
    )
    self.assertEqual(
        kernel._resolve_tpu_precision(jax.lax.Precision.HIGH),
        jax.lax.Precision.HIGH,
    )
    self.assertEqual(
        kernel._resolve_tpu_precision(
            (jax.lax.Precision.HIGH, jax.lax.Precision.HIGH)
        ),
        jax.lax.Precision.HIGH,
    )
    self.assertEqual(
        kernel._resolve_tpu_precision(
            jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3
        ),
        jax.lax.Precision.HIGH,
    )
    self.assertEqual(
        kernel._resolve_tpu_precision(jax.lax.Precision.HIGHEST),
        jax.lax.Precision.HIGHEST,
    )
    self.assertEqual(
        kernel._resolve_tpu_precision(
            jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
        ),
        jax.lax.Precision.HIGHEST,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="f32_f32_f32",
          unsupported=jax.lax.DotAlgorithmPreset.F32_F32_F32,
      ),
      dict(
          testcase_name="f16_f16_f32",
          unsupported=jax.lax.DotAlgorithmPreset.F16_F16_F32,
      ),
      dict(
          testcase_name="bf16_bf16_f32_x9",
          unsupported=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9,
      ),
      dict(
          testcase_name="mismatched_precision_tuple",
          unsupported=(jax.lax.Precision.HIGH, jax.lax.Precision.DEFAULT),
      ),
      dict(
          testcase_name="dot_algorithm",
          unsupported=jax.lax.DotAlgorithm(
              lhs_precision_type=jnp.float16,
              rhs_precision_type=jnp.float16,
              accumulation_type=jnp.float32,
              lhs_component_count=1,
              rhs_component_count=1,
              num_primitive_operations=1,
          ),
      ),
  )
  def test_resolve_tpu_precision_unsupported(self, unsupported):
    with self.assertRaisesRegex(NotImplementedError, "not supported"):
      kernel._resolve_tpu_precision(unsupported)

  @parameterized.named_parameters(
      dict(
          testcase_name="default_preserves_bf16_operands",
          lhs_dtype=jnp.bfloat16,
          rhs_dtype=jnp.float32,
          precision=jax.lax.Precision.DEFAULT,
          expected_lhs_dtype=jnp.bfloat16,
          expected_rhs_dtype=jnp.float32,
          expected_precision=jax.lax.Precision.DEFAULT,
      ),
      dict(
          testcase_name="bf16_x_bf16_high_uses_default",
          lhs_dtype=jnp.bfloat16,
          rhs_dtype=jnp.bfloat16,
          precision=jax.lax.Precision.HIGH,
          expected_lhs_dtype=jnp.bfloat16,
          expected_rhs_dtype=jnp.bfloat16,
          expected_precision=jax.lax.Precision.DEFAULT,
      ),
      dict(
          testcase_name="bf16_x_f32_high_upcasts_lhs",
          lhs_dtype=jnp.bfloat16,
          rhs_dtype=jnp.float32,
          precision=jax.lax.Precision.HIGH,
          expected_lhs_dtype=jnp.float32,
          expected_rhs_dtype=jnp.float32,
          expected_precision=jax.lax.Precision.HIGH,
      ),
      dict(
          testcase_name="f32_x_bf16_highest_upcasts_rhs",
          lhs_dtype=jnp.float32,
          rhs_dtype=jnp.bfloat16,
          precision=jax.lax.Precision.HIGHEST,
          expected_lhs_dtype=jnp.float32,
          expected_rhs_dtype=jnp.float32,
          expected_precision=jax.lax.Precision.HIGHEST,
      ),
  )
  def test_dot_general_precision_operand_normalization(
      self,
      lhs_dtype,
      rhs_dtype,
      precision,
      expected_lhs_dtype,
      expected_rhs_dtype,
      expected_precision,
  ):
    lhs = jnp.zeros((4, 4), dtype=lhs_dtype)
    rhs = jnp.zeros((4, 4), dtype=rhs_dtype)
    dims = (((1,), (0,)), ((), ()))
    with mock.patch.object(jax.lax, "dot_general", autospec=True) as mock_dot:
      kernel._dot_general(
          lhs,
          rhs,
          dims,
          precision=precision,
          preferred_element_type=jnp.float32,
      )
    mock_dot.assert_called_once()
    call_lhs, call_rhs = mock_dot.call_args.args[:2]
    self.assertEqual(call_lhs.dtype, expected_lhs_dtype)
    self.assertEqual(call_rhs.dtype, expected_rhs_dtype)
    self.assertEqual(mock_dot.call_args.kwargs["precision"], expected_precision)

  @parameterized.named_parameters(
      dict(
          testcase_name="f32_x_f32",
          x_dtype=jnp.float32,
          w_dtype=jnp.float32,
      ),
      dict(
          testcase_name="f32_x_bf16",
          x_dtype=jnp.float32,
          w_dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="bf16_x_f32",
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.float32,
      ),
  )
  def test_kernel_fwd_precision_accuracy(self, x_dtype, w_dtype):
    b_dim, h_dim, v_dim = 2048, 1024, 4096
    x, labels, w = numerics.random_initialize(
        (
            jax.ShapeDtypeStruct((b_dim, h_dim), x_dtype),
            numerics.RangedArrayInitializer((b_dim,), jnp.int32, 0, v_dim),
            jax.ShapeDtypeStruct((h_dim, v_dim), w_dtype),
        ),
        seed=42,
    )
    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x.astype(jnp.float32),
            labels,
            w.astype(jnp.float32),
            reduction="mean",
            precision=jax.lax.Precision.HIGHEST,
        )
    )

    def run_fwd(prec):
      return kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
          x,
          labels,
          w,
          reduction="mean",
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          precision=prec,
      )

    _, lse_default = run_fwd(jax.lax.DotAlgorithmPreset.BF16_BF16_F32)
    loss_high, lse_high = run_fwd(jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3)
    loss_highest, lse_highest = run_fwd(
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
    )

    err_lse_default = float(jnp.max(jnp.abs(lse_default - ref_lse)))
    err_lse_high = float(jnp.max(jnp.abs(lse_high - ref_lse)))
    self.assertLess(err_lse_high, err_lse_default / 10.0)
    self._assert_allclose(
        loss_high, ref_loss, atol=5e-4, rtol=5e-4, name="loss_high"
    )
    self._assert_allclose(
        lse_high, ref_lse, atol=5e-4, rtol=5e-4, name="lse_high"
    )
    self._assert_allclose(
        loss_highest, ref_loss, atol=1e-4, rtol=1e-4, name="loss_highest"
    )
    self._assert_allclose(
        lse_highest, ref_lse, atol=1e-4, rtol=1e-4, name="lse_highest"
    )
    with self.assertRaisesRegex(NotImplementedError, "not supported"):
      run_fwd(jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9)

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_full_grads",
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.bfloat16,
          compute_w_grad=True,
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          block_sizes=None,
      ),
      dict(
          testcase_name="bf16_dx_only",
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.bfloat16,
          compute_w_grad=False,
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          block_sizes=None,
      ),
      dict(
          testcase_name="f32_full_grads",
          x_dtype=jnp.float32,
          w_dtype=jnp.float32,
          compute_w_grad=True,
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          block_sizes=None,
      ),
      dict(
          testcase_name="f32_x_bf16_full_grads",
          x_dtype=jnp.float32,
          w_dtype=jnp.bfloat16,
          compute_w_grad=True,
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          block_sizes=None,
      ),
      dict(
          testcase_name="bf16_x_f32_full_grads",
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.float32,
          compute_w_grad=True,
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          block_sizes=None,
      ),
      dict(
          testcase_name="bf16_multi_block_full_grads",
          x_dtype=jnp.bfloat16,
          w_dtype=jnp.bfloat16,
          compute_w_grad=True,
          b_dim=2048,
          h_dim=1024,
          v_dim=4096,
          block_sizes=(1024, 512, 1024),
      ),
  )
  def test_kernel_bwd_precision_accuracy(
      self, x_dtype, w_dtype, compute_w_grad, b_dim, h_dim, v_dim, block_sizes
  ):
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), x_dtype)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), w_dtype)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    # Use high-precision f32 reference so precision differences in the backward
    # contractions (especially f32 s x bf16 w/x) are measured cleanly.
    x_f32 = x.astype(jnp.float32)
    w_f32 = w.astype(jnp.float32)
    lse = jax.nn.logsumexp(
        jnp.matmul(x_f32, w_f32, precision=jax.lax.Precision.HIGHEST), axis=-1
    )
    ref_dx, ref_dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        1.0,
        lse,
        x_f32,
        labels,
        w_f32,
        reduction="mean",
        precision=jax.lax.Precision.HIGHEST,
    )

    def run_bwd(prec):
      if block_sizes is None:
        config = kernel.get_heuristic_bwd_config(
            b_dim,
            h_dim,
            v_dim,
            dtype=x_dtype,
            w_dtype=w_dtype,
            compute_w_grad=compute_w_grad,
            precision=prec,
        )
        bt, ht, vt = (
            config.b_block_size,
            config.h_block_size,
            config.v_block_size,
        )
      else:
        bt, ht, vt = block_sizes
      return kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
          1.0,
          lse,
          x,
          labels,
          w,
          reduction="mean",
          b_block_size=bt,
          h_block_size=ht,
          v_block_size=vt,
          compute_w_grad=compute_w_grad,
          precision=prec,
      )

    dx_default, dw_default = run_bwd(jax.lax.DotAlgorithmPreset.BF16_BF16_F32)
    dx_high, dw_high = run_bwd(jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3)
    dx_highest, dw_highest = run_bwd(
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
    )

    err_dx_default = float(jnp.max(jnp.abs(dx_default - ref_dx)))
    err_dx_high = float(jnp.max(jnp.abs(dx_high - ref_dx)))
    err_dx_highest = float(jnp.max(jnp.abs(dx_highest - ref_dx)))
    # HIGH (bf16x3) recovers ~16 mantissa bits vs 7 for DEFAULT (1-pass bf16).
    self.assertLess(err_dx_high, err_dx_default / 10.0)
    self._assert_allclose(dx_high, ref_dx, atol=5e-4, rtol=5e-4, name="dx_high")
    self._assert_allclose(
        dx_highest, ref_dx, atol=1e-4, rtol=1e-4, name="dx_highest"
    )
    self.assertLessEqual(err_dx_highest, err_dx_high + 1e-6)

    if compute_w_grad:
      self.assertIsNotNone(dw_default)
      self.assertIsNotNone(dw_high)
      self.assertIsNotNone(dw_highest)
      err_dw_default = float(jnp.max(jnp.abs(dw_default - ref_dw)))
      err_dw_high = float(jnp.max(jnp.abs(dw_high - ref_dw)))
      self.assertLess(err_dw_high, err_dw_default / 10.0)
      self._assert_allclose(
          dw_high, ref_dw, atol=5e-4, rtol=5e-4, name="dw_high"
      )
      self._assert_allclose(
          dw_highest, ref_dw, atol=1e-4, rtol=1e-4, name="dw_highest"
      )
    else:
      self.assertIsNone(dw_default)
      self.assertIsNone(dw_high)
      self.assertIsNone(dw_highest)

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_rows_sum",
          b_dim=2048,
          h_dim=512,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          nv=0,
          reduction="sum",
          dtype=jnp.bfloat16,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="negative_clamped_mean",
          b_dim=2048,
          h_dim=512,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          nv=-7,
          reduction="mean",
          dtype=jnp.float32,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="straddle_block0_none_dx_only",
          b_dim=2048,
          h_dim=512,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          nv=300,
          reduction="none",
          dtype=jnp.bfloat16,
          compute_w_grad=False,
      ),
      dict(
          testcase_name="exact_block_boundary_mean_multi_h",
          b_dim=2048,
          h_dim=1024,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          nv=1024,
          reduction="mean",
          dtype=jnp.bfloat16,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="unaligned_zero_mean",
          b_dim=2300,
          h_dim=520,
          v_dim=2100,
          b_block_size=1024,
          h_block_size=256,
          v_block_size=1024,
          nv=0,
          reduction="mean",
          dtype=jnp.float32,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="straddle_mid_unaligned_sum",
          b_dim=2300,
          h_dim=520,
          v_dim=2100,
          b_block_size=1024,
          h_block_size=256,
          v_block_size=1024,
          nv=1500,
          reduction="sum",
          dtype=jnp.float32,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="full_batch_none",
          b_dim=2048,
          h_dim=512,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          nv=2048,
          reduction="none",
          dtype=jnp.float32,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="above_b_dim_clamped_mean",
          b_dim=2048,
          h_dim=512,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          nv=5000,
          reduction="mean",
          dtype=jnp.bfloat16,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="unaligned_b_dim_above_b_dim_sum",
          b_dim=2300,
          h_dim=520,
          v_dim=2100,
          b_block_size=1024,
          h_block_size=256,
          v_block_size=1024,
          nv=2500,
          reduction="sum",
          dtype=jnp.float32,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="straddle_final_partial_block_sum",
          b_dim=2300,
          h_dim=520,
          v_dim=2100,
          b_block_size=1024,
          h_block_size=256,
          v_block_size=1024,
          nv=2100,
          reduction="sum",
          dtype=jnp.float32,
          compute_w_grad=True,
      ),
      dict(
          testcase_name="straddle_mid_mean_dx_only",
          b_dim=2048,
          h_dim=512,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          nv=1500,
          reduction="mean",
          dtype=jnp.bfloat16,
          compute_w_grad=False,
      ),
      dict(
          testcase_name="zero_rows_mean_dx_only",
          b_dim=2048,
          h_dim=512,
          v_dim=2048,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          nv=0,
          reduction="mean",
          dtype=jnp.bfloat16,
          compute_w_grad=False,
      ),
  )
  def test_kernel_num_valid_rows_matches_sliced(
      self,
      b_dim,
      h_dim,
      v_dim,
      b_block_size,
      h_block_size,
      v_block_size,
      nv,
      reduction,
      dtype,
      compute_w_grad,
  ):
    x_shape = jax.ShapeDtypeStruct((b_dim, h_dim), dtype)
    labels_shape = numerics.RangedArrayInitializer(
        (b_dim,), jnp.int32, 0, v_dim
    )
    w_shape = jax.ShapeDtypeStruct((h_dim, v_dim), dtype)
    x, labels, w = numerics.random_initialize(
        (x_shape, labels_shape, w_shape), seed=42
    )
    clamped_nv = max(0, min(nv, b_dim))

    # Poison padded rows with NaN and sentinel labels (-1) so any leak past
    # num_valid_rows is caught.
    x_poisoned = x.at[clamped_nv:].set(jnp.nan)
    labels_poisoned = labels.at[clamped_nv:].set(-1)
    if reduction == "none":
      dout = numerics.random_initialize(
          (jax.ShapeDtypeStruct((b_dim,), jnp.float32),), seed=99
      )[0]
      dout_poisoned = dout.at[clamped_nv:].set(jnp.nan)
    else:
      dout = jnp.array(1.3, dtype=jnp.float32)
      dout_poisoned = dout

    nv_arg = jnp.array([nv], dtype=jnp.int32) if nv % 2 == 0 else jnp.int32(nv)
    loss, lse = kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
        x_poisoned,
        labels_poisoned,
        w,
        b_block_size=b_block_size,
        h_block_size=h_block_size,
        v_block_size=v_block_size,
        reduction=reduction,
        num_valid_rows=nv_arg,
    )
    dx, dw = kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
        dout_poisoned,
        lse,
        x_poisoned,
        labels_poisoned,
        w,
        b_block_size=b_block_size,
        h_block_size=h_block_size,
        v_block_size=v_block_size,
        reduction=reduction,
        compute_w_grad=compute_w_grad,
        num_valid_rows=nv_arg,
    )
    if not compute_w_grad:
      self.assertIsNone(dw)

    self.assertTrue(jnp.all(lse[clamped_nv:] == 0.0))
    self.assertTrue(jnp.all(dx[clamped_nv:] == 0.0))
    if reduction == "none":
      self.assertTrue(jnp.all(loss[clamped_nv:] == 0.0))

    if clamped_nv == 0:
      self.assertTrue(jnp.all(loss == 0.0))
      self.assertTrue(jnp.all(lse == 0.0))
      self.assertTrue(jnp.all(dx == 0.0))
      if dw is not None:
        self.assertTrue(jnp.all(dw == 0.0))
      return

    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x[:clamped_nv].astype(jnp.float32),
            labels[:clamped_nv],
            w.astype(jnp.float32),
            reduction=reduction,
        )
    )
    ref_dout = dout[:clamped_nv] if reduction == "none" else dout
    ref_dx, ref_dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        ref_dout,
        ref_lse,
        x[:clamped_nv].astype(jnp.float32),
        labels[:clamped_nv],
        w.astype(jnp.float32),
        reduction=reduction,
    )
    if reduction == "none":
      self._assert_allclose(
          loss[:clamped_nv], ref_loss, atol=5e-2, rtol=5e-2, name="loss"
      )
    else:
      self._assert_allclose(loss, ref_loss, atol=5e-2, rtol=5e-2, name="loss")
    self._assert_allclose(
        lse[:clamped_nv], ref_lse, atol=5e-2, rtol=5e-2, name="lse"
    )
    self._assert_allclose(
        dx[:clamped_nv], ref_dx, atol=5e-2, rtol=5e-2, name="dx"
    )
    if dw is not None:
      self._assert_allclose(dw, ref_dw, atol=5e-2, rtol=5e-2, name="dw")

  def test_kernel_num_valid_rows_no_recompilation(self):
    b_dim, h_dim, v_dim = 2048, 512, 2048
    x, labels, w = numerics.random_initialize(
        (
            jax.ShapeDtypeStruct((b_dim, h_dim), jnp.bfloat16),
            numerics.RangedArrayInitializer((b_dim,), jnp.int32, 0, v_dim),
            jax.ShapeDtypeStruct((h_dim, v_dim), jnp.bfloat16),
        ),
        seed=42,
    )
    trace_count = 0

    @jax.jit
    def fwd_bwd(x_in, labels_in, w_in, nv_in):
      nonlocal trace_count
      trace_count += 1
      loss, lse = (
          kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
              x_in,
              labels_in,
              w_in,
              b_block_size=1024,
              h_block_size=512,
              v_block_size=1024,
              reduction="mean",
              num_valid_rows=nv_in,
          )
      )
      dx, dw = kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
          1.0,
          lse,
          x_in,
          labels_in,
          w_in,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          reduction="mean",
          num_valid_rows=nv_in,
      )
      return loss, lse, dx, dw

    for nv in (0, 2048, 500, 1024, 0):
      loss, lse, dx, dw = fwd_bwd(x, labels, w, jnp.int32(nv))
      if nv == 0:
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(jnp.all(lse == 0.0))
        self.assertTrue(jnp.all(dx == 0.0))
        self.assertTrue(jnp.all(dw == 0.0))
      else:
        ref_loss, ref_lse = (
            reference.linear_softmax_cross_entropy_loss_fwd_reference(
                x[:nv].astype(jnp.float32),
                labels[:nv],
                w.astype(jnp.float32),
                reduction="mean",
            )
        )
        ref_dx, ref_dw = (
            reference.linear_softmax_cross_entropy_loss_bwd_reference(
                1.0,
                ref_lse,
                x[:nv].astype(jnp.float32),
                labels[:nv],
                w.astype(jnp.float32),
                reduction="mean",
            )
        )
        self._assert_allclose(
            loss, ref_loss, atol=5e-2, rtol=5e-2, name=f"loss_nv_{nv}"
        )
        self._assert_allclose(
            lse[:nv], ref_lse, atol=5e-2, rtol=5e-2, name=f"lse_nv_{nv}"
        )
        self.assertTrue(jnp.all(lse[nv:] == 0.0))
        self._assert_allclose(
            dx[:nv], ref_dx, atol=5e-2, rtol=5e-2, name=f"dx_nv_{nv}"
        )
        self.assertTrue(jnp.all(dx[nv:] == 0.0))
        self._assert_allclose(
            dw, ref_dw, atol=5e-2, rtol=5e-2, name=f"dw_nv_{nv}"
        )
    self.assertEqual(trace_count, 1)

  def test_kernel_num_valid_rows_clamps_wide_integers(self):
    int32_max = jnp.iinfo(jnp.int32).max
    int32_min = jnp.iinfo(jnp.int32).min
    for raw_nv, expected in (
        (jnp.uint32(2**31 + 100), int32_max),
        (jnp.uint32(2**32 - 1), int32_max),
        (2**40, int32_max),
        (-(2**40), int32_min),
    ):
      prepared = kernel._prepare_num_valid_rows(raw_nv)
      self.assertIsNotNone(prepared)
      self.assertEqual(int(prepared[0]), expected)
    with jax.enable_x64():
      for raw_nv, expected in (
          (jnp.int64(2**40), int32_max),
          (jnp.int64(-(2**40)), int32_min),
      ):
        prepared = kernel._prepare_num_valid_rows(raw_nv)
        self.assertIsNotNone(prepared)
        self.assertEqual(int(prepared[0]), expected)

    b_dim, h_dim, v_dim = 1024, 512, 1024
    x, labels, w = numerics.random_initialize(
        (
            jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32),
            numerics.RangedArrayInitializer((b_dim,), jnp.int32, 0, v_dim),
            jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32),
        ),
        seed=42,
    )
    nv_overflow = jnp.uint32(2**31 + 100)
    ref_loss, ref_lse = (
        reference.linear_softmax_cross_entropy_loss_fwd_reference(
            x, labels, w, reduction="mean"
        )
    )
    ref_dx, ref_dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
        1.0, ref_lse, x, labels, w, reduction="mean"
    )
    for nv_high in (nv_overflow, 2**40):
      loss, lse = (
          kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
              x,
              labels,
              w,
              b_block_size=1024,
              h_block_size=512,
              v_block_size=1024,
              reduction="mean",
              num_valid_rows=nv_high,
          )
      )
      dx, dw = kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
          1.0,
          lse,
          x,
          labels,
          w,
          b_block_size=1024,
          h_block_size=512,
          v_block_size=1024,
          reduction="mean",
          num_valid_rows=nv_high,
      )
      self._assert_allclose(loss, ref_loss, atol=5e-2, rtol=5e-2, name="loss")
      self._assert_allclose(dx, ref_dx, atol=5e-2, rtol=5e-2, name="dx")
      self._assert_allclose(dw, ref_dw, atol=5e-2, rtol=5e-2, name="dw")

    loss_neg, lse_neg = (
        kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
            x,
            labels,
            w,
            b_block_size=1024,
            h_block_size=512,
            v_block_size=1024,
            reduction="mean",
            num_valid_rows=-(2**40),
        )
    )
    dx_neg, dw_neg = (
        kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
            1.0,
            lse_neg,
            x,
            labels,
            w,
            b_block_size=1024,
            h_block_size=512,
            v_block_size=1024,
            reduction="mean",
            num_valid_rows=-(2**40),
        )
    )
    self.assertEqual(float(loss_neg), 0.0)
    self.assertTrue(jnp.all(lse_neg == 0.0))
    self.assertTrue(jnp.all(dx_neg == 0.0))
    self.assertTrue(jnp.all(dw_neg == 0.0))

  def test_kernel_num_valid_rows_invalid_shape_raises(self):
    x, labels, w = numerics.random_initialize(
        (
            jax.ShapeDtypeStruct((1024, 512), jnp.float32),
            numerics.RangedArrayInitializer((1024,), jnp.int32, 0, 1024),
            jax.ShapeDtypeStruct((512, 1024), jnp.float32),
        ),
        seed=42,
    )
    lse = jnp.zeros((1024,), dtype=jnp.float32)
    bad_nv = jnp.array([100, 200], dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "scalar or shape"):
      kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
          x, labels, w, num_valid_rows=bad_nv
      )
    with self.assertRaisesRegex(ValueError, "scalar or shape"):
      kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
          1.0, lse, x, labels, w, num_valid_rows=bad_nv
      )
    for bad_dtype_nv in (
        jnp.array(3.5, dtype=jnp.float32),
        jnp.array(True),
        True,
    ):
      with self.assertRaisesRegex(ValueError, "integer dtype"):
        kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
            x, labels, w, num_valid_rows=bad_dtype_nv
        )
      with self.assertRaisesRegex(ValueError, "integer dtype"):
        kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
            1.0, lse, x, labels, w, num_valid_rows=bad_dtype_nv
        )


class HeuristicConfigTest(parameterized.TestCase):

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  @parameterized.named_parameters(
      dict(
          testcase_name="vmem_16mb",
          b_dim=4096,
          h_dim=512,
          v_dim=32768,
          vmem_limit_bytes=16 * 1024 * 1024,
          expected_config=kernel.Config(
              b_block_size=1024, h_block_size=512, v_block_size=512
          ),
      ),
      dict(
          testcase_name="vmem_32mb",
          b_dim=4096,
          h_dim=512,
          v_dim=32768,
          vmem_limit_bytes=32 * 1024 * 1024,
          expected_config=kernel.Config(
              b_block_size=1024, h_block_size=512, v_block_size=1024
          ),
      ),
      dict(
          testcase_name="vmem_57mb",
          b_dim=4096,
          h_dim=512,
          v_dim=32768,
          vmem_limit_bytes=57 * 1024 * 1024,
          expected_config=kernel.Config(
              b_block_size=1024, h_block_size=512, v_block_size=2048
          ),
      ),
  )
  def test_get_heuristic_fwd_config(
      self,
      b_dim,
      h_dim,
      v_dim,
      vmem_limit_bytes,
      expected_config,
      dtype=jnp.float32,
  ):
    config = kernel.get_heuristic_fwd_config(
        b_dim=b_dim,
        h_dim=h_dim,
        v_dim=v_dim,
        dtype=dtype,  # pyrefly: ignore[bad-argument-type]
        vmem_limit_bytes=vmem_limit_bytes,
    )
    self.assertEqual(config, expected_config)

    op_config = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLoss.get_heuristic_fwd_config(
        b_dim=b_dim,
        h_dim=h_dim,
        v_dim=v_dim,
        dtype=dtype,  # pyrefly: ignore[bad-argument-type]
        vmem_limit_bytes=vmem_limit_bytes,
    )
    self.assertEqual(op_config, expected_config)

    self.assertEqual(b_dim % config.b_block_size, 0)
    self.assertEqual(h_dim % config.h_block_size, 0)
    self.assertEqual(v_dim % config.v_block_size, 0)

    vmem_used = kernel._calculate_fwd_vmem_bytes(
        config.b_block_size,
        config.h_block_size,
        config.v_block_size,
        dtype=dtype,  # pyrefly: ignore[bad-argument-type]
    )
    self.assertLessEqual(vmem_used, vmem_limit_bytes)

  @parameterized.named_parameters(
      dict(
          testcase_name="vmem_16mb",
          b_dim=4096,
          h_dim=512,
          v_dim=32768,
          vmem_limit_bytes=16 * 1024 * 1024,
          expected_v_block_size=128,
          expected_single_w_h1_v_block_size=256,
      ),
      dict(
          testcase_name="vmem_32mb",
          b_dim=4096,
          h_dim=512,
          v_dim=32768,
          vmem_limit_bytes=32 * 1024 * 1024,
          expected_v_block_size=512,
          expected_single_w_h1_v_block_size=1024,
      ),
      dict(
          testcase_name="vmem_57mb",
          b_dim=4096,
          h_dim=512,
          v_dim=32768,
          vmem_limit_bytes=57 * 1024 * 1024,
          expected_v_block_size=1024,
          expected_single_w_h1_v_block_size=2048,
      ),
  )
  def test_get_heuristic_bwd_config(
      self,
      b_dim,
      h_dim,
      v_dim,
      vmem_limit_bytes,
      expected_v_block_size,
      expected_single_w_h1_v_block_size,
      dtype=jnp.float32,
  ):
    tpu_info = pltpu.get_tpu_info()
    single_w_h1 = kernel._is_single_w_h1(h_dim, h_dim, tpu_info.generation)
    expected_config = kernel.Config(
        b_block_size=1024,
        h_block_size=512,
        v_block_size=(
            expected_single_w_h1_v_block_size
            if single_w_h1
            else expected_v_block_size
        ),
    )
    config = kernel.get_heuristic_bwd_config(
        b_dim=b_dim,
        h_dim=h_dim,
        v_dim=v_dim,
        dtype=dtype,  # pyrefly: ignore[bad-argument-type]
        vmem_limit_bytes=vmem_limit_bytes,
    )
    self.assertEqual(config, expected_config)

    op_config = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp.get_heuristic_bwd_config(
        b_dim=b_dim,
        h_dim=h_dim,
        v_dim=v_dim,
        dtype=dtype,  # pyrefly: ignore[bad-argument-type]
        vmem_limit_bytes=vmem_limit_bytes,
    )
    self.assertEqual(op_config, expected_config)

    self.assertEqual(b_dim % config.b_block_size, 0)
    self.assertEqual(h_dim % config.h_block_size, 0)
    self.assertEqual(v_dim % config.v_block_size, 0)

    vmem_used = kernel._calculate_bwd_vmem_bytes(
        config.b_block_size,
        config.h_block_size,
        config.v_block_size,
        dtype=dtype,  # pyrefly: ignore[bad-argument-type]
        single_w_h1=kernel._is_single_w_h1(
            h_dim, config.h_block_size, tpu_info.generation
        ),
    )
    self.assertLessEqual(vmem_used, vmem_limit_bytes)

  @parameterized.named_parameters(
      dict(testcase_name="h1024", h_dim=1024),
      dict(testcase_name="h640", h_dim=640),
      dict(testcase_name="h520", h_dim=520),
      dict(testcase_name="h768", h_dim=768),
      dict(testcase_name="h256", h_dim=256),
      dict(testcase_name="h200", h_dim=200),
      dict(testcase_name="h2048", h_dim=2048),
      dict(testcase_name="h4096", h_dim=4096),
  )
  def test_heuristic_bwd_never_two_h_blocks(self, h_dim: int):
    config = kernel.get_heuristic_bwd_config(
        b_dim=4096,
        h_dim=h_dim,
        v_dim=119548,
        dtype=jnp.dtype(jnp.float32),
    )
    num_h_blocks = math.ceil(h_dim / config.h_block_size)
    self.assertNotEqual(
        num_h_blocks,
        2,
        f"h_dim={h_dim} yielded exactly 2 H blocks ({config.h_block_size=}), "
        "triggering the slow single-buffered x_grad fallback.",
    )
    for vmem_mb in (16, 32):
      cfg_constrained = kernel.get_heuristic_bwd_config(
          b_dim=4096,
          h_dim=h_dim,
          v_dim=32768,
          dtype=jnp.dtype(jnp.float32),
          vmem_limit_bytes=vmem_mb * 1024 * 1024,
      )
      self.assertNotEqual(
          math.ceil(h_dim / cfg_constrained.h_block_size),
          2,
          f"h_dim={h_dim} at {vmem_mb}MB VMEM yielded exactly 2 H blocks.",
      )

  def test_high_precision_vmem_shrinks_bwd_v_block(self):
    tpu_7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    with mock.patch.object(
        pltpu, "get_tpu_info", return_value=tpu_7x, autospec=True
    ):
      cfg_none = kernel.get_heuristic_bwd_config(
          1024, 512, 2048, dtype=jnp.dtype(jnp.float32)
      )
      cfg_default = kernel.get_heuristic_bwd_config(
          1024,
          512,
          2048,
          dtype=jnp.dtype(jnp.float32),
          precision=jax.lax.Precision.DEFAULT,
      )
      cfg_high = kernel.get_heuristic_bwd_config(
          1024,
          512,
          2048,
          dtype=jnp.dtype(jnp.float32),
          precision=jax.lax.Precision.HIGH,
      )
      cfg_highest = kernel.get_heuristic_bwd_config(
          1024,
          512,
          2048,
          dtype=jnp.dtype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )
    self.assertEqual(cfg_default, cfg_none)
    self.assertLess(cfg_high.v_block_size, cfg_default.v_block_size)
    self.assertLessEqual(cfg_highest.v_block_size, cfg_high.v_block_size)

  def test_precision_vmem_bytes_fwd_and_bwd(self):
    bt, ht, vt = 1024, 512, 2048
    bf16 = jnp.dtype(jnp.bfloat16)
    f32 = jnp.dtype(jnp.float32)

    # Pure bf16 forward stays at DEFAULT with zero precision overhead.
    fwd_bf16_def = kernel._calculate_fwd_vmem_bytes(
        bt, ht, vt, dtype=bf16, precision=jax.lax.Precision.DEFAULT
    )
    self.assertEqual(
        kernel._calculate_fwd_vmem_bytes(
            bt, ht, vt, dtype=bf16, precision=jax.lax.Precision.HIGHEST
        ),
        fwd_bf16_def,
    )
    # Forward with any f32 operand adds 4 B/elem (HIGH) or 8 B/elem (HIGHEST).
    fwd_f32_def = kernel._calculate_fwd_vmem_bytes(
        bt, ht, vt, dtype=f32, precision=jax.lax.Precision.DEFAULT
    )
    self.assertEqual(
        kernel._calculate_fwd_vmem_bytes(
            bt, ht, vt, dtype=f32, precision=jax.lax.Precision.HIGH
        )
        - fwd_f32_def,
        (bt * ht + ht * vt) * 4,
    )
    self.assertEqual(
        kernel._calculate_fwd_vmem_bytes(
            bt,
            ht,
            vt,
            dtype=f32,
            w_dtype=bf16,
            precision=jax.lax.Precision.HIGHEST,
        )
        - kernel._calculate_fwd_vmem_bytes(
            bt,
            ht,
            vt,
            dtype=f32,
            w_dtype=bf16,
            precision=jax.lax.Precision.DEFAULT,
        ),
        2 * (bt * ht + ht * vt) * 4,
    )

    # Backward HIGH charges full 4 B/elem for s, w, and x on both bf16 and f32.
    for dt in (bf16, f32):
      bwd_def = kernel._calculate_bwd_vmem_bytes(
          bt, ht, vt, dtype=dt, precision=jax.lax.Precision.DEFAULT
      )
      bwd_high = kernel._calculate_bwd_vmem_bytes(
          bt, ht, vt, dtype=dt, precision=jax.lax.Precision.HIGH
      )
      bwd_highest = kernel._calculate_bwd_vmem_bytes(
          bt, ht, vt, dtype=dt, precision=jax.lax.Precision.HIGHEST
      )
      self.assertEqual(bwd_high - bwd_def, (bt * vt + ht * vt + bt * ht) * 4)
      self.assertEqual(
          bwd_highest - bwd_def, (2 * bt * vt + ht * vt + bt * ht) * 4
      )

    # With compute_w_grad=False and pure bf16, x skips precision overhead.
    bwd_dx_def = kernel._calculate_bwd_vmem_bytes(
        bt,
        ht,
        vt,
        dtype=bf16,
        compute_w_grad=False,
        precision=jax.lax.Precision.DEFAULT,
    )
    self.assertEqual(
        kernel._calculate_bwd_vmem_bytes(
            bt,
            ht,
            vt,
            dtype=bf16,
            compute_w_grad=False,
            precision=jax.lax.Precision.HIGH,
        )
        - bwd_dx_def,
        (bt * vt + ht * vt) * 4,
    )
    self.assertEqual(
        kernel._calculate_bwd_vmem_bytes(
            bt,
            ht,
            vt,
            dtype=bf16,
            compute_w_grad=False,
            precision=jax.lax.Precision.HIGHEST,
        )
        - bwd_dx_def,
        (2 * bt * vt + ht * vt) * 4,
    )
    # Mixed-dtype compute_w_grad=False still upcasts/splits x in x @ w.
    self.assertEqual(
        kernel._calculate_bwd_vmem_bytes(
            bt,
            ht,
            vt,
            dtype=f32,
            w_dtype=bf16,
            compute_w_grad=False,
            precision=jax.lax.Precision.HIGH,
        )
        - kernel._calculate_bwd_vmem_bytes(
            bt,
            ht,
            vt,
            dtype=f32,
            w_dtype=bf16,
            compute_w_grad=False,
            precision=jax.lax.Precision.DEFAULT,
        ),
        (bt * vt + ht * vt + bt * ht) * 4,
    )

  def test_precision_vmem_fwd_large_vocab_and_autotuning_configs(self):
    tpu_7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    f32 = jnp.dtype(jnp.float32)
    with mock.patch.object(
        pltpu, "get_tpu_info", return_value=tpu_7x, autospec=True
    ):
      fwd_def = kernel.get_heuristic_fwd_config(
          1024, 1024, 3000, dtype=f32, precision=jax.lax.Precision.DEFAULT
      )
      fwd_high = kernel.get_heuristic_fwd_config(
          1024, 1024, 3000, dtype=f32, precision=jax.lax.Precision.HIGH
      )
      fwd_highest = kernel.get_heuristic_fwd_config(
          1024, 1024, 3000, dtype=f32, precision=jax.lax.Precision.HIGHEST
      )
      lv_fwd_def = kernel.get_heuristic_fwd_config(
          4096, 2048, 65536, dtype=f32, precision=jax.lax.Precision.DEFAULT
      )
      lv_fwd_high = kernel.get_heuristic_fwd_config(
          4096, 2048, 65536, dtype=f32, precision=jax.lax.Precision.HIGH
      )
      lv_fwd_highest = kernel.get_heuristic_fwd_config(
          4096, 2048, 65536, dtype=f32, precision=jax.lax.Precision.HIGHEST
      )
      lv_bwd_def = kernel.get_heuristic_bwd_config(
          4096, 4096, 65536, dtype=f32, precision=jax.lax.Precision.DEFAULT
      )
      lv_bwd_high = kernel.get_heuristic_bwd_config(
          4096, 4096, 65536, dtype=f32, precision=jax.lax.Precision.HIGH
      )
      lv_bwd_highest = kernel.get_heuristic_bwd_config(
          4096, 4096, 65536, dtype=f32, precision=jax.lax.Precision.HIGHEST
      )

      fwd_op = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
      x_fwd = jax.ShapeDtypeStruct((1024, 1024), f32)
      labels = jax.ShapeDtypeStruct((1024,), jnp.int32)
      w_fwd = jax.ShapeDtypeStruct((1024, 2048), f32)
      fwd_cfgs_def = fwd_op._get_autotuning_configs(
          fwd_op.bind(x_fwd, labels, w_fwd, precision=jax.lax.Precision.DEFAULT)
      )
      fwd_cfgs_high = fwd_op._get_autotuning_configs(
          fwd_op.bind(x_fwd, labels, w_fwd, precision=jax.lax.Precision.HIGH)
      )
      fwd_cfgs_highest = fwd_op._get_autotuning_configs(
          fwd_op.bind(x_fwd, labels, w_fwd, precision=jax.lax.Precision.HIGHEST)
      )

      vjp_op = (
          pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp()
      )
      x_bwd = jax.ShapeDtypeStruct((1024, 512), f32)
      w_bwd = jax.ShapeDtypeStruct((512, 2048), f32)
      lse = jax.ShapeDtypeStruct((1024,), f32)
      scalar = jax.ShapeDtypeStruct((), f32)
      vjp_cfgs_def = vjp_op._get_autotuning_configs(
          vjp_op.bind(
              (lse,),
              scalar,
              scalar,
              x_bwd,
              labels,
              w_bwd,
              precision=jax.lax.Precision.DEFAULT,
          )
      )
      vjp_cfgs_high = vjp_op._get_autotuning_configs(
          vjp_op.bind(
              (lse,),
              scalar,
              scalar,
              x_bwd,
              labels,
              w_bwd,
              precision=jax.lax.Precision.HIGH,
          )
      )
      vjp_cfgs_highest = vjp_op._get_autotuning_configs(
          vjp_op.bind(
              (lse,),
              scalar,
              scalar,
              x_bwd,
              labels,
              w_bwd,
              precision=jax.lax.Precision.HIGHEST,
          )
      )

    self.assertLess(fwd_high.v_block_size, fwd_def.v_block_size)
    self.assertLess(fwd_highest.v_block_size, fwd_high.v_block_size)
    self.assertLess(lv_fwd_high.v_block_size, lv_fwd_def.v_block_size)
    self.assertLess(lv_fwd_highest.v_block_size, lv_fwd_high.v_block_size)
    self.assertEqual(lv_bwd_def.b_block_size, 2048)
    self.assertLess(lv_bwd_high.v_block_size, lv_bwd_def.v_block_size)
    self.assertLessEqual(lv_bwd_highest.v_block_size, lv_bwd_high.v_block_size)
    self.assertNotEmpty(fwd_cfgs_highest)
    self.assertLessEqual(fwd_cfgs_highest, fwd_cfgs_high)
    self.assertLess(fwd_cfgs_high, fwd_cfgs_def)
    self.assertNotEmpty(vjp_cfgs_highest)
    self.assertLessEqual(vjp_cfgs_highest, vjp_cfgs_high)
    self.assertLess(vjp_cfgs_high, vjp_cfgs_def)


class CostEstimateTest(parameterized.TestCase):

  def test_fwd_cost_estimate(self):
    b, h, v = 1024, 512, 2048
    x = jax.ShapeDtypeStruct(shape=(b, h), dtype=jnp.bfloat16)
    labels = jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.int32)
    w = jax.ShapeDtypeStruct(shape=(h, v), dtype=jnp.bfloat16)
    out_type = [
        jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.float32),
        jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.float32),
    ]

    cost = kernel.linear_softmax_cross_entropy_loss_fwd_cost_estimate(
        x=x, labels=labels, w=w, out_type=out_type
    )

    expected_matmul_flops = 2 * b * h * v
    expected_reduction_flops = 2 * b * v + b
    expected_flops = expected_matmul_flops + expected_reduction_flops
    expected_transcendentals = b * v + b
    expected_bytes = b * h * 2 + b * 4 + h * v * 2 + b * 4 + b * 4

    self.assertEqual(cost.flops, expected_flops)
    self.assertEqual(cost.transcendentals, expected_transcendentals)
    self.assertEqual(cost.bytes_accessed, expected_bytes)

  def test_bwd_cost_estimate(self):
    b, h, v = 1024, 512, 2048
    dout = jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.float32)
    x = jax.ShapeDtypeStruct(shape=(b, h), dtype=jnp.bfloat16)
    labels = jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.int32)
    w = jax.ShapeDtypeStruct(shape=(h, v), dtype=jnp.bfloat16)
    lse = jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.float32)
    out_type = [
        jax.ShapeDtypeStruct(shape=(1, b, h), dtype=jnp.float32),
        jax.ShapeDtypeStruct(shape=(h, v), dtype=jnp.float32),
    ]

    cost = kernel.linear_softmax_cross_entropy_loss_bwd_cost_estimate(
        dout=dout, x=x, labels=labels, w=w, lse=lse, out_type=out_type
    )

    expected_matmul_flops = 3 * (2 * b * h * v)
    expected_softmax_flops = 3 * b * v
    expected_flops = expected_matmul_flops + expected_softmax_flops
    expected_transcendentals = b * v
    expected_bytes = (
        b * 4 + b * h * 2 + b * 4 + h * v * 2 + b * 4 + b * h * 4 + h * v * 4
    )

    self.assertEqual(cost.flops, expected_flops)
    self.assertEqual(cost.transcendentals, expected_transcendentals)
    self.assertEqual(cost.bytes_accessed, expected_bytes)

  def test_bwd_cost_estimate_without_w_grad(self):
    b, h, v = 1024, 512, 2048
    dout = jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.float32)
    x = jax.ShapeDtypeStruct(shape=(b, h), dtype=jnp.bfloat16)
    labels = jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.int32)
    w = jax.ShapeDtypeStruct(shape=(h, v), dtype=jnp.bfloat16)
    lse = jax.ShapeDtypeStruct(shape=(b,), dtype=jnp.float32)
    out_type = [jax.ShapeDtypeStruct(shape=(1, b, h), dtype=jnp.float32)]

    cost = kernel.linear_softmax_cross_entropy_loss_bwd_cost_estimate(
        dout=dout,
        x=x,
        labels=labels,
        w=w,
        lse=lse,
        out_type=out_type,
        compute_w_grad=False,
    )
    cost_default_out = (
        kernel.linear_softmax_cross_entropy_loss_bwd_cost_estimate(
            dout=dout,
            x=x,
            labels=labels,
            w=w,
            lse=lse,
            compute_w_grad=False,
        )
    )

    expected_flops = 2 * (2 * b * h * v) + 3 * b * v
    expected_bytes = b * 4 + b * h * 2 + b * 4 + h * v * 2 + b * 4 + b * h * 4
    self.assertEqual(cost.flops, expected_flops)
    self.assertEqual(cost.transcendentals, b * v)
    self.assertEqual(cost.bytes_accessed, expected_bytes)
    self.assertEqual(cost_default_out, cost)

    # Verify the backward kernel builder passes w_grad output bytes to
    # `pl.kernel`'s cost_estimate only when compute_w_grad=True.
    captured_costs: dict[bool, Any] = {}

    def _capture_kernel(*, out_type, cost_estimate, **kwargs):
      del kwargs
      captured_costs[len(out_type) == 2] = cost_estimate

      def _decorate(fn):
        del fn
        return lambda *args: [
            jnp.zeros(spec.shape, spec.dtype) for spec in out_type
        ]

      return _decorate

    with (
        mock.patch.object(
            kernel.pltpu,
            "get_tpu_info",
            return_value=_mock_tpu_info(),
            autospec=True,
        ),
        mock.patch.object(
            kernel.pl, "kernel", side_effect=_capture_kernel, autospec=True
        ),
    ):
      for compute_w_grad in (True, False):
        jax.eval_shape(
            lambda d, xv, lab, wv, lv, cwg=compute_w_grad: (
                kernel.linear_softmax_cross_entropy_loss_backward_pallas_kernel(
                    d,
                    xv,
                    lab,
                    wv,
                    lv,
                    b_dim=b,
                    h_dim=h,
                    v_dim=v,
                    preferred_element_type=jnp.dtype(jnp.float32),
                    b_block_size=1024,
                    h_block_size=512,
                    v_block_size=1024,
                    compute_w_grad=cwg,
                )
            ),
            dout,
            x,
            labels,
            w,
            lse,
        )
    self.assertEqual(
        captured_costs[True].bytes_accessed
        - captured_costs[False].bytes_accessed,
        h * v * 4,
    )

  def test_bwd_vmem_and_heuristic_without_w_grad(self):
    vmem_with = kernel._calculate_bwd_vmem_bytes(
        1024, 512, 2048, dtype=jnp.dtype(jnp.bfloat16), compute_w_grad=True
    )
    vmem_without = kernel._calculate_bwd_vmem_bytes(
        1024, 512, 2048, dtype=jnp.dtype(jnp.bfloat16), compute_w_grad=False
    )
    self.assertLess(vmem_without, vmem_with)

    vmem_h1_with = kernel._calculate_bwd_vmem_bytes(
        1024,
        512,
        2048,
        dtype=jnp.dtype(jnp.bfloat16),
        single_w_h1=True,
        compute_w_grad=True,
    )
    vmem_h1_without = kernel._calculate_bwd_vmem_bytes(
        1024,
        512,
        2048,
        dtype=jnp.dtype(jnp.bfloat16),
        single_w_h1=True,
        compute_w_grad=False,
    )
    self.assertEqual(vmem_h1_with - vmem_h1_without, 512 * 2048 * 16)

    mock_tpu_info = _mock_tpu_info()
    with mock.patch.object(
        kernel.pltpu,
        "get_tpu_info",
        return_value=mock_tpu_info,
        autospec=True,
    ):
      vmem_limit = 32 * 1024 * 1024
      cfg_with = kernel.get_heuristic_bwd_config(
          4096,
          512,
          32768,
          dtype=jnp.dtype(jnp.bfloat16),
          vmem_limit_bytes=vmem_limit,
          compute_w_grad=True,
      )
      cfg_without = kernel.get_heuristic_bwd_config(
          4096,
          512,
          32768,
          dtype=jnp.dtype(jnp.bfloat16),
          vmem_limit_bytes=vmem_limit,
          compute_w_grad=False,
      )
    self.assertGreater(cfg_without.v_block_size, cfg_with.v_block_size)
    self.assertLessEqual(
        kernel._calculate_bwd_vmem_bytes(
            cfg_without.b_block_size,
            cfg_without.h_block_size,
            cfg_without.v_block_size,
            dtype=jnp.dtype(jnp.bfloat16),
            compute_w_grad=False,
        ),
        vmem_limit,
    )

    vmem_64mb = 64 * 1024 * 1024
    mock_64mb = _mock_tpu_info(vmem_capacity_bytes=vmem_64mb)
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", return_value=mock_64mb, autospec=True
    ):
      cfg_lv_with = kernel.get_heuristic_bwd_config(
          4096,
          4096,
          65536,
          dtype=jnp.dtype(jnp.float32),
          vmem_limit_bytes=None,
          compute_w_grad=True,
      )
      cfg_lv_without = kernel.get_heuristic_bwd_config(
          4096,
          4096,
          65536,
          dtype=jnp.dtype(jnp.float32),
          vmem_limit_bytes=None,
          compute_w_grad=False,
      )
    self.assertEqual(cfg_lv_with.b_block_size, 2048)
    self.assertEqual(cfg_lv_without.b_block_size, 2048)
    self.assertGreater(cfg_lv_without.v_block_size, cfg_lv_with.v_block_size)
    self.assertLessEqual(
        kernel._calculate_bwd_vmem_bytes(
            cfg_lv_without.b_block_size,
            cfg_lv_without.h_block_size,
            cfg_lv_without.v_block_size,
            dtype=jnp.dtype(jnp.float32),
            compute_w_grad=False,
        ),
        int(0.95 * vmem_64mb),
    )


class SafeInputOutputBufferCountTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="out_1_passthrough",
          requested=(2, 1),
          revisit_distance=2,
          expected=(2, 1),
      ),
      dict(
          testcase_name="none_revisit_passthrough",
          requested=(2, 2),
          revisit_distance=None,
          expected=(2, 2),
      ),
      dict(
          testcase_name="distance_1_passthrough",
          requested=(2, 2),
          revisit_distance=1,
          expected=(2, 2),
      ),
      dict(
          testcase_name="distance_2_fallback",
          requested=(2, 2),
          revisit_distance=2,
          expected=(2, 1),
      ),
      dict(
          testcase_name="distance_3_safe",
          requested=(2, 2),
          revisit_distance=3,
          expected=(2, 2),
      ),
      dict(
          testcase_name="in_1_out_2_distance_2_safe",
          requested=(1, 2),
          revisit_distance=2,
          expected=(1, 2),
      ),
      dict(
          testcase_name="in_3_out_2_distance_2_fallback",
          requested=(3, 2),
          revisit_distance=2,
          expected=(2, 1),
      ),
      dict(
          testcase_name="in_3_out_1_distance_2_fallback",
          requested=(3, 1),
          revisit_distance=2,
          expected=(2, 1),
      ),
      dict(
          testcase_name="int_input_safe",
          requested=2,
          revisit_distance=2,
          expected=2,
      ),
      dict(
          testcase_name="int_input_fallback",
          requested=3,
          revisit_distance=2,
          expected=(2, 1),
      ),
  )
  def test_safe_input_output_buffer_count(
      self,
      requested: tuple[int, int] | int,
      revisit_distance: int | None,
      expected: tuple[int, int] | int,
  ):
    actual = kernel._safe_input_output_buffer_count(requested, revisit_distance)
    self.assertEqual(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="h2_b1_22",
          num_b_blocks=1,
          num_h_blocks=2,
          num_v_blocks_per_core=8,
          requested=(2, 2),
          expected_revisit=2,
          expected_buf=(2, 1),
      ),
      dict(
          testcase_name="h2_b4_23",
          num_b_blocks=4,
          num_h_blocks=2,
          num_v_blocks_per_core=8,
          requested=(2, 3),
          expected_revisit=2,
          expected_buf=(2, 1),
      ),
      dict(
          testcase_name="h3_b1_33",
          num_b_blocks=1,
          num_h_blocks=3,
          num_v_blocks_per_core=8,
          requested=(3, 3),
          expected_revisit=3,
          expected_buf=(3, 1),
      ),
      dict(
          testcase_name="h4_b2_33",
          num_b_blocks=2,
          num_h_blocks=4,
          num_v_blocks_per_core=8,
          requested=(3, 3),
          expected_revisit=4,
          expected_buf=(3, 1),
      ),
      dict(
          testcase_name="h5_b2_33_safe",
          num_b_blocks=2,
          num_h_blocks=5,
          num_v_blocks_per_core=8,
          requested=(3, 3),
          expected_revisit=5,
          expected_buf=(3, 3),
      ),
      dict(
          testcase_name="h1_b1_none",
          num_b_blocks=1,
          num_h_blocks=1,
          num_v_blocks_per_core=8,
          requested=(3, 3),
          expected_revisit=None,
          expected_buf=(3, 3),
      ),
      dict(
          testcase_name="h1_b4_v2",
          num_b_blocks=4,
          num_h_blocks=1,
          num_v_blocks_per_core=2,
          requested=(2, 2),
          expected_revisit=2,
          expected_buf=(2, 1),
      ),
      dict(
          testcase_name="h1_b4_v4_safe",
          num_b_blocks=4,
          num_h_blocks=1,
          num_v_blocks_per_core=4,
          requested=(2, 2),
          expected_revisit=4,
          expected_buf=(2, 2),
      ),
  )
  def test_w_grad_revisit_distance_avoids_waw_dma_overlap(
      self,
      num_b_blocks: int,
      num_h_blocks: int,
      num_v_blocks_per_core: int,
      requested: tuple[int, int],
      expected_revisit: int | None,
      expected_buf: tuple[int, int],
  ) -> None:
    revisit = kernel._w_grad_revisit_distance(
        num_b_blocks, num_h_blocks, num_v_blocks_per_core
    )
    self.assertEqual(revisit, expected_revisit)
    self.assertEqual(
        kernel._safe_input_output_buffer_count(requested, revisit),
        expected_buf,
    )


def _mock_tpu_info(**overrides: int) -> kernel.pltpu.TpuInfo:
  """Returns a hermetic TpuInfo based on TPU v6e with the given overrides.

  Uses `get_tpu_info_for_chip` rather than `get_tpu_info` so that tests do not
  depend on (or fail without) the physical device the test runs on.

  Args:
    **overrides: TpuInfo fields to override (e.g. `num_lanes=256`).
  """
  base_info = kernel.pltpu.get_tpu_info_for_chip(
      kernel.pltpu.ChipVersion.TPU_V6E, 1
  )
  overrides.setdefault("vmem_capacity_bytes", 128 * 1024 * 1024)
  return dataclasses.replace(base_info, **overrides)


def _mock_chip_tpu_info(
    chip_version: kernel.pltpu.ChipVersion,
    num_cores: int,
) -> kernel.pltpu.TpuInfo:
  """Returns a hermetic TpuInfo for `chip_version` with `num_cores` cores."""
  base_cores = (
      2
      if chip_version == kernel.pltpu.ChipVersion.TPU_V5P and num_cores == 2
      else 1
  )
  info = kernel.pltpu.get_tpu_info_for_chip(chip_version, base_cores)
  if info.num_cores != num_cores:
    info = dataclasses.replace(info, num_cores=num_cores)
  return info


class LargeVocabHeuristicTest(parameterized.TestCase):
  """Hermetic tests for large-vocabulary fwd/bwd heuristics across TPU chips."""

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu_v5p_2c",
          chip_version=pltpu.ChipVersion.TPU_V5P,
          num_cores=2,
      ),
      dict(
          testcase_name="tpu_v6e_1c",
          chip_version=pltpu.ChipVersion.TPU_V6E,
          num_cores=1,
      ),
      dict(
          testcase_name="tpu_7_1c",
          chip_version=pltpu.ChipVersion.TPU_7,
          num_cores=1,
      ),
      dict(
          testcase_name="tpu_7x_2c",
          chip_version=pltpu.ChipVersion.TPU_7X,
          num_cores=2,
      ),
      dict(
          testcase_name="tpu_8i_2c",
          chip_version=pltpu.ChipVersion.TPU_8I,
          num_cores=2,
      ),
  )
  def test_large_vocab_heuristics_fit_vmem_and_avoid_two_h_blocks(
      self,
      chip_version: pltpu.ChipVersion,
      num_cores: int,
  ) -> None:
    tpu_info = _mock_chip_tpu_info(chip_version, num_cores)
    shapes = (
        (1024, 256, 119548),
        (4096, 256, 119548),
        (1024, 512, 119548),
        (4096, 512, 119548),
        (4096, 640, 119548),
        (4096, 1024, 119548),
        (4096, 2560, 262144),
        (1024, 4096, 128256),
        (16384, 7168, 128256),
    )
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_info
    ):
      vmem_cap = kernel._get_vmem_limit_bytes(fraction=0.95)
      for dtype in (jnp.float16, jnp.bfloat16, jnp.float32):
        # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
        dt = jnp.dtype(dtype)
        for b_dim, h_dim, v_dim in shapes:
          with self.subTest(dtype=dt.name, b=b_dim, h=h_dim, v=v_dim):
            fwd_cfg = kernel.get_heuristic_fwd_config(
                b_dim,
                h_dim,
                v_dim,
                dtype=dt,  # pyrefly: ignore[bad-argument-type]
            )
            self.assertEqual(fwd_cfg.b_block_size % tpu_info.num_lanes, 0)
            self.assertEqual(fwd_cfg.h_block_size % tpu_info.num_lanes, 0)
            self.assertEqual(fwd_cfg.v_block_size % tpu_info.num_lanes, 0)
            self.assertLessEqual(
                kernel._calculate_fwd_vmem_bytes(
                    fwd_cfg.b_block_size,
                    fwd_cfg.h_block_size,
                    fwd_cfg.v_block_size,
                    dtype=dt,  # pyrefly: ignore[bad-argument-type]
                ),
                vmem_cap,
            )

            bwd_cfg = kernel.get_heuristic_bwd_config(
                b_dim,
                h_dim,
                v_dim,
                dtype=dt,  # pyrefly: ignore[bad-argument-type]
            )
            self.assertEqual(bwd_cfg.b_block_size % tpu_info.num_lanes, 0)
            self.assertEqual(bwd_cfg.h_block_size % tpu_info.num_lanes, 0)
            self.assertEqual(bwd_cfg.v_block_size % tpu_info.num_lanes, 0)
            self.assertNotEqual(math.ceil(h_dim / bwd_cfg.h_block_size), 2)
            single_w_h1 = kernel._is_single_w_h1(
                h_dim, bwd_cfg.h_block_size, tpu_info.generation
            )
            self.assertLessEqual(
                kernel._calculate_bwd_vmem_bytes(
                    bwd_cfg.b_block_size,
                    bwd_cfg.h_block_size,
                    bwd_cfg.v_block_size,
                    dtype=dt,  # pyrefly: ignore[bad-argument-type]
                    buffer_count=bwd_cfg.buffer_count,
                    single_w_h1=single_w_h1,
                ),
                vmem_cap,
            )

  def test_fwd_f32_h512_capped_at_2560_and_vmem_fallback(self) -> None:
    """Caps float32 max_vt at 2560 for 256 < ht <= 512 on 64 MiB TPUs."""
    # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
    dt_f32 = jnp.dtype(jnp.float32)
    for chip_version, num_cores in (
        (pltpu.ChipVersion.TPU_7, 1),
        (pltpu.ChipVersion.TPU_7X, 2),
        (pltpu.ChipVersion.TPU_V5P, 2),
    ):
      tpu_info = _mock_chip_tpu_info(chip_version, num_cores)
      with mock.patch.object(
          kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_info
      ):
        cfg = kernel.get_heuristic_fwd_config(
            1024,
            512,
            119548,
            dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
        )
        self.assertLessEqual(cfg.v_block_size, 2560)
        self.assertLessEqual(
            kernel._calculate_fwd_vmem_bytes(
                cfg.b_block_size,
                cfg.h_block_size,
                cfg.v_block_size,
                dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
            ),
            kernel._get_vmem_limit_bytes(fraction=0.95),
        )

    # Verify fallback when _select_effective_fwd_blocks exceeds vmem_cap.
    tpu_info = _mock_chip_tpu_info(pltpu.ChipVersion.TPU_7, 1)
    with (
        mock.patch.object(
            kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_info
        ),
        mock.patch.object(
            kernel,
            "_select_effective_fwd_blocks",
            autospec=True,
            return_value=(1024, 512, 3072),
        ),
    ):
      fallback_cfg = kernel.get_heuristic_fwd_config(
          1024,
          512,
          119548,
          dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
      )
      self.assertLess(fallback_cfg.v_block_size, 3072)
      self.assertLessEqual(
          kernel._calculate_fwd_vmem_bytes(
              fallback_cfg.b_block_size,
              fallback_cfg.h_block_size,
              fallback_cfg.v_block_size,
              dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
          ),
          kernel._get_vmem_limit_bytes(fraction=0.95),
      )

  def test_single_w_h1_vmem_savings_and_b4096_f32_expectations(self) -> None:
    """Models single_w_h1 VMEM savings and b4096_f32 chip expectations."""
    bt, ht, vt = 2048, 256, 1664
    # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
    dt_f32 = jnp.dtype(jnp.float32)
    unfused = kernel._calculate_bwd_vmem_bytes(
        bt,
        ht,
        vt,
        dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
        buffer_count=(2, 2),
        single_w_h1=False,
    )
    fused = kernel._calculate_bwd_vmem_bytes(
        bt,
        ht,
        vt,
        dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
        buffer_count=(2, 2),
        single_w_h1=True,
    )
    expected_savings = (
        bt * ht * 4  # x_grad output (2 buf) vs input_output (3 buf)
        + ht * vt * (2 * 4)  # 1 fewer double-buffered float32 w tile
        + bt * vt * 4  # 1 fewer xw_scratch slot
    )
    self.assertEqual(unfused - fused, expected_savings)

    # On 64 MiB 2-core Gen7 (TPU_7X), single_w_h1 configs fit 0.95 * 64 MiB.
    tpu_7x = _mock_chip_tpu_info(pltpu.ChipVersion.TPU_7X, 2)
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_7x
    ):
      cfg_b4096_f32 = kernel.get_heuristic_bwd_config(
          4096,
          256,
          119548,
          dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
      )
      self.assertEqual(cfg_b4096_f32.b_block_size, 2048)
      self.assertEqual(cfg_b4096_f32.h_block_size, 256)
      self.assertEqual(cfg_b4096_f32.v_block_size, 1664)
      cfg_bf16 = kernel.get_heuristic_bwd_config(
          4096,
          512,
          119548,
          dtype=jnp.dtype(jnp.bfloat16),  # pyrefly: ignore[bad-argument-type]
      )
      self.assertEqual(cfg_bf16.b_block_size, 2048)
      self.assertEqual(cfg_bf16.h_block_size, 512)
      self.assertEqual(cfg_bf16.v_block_size, 1152)

    # >64 MiB chips (128 MiB TPU_V6E, 192 MiB TPU_8I) keep un-clamped tiles.
    tpu_v6e = _mock_chip_tpu_info(pltpu.ChipVersion.TPU_V6E, 1)
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_v6e
    ):
      dt_bf16 = jnp.dtype(jnp.bfloat16)
      fwd_v6e = kernel.get_heuristic_fwd_config(
          1024,
          256,
          119548,
          dtype=dt_bf16,  # pyrefly: ignore[bad-argument-type]
      )
      bwd_v6e = kernel.get_heuristic_bwd_config(
          1024,
          256,
          119548,
          dtype=dt_bf16,  # pyrefly: ignore[bad-argument-type]
      )
      self.assertEqual(fwd_v6e.v_block_size, 6784)
      self.assertEqual(bwd_v6e.v_block_size, 6144)

    tpu_8i = _mock_chip_tpu_info(pltpu.ChipVersion.TPU_8I, 2)
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_8i
    ):
      cfg_8i = kernel.get_heuristic_bwd_config(
          4096,
          256,
          119548,
          dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
      )
      self.assertEqual(cfg_8i.b_block_size, 1024)
      self.assertGreater(cfg_8i.v_block_size, 6144)

    # On 64 MiB 2-core Gen5 (TPU_V5P, unfused), b4096_f32 falls back to 1024.
    tpu_v5p = _mock_chip_tpu_info(pltpu.ChipVersion.TPU_V5P, 2)
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_v5p
    ):
      cfg_v5p = kernel.get_heuristic_bwd_config(
          4096,
          256,
          119548,
          dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
      )
      self.assertEqual(cfg_v5p.b_block_size, 1024)

    # On 1-core chips (TPU_V6E, TPU_7), b4096_f32 keeps b_block_size=1024.
    for chip_version in (pltpu.ChipVersion.TPU_V6E, pltpu.ChipVersion.TPU_7):
      tpu_1c = _mock_chip_tpu_info(chip_version, 1)
      with mock.patch.object(
          kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_1c
      ):
        cfg_1c = kernel.get_heuristic_bwd_config(
            4096,
            256,
            119548,
            dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
        )
        self.assertEqual(cfg_1c.b_block_size, 1024)

  @parameterized.named_parameters(
      dict(testcase_name="int_1", buffer_count=1),
      dict(testcase_name="tuple_1_1", buffer_count=(1, 1)),
      dict(testcase_name="int_2", buffer_count=2),
      dict(testcase_name="tuple_2_2", buffer_count=(2, 2)),
      dict(testcase_name="tuple_3_2", buffer_count=(3, 2)),
      dict(testcase_name="tuple_2_3", buffer_count=(2, 3)),
      dict(testcase_name="tuple_3_3", buffer_count=(3, 3)),
  )
  def test_bwd_heuristic_preserves_buffer_count(
      self, buffer_count: tuple[int, int] | int
  ) -> None:
    """Preserves explicit caller buffer_count across 64 MiB and 192 MiB TPUs."""
    # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
    dt_bf16 = jnp.dtype(jnp.bfloat16)
    for chip_version in (
        pltpu.ChipVersion.TPU_V5P,
        pltpu.ChipVersion.TPU_7X,
        pltpu.ChipVersion.TPU_8I,
    ):
      tpu_info = _mock_chip_tpu_info(chip_version, 2)
      with mock.patch.object(
          kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_info
      ):
        for b_dim, h_dim, v_dim in (
            (4096, 256, 119548),
            (4096, 4096, 128256),
        ):
          with self.subTest(chip=chip_version.name, b=b_dim, h=h_dim):
            cfg = kernel.get_heuristic_bwd_config(
                b_dim,
                h_dim,
                v_dim,
                dtype=dt_bf16,  # pyrefly: ignore[bad-argument-type]
                buffer_count=buffer_count,
            )
            self.assertEqual(cfg.buffer_count, buffer_count)
            self.assertLessEqual(
                kernel._calculate_bwd_vmem_bytes(
                    cfg.b_block_size,
                    cfg.h_block_size,
                    cfg.v_block_size,
                    dtype=dt_bf16,  # pyrefly: ignore[bad-argument-type]
                    buffer_count=cfg.buffer_count,
                    single_w_h1=kernel._is_single_w_h1(
                        h_dim, cfg.h_block_size, tpu_info.generation
                    ),
                ),
                kernel._get_vmem_limit_bytes(fraction=0.95),
            )

  def test_float16_heuristics_match_upcasted_float32_and_direct_bt2048(
      self,
  ) -> None:
    """Verifies float16->float32 normalization and direct bt=2048 VMEM sizing."""
    # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
    dt_f16 = jnp.dtype(jnp.float16)
    dt_bf16 = jnp.dtype(jnp.bfloat16)
    dt_f32 = jnp.dtype(jnp.float32)

    for chip_version, num_cores in (
        (pltpu.ChipVersion.TPU_V5P, 2),
        (pltpu.ChipVersion.TPU_7, 1),
        (pltpu.ChipVersion.TPU_7X, 2),
        (pltpu.ChipVersion.TPU_8I, 2),
    ):
      tpu_info = _mock_chip_tpu_info(chip_version, num_cores)
      with mock.patch.object(
          kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_info
      ):
        for b_dim, h_dim, v_dim in (
            (1024, 512, 119548),
            (4096, 256, 119548),
            (4096, 4096, 128256),
        ):
          with self.subTest(chip=chip_version.name, b=b_dim, h=h_dim):
            self.assertEqual(
                kernel.get_heuristic_fwd_config(
                    b_dim,
                    h_dim,
                    v_dim,
                    dtype=dt_f16,  # pyrefly: ignore[bad-argument-type]
                ),
                kernel.get_heuristic_fwd_config(
                    b_dim,
                    h_dim,
                    v_dim,
                    dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
                ),
            )
            self.assertEqual(
                kernel.get_heuristic_bwd_config(
                    b_dim,
                    h_dim,
                    v_dim,
                    dtype=dt_f16,  # pyrefly: ignore[bad-argument-type]
                ),
                kernel.get_heuristic_bwd_config(
                    b_dim,
                    h_dim,
                    v_dim,
                    dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
                ),
            )

    # Direct VMEM sizing in _select_effective_bwd_blocks avoids fallback on
    # Gen<7 float32 and scales vt directly for larger caller buffer_count.
    tpu_v5p = _mock_chip_tpu_info(pltpu.ChipVersion.TPU_V5P, 2)
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_v5p
    ):
      bt_f32, ht_f32, vt_f32 = kernel._select_effective_bwd_blocks(
          b_dim=4096,
          h_dim=256,
          v_dim=119548,
          dtype_bytes=4,
          b_block_size=1024,
          h_block_size=256,
          v_block_size=1024,
          buffer_count=(2, 2),
      )
      self.assertEqual((bt_f32, ht_f32, vt_f32), (1024, 256, 2432))

      bt_33, ht_33, vt_33 = kernel._select_effective_bwd_blocks(
          b_dim=4096,
          h_dim=256,
          v_dim=119548,
          dtype_bytes=2,
          b_block_size=1024,
          h_block_size=256,
          v_block_size=1024,
          buffer_count=(3, 3),
      )
      self.assertEqual((bt_33, ht_33, vt_33), (2048, 256, 1280))
      cfg_33 = kernel.get_heuristic_bwd_config(
          4096,
          256,
          119548,
          dtype=dt_bf16,  # pyrefly: ignore[bad-argument-type]
          buffer_count=(3, 3),
      )
      self.assertEqual(
          cfg_33,
          kernel.Config(
              b_block_size=2048,
              h_block_size=256,
              v_block_size=1280,
              buffer_count=(3, 3),
          ),
      )


class TpuLaneAndSublaneAlignmentTest(parameterized.TestCase):
  """Tests heuristics and validation on TPUs with non-default lane counts."""

  @parameterized.named_parameters(
      dict(
          testcase_name="default_mxu",
          b_dim=2048,
          h_dim=384,
          v_dim=384,
          tpu_overrides={},
          vmem_limit_bytes=None,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="raw_h_dim_max_below_num_lanes",
          b_dim=2048,
          h_dim=384,
          v_dim=384,
          tpu_overrides=dict(mxu_column_size=128, num_mxus=1),
          vmem_limit_bytes=None,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="raw_h_dim_max_not_multiple_of_num_lanes",
          b_dim=2048,
          h_dim=1008,
          v_dim=1000,
          tpu_overrides=dict(mxu_column_size=128, num_mxus=3),
          vmem_limit_bytes=None,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="h_dim_768",
          b_dim=2048,
          h_dim=768,
          v_dim=4096,
          tpu_overrides={},
          vmem_limit_bytes=None,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="two_h_block_avoidance",
          b_dim=2048,
          h_dim=1024,
          v_dim=4096,
          tpu_overrides={},
          vmem_limit_bytes=None,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="small_dims",
          b_dim=512,
          h_dim=128,
          v_dim=128,
          tpu_overrides={},
          vmem_limit_bytes=None,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="non_power_of_two_batch",
          b_dim=1280,
          h_dim=1280,
          v_dim=2816,
          tpu_overrides={},
          vmem_limit_bytes=None,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="tight_vmem_fallback",
          b_dim=2048,
          h_dim=1024,
          v_dim=4096,
          tpu_overrides={},
          vmem_limit_bytes=1024,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name="num_lanes_384",
          b_dim=4608,
          h_dim=768,
          v_dim=1536,
          tpu_overrides=dict(num_lanes=384),
          vmem_limit_bytes=None,
          dtype=jnp.float32,
      ),
  )
  def test_heuristic_respects_custom_tpu_lane_count(
      self,
      b_dim: int,
      h_dim: int,
      v_dim: int,
      tpu_overrides: dict[str, int],
      vmem_limit_bytes: int | None,
      dtype: jnp.dtype,
  ) -> None:
    """Heuristic block sizes are positive, lane-aligned, and pass validation."""
    overrides = dict(num_lanes=256, num_sublanes=16)
    overrides.update(tpu_overrides)
    mock_tpu_info = _mock_tpu_info(**overrides)
    num_lanes = mock_tpu_info.num_lanes
    x = jnp.zeros((b_dim, h_dim), dtype=dtype)
    labels = jnp.zeros((b_dim,), dtype=jnp.int32)
    w = jnp.zeros((h_dim, v_dim), dtype=dtype)

    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", return_value=mock_tpu_info
    ):
      fwd_cfg = kernel.get_heuristic_fwd_config(
          b_dim, h_dim, v_dim, dtype=dtype, vmem_limit_bytes=vmem_limit_bytes
      )
      bwd_cfg = kernel.get_heuristic_bwd_config(
          b_dim, h_dim, v_dim, dtype=dtype, vmem_limit_bytes=vmem_limit_bytes
      )
      for name, cfg in (("fwd", fwd_cfg), ("bwd", bwd_cfg)):
        with self.subTest(name):
          self.assertGreaterEqual(
              cfg.b_block_size, mock_tpu_info.num_sublanes * num_lanes
          )
          self.assertGreater(cfg.h_block_size, 0)
          self.assertGreater(cfg.v_block_size, 0)
          self.assertEqual(cfg.b_block_size % num_lanes, 0)
          self.assertEqual(cfg.h_block_size % num_lanes, 0)
          self.assertEqual(cfg.v_block_size % num_lanes, 0)
          # Must not raise.
          kernel.validate_inputs(
              x,
              labels,
              w,
              b_block_size=cfg.b_block_size,
              h_block_size=cfg.h_block_size,
              v_block_size=cfg.v_block_size,
          )

  def test_heuristic_avoids_two_h_blocks_in_bwd(self) -> None:
    """The 2-H-block bwd avoidance never yields 2 lane-aligned blocks."""
    mock_tpu_info = _mock_tpu_info(num_lanes=256, num_sublanes=16)
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", return_value=mock_tpu_info
    ):
      fwd_cfg = kernel.get_heuristic_fwd_config(
          2048, 1024, 4096, dtype=jnp.dtype(jnp.bfloat16)
      )
      bwd_cfg = kernel.get_heuristic_bwd_config(
          2048, 1024, 4096, dtype=jnp.dtype(jnp.bfloat16)
      )
    # Precondition: the forward heuristic picks 2 H blocks for this shape.
    self.assertEqual(math.ceil(1024 / fwd_cfg.h_block_size), 2)
    self.assertNotEqual(math.ceil(1024 / bwd_cfg.h_block_size), 2)
    self.assertEqual(bwd_cfg.h_block_size % 256, 0)

  def test_validate_inputs_enforces_lane_alignment(self) -> None:
    """validate_inputs enforces custom lane and sublane alignment."""
    mock_tpu_info = _mock_tpu_info(num_lanes=256, num_sublanes=16)
    x = jnp.zeros((1024, 256), dtype=jnp.float32)
    labels = jnp.zeros((1024,), dtype=jnp.int32)
    w = jnp.zeros((256, 1024), dtype=jnp.float32)

    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", return_value=mock_tpu_info
    ):
      # 256-lane / 16-sublane aligned inputs should pass without raising,
      # including b_block_size < 1024.
      cfg_small_b = kernel.Config(
          b_block_size=256, h_block_size=256, v_block_size=256
      )
      kernel.validate_inputs(
          x,
          labels,
          w,
          b_block_size=cfg_small_b.b_block_size,
          h_block_size=cfg_small_b.h_block_size,
          v_block_size=cfg_small_b.v_block_size,
      )
      kernel.validate_inputs(
          x, labels, w, b_block_size=1280, h_block_size=512, v_block_size=768
      )
      # Non-positive or 128-aligned (not 256-aligned) should raise ValueError.
      for bad_b in (0, -256, 1152):
        with self.assertRaisesRegex(
            ValueError, r"b_block_size must be a positive multiple of 256"
        ):
          kernel.validate_inputs(
              x,
              labels,
              w,
              b_block_size=bad_b,
              h_block_size=256,
              v_block_size=256,
          )
      for bad_h in (0, -256, 128):
        with self.assertRaisesRegex(
            ValueError, r"h_block_size must be a positive multiple of 256"
        ):
          kernel.validate_inputs(
              x,
              labels,
              w,
              b_block_size=1024,
              h_block_size=bad_h,
              v_block_size=256,
          )
      for bad_v in (0, -256, 128):
        with self.assertRaisesRegex(
            ValueError, r"v_block_size must be a positive multiple of 256"
        ):
          kernel.validate_inputs(
              x,
              labels,
              w,
              b_block_size=1024,
              h_block_size=256,
              v_block_size=bad_v,
          )
      # 8-aligned but not 16-aligned sublane dimension should raise ValueError
      w_bad_h = jnp.zeros((248, 1024), dtype=jnp.float32)
      x_bad_h = jnp.zeros((1024, 248), dtype=jnp.float32)
      with self.assertRaisesRegex(
          ValueError, r"hidden dimension of w must be a multiple of 16, got 248"
      ):
        kernel.validate_inputs(
            x_bad_h,
            labels,
            w_bad_h,
            b_block_size=1024,
            h_block_size=256,
            v_block_size=256,
        )


class AutotuningCandidateConfigsTest(parameterized.TestCase):
  """Tests that `_get_autotuning_configs` generates valid candidate search spaces.

  Note: This does NOT test or assert an autotuned "best" config (which is an
  empirical result that can vary across tuning runs, JAX/Pallas releases, or
  hardware platforms). Instead, it unit tests the candidate generation and
  pruning logic to ensure that every candidate configuration admitted into the
  autotuner search space satisfies hardware feasibility invariants:
    1. VMEM capacity: Candidate block sizes fit within hardware VMEM limits
       (calculated via `_calculate_{fwd,bwd}_vmem_bytes`), preventing compiler
       VMEM OOM crashes during fleet-scale autotuning sweeps.
    2. Multi-core partitioning: The number of vocabulary blocks divides evenly
       across cores when >= max_cores, avoiding idle cores or sequencer hangs.
    3. Pipeline safety (bwd): Excludes `ceil(h_dim / h_block_size) == 2` to
       avoid the synchronous `(in, 1)` output-buffer fallback in
       `emit_pipeline`.
  """

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  def test_get_autotuning_configs_fwd(self):
    op = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    x = jnp.zeros((4096, 4096), dtype=jnp.bfloat16)
    labels = jnp.zeros((4096,), dtype=jnp.int32)
    w = jnp.zeros((4096, 119548), dtype=jnp.bfloat16)
    ba = op.bind(x=x, labels=labels, w=w, reduction="sum")
    configs = op._get_autotuning_configs(ba)
    self.assertNotEmpty(configs)

    vmem_limit_bytes = kernel._get_vmem_limit_bytes(fraction=0.95)

    for config in configs:
      # 1. VMEM capacity check
      vmem_used = kernel._calculate_fwd_vmem_bytes(
          config.b_block_size,
          config.h_block_size,
          config.v_block_size,
          dtype=x.dtype,
          w_dtype=w.dtype,
      )
      self.assertLessEqual(vmem_used, vmem_limit_bytes)

  @parameterized.named_parameters(
      ("h_dim_512", 512),
      ("h_dim_1024", 1024),
      ("h_dim_4096", 4096),
  )
  def test_get_autotuning_configs_bwd(self, h_dim: int):
    op_vjp = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp()
    x = jnp.zeros((4096, h_dim), dtype=jnp.bfloat16)
    labels = jnp.zeros((4096,), dtype=jnp.int32)
    w = jnp.zeros((h_dim, 119548), dtype=jnp.bfloat16)
    lse = jnp.zeros((4096,), dtype=jnp.float32)
    dout = jnp.zeros((), dtype=jnp.float32)
    out = jnp.zeros((), dtype=jnp.float32)
    ba = op_vjp.bind(
        residuals=(lse,),
        out=out,
        dout=dout,
        x=x,
        labels=labels,
        w=w,
        reduction="sum",
        return_residuals=False,
    )
    configs = op_vjp._get_autotuning_configs(ba)
    self.assertNotEmpty(configs)

    vmem_limit_bytes = kernel._get_vmem_limit_bytes(fraction=0.95)
    tpu_info = pltpu.get_tpu_info()
    max_cores = tpu_info.num_cores

    for config in configs:
      # 1. VMEM capacity check
      vmem_used = kernel._calculate_bwd_vmem_bytes(
          b_block_size=config.b_block_size,
          h_block_size=config.h_block_size,
          v_block_size=config.v_block_size,
          dtype=x.dtype,
          w_dtype=w.dtype,
          buffer_count=config.buffer_count,
          single_w_h1=kernel._is_single_w_h1(
              h_dim, config.h_block_size, tpu_info.generation
          ),
      )
      self.assertLessEqual(vmem_used, vmem_limit_bytes)

      # 2. Multi-core partitioning compatibility check
      num_v_blocks = math.ceil(119548 / config.v_block_size)
      if max_cores > 1 and num_v_blocks >= max_cores:
        self.assertEqual(num_v_blocks % max_cores, 0)

      # 3. Synchronous (2, 1) output fallback avoidance check
      self.assertNotEqual(math.ceil(h_dim / config.h_block_size), 2)


_NON_ALIGNED_VOCAB_CONFIGS = (
    ("heuristic", (2, 2)),
    (5504, (2, 2)),
    (6144, (2, 2)),
    (4096, (2, 2)),
    (4096, (3, 3)),
)

_NON_ALIGNED_VOCAB_DTYPES = (
    ("bf16_bf16", jnp.bfloat16, jnp.bfloat16),
    ("f32_bf16", jnp.float32, jnp.bfloat16),
)

_NON_ALIGNED_VOCAB_SCENARIOS = (
    "random_normal",
    "padded_batch_realistic",
    "all_masked",
    "large_magnitude_logits",
    "nan_in_x",
)

_NON_ALIGNED_VOCAB_B4096_CONFIGS = (
    (
        "f32_f32_candidate_config_b2048_v2048_buf3_2",
        jnp.float32,
        jnp.float32,
        2048,
        256,
        2048,
        (3, 2),
    ),
    (
        "f32_f32_heuristic",
        jnp.float32,
        jnp.float32,
        None,
        None,
        "heuristic",
        (2, 2),
    ),
    (
        "f32_f32_b1024_v5504_buf2_2",
        jnp.float32,
        jnp.float32,
        1024,
        256,
        5504,
        (2, 2),
    ),
    (
        "f32_bf16_candidate_config_b1024_v5504_buf2_2",
        jnp.float32,
        jnp.bfloat16,
        1024,
        256,
        5504,
        (2, 2),
    ),
    (
        "bf16_bf16_candidate_config_b1024_v6144_buf2_2",
        jnp.bfloat16,
        jnp.bfloat16,
        1024,
        256,
        6144,
        (2, 2),
    ),
    (
        "bf16_f32_candidate_config_b2048_v2048_buf2_3",
        jnp.bfloat16,
        jnp.float32,
        2048,
        256,
        2048,
        (2, 3),
    ),
)


def _generate_non_aligned_vocab_test_cases() -> list[dict[str, Any]]:
  cases = []
  for dtype_name, x_dtype, w_dtype in _NON_ALIGNED_VOCAB_DTYPES:
    for v_block_size, buffer_count in _NON_ALIGNED_VOCAB_CONFIGS:
      name = (
          f"{dtype_name}_v_{v_block_size}_buf_"
          f"{buffer_count[0]}_{buffer_count[1]}"
      )
      cases.append(
          dict(
              testcase_name=name,
              x_dtype=x_dtype,
              w_dtype=w_dtype,
              v_block_size=v_block_size,
              buffer_count=buffer_count,
          )
      )
  return cases


def _generate_non_aligned_vocab_b4096_test_cases() -> list[dict[str, Any]]:
  cases = []
  for (
      name_suffix,
      x_dtype,
      w_dtype,
      b_block_size,
      h_block_size,
      v_block_size,
      buffer_count,
  ) in _NON_ALIGNED_VOCAB_B4096_CONFIGS:
    cases.append(
        dict(
            testcase_name=name_suffix,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_block_size=b_block_size,
            h_block_size=h_block_size,
            v_block_size=v_block_size,
            buffer_count=buffer_count,
        )
    )
  return cases


class NonAlignedVocabBwdTest(parameterized.TestCase):
  """Tests the backward kernel at large non-aligned vocabulary shapes.

  Uses V=119548, which is not divisible by the tested `v_block_size` values or
  by 128, so the final vocabulary block is partial and must be tail-masked.
  """

  def setUp(self) -> None:
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  def _assert_allclose(
      self,
      actual: jax.Array,
      expected: jax.Array,
      atol: float = 1e-4,
      rtol: float = 1e-4,
      name: str = "",
  ) -> None:
    """Asserts that two arrays are close, printing detailed diagnostic info on failure."""
    abs_err = jnp.abs(actual - expected)
    max_abs_err = float(jnp.max(abs_err))
    max_rel_err = float(jnp.max(abs_err / (jnp.abs(expected) + 1e-7)))
    mismatched = abs_err > (atol + rtol * jnp.abs(expected))
    mismatch_count = int(jnp.sum(mismatched))
    total_elements = actual.size

    diag = ""
    if mismatch_count > 0:
      if actual.ndim == 0:
        first_idx: tuple[int, ...] = ()
      else:
        first_idx = tuple(int(x[0]) for x in jnp.where(mismatched))
      diag = (
          f"\n[{name}] NUMERICAL MISMATCH:\n"
          f"  Shape: {actual.shape}, Dtype: {actual.dtype}\n"
          f"  Max Absolute Error: {max_abs_err:.6e}  (tolerance atol={atol})\n"
          f"  Max Relative Error: {max_rel_err:.6e}  (tolerance rtol={rtol})\n"
          f"  Mismatched Elements: {mismatch_count} / {total_elements} "
          f"({100.0 * mismatch_count / total_elements:.2f}%)\n"
          f"  First mismatch at index {first_idx}:\n"
          f"    Actual (Kernel):   {actual[first_idx]}\n"
          f"    Expected (Ref):    {expected[first_idx]}\n"
          f"    Absolute Diff:     {abs_err[first_idx]}\n"
      )

    self.assertEqual(
        mismatch_count,
        0,
        msg=diag
        or f"[{name}] arrays are not close within atol={atol}, rtol={rtol}",
    )

  def _generate_inputs(
      self,
      scenario: str,
      x_dtype: jnp.dtype,
      w_dtype: jnp.dtype,
      rng_key: jax.Array,
      b: int = 1024,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    h, v = 256, 119548
    k1, k2, k3, k4 = jax.random.split(rng_key, 4)
    x = jax.random.normal(k1, (b, h), dtype=x_dtype)
    w = jax.random.normal(k2, (h, v), dtype=w_dtype) / math.sqrt(h)
    labels = jax.random.randint(k3, (b,), minval=0, maxval=v, dtype=jnp.int32)
    dout = jax.random.normal(k4, (b,), dtype=jnp.float32)

    if scenario == "random_normal":
      pass
    elif scenario == "padded_batch_realistic":
      # ~50% masked rows simulating padded sequence batches:
      valid_mask = jnp.arange(b) % 2 == 0
      x = jnp.where(valid_mask[:, None], x, jnp.zeros_like(x))
      tail_labels = jnp.array([v - 1, v - 2, v - 100, v - 500], dtype=jnp.int32)
      valid_indices = jnp.array([0, 2, 4, 6], dtype=jnp.int32)
      labels = labels.at[valid_indices].set(tail_labels)
      labels = jnp.where(valid_mask, labels, 0)
      dout = jnp.where(valid_mask, dout, 0.0)
    elif scenario == "all_masked":
      x = jnp.zeros((b, h), dtype=x_dtype)
      labels = jnp.zeros((b,), dtype=jnp.int32)
      dout = jnp.zeros((b,), dtype=jnp.float32)
    elif scenario == "large_magnitude_logits":
      x = x * 1000.0
    elif scenario == "nan_in_x":
      nan_indices = jnp.array([0, 5, 42])
      x = x.at[nan_indices].set(jnp.nan)
    else:
      raise ValueError(f"Unknown scenario: {scenario}")

    return x, labels, w, dout

  def test_heuristic_bwd_config_non_aligned_vocab(self) -> None:
    cfg_bf16 = kernel.get_heuristic_bwd_config(
        1024,
        256,
        119548,
        dtype=jnp.dtype(jnp.bfloat16),  # pyrefly: ignore[bad-argument-type]
    )
    cfg_f32 = kernel.get_heuristic_bwd_config(
        1024,
        256,
        119548,
        dtype=jnp.dtype(jnp.float32),  # pyrefly: ignore[bad-argument-type]
    )
    self.assertEqual(cfg_bf16.b_block_size, 1024)
    self.assertEqual(cfg_bf16.h_block_size, 256)
    self.assertEqual(cfg_f32.b_block_size, 1024)
    self.assertEqual(cfg_f32.h_block_size, 256)

    # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
    cfg_b4096_f32 = kernel.get_heuristic_bwd_config(
        4096,
        256,
        119548,
        dtype=jnp.dtype(jnp.float32),  # pyrefly: ignore[bad-argument-type]
    )
    tpu_info = pltpu.get_tpu_info()
    dt_f32 = jnp.dtype(jnp.float32)
    supports_large_vocab = kernel._supports_large_vocab_heuristic(
        tpu_info, 4096, 119548
    )
    fits_b2048 = kernel._calculate_bwd_vmem_bytes(
        2048,
        256,
        1664,
        dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
        single_w_h1=kernel._is_single_w_h1(256, 256, tpu_info.generation),
    ) <= kernel._get_vmem_limit_bytes(fraction=0.95)
    expected_b_block_size = (
        2048
        if (supports_large_vocab and tpu_info.num_cores > 1 and fits_b2048)
        else tpu_info.num_sublanes * tpu_info.num_lanes
    )
    self.assertEqual(cfg_b4096_f32.b_block_size, expected_b_block_size)
    self.assertEqual(cfg_b4096_f32.h_block_size, 256)
    self.assertLessEqual(
        kernel._calculate_bwd_vmem_bytes(
            cfg_b4096_f32.b_block_size,
            cfg_b4096_f32.h_block_size,
            cfg_b4096_f32.v_block_size,
            dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
            buffer_count=cfg_b4096_f32.buffer_count,
            single_w_h1=kernel._is_single_w_h1(
                256, cfg_b4096_f32.h_block_size, tpu_info.generation
            ),
        ),
        kernel._get_vmem_limit_bytes(fraction=0.95),
    )

  def _run_non_aligned_vocab_bwd_test(
      self,
      b_dim: int,
      x_dtype: jnp.dtype,
      w_dtype: jnp.dtype,
      resolved_config: kernel.Config,
  ) -> None:
    rng_key = jax.random.key(42)
    op = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLoss(
        config=resolved_config
    )

    for scenario in _NON_ALIGNED_VOCAB_SCENARIOS:
      x, labels, w, dout = self._generate_inputs(
          scenario, x_dtype, w_dtype, rng_key, b=b_dim
      )

      # Reference in f32
      x_f32 = x.astype(jnp.float32)
      w_f32 = w.astype(jnp.float32)
      dout_f32 = dout.astype(jnp.float32)

      ref_loss, ref_lse = (
          reference.linear_softmax_cross_entropy_loss_fwd_reference(
              x_f32, labels, w_f32, reduction="none"
          )
      )
      ref_dx, ref_dw = (
          reference.linear_softmax_cross_entropy_loss_bwd_reference(
              dout_f32, ref_lse, x_f32, labels, w_f32, reduction="none"
          )
      )

      try:
        # Kernel forward
        k_loss, k_lse = (
            kernel.linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
                x,
                labels,
                w,
                b_block_size=resolved_config.b_block_size,
                h_block_size=resolved_config.h_block_size,
                v_block_size=resolved_config.v_block_size,
                reduction="none",
            )
        )

        # Kernel direct backward
        k_dx, k_dw = (
            kernel.linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
                dout,
                k_lse,
                x,
                labels,
                w,
                reduction="none",
                b_block_size=resolved_config.b_block_size,
                h_block_size=resolved_config.h_block_size,
                v_block_size=resolved_config.v_block_size,
                buffer_count=resolved_config.buffer_count,
            )
        )

        loss_vjp = dx_vjp = dw_vjp = None
        if scenario == "random_normal":
          # Kernel via Op VJP (verified once per config to avoid duplicate
          # XLA compilations across input scenarios)
          def fwd_fn(_x: jax.Array, _w: jax.Array) -> jax.Array:
            return op(_x, labels, _w, reduction="none")

          loss_vjp, vjp_fn = jax.vjp(fwd_fn, x, w)
          dx_vjp, dw_vjp = vjp_fn(dout)
      except Exception as e:
        if "Ran out of memory in memory space vmem" in str(e):
          self.skipTest(
              f"Config {resolved_config} exceeds hardware VMEM on this"
              f" platform: {e}"
          )
        raise

      with self.subTest(scenario=scenario):
        # Consistency check between VJP and direct kernel call
        if scenario == "random_normal":
          assert (
              loss_vjp is not None and dx_vjp is not None and dw_vjp is not None
          )
          self._assert_allclose(
              loss_vjp, k_loss, atol=1e-4, rtol=1e-4, name="loss_vjp_vs_direct"
          )
          self.assertEqual(dx_vjp.dtype, x.dtype)
          self.assertEqual(dw_vjp.dtype, w.dtype)
          self._assert_allclose(
              dx_vjp,
              k_dx.astype(x.dtype),
              atol=1e-4,
              rtol=1e-4,
              name="dx_vjp_vs_direct",
          )
          self._assert_allclose(
              dw_vjp,
              k_dw.astype(w.dtype),
              atol=1e-4,
              rtol=1e-4,
              name="dw_vjp_vs_direct",
          )

        if scenario == "nan_in_x":
          nan_indices = jnp.array([0, 5, 42])
          non_nan_mask = jnp.ones(b_dim, dtype=bool).at[nan_indices].set(False)

          # Check finiteness on non-NaN rows
          self.assertTrue(
              bool(jnp.all(jnp.isfinite(k_loss[non_nan_mask]))),
              msg="Kernel loss has NaNs in non-NaN rows",
          )
          self.assertTrue(
              bool(jnp.all(jnp.isfinite(k_lse[non_nan_mask]))),
              msg="Kernel lse has NaNs in non-NaN rows",
          )
          self.assertTrue(
              bool(jnp.all(jnp.isfinite(k_dx[non_nan_mask]))),
              msg="Kernel dx has NaNs in non-NaN rows",
          )

          # Assert non-NaN rows of dx match reference
          self._assert_allclose(
              k_dx[non_nan_mask],
              ref_dx[non_nan_mask],
              atol=1e-1,
              rtol=1e-1,
              name="nan_in_x_dx_valid_rows",
          )
        else:
          # Assert finiteness where reference is finite
          self.assertTrue(
              bool(jnp.all(jnp.isfinite(k_loss))),
              msg=f"Non-finite values in kernel loss for {scenario}",
          )
          self.assertTrue(
              bool(jnp.all(jnp.isfinite(k_lse))),
              msg=f"Non-finite values in kernel lse for {scenario}",
          )
          self.assertTrue(
              bool(jnp.all(jnp.isfinite(k_dx))),
              msg=f"Non-finite values in kernel dx for {scenario}",
          )
          self.assertTrue(
              bool(jnp.all(jnp.isfinite(k_dw))),
              msg=f"Non-finite values in kernel dw for {scenario}",
          )

          if scenario == "all_masked":
            tol = 1e-4
            dw_tol = 1e-4
          elif scenario == "large_magnitude_logits":
            tol = 2e-1
            dw_tol = 2e-1
          elif x_dtype == jnp.float32:
            tol = 1e-4
            dw_tol = 2e-4  # Headroom for B=1024/4096 dot_general reduction
          else:
            tol = 5e-2
            dw_tol = 5e-2

          self._assert_allclose(
              k_loss, ref_loss, atol=tol, rtol=tol, name=f"{scenario}_loss"
          )
          self._assert_allclose(
              k_dx, ref_dx, atol=tol, rtol=tol, name=f"{scenario}_dx"
          )
          self._assert_allclose(
              k_dw, ref_dw, atol=dw_tol, rtol=dw_tol, name=f"{scenario}_dw"
          )

  @parameterized.named_parameters(*_generate_non_aligned_vocab_test_cases())
  def test_non_aligned_vocab_bwd(
      self,
      x_dtype: jnp.dtype,
      w_dtype: jnp.dtype,
      v_block_size: int | str,
      buffer_count: tuple[int, int],
  ) -> None:
    b_dim, h_dim, v_dim = 1024, 256, 119548
    if v_block_size == "heuristic":
      resolved_config = kernel.get_heuristic_bwd_config(
          b_dim=b_dim,
          h_dim=h_dim,
          v_dim=v_dim,
          dtype=jnp.dtype(x_dtype),  # pyrefly: ignore[bad-argument-type]
          buffer_count=buffer_count,
      )
    else:
      resolved_config = kernel.Config(
          b_block_size=1024,
          h_block_size=256,
          v_block_size=int(v_block_size),
          buffer_count=buffer_count,
      )
    self._run_non_aligned_vocab_bwd_test(
        b_dim=b_dim,
        x_dtype=x_dtype,
        w_dtype=w_dtype,
        resolved_config=resolved_config,
    )

  @parameterized.named_parameters(
      *_generate_non_aligned_vocab_b4096_test_cases()
  )
  def test_non_aligned_vocab_bwd_b4096(
      self,
      x_dtype: jnp.dtype,
      w_dtype: jnp.dtype,
      b_block_size: int | None,
      h_block_size: int | None,
      v_block_size: int | str,
      buffer_count: tuple[int, int],
  ) -> None:
    b_dim, h_dim, v_dim = 4096, 256, 119548
    if v_block_size == "heuristic":
      resolved_config = kernel.get_heuristic_bwd_config(
          b_dim=b_dim,
          h_dim=h_dim,
          v_dim=v_dim,
          dtype=jnp.dtype(x_dtype),  # pyrefly: ignore[bad-argument-type]
          buffer_count=buffer_count,
      )
    else:
      assert b_block_size is not None and h_block_size is not None
      resolved_config = kernel.Config(
          b_block_size=b_block_size,
          h_block_size=h_block_size,
          v_block_size=int(v_block_size),
          buffer_count=buffer_count,
      )
    self._run_non_aligned_vocab_bwd_test(
        b_dim=b_dim,
        x_dtype=x_dtype,
        w_dtype=w_dtype,
        resolved_config=resolved_config,
    )


if __name__ == "__main__":
  absltest.main()
