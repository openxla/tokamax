# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Tests for Pallas Mosaic TPU v2 Ragged Dot (GMM v2)."""

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import qwix
from tokamax._src import quantization
from tokamax._src.ops.gmm_v2 import gmm_v2 as gmm_backend
from tokamax._src.ops.gmm_v2 import tgmm_v2 as tgmm_backend
from tokamax._src.ops.gmm_v2 import util as gmm_util
from tokamax._src.ops.ragged_dot import api as ragged_dot_api
from tokamax._src.ops.ragged_dot import pallas_mosaic_tpu_v2
from tokamax.ops import op_fusion


def _rms_norm(
    x: jax.Array, weight: jax.Array, eps: float = 1e-6
) -> jax.Array:
  """Applies RMS normalization along the last dimension."""
  ms = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
  return (x.astype(jnp.float32) * jax.lax.rsqrt(ms + eps)).astype(
      x.dtype
  ) * weight


class PallasMosaicTpuV2OpParameterPipingTest(parameterized.TestCase):
  """Verifies PallasMosaicTpuV2RaggedDot pipes kwargs correctly to the kernel.

  Each test below mirrors the kernel test cases in
  `gmm_v2_test.py`. Here we instead route the *same* inputs
  through `PallasMosaicTpuV2RaggedDot` Op and compare with the direct kernel
  call. Because both paths end up in the same kernel with the same default
  tiling, any disagreement means the API failed to thread a kwarg through to
  the kernel unchanged.
  """

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 5:
      self.skipTest("Only supported on TPU gen 5+.")
    super().setUp()

  def _assert_gmm_api_matches_kernel(
      self,
      lhs,
      rhs,
      group_sizes,
      *,
      op_kwargs,
      kernel_kwargs,
      op_lhs=None,
      op_rhs=None,
      atol=2e-2,
      rtol=2e-2,
  ):
    if (
        "zero_initialize" not in op_kwargs
        and "zero_initialize" not in kernel_kwargs
    ):
      op_kwargs = dict(zero_initialize=True, **op_kwargs)
      kernel_kwargs = dict(zero_initialize=True, **kernel_kwargs)
    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()
    via_op = op(
        lhs if op_lhs is None else op_lhs,
        rhs if op_rhs is None else op_rhs,
        group_sizes=group_sizes,
        **op_kwargs,
    )
    via_kernel = gmm_backend.gmm_v2(
        lhs, rhs, group_sizes=group_sizes, **kernel_kwargs
    )
    chex.assert_trees_all_close(via_op, via_kernel, atol=atol, rtol=rtol)

  def test_gmm_basic_pipes(self):
    # Mirrors test_gmm_basic: exercises `group_offset`.
    batch_size, in_size, out_size = 256, 256, 256
    num_groups, group_offset = 4, 1
    num_local_groups = num_groups - group_offset
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    lhs = jax.random.normal(k0, (batch_size, in_size), jnp.bfloat16)
    rhs = jax.random.normal(
        k1, (num_local_groups, in_size, out_size), jnp.bfloat16
    )
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    kwargs = dict(
        group_offset=jnp.array([group_offset], jnp.int32),
    )
    self._assert_gmm_api_matches_kernel(
        lhs,
        rhs,
        group_sizes,
        op_kwargs=kwargs,
        kernel_kwargs=kwargs,
    )

  def test_tgmm_drhs_pipes(self):
    """Exercises the drhs (tgmm) path: the op must match a direct `tgmm_v2`.

    This one mirrors
    `test_tgmm_basic` in the kernel test but routes through the op. drhs is
    op-only: it needs the local group count (`num_actual_groups`, normally
    injected by the custom vjp), so we set it on a dedicated op instance, and
    `api.ragged_dot_general` rejects a direct drhs call.
    """
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)  # [m, k]
    grad = jax.random.normal(k1, (m, n), jnp.bfloat16)  # [m, n]
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    drhs_op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        num_actual_groups=num_groups
    )
    via_op = drhs_op(
        lhs,
        grad,
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=pallas_mosaic_tpu_v2.DRHS_RAGGED_DOT_DIM_NUMS,
        preferred_element_type=jnp.bfloat16,
    )
    via_kernel = tgmm_backend.tgmm_v2(
        lhs,
        grad,
        group_sizes=group_sizes,
        num_actual_groups=num_groups,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_close(via_op, via_kernel, atol=2e-2, rtol=2e-2)

  def test_tgmm_drhs_with_tile_info_pipes(self):
    """Mirrors `test_tgmm_with_tile_info`.

    The op selects tiling from its `Config`, so we set `config` to the same
    tiles passed as `tile_info` to the direct `tgmm_v2` call; the two must then
    produce identical results across tile sizes.
    """
    tile_m, tile_k, tile_n = 256, 256, 256
    m, k, n, num_groups = 256, 1024, 1024, 16
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)  # [m, k]
    grad = jax.random.normal(k1, (m, n), jnp.bfloat16)  # [m, n]
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    config = pallas_mosaic_tpu_v2.Config(
        tile_m=tile_m, tile_k=tile_k, tile_n=tile_n
    )
    drhs_op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        num_actual_groups=num_groups, config=config
    )
    via_op = drhs_op(
        lhs,
        grad,
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=pallas_mosaic_tpu_v2.DRHS_RAGGED_DOT_DIM_NUMS,
        preferred_element_type=jnp.bfloat16,
    )
    via_kernel = tgmm_backend.tgmm_v2(
        lhs,
        grad,
        group_sizes=group_sizes,
        num_actual_groups=num_groups,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        tile_info=gmm_backend.TileSizes(
            tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=tile_m
        ),
    )
    chex.assert_trees_all_close(via_op, via_kernel, atol=2e-2, rtol=2e-2)

  @parameterized.parameters(500, 1024)
  def test_tgmm_drhs_with_rhs_scale_pipes(self, n):
    """Mirrors `test_tgmm_with_tile_info`.

    The op selects tiling from its `Config`, so we set `config` to the same
    tiles passed as `tile_info` to the direct `tgmm_v2` call; the two must then
    produce identical results across tile sizes.
    """
    lhs_dtype, rhs_quant_dtype = jnp.float8_e4m3fn, jnp.float8_e5m2
    m, k, num_groups = 256, 1024, 16
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16).astype(
        lhs_dtype
    )  # [m, k]
    grad = jax.random.normal(k1, (m, n), jnp.float32)  # [m, n]
    grad_q, grad_scale = gmm_util.quantize_tensor(
        grad,
        rhs_quant_dtype,  # pyrefly: ignore[bad-argument-type]
        axis=0,
        block_size=m,
    )
    grad_scale = jnp.expand_dims(grad_scale, axis=1)  # [1, 1, N]
    assert grad_scale.shape == (1, 1, n)
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    drhs_op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        num_actual_groups=num_groups
    )
    for has_pad_ref in sorted({gmm_backend.HAS_PAD_REF, False}):
      jax.clear_caches()
      with mock.patch.object(gmm_backend, "HAS_PAD_REF", has_pad_ref):
        via_op = drhs_op(
            lhs,
            qwix.QArray(grad_q, grad_scale),
            group_sizes=group_sizes,
            ragged_dot_dimension_numbers=(
                pallas_mosaic_tpu_v2.DRHS_RAGGED_DOT_DIM_NUMS
            ),
            preferred_element_type=jnp.bfloat16,
        )
        via_kernel = tgmm_backend.tgmm_v2(
            lhs,
            grad_q,
            group_sizes=group_sizes,
            rhs_scale=grad_scale,
            num_actual_groups=num_groups,
            preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        )
      chex.assert_trees_all_close(via_op, via_kernel, atol=2e-2, rtol=2e-2)

  @parameterized.product(
      n=[500, 1024],
      group_offset=[0, 2],
  )
  def test_tgmm_drhs_with_per_group_rhs_scale_pipes(self, n, group_offset):
    lhs_dtype, rhs_quant_dtype = jnp.float8_e4m3fn, jnp.float8_e5m2
    m, k, num_groups = 256, 1024, 16
    num_local_groups = num_groups - group_offset
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16).astype(lhs_dtype)
    grad = jax.random.normal(k1, (m, n), jnp.float32)
    grad_q, _ = gmm_util.quantize_tensor(
        grad,
        rhs_quant_dtype,  # pyrefly: ignore[bad-argument-type]
        axis=0,
        block_size=m,
    )
    grad_scale = jax.random.uniform(
        k2, (num_local_groups, 1, n), dtype=jnp.float32, minval=0.1, maxval=2.0
    )
    group_sizes = gmm_util.get_group_sizes(m, num_groups)
    group_offset_arr = jnp.array([group_offset], dtype=jnp.int32)

    drhs_op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        num_actual_groups=num_local_groups
    )
    via_op = drhs_op(
        lhs,
        qwix.QArray(grad_q, grad_scale),
        group_sizes=group_sizes,
        group_offset=group_offset_arr,
        ragged_dot_dimension_numbers=(
            pallas_mosaic_tpu_v2.DRHS_RAGGED_DOT_DIM_NUMS
        ),
        preferred_element_type=jnp.bfloat16,
    )
    via_kernel = tgmm_backend.tgmm_v2(
        lhs,
        grad_q,
        group_sizes=group_sizes,
        rhs_scale=grad_scale,
        group_offset=group_offset_arr,
        num_actual_groups=num_local_groups,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_close(via_op, via_kernel, atol=2e-2, rtol=2e-2)

  def test_gmm_weight_quantized_pipes(self):
    # Mirrors test_gmm_weight_quantized: jnp.float8_e4m3fn
    # `rhs` + `rhs_scale` +
    # `group_offset`, with `maybe_quantize_lhs=False`.
    batch_size, in_size, out_size = 128, 512, 512
    num_groups, group_offset, block_size = 4, 1, 256
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = gmm_util.quantize_tensor(
        rhs, jnp.float8_e4m3fn, axis=1, block_size=block_size  # pyrefly: ignore[bad-argument-type]
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    op_rhs = qwix.QArray(rhs_q, rhs_scale)
    op_kwargs = dict(
        group_offset=jnp.array([group_offset], jnp.int32),
    )
    kernel_kwargs = dict(
        rhs_scale=rhs_scale,
        group_offset=jnp.array([group_offset], jnp.int32),
        maybe_quantize_lhs=False,
    )
    self._assert_gmm_api_matches_kernel(
        lhs,
        rhs_q,
        group_sizes,
        op_rhs=op_rhs,
        op_kwargs=op_kwargs,
        kernel_kwargs=kernel_kwargs,
    )

  def test_gmm_activation_weight_quantized_pipes(self):
    # Mirrors test_gmm_activation_weight_quantized:
    # jnp.float8_e4m3fn `rhs` + `rhs_scale` with
    # `maybe_quantize_lhs=True` (the lhs-quantization path).
    tpu_info = pltpu.get_tpu_info()
    if not (
        tpu_info.is_matmul_supported(jnp.float8_e4m3fn, jnp.float8_e4m3fn)
    ) and not gmm_backend.is_manually_cast_matmul_dtype_combo(
        jnp.float8_e4m3fn, jnp.float8_e4m3fn
    ):
      self.skipTest(
          "Combination float8_e4m3fn and float8_e4m3fn not supported by the"
          " kernel."
      )
    batch_size, in_size, out_size = 128, 512, 512
    num_groups, block_size = 4, 512
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = gmm_util.quantize_tensor(
        rhs, jnp.float8_e4m3fn, axis=1, block_size=block_size  # pyrefly: ignore[bad-argument-type]
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    op_lhs = quantization.AsQArray(lhs, jnp.float8_e4m3fn)
    op_rhs = qwix.QArray(rhs_q, rhs_scale)
    self._assert_gmm_api_matches_kernel(
        lhs,
        rhs_q,
        group_sizes,
        op_lhs=op_lhs,
        op_rhs=op_rhs,
        op_kwargs={},
        kernel_kwargs=dict(rhs_scale=rhs_scale, maybe_quantize_lhs=True),
    )

  def test_gmm_quantize_lhs_with_lhs_scale_pipes(self):
    # Mirrors test_gmm_quantize_lhs_with_lhs_scale:
    # jnp.float8_e4m3fn `rhs` + `rhs_scale` with
    # `maybe_quantize_lhs=True` and a user-provided `lhs_scale`.
    tpu_info = pltpu.get_tpu_info()
    if not (
        tpu_info.is_matmul_supported(jnp.float8_e4m3fn, jnp.float8_e4m3fn)
    ) and not gmm_backend.is_manually_cast_matmul_dtype_combo(
        jnp.float8_e4m3fn, jnp.float8_e4m3fn
    ):
      self.skipTest(
          "Combination float8_e4m3fn and float8_e4m3fn not supported by the"
          " kernel."
      )
    batch_size, in_size, out_size = 128, 512, 512
    num_groups, group_offset, block_size = 4, 1, 512
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = gmm_util.quantize_tensor(
        rhs, jnp.float8_e4m3fn, axis=1, block_size=block_size  # pyrefly: ignore[bad-argument-type]
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    lhs_scale = jnp.full((1, 1), 224.0 / 448.0, dtype=jnp.float32)
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    op_lhs = quantization.AsQArray(
        lhs, jnp.float8_e4m3fn, calibration_method="fixed,-224,224"
    )
    op_rhs = qwix.QArray(rhs_q, rhs_scale)
    op_kwargs = dict(
        group_offset=jnp.array([group_offset], jnp.int32),
    )
    kernel_kwargs = dict(
        rhs_scale=rhs_scale,
        group_offset=jnp.array([group_offset], jnp.int32),
        maybe_quantize_lhs=True,
        lhs_scale=lhs_scale,
    )
    self._assert_gmm_api_matches_kernel(
        lhs,
        rhs_q,
        group_sizes,
        op_lhs=op_lhs,
        op_rhs=op_rhs,
        op_kwargs=op_kwargs,
        kernel_kwargs=kernel_kwargs,
    )

  def test_gmm_implicit_padding_pipes(self):
    # Mirrors test_gmm_implicit_padding: non-tile-aligned `in_size`/`out_size`.
    batch_size, in_size, out_size = 128, 255, 255
    num_groups = 4
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    lhs = jax.random.normal(k0, (batch_size, in_size), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, in_size, out_size), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    self._assert_gmm_api_matches_kernel(
        lhs, rhs, group_sizes, op_kwargs={}, kernel_kwargs={}
    )

  def test_gmm_weight_quantized_padding_pipes(self):
    # Mirrors test_gmm_weight_quantized_padding:
    # jnp.float8_e4m3fn `rhs` + `rhs_scale` with a non-tile-aligned `out_size`.
    batch_size, in_size, out_size = 128, 512, 500
    num_groups, block_size = 4, 512
    key = jax.random.key(0)

    lhs = jax.random.normal(key, (batch_size, in_size), jnp.bfloat16)
    rhs = jax.random.normal(key, (num_groups, in_size, out_size), jnp.bfloat16)
    rhs_q, rhs_scale = gmm_util.quantize_tensor(
        rhs, jnp.float8_e4m3fn, axis=1, block_size=block_size  # pyrefly: ignore[bad-argument-type]
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    op_rhs = qwix.QArray(rhs_q, rhs_scale)
    op_kwargs = dict()
    kernel_kwargs = dict(
        rhs_scale=rhs_scale, maybe_quantize_lhs=False
    )
    self._assert_gmm_api_matches_kernel(
        lhs,
        rhs_q,
        group_sizes,
        op_rhs=op_rhs,
        op_kwargs=op_kwargs,
        kernel_kwargs=kernel_kwargs,
    )

  def test_gmm_nonlocal_groups_produce_zeros_pipes(self):
    # Mirrors test_gmm_nonlocal_groups_produce_zeros:
    # a `group_offset` that makes
    # some global groups non-local (group < 0 or group >= num_local_groups), so
    # the kernel zero-fills their rows. `group_sizes` has `num_groups` entries
    # while `rhs` carries only `num_local_groups` weights.
    batch_size, in_size, out_size = 128, 256, 256
    num_groups, group_offset, num_local_groups = 16, 2, 4
    key = jax.random.key(0)

    lhs = jax.random.normal(key, (batch_size, in_size), jnp.bfloat16)
    rhs = jax.random.normal(
        key, (num_local_groups, in_size, out_size), jnp.bfloat16
    )
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    kwargs = dict(
        group_offset=jnp.array([group_offset], jnp.int32),
    )
    self._assert_gmm_api_matches_kernel(
        lhs,
        rhs,
        group_sizes,
        op_kwargs=kwargs,
        kernel_kwargs=kwargs,
    )

  def test_gmm_fused_activation_pipes(self):
    # Mirrors test_gmm_fused_activation: `fuse_act` (GLU-style, halves `n`).
    # `out_size` is a multiple of 2 * num_lanes (256) so the gate/up
    # split validates.
    batch_size, in_size, out_size = 128, 512, 512
    num_groups = 4
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    lhs = jax.random.uniform(k0, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        k1, (num_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    op_kwargs = dict(fuse_gateup_activation="silu")
    kernel_kwargs = dict(fuse_act="silu")
    self._assert_gmm_api_matches_kernel(
        lhs,
        rhs,
        group_sizes,
        op_kwargs=op_kwargs,
        kernel_kwargs=kernel_kwargs,
    )

  def test_gmm_preferred_element_type_pipes(self):
    """`preferred_element_type` must reach the kernel and set the output dtype.

    With a non-default output dtype (f32), a wrapper that dropped the kwarg
    would return bf16 (`lhs.dtype`); the explicit dtype checks below catch that
    even though the values themselves would still be numerically close.
    """
    batch_size, in_size, out_size = 256, 256, 256
    num_groups = 4
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    lhs = jax.random.normal(k0, (batch_size, in_size), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, in_size, out_size), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()
    via_op = op(
        lhs, rhs, group_sizes=group_sizes, preferred_element_type=jnp.float32
    )
    via_kernel = gmm_backend.gmm_v2(
        lhs, rhs, group_sizes=group_sizes, preferred_element_type=jnp.float32  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    self.assertEqual(via_op.dtype, jnp.float32)
    self.assertEqual(via_kernel.dtype, jnp.float32)
    chex.assert_trees_all_close(via_op, via_kernel, atol=2e-2, rtol=2e-2)

  def test_gmm_precision_pipes(self):
    """`precision` must thread through the API to the kernel without error.

    The v2 kernel ignores `precision` (it exists only for API compatibility and
    is `del`-eted inside `gmm_v2`), so this is an accepts-and-forwards check
    rather than a numeric one: the API must accept a non-default precision and
    still produce the same result as the direct kernel call.
    """
    batch_size, in_size, out_size = 256, 256, 256
    num_groups = 4
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    lhs = jax.random.normal(k0, (batch_size, in_size), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, in_size, out_size), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(batch_size, num_groups)

    kwargs = dict(precision=jax.lax.Precision.HIGHEST)
    self._assert_gmm_api_matches_kernel(
        lhs,
        rhs,
        group_sizes,
        op_kwargs=kwargs,
        kernel_kwargs=kwargs,
    )

  def test_gmm_tpu_inference(self):
    """Mirrors how tpu-inference's fused MoE invokes gmm_v2.
    """
    tokens, hidden, intermediate = 256, 256, 256
    n = 2 * intermediate  # fused gate/up; `fuse_act` halves it back down.
    num_experts = 4
    k0, k1 = jax.random.split(jax.random.key(0), 2)

    x = jax.random.uniform(k0, (tokens, hidden), jnp.bfloat16, -1, 1)
    w1 = jax.random.uniform(k1, (num_experts, hidden, n), jnp.bfloat16, -1, 1)
    group_sizes = gmm_util.get_group_sizes(tokens, num_experts)
    # tpu-inference passes `group_offset[0]` (a 0-d scalar) from
    # `jnp.array([0])`.
    group_offset = jnp.array([0], jnp.int32)[0]

    op_kwargs = dict(
        group_offset=group_offset,
        fuse_gateup_activation="silu",
        zero_initialize=False,
        preferred_element_type=x.dtype,
    )
    kernel_kwargs = dict(
        group_offset=group_offset,
        fuse_act="silu",
        zero_initialize=False,
        preferred_element_type=x.dtype,
    )
    self._assert_gmm_api_matches_kernel(
        x,
        w1,
        group_sizes,
        op_kwargs=op_kwargs,
        kernel_kwargs=kernel_kwargs,
    )

  def test_gmm_maxtext(self):
    m, k, n, num_groups = 256, 256, 256, 4
    block_size = 256
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    grad = jax.random.normal(k2, (m, n), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    # MaxText quantizes the expert weights and passes `rhs_scale` to the forward
    # gmm; mirror that with a quantized rhs here.
    rhs_q, rhs_scale = gmm_util.quantize_tensor(
        rhs, jnp.float8_e4m3fn, axis=1, block_size=block_size  # pyrefly: ignore[bad-argument-type]
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()
    # `drhs` (tgmm) needs the local group count, which the custom vjp normally
    # injects; for a *direct* call we construct an op with it set.
    drhs_op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        num_actual_groups=num_groups
    )

    # Forward: gmm over the quantized weights (DEFAULT dims).
    out = op(
        lhs,
        qwix.QArray(rhs_q, rhs_scale),
        group_sizes=group_sizes,
        preferred_element_type=jnp.bfloat16,
    )
    # Backward dlhs: gmm over a transposed rhs (DLHS dims; the op transposes the
    # rhs internally).
    dlhs = op(
        grad,
        rhs,
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=pallas_mosaic_tpu_v2.DLHS_RAGGED_DOT_DIM_NUMS,
        preferred_element_type=lhs.dtype,
    )
    # Backward drhs: tgmm (DRHS dims).
    drhs = drhs_op(
        lhs,
        grad,
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=pallas_mosaic_tpu_v2.DRHS_RAGGED_DOT_DIM_NUMS,
        preferred_element_type=rhs.dtype,
    )

    # References: the exact kernel calls the op makes internally for each path.
    # `maybe_quantize_lhs=False` matches the op default (gmm_v2's own default is
    # True, so it must be set explicitly here).
    out_ref = gmm_backend.gmm_v2(
        lhs,
        rhs_q,
        group_sizes=group_sizes,
        rhs_scale=rhs_scale,
        maybe_quantize_lhs=False,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    dlhs_ref = gmm_backend.gmm_v2(
        grad,
        rhs.swapaxes(1, 2),
        group_sizes=group_sizes,
        preferred_element_type=lhs.dtype,
    )
    drhs_ref = tgmm_backend.tgmm_v2(
        lhs,
        grad,
        group_sizes=group_sizes,
        num_actual_groups=num_groups,
        preferred_element_type=rhs.dtype,
    )

    chex.assert_trees_all_close(out, out_ref, atol=2e-2, rtol=2e-2)
    chex.assert_trees_all_close(dlhs, dlhs_ref, atol=2e-2, rtol=2e-2)
    chex.assert_trees_all_close(drhs, drhs_ref, atol=2e-2, rtol=2e-2)

  def test_autotuning_configs(self):
    k0, k1 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(k0, (128, 128), jnp.bfloat16)
    rhs = jax.random.normal(k1, (4, 128, 128), jnp.bfloat16)
    group_sizes = jnp.array([32, 32, 32, 32], jnp.int32)
    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()
    configs = op.bind(lhs, rhs, group_sizes=group_sizes).autotuning_configs
    self.assertGreater(len(configs), 1)
    expected = gmm_backend.gmm_v2(
        lhs, rhs, group_sizes=group_sizes, zero_initialize=True
    )
    for config in configs:
      with self.subTest(f"{config=}"):
        actual = op.replace(config=config)(
            lhs, rhs, group_sizes=group_sizes, zero_initialize=True
        )
        chex.assert_trees_all_close(actual, expected, atol=2e-2, rtol=2e-2)

    dlhs_configs = op.bind(
        jax.ShapeDtypeStruct((128, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16),
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=pallas_mosaic_tpu_v2.DLHS_RAGGED_DOT_DIM_NUMS,
    ).autotuning_configs - {pallas_mosaic_tpu_v2.Config()}
    self.assertTrue(all(c.tile_k == 128 for c in dlhs_configs))
    self.assertIn(256, {c.tile_n for c in dlhs_configs})

    drhs_configs = op.bind(
        jax.ShapeDtypeStruct((128, 7168), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 2048), jnp.bfloat16),
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=pallas_mosaic_tpu_v2.DRHS_RAGGED_DOT_DIM_NUMS,
    ).autotuning_configs - {pallas_mosaic_tpu_v2.Config()}
    self.assertTrue(all(c.tile_k % 128 == 0 for c in drhs_configs))
    self.assertTrue(all(c.lhs_buffer_count is None for c in drhs_configs))

    # Odd multiples of 128 lanes (e.g. 1408 = 11*128, 1664 = 13*128) must
    # include the tightest lane-aligned 2-way splits (768 and 896) so MegaCore
    # autotuning can partition across 2 TensorCores with minimal padding.
    odd_lane_configs = op.bind(
        jax.ShapeDtypeStruct((128, 1408), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 1408, 1664), jnp.bfloat16),
        group_sizes=group_sizes,
    ).autotuning_configs - {pallas_mosaic_tpu_v2.Config()}
    self.assertIn(768, {c.tile_k for c in odd_lane_configs})
    self.assertIn(896, {c.tile_n for c in odd_lane_configs})

  def test_gmm_fused_rms_norm(self):
    """Tests fusing RMS norm before ragged_dot inside @op_fusion.fuse."""
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs = jax.random.normal(k2, (num_groups, k, n), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()

    @jax.jit
    @op_fusion.fuse
    def fused_gmm(x, w, rhs, gs):
      x_norm = _rms_norm(x, w)
      return op(x_norm, rhs, group_sizes=gs, zero_initialize=True)

    @jax.jit
    @op_fusion.fuse
    def fused_api_ragged_dot(x, w, rhs, gs):
      x_norm = _rms_norm(x, w)
      return ragged_dot_api.ragged_dot(
          x_norm, rhs, group_sizes=gs, implementation="mosaic_tpu_v2"
      )

    out_fused = fused_gmm(lhs, rms_weight, rhs, group_sizes)
    out_api_fused = fused_api_ragged_dot(lhs, rms_weight, rhs, group_sizes)
    out_ref = gmm_backend.gmm_v2(
        _rms_norm(lhs, rms_weight), rhs, group_sizes, zero_initialize=True
    )
    chex.assert_trees_all_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)
    chex.assert_trees_all_close(out_api_fused, out_ref, atol=2e-2, rtol=2e-2)

  def test_gmm_fused_rms_norm_and_epilogue(self):
    """Tests fusing RMS norm prologue and bias/scale epilogue in gmm_v2."""
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3 = jax.random.split(jax.random.key(1), 4)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs = jax.random.normal(k2, (num_groups, k, n), jnp.bfloat16)
    out_bias = jax.random.normal(k3, (1, n), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()

    @jax.jit
    @op_fusion.fuse
    def fused_gmm_epilogue(x, w, rhs, b, gs):
      x_norm = _rms_norm(x, w)
      out = op(x_norm, rhs, group_sizes=gs, zero_initialize=True)
      return jax.nn.silu(out + b)

    for gs in (
        group_sizes,
        jnp.array([3, 2, 17, m - 22], dtype=jnp.int32),
    ):
      out_fused = fused_gmm_epilogue(lhs, rms_weight, rhs, out_bias, gs)
      out_ref = jax.nn.silu(
          gmm_backend.gmm_v2(
              _rms_norm(lhs, rms_weight), rhs, gs, zero_initialize=True
          )
          + out_bias
      )
      chex.assert_trees_all_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)

  def test_gmm_fused_output_rms_norm(self):
    """Tests fusing RMS norm on the output of ragged_dot (gmm_v2)."""
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    rms_weight = jax.random.normal(k2, (1, n), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()

    @jax.jit
    @op_fusion.fuse
    def fused_gmm_output_rms_norm(x, rhs, w, gs):
      out = op(x, rhs, group_sizes=gs, zero_initialize=True)
      return _rms_norm(out, w)

    @jax.jit
    @op_fusion.fuse
    def fused_api_output_rms_norm(x, rhs, w, gs):
      out = ragged_dot_api.ragged_dot(
          x, rhs, group_sizes=gs, implementation="mosaic_tpu_v2"
      )
      return _rms_norm(out, w)

    out_fused = fused_gmm_output_rms_norm(lhs, rhs, rms_weight, group_sizes)
    out_api_fused = fused_api_output_rms_norm(
        lhs, rhs, rms_weight, group_sizes
    )
    out_ref = _rms_norm(
        gmm_backend.gmm_v2(lhs, rhs, group_sizes, zero_initialize=True),
        rms_weight,
    )
    chex.assert_trees_all_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)
    chex.assert_trees_all_close(out_api_fused, out_ref, atol=2e-2, rtol=2e-2)

  def test_tgmm_drhs_fused_rms_norm(self):
    """Tests fusing RMS norm before tgmm_v2 (drhs) inside @op_fusion.fuse."""
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(2), 3)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    grad = jax.random.normal(k2, (m, n), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        num_actual_groups=num_groups
    )

    @jax.jit
    @op_fusion.fuse
    def fused_tgmm(x, w, dy, gs):
      x_norm = _rms_norm(x, w)
      return op(
          x_norm,
          dy,
          group_sizes=gs,
          ragged_dot_dimension_numbers=(
              pallas_mosaic_tpu_v2.DRHS_RAGGED_DOT_DIM_NUMS
          ),
          preferred_element_type=jnp.bfloat16,
      )

    out_fused = fused_tgmm(lhs, rms_weight, grad, group_sizes)
    out_ref = tgmm_backend.tgmm_v2(
        _rms_norm(lhs, rms_weight),
        grad,
        group_sizes=group_sizes,
        num_actual_groups=num_groups,
        preferred_element_type=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
    )
    chex.assert_trees_all_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)

  def test_gmm_op_fuse_with_explicit_custom_vjp(self):
    """Tests `@op_fusion.fuse` inside an explicit `@jax.custom_vjp`."""
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2, k3 = jax.random.split(jax.random.key(3), 4)

    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rms_weight = jax.random.normal(k1, (1, k), jnp.bfloat16)
    rhs = jax.random.normal(k2, (num_groups, k, n), jnp.bfloat16) / jnp.sqrt(
        jnp.array(k, jnp.bfloat16)
    )
    dout = jax.random.normal(k3, (m, n), jnp.bfloat16) / jnp.sqrt(
        jnp.array(n, jnp.bfloat16)
    )
    group_sizes = gmm_util.get_group_sizes(m, num_groups)

    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()
    drhs_op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        num_actual_groups=num_groups
    )

    @op_fusion.fuse
    def fused_fwd_kernel(x, w, r):
      return op(
          _rms_norm(x, w), r, group_sizes=group_sizes, zero_initialize=True
      )

    @op_fusion.fuse
    def fused_drhs_kernel(x, w, dy):
      return drhs_op(
          _rms_norm(x, w),
          dy,
          group_sizes=group_sizes,
          ragged_dot_dimension_numbers=(
              pallas_mosaic_tpu_v2.DRHS_RAGGED_DOT_DIM_NUMS
          ),
          preferred_element_type=rhs.dtype,
      )

    @jax.custom_vjp
    def fused_gmm(x, w, r):
      return fused_fwd_kernel(x, w, r)

    def fused_gmm_fwd(x, w, r):
      return fused_fwd_kernel(x, w, r), (x, w, r)

    def fused_gmm_bwd(residuals, dy):
      x, w, r = residuals
      dr = fused_drhs_kernel(x, w, dy)
      dx_norm = op(
          dy,
          r,
          group_sizes=group_sizes,
          ragged_dot_dimension_numbers=(
              pallas_mosaic_tpu_v2.DLHS_RAGGED_DOT_DIM_NUMS
          ),
          zero_initialize=True,
      )
      _, rms_vjp = jax.vjp(_rms_norm, x, w)
      dx, dw = rms_vjp(dx_norm)
      return dx, dw, dr

    fused_gmm.defvjp(fused_gmm_fwd, fused_gmm_bwd)

    def loss_fused(x, w, r):
      return jnp.sum((fused_gmm(x, w, r) * dout).astype(jnp.float32))

    def loss_ref(x, w, r):
      ref_out = op(
          _rms_norm(x, w), r, group_sizes=group_sizes, zero_initialize=True
      )
      return jnp.sum((ref_out * dout).astype(jnp.float32))

    val_fused, grads_fused = jax.jit(
        jax.value_and_grad(loss_fused, argnums=(0, 1, 2))
    )(lhs, rms_weight, rhs)
    val_ref, grads_ref = jax.jit(
        jax.value_and_grad(loss_ref, argnums=(0, 1, 2))
    )(lhs, rms_weight, rhs)

    chex.assert_trees_all_close(val_fused, val_ref, atol=2e-2, rtol=2e-2)
    chex.assert_trees_all_close(grads_fused, grads_ref, atol=2e-2, rtol=2e-2)


class PallasMosaicTpuV2VjpConfigTest(parameterized.TestCase):
  """Verifies which tiling the dlhs sub-op of the custom vjp uses."""

  def setUp(self) -> None:
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 5:
      self.skipTest("Only supported on TPU gen 5+.")
    super().setUp()

  def _grads_and_dlhs_tile_infos(
      self,
      op: pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot,
      lhs: jax.Array,
      rhs: jax.Array,
      group_sizes: jax.Array,
  ) -> tuple[tuple[jax.Array, jax.Array], list[object]]:
    """Returns the vjp grads and the `tile_info` of each dlhs kernel call."""

    def loss(x: jax.Array, w: jax.Array) -> jax.Array:
      out = op(x, w, group_sizes=group_sizes, preferred_element_type=x.dtype)
      return jnp.sum(out.astype(jnp.float32))

    tile_infos: list[object] = []
    abstract_eval_depth = 0
    v2_cls = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot
    orig_abstract_eval = v2_cls._abstract_eval  # pylint: disable=protected-access
    orig_gmm_v2 = gmm_backend.gmm_v2

    def tracked_abstract_eval(op_self, ba):
      nonlocal abstract_eval_depth
      abstract_eval_depth += 1
      try:
        return orig_abstract_eval(op_self, ba)
      finally:
        abstract_eval_depth -= 1

    def recording_gmm_v2(*args, **kwargs):
      if abstract_eval_depth == 0 and kwargs.get("transpose_rhs"):
        tile_infos.append(kwargs["tile_info"])
      return orig_gmm_v2(*args, **kwargs)

    jax.clear_caches()
    with (
        mock.patch.object(v2_cls, "_abstract_eval", tracked_abstract_eval),
        mock.patch.object(gmm_backend, "gmm_v2", recording_gmm_v2),
    ):
      grads = jax.grad(loss, argnums=(0, 1))(lhs, rhs)
    return grads, tile_infos

  def _inputs(self) -> tuple[jax.Array, jax.Array, jax.Array]:
    m, k, n, num_groups = 384, 768, 512, 3
    k0, k1 = jax.random.split(jax.random.key(0), 2)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    group_sizes = gmm_util.get_group_sizes(m, num_groups)
    return lhs, rhs, group_sizes

  def test_forward_config_is_not_swapped_into_dlhs(self) -> None:
    # A forward tiling that splits `n` (e.g. across MegaCore TensorCores) must
    # not be swapped into the dlhs tiling, where `n` is the contracting
    # dimension and the forward `k` is the output dimension.
    lhs, rhs, group_sizes = self._inputs()
    fwd_config = pallas_mosaic_tpu_v2.Config(
        tile_m=128, tile_k=768, tile_n=256, bucket_base=128
    )
    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(config=fwd_config)
    (dlhs, drhs), tile_infos = self._grads_and_dlhs_tile_infos(
        op, lhs, rhs, group_sizes
    )
    self.assertLen(tile_infos, 1)
    self.assertIs(tile_infos[0], gmm_backend.calculate_tiling_from_request)

    (expected_dlhs, expected_drhs), _ = self._grads_and_dlhs_tile_infos(
        pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(),
        lhs,
        rhs,
        group_sizes,
    )
    chex.assert_trees_all_close(dlhs, expected_dlhs, atol=2e-1, rtol=2e-2)
    chex.assert_trees_all_close(drhs, expected_drhs, atol=2e-1, rtol=2e-2)

  def test_explicit_dlhs_config_is_used(self) -> None:
    lhs, rhs, group_sizes = self._inputs()
    dlhs_config = pallas_mosaic_tpu_v2.Config(
        tile_m=128, tile_k=512, tile_n=384, bucket_base=64, lhs_buffer_count=2
    )
    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        config=pallas_mosaic_tpu_v2.Config(
            tile_m=128, tile_k=768, tile_n=256, bucket_base=128
        ),
        dlhs_config=dlhs_config,
    )
    _, tile_infos = self._grads_and_dlhs_tile_infos(op, lhs, rhs, group_sizes)
    self.assertEqual(
        tile_infos,
        [
            gmm_backend.TileSizes(
                tile_m=128,
                tile_k=512,
                tile_n=384,
                bucket_base=64,
                lhs_buffer_count=2,
            )
        ],
    )

  def test_vjp_zero_initialize_unvisited_rows(self) -> None:
    m, k, n, num_groups = 256, 256, 256, 4
    k0, k1, k2 = jax.random.split(jax.random.key(5), 3)
    lhs = jax.random.normal(k0, (m, k), jnp.bfloat16)
    rhs = jax.random.normal(k1, (num_groups, k, n), jnp.bfloat16)
    dout = jax.random.normal(k2, (m, n), jnp.bfloat16)
    group_sizes = jnp.array([32, 0, 64, 32], dtype=jnp.int32)
    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot()

    def loss(x, w):
      out = op(x, w, group_sizes=group_sizes, zero_initialize=True)
      return jnp.sum((out * dout).astype(jnp.float32))

    dlhs, drhs = jax.jit(jax.grad(loss, argnums=(0, 1)))(lhs, rhs)
    expected_dlhs = gmm_backend.gmm_v2(
        dout,
        rhs.swapaxes(1, 2),
        group_sizes=group_sizes,
        zero_initialize=True,
    )
    expected_drhs = tgmm_backend.tgmm_v2(
        lhs,
        dout,
        group_sizes=group_sizes,
        num_actual_groups=num_groups,
        preferred_element_type=rhs.dtype,
    )
    chex.assert_trees_all_close(dlhs, expected_dlhs, atol=2e-2, rtol=2e-2)
    chex.assert_trees_all_close(drhs, expected_drhs, atol=2e-2, rtol=2e-2)
    chex.assert_trees_all_equal(dlhs[128:], jnp.zeros_like(dlhs[128:]))


class PairedRaggedDotTest(parameterized.TestCase):

  def setUp(self) -> None:
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    if pltpu.get_tpu_info().generation < 5:
      self.skipTest("Only supported on TPU gen 5+.")
    super().setUp()

  @parameterized.parameters(
      # (k, n, configs): heuristic tiles; explicit tiles with M-buckets and a
      # single dlhs K step; explicit tiles with a multi-K dlhs and n = 704.
      (512, 768, None),
      (
          512,
          768,
          (
              pallas_mosaic_tpu_v2.Config(
                  tile_m=512, tile_k=512, tile_n=768, bucket_base=128
              ),
              pallas_mosaic_tpu_v2.Config(
                  tile_m=512, tile_k=768, tile_n=512, bucket_base=256
              ),
              pallas_mosaic_tpu_v2.Config(tile_m=256, tile_k=512, tile_n=768),
          ),
      ),
      (
          1024,
          704,
          (
              pallas_mosaic_tpu_v2.Config(tile_m=256, tile_k=1024, tile_n=768),
              pallas_mosaic_tpu_v2.Config(
                  tile_m=256, tile_k=256, tile_n=1024, bucket_base=128
              ),
              None,
          ),
      ),
  )
  def test_paired_ragged_dot(self, k, n, configs) -> None:
    config, dlhs_config, drhs_config = configs or (None, None, None)
    m, num_groups = 2048, 6
    ks = jax.random.split(jax.random.key(7), 5)
    lhs = jax.random.normal(ks[0], (m, k), jnp.bfloat16)
    rhs0 = jax.random.normal(ks[1], (num_groups, k, n), jnp.bfloat16)
    rhs1 = jax.random.normal(ks[2], (num_groups, k, n), jnp.bfloat16)
    dout0 = jax.random.normal(ks[3], (m, n), jnp.bfloat16)
    dout1 = jax.random.normal(ks[4], (m, n), jnp.bfloat16)
    group_sizes = jnp.array([300, 0, 512, 77, 600, 211], jnp.int32)
    end = int(group_sizes.sum())

    def paired(x, w0, w1):
      return pallas_mosaic_tpu_v2.paired_ragged_dot(
          x,
          w0,
          w1,
          group_sizes,
          preferred_element_type=jnp.bfloat16,
          config=config,
          dlhs_config=dlhs_config,
          drhs_config=drhs_config,
          zero_initialize=True,
      )

    op = pallas_mosaic_tpu_v2.PallasMosaicTpuV2RaggedDot(
        config=config or pallas_mosaic_tpu_v2.Config(),
        dlhs_config=dlhs_config,
        drhs_config=drhs_config,
    )

    def unpaired(x, w0, w1):
      f = functools.partial(
          op,
          group_sizes=group_sizes,
          preferred_element_type=jnp.bfloat16,
          zero_initialize=True,
      )
      return f(x, w0), f(x, w1)

    outs, paired_vjp = jax.vjp(paired, lhs, rhs0, rhs1)
    dlhs, drhs0, drhs1 = jax.jit(paired_vjp)((dout0, dout1))
    ref_outs, unpaired_vjp = jax.vjp(unpaired, lhs, rhs0, rhs1)
    ref_dlhs, ref_drhs0, ref_drhs1 = jax.jit(unpaired_vjp)((dout0, dout1))

    # Forward and weight gradients run the op's kernels.
    chex.assert_trees_all_equal(outs, ref_outs)
    chex.assert_trees_all_equal((drhs0, drhs1), (ref_drhs0, ref_drhs1))

    # The input gradient is one f32 accumulation of both contractions.
    def ref_dlhs_f32(dout, w):
      return jax.lax.ragged_dot(
          dout.astype(jnp.float32),
          jnp.swapaxes(w, 1, 2).astype(jnp.float32),
          group_sizes,
          precision=jax.lax.Precision.HIGHEST,
      )

    want = ref_dlhs_f32(dout0, rhs0) + ref_dlhs_f32(dout1, rhs1)
    err = jnp.abs(dlhs[:end].astype(jnp.float32) - want[:end])
    ref_err = jnp.abs(ref_dlhs[:end].astype(jnp.float32) - want[:end])
    # At most half a bf16 ulp (one rounding), and no worse than two rounded
    # GMMs plus a rounded add.
    self.assertLessEqual(
        float(jnp.max(err / jnp.maximum(jnp.abs(want[:end]), 1.0))), 2**-8
    )
    self.assertLessEqual(float(jnp.mean(err)), float(jnp.mean(ref_err)))
    chex.assert_trees_all_equal(dlhs[end:], jnp.zeros_like(dlhs[end:]))

  def test_paired_ragged_dot_rejects_mismatched_rhs(self) -> None:
    lhs = jnp.zeros((128, 256), jnp.bfloat16)
    rhs = jnp.zeros((2, 256, 256), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "must match"):
      pallas_mosaic_tpu_v2.paired_ragged_dot(
          lhs, rhs, rhs[:, :, :128], jnp.array([64, 64], jnp.int32)
      )


if __name__ == "__main__":
  absltest.main()
