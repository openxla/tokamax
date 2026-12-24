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
"""Unit tests for compute.matmul, run as regular JAX outside a kernel."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import quant_util
from tokamax._src.ops.experimental.routing_moe.common import spec
from tokamax._src.ops.experimental.routing_moe.gmm import compute
from tokamax._src.ops.experimental.routing_moe.gmm import config
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_assert

_TILE_M, _TILE_K, _TILE_N = 16, 1024, 512
_X_Q_BLOCK_SIZE = 512


def _compute_config(
    mode: config.MatmulMode,
    matmul_dtype: jax.typing.DTypeLike,
    w_dtype: jax.typing.DTypeLike,
) -> config.ComputeConfig:
  quant = None
  if mode == config.MatmulMode.QUANTIZED:
    quant = spec.SubchannelQuantSpec(
        block_size=_X_Q_BLOCK_SIZE,
        is_replicated_scale=False,
        scale_dtype=jnp.dtype(jnp.float32),
    )
  return config.ComputeConfig(
      matmul_mode=mode,
      matmul_dtype=jnp.dtype(matmul_dtype),
      w_dtype=jnp.dtype(w_dtype),
      acc_dtype=jnp.dtype(jnp.bfloat16),
      tpu_info=extended_tpu_info.ExtendedTpuInfo.from_chip(
          pltpu.ChipVersion.TPU_7X
      ),
      dynamic_quant=quant,
      static_quant=None,
      w_quant=None,
  )


def _inputs(
    has_bias: bool,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  kx, kw, kb = jax.random.split(jax.random.key(0), 3)
  x = jax.random.normal(kx, (_TILE_M, _TILE_K), jnp.bfloat16)
  w = jax.random.normal(kw, (_TILE_K, _TILE_N), jnp.float32) / _TILE_K**0.5
  bias = None
  if has_bias:
    bias = jax.random.normal(kb, (1, _TILE_N), jnp.float32)
  return x, w, bias


def _quantize_w(
    w: jax.Array, dtype: jax.typing.DTypeLike, block_size: int
) -> tuple[jax.Array, jax.Array]:
  """Returns `w` quantized per K block and its `(num_blocks, 1, n)` scale."""
  k, n = w.shape
  blocks = w.reshape(k // block_size, block_size, n)
  absmax = jnp.max(jnp.abs(blocks), axis=1, keepdims=True)
  scale = absmax / quant_util.dtype_max(dtype)
  w_q = (blocks / scale).astype(dtype).reshape(k, n)
  return w_q, scale


def _reference(
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array | None,
    bias: jax.Array | None,
) -> np.ndarray:
  w = w.astype(jnp.float32)
  if w_scale is not None:
    num_blocks = w_scale.shape[0]
    w = (w.reshape(num_blocks, -1, w.shape[1]) * w_scale).reshape(w.shape)
  out = x.astype(jnp.float32) @ w
  if bias is not None:
    out += bias
  return np.asarray(out)


class MatmulTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_unquantized(self, has_bias: bool):
    x, w, bias = _inputs(has_bias)
    w = w.astype(jnp.bfloat16)
    cfg = _compute_config(
        config.MatmulMode.UNQUANTIZED, jnp.bfloat16, jnp.bfloat16
    )

    actual = compute.matmul(cfg, x, w, None, bias)

    helper_assert.assert_close(
        actual.astype(jnp.float32),
        _reference(x, w, None, bias),
        rtol=2e-2,
        atol=2e-2,
    )

  @parameterized.product(
      mode=[
          config.MatmulMode.WEIGHT_ONLY_SCALE_AFTER,
          config.MatmulMode.WEIGHT_ONLY_SCALE_BEFORE,
      ],
      w_dtype=[jnp.float8_e4m3fn, jnp.int8],
      w_q_block_size=[128, 512, 1024],
      has_bias=[False, True],
  )
  def test_weight_only(
      self,
      mode: config.MatmulMode,
      w_dtype: jnp.dtype,
      w_q_block_size: int,
      has_bias: bool,
  ):
    x, w, bias = _inputs(has_bias)
    w_q, w_scale = _quantize_w(w, w_dtype, w_q_block_size)
    cfg = _compute_config(mode, jnp.bfloat16, w_dtype)

    actual = compute.matmul(cfg, x, w_q, w_scale, bias)

    helper_assert.assert_close(
        actual.astype(jnp.float32),
        _reference(x, w_q, w_scale, bias),
        rtol=5e-2,
        atol=5e-2,
    )

  def test_weight_only_scale_before_partial_mxu_strip(self):
    kx, kw = jax.random.split(jax.random.key(2), 2)
    tile_n = 384  # One full 256-column strip plus one 128-column tail on 7x.
    x = jax.random.normal(kx, (_TILE_M, _TILE_K), jnp.bfloat16)
    w = jax.random.normal(kw, (_TILE_K, tile_n), jnp.float32) / _TILE_K**0.5
    w_q, w_scale = _quantize_w(w, jnp.float8_e4m3fn, 128)
    cfg = _compute_config(
        config.MatmulMode.WEIGHT_ONLY_SCALE_BEFORE,
        jnp.bfloat16,
        jnp.float8_e4m3fn,
    )

    actual = compute.matmul(cfg, x, w_q, w_scale, None)

    helper_assert.assert_close(
        actual.astype(jnp.float32),
        _reference(x, w_q, w_scale, None),
        rtol=5e-2,
        atol=5e-2,
    )

  @parameterized.product(
      w_dtype=[jnp.float8_e4m3fn, jnp.int8],
      w_q_block_size=[128, 512, 1024],
      has_bias=[False, True],
  )
  def test_quantized(
      self, w_dtype: jnp.dtype, w_q_block_size: int, has_bias: bool
  ):
    x, w, bias = _inputs(has_bias)
    w_q, w_scale = _quantize_w(w, w_dtype, w_q_block_size)
    cfg = _compute_config(config.MatmulMode.QUANTIZED, w_dtype, w_dtype)

    actual = compute.matmul(cfg, x, w_q, w_scale, bias)

    helper_assert.assert_close(
        actual.astype(jnp.float32),
        _reference(x, w_q, w_scale, bias),
        rtol=1e-1,
        atol=1e-1,
    )

  @parameterized.product(
      w_dtype=[jnp.float8_e4m3fn, jnp.int8],
      w_q_block_size=[128, 512, 1024],
      is_replicated_scale=[False, True],
      has_bias=[False, True],
  )
  def test_prequantized_per_row(
      self,
      w_dtype: jnp.dtype,
      w_q_block_size: int,
      is_replicated_scale: bool,
      has_bias: bool,
  ):
    x, w, bias = _inputs(has_bias)
    w_q, w_scale = _quantize_w(w, w_dtype, w_q_block_size)
    q_spec = spec.SubchannelQuantSpec(
        block_size=_TILE_K,
        is_replicated_scale=is_replicated_scale,
        scale_dtype=jnp.dtype(jnp.float32),
    )
    scales, inv_scales = quant_util.compute_scale(x, w_dtype, q_spec)
    x_q = quant_util.quantize(x, inv_scales, w_dtype)
    scales_f32 = scales.astype(jnp.float32)
    if is_replicated_scale:
      packed_scales = [jnp.broadcast_to(scales_f32, (_TILE_M, 256))]
    else:
      packed_scales = [scales_f32]
    cfg = config.ComputeConfig(
        matmul_mode=config.MatmulMode.QUANTIZED,
        matmul_dtype=jnp.dtype(w_dtype),
        w_dtype=jnp.dtype(w_dtype),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=extended_tpu_info.ExtendedTpuInfo.from_chip(
            pltpu.ChipVersion.TPU_7X
        ),
        dynamic_quant=None,
        static_quant=q_spec,
        w_quant=spec.SubchannelQuantSpec(
            block_size=w_q_block_size,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )

    actual = compute.matmul(cfg, x_q, w_q, w_scale, bias, packed_scales)

    self.assertEqual(actual.dtype, cfg.acc_dtype)
    helper_assert.assert_close(
        actual.astype(jnp.float32),
        _reference(x, w_q, w_scale, bias),
        rtol=1e-1,
        atol=1e-1,
    )

  @parameterized.product(
      w_dtype=[jnp.float8_e4m3fn, jnp.int8],
      w_q_block_size=[128, 512, 1024],
      has_bias=[False, True],
  )
  def test_prequantized_subchannel(
      self,
      w_dtype: jnp.dtype,
      w_q_block_size: int,
      has_bias: bool,
  ):
    x, w, bias = _inputs(has_bias)
    # Give each 512-wide block a distinct scale so scale mix-ups fail loudly.
    block_scales = jnp.array([0.125, 1.0], dtype=jnp.bfloat16)
    x = (
        x.reshape(_TILE_M, 2, _X_Q_BLOCK_SIZE) * block_scales[:, None]
    ).reshape(_TILE_M, _TILE_K)
    w_q, w_scale = _quantize_w(w, w_dtype, w_q_block_size)
    q_spec = spec.SubchannelQuantSpec(
        block_size=_X_Q_BLOCK_SIZE,
        is_replicated_scale=False,
        scale_dtype=jnp.dtype(jnp.float32),
    )
    x_blocks, x_scales = [], []
    for start in range(0, _TILE_K, _X_Q_BLOCK_SIZE):
      block = x[:, start : start + _X_Q_BLOCK_SIZE]
      scale, inv_scale = quant_util.compute_scale(block, w_dtype, q_spec)
      x_blocks.append(quant_util.quantize(block, inv_scale, w_dtype))
      x_scales.append(scale.astype(jnp.float32))
    x_q = jnp.concat(x_blocks, axis=-1)
    cfg = config.ComputeConfig(
        matmul_mode=config.MatmulMode.QUANTIZED,
        matmul_dtype=jnp.dtype(w_dtype),
        w_dtype=jnp.dtype(w_dtype),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=extended_tpu_info.ExtendedTpuInfo.from_chip(
            pltpu.ChipVersion.TPU_7X
        ),
        dynamic_quant=None,
        static_quant=q_spec,
        w_quant=spec.SubchannelQuantSpec(
            block_size=w_q_block_size,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )

    actual = compute.matmul(cfg, x_q, w_q, w_scale, bias, x_scales)
    dyn_cfg = _compute_config(config.MatmulMode.QUANTIZED, w_dtype, w_dtype)
    expected_dyn = compute.matmul(dyn_cfg, x, w_q, w_scale, bias)

    self.assertEqual(actual.dtype, cfg.acc_dtype)
    helper_assert.assert_bit_exact(actual, expected_dyn)
    helper_assert.assert_close(
        actual.astype(jnp.float32),
        _reference(x, w_q, w_scale, bias),
        rtol=1e-1,
        atol=1e-1,
    )

  def test_prequantized_non_dividing_w_block(self):
    kx, kw = jax.random.split(jax.random.key(1), 2)
    tile_k, w_q_block_size = 1536, 768
    x = jax.random.normal(kx, (_TILE_M, tile_k), jnp.bfloat16)
    w = jax.random.normal(kw, (tile_k, _TILE_N), jnp.float32) / tile_k**0.5
    w_q, w_scale = _quantize_w(w, jnp.float8_e4m3fn, w_q_block_size)
    q_spec = spec.SubchannelQuantSpec(
        block_size=tile_k,
        is_replicated_scale=True,
        scale_dtype=jnp.dtype(jnp.float32),
    )
    scales, inv_scales = quant_util.compute_scale(x, jnp.float8_e4m3fn, q_spec)
    x_q = quant_util.quantize(x, inv_scales, jnp.float8_e4m3fn)
    packed_scales = [
        jnp.broadcast_to(scales.astype(jnp.float32), (_TILE_M, 256))
    ]
    cfg = config.ComputeConfig(
        matmul_mode=config.MatmulMode.QUANTIZED,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=extended_tpu_info.ExtendedTpuInfo.from_chip(
            pltpu.ChipVersion.TPU_7X
        ),
        dynamic_quant=None,
        static_quant=q_spec,
        w_quant=spec.SubchannelQuantSpec(
            block_size=w_q_block_size,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )

    actual = compute.matmul(cfg, x_q, w_q, w_scale, None, packed_scales)

    helper_assert.assert_close(
        actual.astype(jnp.float32),
        _reference(x, w_q, w_scale, None),
        rtol=1e-1,
        atol=1e-1,
    )

  def test_prequant_x_scale_mismatch_raises(self):
    x, w, bias = _inputs(False)
    w_q, w_scale = _quantize_w(w, jnp.float8_e4m3fn, 512)
    q_spec = spec.SubchannelQuantSpec(
        block_size=_TILE_K,
        is_replicated_scale=True,
        scale_dtype=jnp.dtype(jnp.float32),
    )
    prequant_cfg = config.ComputeConfig(
        matmul_mode=config.MatmulMode.QUANTIZED,
        matmul_dtype=jnp.dtype(jnp.float8_e4m3fn),
        w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        acc_dtype=jnp.dtype(jnp.bfloat16),
        tpu_info=extended_tpu_info.ExtendedTpuInfo.from_chip(
            pltpu.ChipVersion.TPU_7X
        ),
        dynamic_quant=None,
        static_quant=q_spec,
        w_quant=spec.SubchannelQuantSpec(
            block_size=512,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        ),
    )
    with self.assertRaisesRegex(ValueError, "x_scale must be provided"):
      compute.matmul(prequant_cfg, x, w_q, w_scale, bias)

    dyn_cfg = _compute_config(
        config.MatmulMode.QUANTIZED, jnp.float8_e4m3fn, jnp.float8_e4m3fn
    )
    with self.assertRaisesRegex(ValueError, "x_scale cannot be provided"):
      compute.matmul(
          dyn_cfg,
          x,
          w_q,
          w_scale,
          bias,
          [jnp.ones((_TILE_M, 1), dtype=jnp.float32)],
      )


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class E4m3ScaleTest(parameterized.TestCase):

  def test_packed_e4m3_scale_decode_is_exact(self):
    # Every finite e4m3 code (all but the two NaNs) as a block scale.
    k, n, block_size = 256, 128, 16
    # float4_e2m1fn has no NaN and no infinity.
    # For e4m3: e4m3 is 8 bits, so there are 2^8 = 256 bit patterns.
    # 0x7F: binary 0111 1111. The e4m3 layout is S EEEE MMM.
    # float8_e4m3fn also has no infinity, but it does have a NaN: 0x7F (+NaN)
    # and 0xFF (−NaN).
    # c & 0x7F != 0x7F: c & 0x7F drops the sign bit and keeps the other 7. If
    # those 7 bits are all ones, the code is NaN, so it's skipped. That leaves
    # 254 finite codes, every possible scale value.
    # uint8: these are raw bit patterns, not numbers. The test stores them as
    # 8-bit unsigned integers, then jax.lax.bitcast_convert_type(...,
    # jnp.float8_e4m3fn) reinterprets the same bits as e4m3 without changing
    # them.
    codes = np.array([c for c in range(256) if c & 0x7F != 0x7F], np.uint8)
    num_blocks = k // block_size
    w_scale = jax.lax.bitcast_convert_type(
        jnp.asarray(np.resize(codes, (num_blocks, n))),
        jnp.float8_e4m3fn,
    )
    rng = np.random.default_rng(0)
    values = np.array(_E2M1_VALUES)
    values = np.concatenate([values, -values])
    w_q = jnp.asarray(rng.choice(values, (k, n)), jnp.float4_e2m1fn)
    # `matmul_dtype = bf16``: the activation stays bf16 and isn't quantized.
    # `WEIGHT_ONLY_SCALE_BEFORE``: the block size is 16, smaller than the MXU,
    # and `x` isn't quantized.
    cfg = dataclasses.replace(
        _compute_config(
            config.MatmulMode.WEIGHT_ONLY_SCALE_BEFORE,
            jnp.bfloat16,
            jnp.float4_e2m1fn,
        ),
        w_quant=spec.SubchannelQuantSpec(
            block_size=block_size,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float8_e4m3fn),
        ),
    )

    # The identity reads out the dequantized weights. Each e2m1 x e4m3 product
    # is exact in bf16, so the decode must match bit for bit.
    x = jnp.eye(k, dtype=jnp.bfloat16)
    # The kernel tile holds the scales packed: [num_blocks // 4, 4, n].
    packed_scale = w_scale.reshape(num_blocks // 4, 4, n)
    actual = compute.matmul(cfg, x, w_q, packed_scale, None)

    expected = _reference(x, w_q, w_scale[:, None, :].astype(jnp.float32), None)
    np.testing.assert_array_equal(np.asarray(actual, np.float32), expected)

  @parameterized.product(
      mode=[
          config.MatmulMode.WEIGHT_ONLY_SCALE_BEFORE,
          config.MatmulMode.WEIGHT_ONLY_SCALE_AFTER,
          config.MatmulMode.QUANTIZED,
      ],
      has_bias=[False, True],
  )
  def test_global_scale_multiplies_output_before_bias(
      self, mode: config.MatmulMode, has_bias: bool
  ):
    x, w, bias = _inputs(has_bias)
    w_q, w_scale = _quantize_w(w, jnp.float8_e4m3fn, 128)
    matmul_dtype = (
        jnp.float8_e4m3fn
        if mode == config.MatmulMode.QUANTIZED
        else jnp.bfloat16
    )
    cfg = _compute_config(mode, matmul_dtype, jnp.float8_e4m3fn)
    w_global_scale = jax.random.uniform(
        jax.random.key(1), (1, _TILE_N), jnp.float32, 0.5, 2.0
    )

    actual = compute.matmul(
        cfg, x, w_q, w_scale, bias, w_global_scale=w_global_scale
    )

    expected = compute.matmul(cfg, x, w_q, w_scale, None).astype(jnp.float32)
    expected *= w_global_scale
    if bias is not None:
      expected += bias
    helper_assert.assert_close(
        actual.astype(jnp.float32), expected, rtol=2e-2, atol=2e-2
    )


if __name__ == "__main__":
  absltest.main()
