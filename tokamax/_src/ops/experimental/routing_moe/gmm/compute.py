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
"""Functions required to perform matrix multiplication."""

import typing

import jax
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import quant_util
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import config


def _swigluoai(
    gate: jax.Array, up: jax.Array, *, alpha: float = 1.702, limit: float = 7.0
) -> jax.Array:
  """Activation used in some models such as GPT-OSS."""

  # Use the limit value provided in GPT-OSS config.
  # TODO: Add ability to configure limit values.
  gate = jnp.clip(gate, max=limit)
  up = jnp.clip(up, min=-limit, max=limit)
  glu = gate * jax.nn.sigmoid(alpha * gate)
  return (up + 1.0) * glu


def _silu_and_mul_with_clamp(
    gate: jax.Array, up: jax.Array, limit: float = 10.0
) -> jax.Array:
  """Activation used in some models such as DeepSeek V4."""
  # Use the limit value provided in DSV4's config.
  # TODO: Add ability configure limit values.
  gate = jnp.clip(gate, max=limit)
  up = jnp.clip(up, min=-limit, max=limit)
  return jax.nn.silu(gate) * up


def _situ_and_mul(
    gate: jax.Array, up: jax.Array, beta: float, linear_beta: float | None
) -> jax.Array:
  gate = beta * jnp.tanh(gate / beta) * jax.nn.sigmoid(gate)
  if linear_beta is not None:
    up = linear_beta * jnp.tanh(up / linear_beta)
  return gate * up


def apply_act_fn(acc: jax.Array, fuse_act: str | None) -> jax.Array:
  """Optionally applies a fused activation function to the accumulator."""

  if fuse_act is None:
    return acc

  acc_gate, acc_up = layout_util.large_deinterleave_lane(acc)
  match fuse_act:
    case "silu":
      return jax.nn.silu(acc_gate) * acc_up
    case "gelu":
      return jax.nn.gelu(acc_gate) * acc_up
    case "gelu_tanh":
      return jax.nn.gelu(acc_gate, approximate=True) * acc_up
    case "swigluoai":
      return _swigluoai(acc_gate, acc_up)
    case "silu_and_mul_with_clamp":
      return _silu_and_mul_with_clamp(acc_gate, acc_up)
    case str() if fuse_act.startswith("situ:"):
      _, beta, linear_beta = fuse_act.split(":")
      linear_beta = None if linear_beta == "none" else float(linear_beta)
      return _situ_and_mul(acc_gate, acc_up, float(beta), linear_beta)
    case _:
      raise NotImplementedError(f"Unsupported activation function: {fuse_act}")


def _quantized_block_matmul(
    cfg: config.ComputeConfig,
    block_x: jax.Array,
    block_x_scale: jax.Array,
    block_w: jax.Array,
    block_w_scale: jax.Array,
    *,
    w_q_block_size: int,
    preferred_element_type: jnp.dtype,
) -> jax.Array:
  """Computes one quantized K-block matmul over weight blocks."""
  x_q_dtype = cfg.matmul_dtype
  block_k = block_x.shape[1]

  # Unlike unquantized path, compiler may not perform implicit type
  # conversion due to numeric concerns. As this can cause unsupported
  # matmul error, explicit type conversion is performed.
  assert block_w.dtype == cfg.w_dtype
  if cfg.needs_w_cast:
    block_w = block_w.astype(x_q_dtype)

  # If w_q_block_size < q_block_size, this loops
  # q_block_size // w_q_block_size times. Otherwise it runs once over the
  # whole x block (end_w is clipped to block_k), and consecutive
  # x blocks share one weight scale.
  # Don't initialize block_acc to jnp.zeros because jnp.zeros causes zero
  # initialization values to materialize.
  block_acc = None
  for w_idx, start_w in enumerate(range(0, block_k, w_q_block_size)):
    end_w = min(block_k, start_w + w_q_block_size)
    sub_acc = jnp.matmul(
        # block_x: [tile_m, block_k]
        block_x[:, start_w:end_w],
        # block_w: [block_k, col_size]
        block_w[start_w:end_w],
        preferred_element_type=preferred_element_type,
    ).astype(cfg.acc_dtype)

    # block_w_scale: [num_sub_blocks, 1, col_size]
    sub_acc *= block_w_scale[w_idx].astype(cfg.acc_dtype)
    block_acc = sub_acc if block_acc is None else block_acc + sub_acc

  assert block_acc is not None
  # Slice clamps to 1 when unbroadcast and trims wider scales on a tail strip.
  block_x_scale = block_x_scale[:, : block_acc.shape[1]]
  return block_acc * block_x_scale.astype(cfg.acc_dtype)


def _quantized_matmul(
    cfg: config.ComputeConfig,
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    x_scale: list[jax.Array] | None = None,
) -> jax.Array:
  """Computes quantized matrix multiplication for a single tile."""
  lhs_quant = cfg.lhs_quant
  assert isinstance(lhs_quant, tensor_spec.SubchannelQuantSpec)
  mxu_size = cfg.tpu_info.mxu_column_size
  tile_k, tile_n = w.shape
  num_w_blocks = w_scale.shape[0]
  x_q_dtype = cfg.matmul_dtype
  x_q_block_size = lhs_quant.block_size
  assert tile_k % num_w_blocks == 0, f"{num_w_blocks=} must divide {tile_k=}."
  w_q_block_size = tile_k // num_w_blocks
  if cfg.static_quant is not None:
    assert x.dtype == x_q_dtype and x_scale is not None
    assert len(x_scale) == (tile_k + x_q_block_size - 1) // x_q_block_size
  # TODO: I think current code assumes x_q_block_size is always
  # smaller than w_q_block_size? Revisit this later.
  # With a single weight block (per-channel), every x block lies within it, so
  # the block sizes need not divide one another.
  assert (
      num_w_blocks == 1
      or max(x_q_block_size, w_q_block_size)
      % min(x_q_block_size, w_q_block_size)
      == 0
  ), f"{x_q_block_size=} and {w_q_block_size=} must divide one another."

  preferred_element_type = cfg.preferred_element_type

  # Without n outer loop, result of quantized matmul becomes available only
  # at the last iteration of the loop. This means [tile_m, tile_n] value
  # needs to be stored until the last iteration. By adding n outer loop,
  # result of [tile_m, mxu_size] becomes available at the end of every k
  # inner loop which can be used to pipeline subsequent VPU or VST ops with
  # MXU ops for the next [tile_m, mxu_size].
  list_acc = []
  for start_n in range(0, tile_n, mxu_size):
    end_n = min(tile_n, start_n + mxu_size)
    tile_acc = None
    for k_idx, start_k in enumerate(range(0, tile_k, x_q_block_size)):
      end_k = min(tile_k, start_k + x_q_block_size)
      block_x = x[:, start_k:end_k]
      if cfg.dynamic_quant is not None:
        # Perform lhs quantization. Note that for every block_lhs,
        # same computation will be performed tile_n//mxu_size times.
        # But we can let compiler perform CSE and avoid recomputation.
        block_x_scale, block_x_scale_inv = quant_util.compute_scale(
            block_x, x_q_dtype, cfg.dynamic_quant
        )
        block_x = quant_util.quantize(block_x, block_x_scale_inv, x_q_dtype)
      else:
        assert x_scale is not None
        block_x_scale = x_scale[k_idx]
      start_w_idx = start_k // w_q_block_size
      end_w_idx = (end_k - 1) // w_q_block_size + 1
      block_acc = _quantized_block_matmul(
          cfg,
          block_x,
          block_x_scale,
          w[start_k:end_k, start_n:end_n],
          w_scale[start_w_idx:end_w_idx, :, start_n:end_n],
          w_q_block_size=w_q_block_size,
          preferred_element_type=preferred_element_type,
      )
      tile_acc = block_acc if tile_acc is None else tile_acc + block_acc
    list_acc.append(tile_acc)
  return jnp.concat(list_acc, axis=1)


def _block_scaled_matmul(
    cfg: config.ComputeConfig,
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    x_scale: list[jax.Array] | None = None,
) -> jax.Array:
  """Computes block-scaled matrix multiplication for a single tile."""
  if x_scale is not None:
    assert len(x_scale) == 1
    return block_scaled.dot_quantized_lhs(
        x, x_scale[0], w, w_scale, acc_dtype=cfg.acc_dtype
    )
  assert isinstance(cfg.w_quant, tensor_spec.BlockScaledQuantSpec)
  return block_scaled.matmul(
      x,
      w,
      w_scale,
      matmul_dtype=cfg.matmul_dtype,
      acc_dtype=cfg.acc_dtype,
      decontiguize=cfg.w_quant.decontiguize,
  )


def _scale_after_matmul(
    cfg: config.ComputeConfig,
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
) -> jax.Array:
  """Computes unquantized x @ quantized_w for a single tile.

  Args:
    cfg: Compute config. `cfg.dynamic_quant` must be None.
    x: Activation tile of shape (tile_m, tile_k), not quantized.
    w: Quantized weight tile of shape (tile_k, tile_n).
    w_scale: Weight scale of shape (num_w_blocks, 1, tile_n), where
      `num_w_blocks` is 1 for per-channel quantization.

  Returns:
    The product of shape (tile_m, tile_n) in `cfg.acc_dtype`.
  """
  assert cfg.dynamic_quant is None
  mxu_size = cfg.tpu_info.mxu_column_size
  tile_k, tile_n = w.shape
  w_num_q_blocks = w_scale.shape[0]
  assert (
      tile_k % w_num_q_blocks == 0
  ), f"{w_num_q_blocks=} must divide {tile_k=}."
  w_q_block_size = tile_k // w_num_q_blocks

  # w is not cast to x's dtype. Mosaic converts dtype combinations the MXU
  # does not support natively.
  list_acc = []
  for start_n in range(0, tile_n, mxu_size):
    end_n = min(tile_n, start_n + mxu_size)
    tile_acc = None
    for start_k in range(0, tile_k, w_q_block_size):
      end_k = start_k + w_q_block_size
      block_acc = jnp.matmul(
          x[:, start_k:end_k],
          w[start_k:end_k, start_n:end_n],
          preferred_element_type=jnp.float32,
      ).astype(cfg.acc_dtype)
      scale_idx = start_k // w_q_block_size
      block_acc *= w_scale[scale_idx, :, start_n:end_n].astype(cfg.acc_dtype)
      tile_acc = block_acc if tile_acc is None else tile_acc + block_acc
    list_acc.append(tile_acc)
  return jnp.concat(list_acc, axis=1)


def _scale_before_matmul(
    cfg: config.ComputeConfig,
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
) -> jax.Array:
  """Computes unquantized x @ quantized_w by dequantizing w first.

  Args:
    cfg: Compute config. `cfg.dynamic_quant` must be None.
    x: Activation tile of shape (tile_m, tile_k), not quantized.
    w: Quantized weight tile of shape (tile_k, tile_n).
    w_scale: Weight scale of shape (num_w_blocks, 1, tile_n).

  Returns:
    The product of shape (tile_m, tile_n) in `cfg.acc_dtype`.
  """
  assert cfg.dynamic_quant is None
  mxu_size = cfg.tpu_info.mxu_column_size
  tile_k, tile_n = w.shape
  num_w_blocks = w_scale.shape[0]
  assert tile_k % num_w_blocks == 0, f"{num_w_blocks=} must divide {tile_k=}."
  list_acc = []
  # Tile along N dimension to minimize register spill.
  for start_n in range(0, tile_n, mxu_size):
    end_n = min(tile_n, start_n + mxu_size)
    slice_n = end_n - start_n

    w_q_slice_n = w[:, start_n:end_n].astype(cfg.matmul_dtype)
    w_q_slice_n = w_q_slice_n.reshape(num_w_blocks, -1, slice_n)

    scale_slice_n = w_scale[:, :, start_n:end_n].astype(cfg.matmul_dtype)
    w_slice_n = (w_q_slice_n * scale_slice_n).reshape(tile_k, slice_n)
    acc_slice_n = jnp.matmul(
        x, w_slice_n, preferred_element_type=jnp.float32
    ).astype(cfg.acc_dtype)
    list_acc.append(acc_slice_n)
  return jnp.concat(list_acc, axis=1)


def _unpack_w_scale(w_scale: jax.Array) -> jax.Array:
  """Reshapes `(num_blocks // packing, packing, n)` to `(num_blocks, 1, n)`."""
  return w_scale.reshape(-1, 1, w_scale.shape[-1])


def matmul(
    cfg: config.ComputeConfig,
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array | None,
    w_bias: jax.Array | None,
    x_scale: list[jax.Array] | None = None,
    *,
    w_global_scale: jax.Array | None = None,
) -> jax.Array:
  """Performs stateless matrix multiplication for a single tile.

  Args:
    cfg: Execution dtype, accumulator dtype, and dynamic quantization settings.
    x: LHS activation tile, pre-quantized when `x_scale` is provided.
    w: RHS expert weight tile.
    w_scale: Optional per-channel or sub-channel RHS scales,
      `(num_blocks // packing, packing, tile_n)`; None when `w` is
      unquantized.
    w_bias: Optional bias added after accumulation; None when unbiased.
    x_scale: Optional pre-computed LHS dynamic quantization scales. When None,
      dynamic quantization scales are computed on-the-fly from `x` if
      `cfg.dynamic_quant` is set.
    w_global_scale: Optional `(1, tile_n)` per-output-channel factor applied
      after accumulation and before the bias.

  Returns:
    Accumulated output tile of shape `[rows, tile_n]`.
  """

  assert (
      cfg.static_quant is None or x_scale is not None
  ), "x_scale must be provided when static_quant is set."
  assert (
      cfg.static_quant is not None or x_scale is None
  ), "x_scale cannot be provided when static_quant is None."
  match cfg.matmul_mode:
    case config.MatmulMode.UNQUANTIZED:
      acc = jnp.matmul(x, w, preferred_element_type=jnp.float32).astype(
          cfg.acc_dtype
      )
    case config.MatmulMode.QUANTIZED:
      assert w_scale is not None
      acc = _quantized_matmul(cfg, x, w, _unpack_w_scale(w_scale), x_scale)
    case config.MatmulMode.BLOCK_SCALED:
      assert w_scale is not None
      acc = _block_scaled_matmul(cfg, x, w, w_scale, x_scale)
    case config.MatmulMode.WEIGHT_ONLY_SCALE_AFTER:
      assert w_scale is not None
      acc = _scale_after_matmul(cfg, x, w, _unpack_w_scale(w_scale))
    case config.MatmulMode.WEIGHT_ONLY_SCALE_BEFORE:
      assert w_scale is not None
      acc = _scale_before_matmul(cfg, x, w, _unpack_w_scale(w_scale))
    case _:
      typing.assert_never(cfg.matmul_mode)

  if w_global_scale is not None:
    acc = (acc.astype(jnp.float32) * w_global_scale).astype(acc.dtype)
  if w_bias is not None:
    acc += w_bias.astype(acc.dtype)

  return acc
