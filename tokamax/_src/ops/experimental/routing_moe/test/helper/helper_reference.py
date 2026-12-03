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
"""Pure-XLA references and unfused baselines for routing_moe tests."""

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes


def _pad_last(x: jax.Array, align: int, mode: str = "constant") -> jax.Array:
  """Pads a 2D array's last axis to a multiple of `align`."""
  padded = (x.shape[-1] + align - 1) // align * align
  return jnp.pad(x, ((0, 0), (0, padded - x.shape[-1])), mode=mode)


def _quantize_and_get_scales(
    grouped: jax.Array, dtype: jnp.dtype
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `grouped` along its last axis and returns `(q, scales)`."""
  if jnp.issubdtype(dtype, jnp.floating):
    dtype_max = float(jnp.finfo(dtype).max)
  else:
    dtype_max = float(jnp.iinfo(dtype).max)

  scales = jnp.max(jnp.abs(grouped), axis=-1, keepdims=True) / dtype_max
  q = (grouped / jnp.where(scales == 0, 1.0, scales)).astype(dtype)

  return q, scales[..., 0]


def _quantize_activation(
    x: jax.Array,
    dtype: jnp.dtype,
    quant: spec_lib.QuantSpec,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes 2D `x` into `(q_x, f32[rows, scale_chunks, 128])`."""
  rows, cols = x.shape
  lanes = 128
  x_f32 = x.astype(jnp.float32)
  match quant:
    case spec_lib.SubchannelQuantSpec(block_size=block_size):
      grouped = _pad_last(x_f32, block_size).reshape(rows, -1, block_size)
      q, scales = _quantize_and_get_scales(grouped, dtype)
      scales = _pad_last(scales, lanes, mode="edge")
    case spec_lib.LaneStridedQuantSpec(block_col_size=block_col_size):
      num_blocks = cols // block_col_size
      grouped = x_f32.reshape(rows, num_blocks, -1, lanes).swapaxes(2, 3)
      q, scales = _quantize_and_get_scales(grouped, dtype)
      q = q.swapaxes(2, 3)

  q_x = q.reshape(rows, -1)[:, :cols]
  scales = scales.reshape(rows, -1, lanes)
  return q_x, scales


@jax.jit(static_argnames=("out_dtype", "quant"))
def xla_input_pack(
    x: jax.Array,
    *,
    out_dtype: jax.typing.DTypeLike | None = None,
    quant: spec_lib.QuantSpec | None = None,
) -> arg.ActivationWrapper[jax.Array]:
  """Relayouts 2D `x` to 4D compact layout in pure XLA."""
  rows, cols = x.shape
  dtype = x.dtype if out_dtype is None else jnp.dtype(out_dtype)
  out_spec = spec_lib.ActivationSpec(rows, cols, dtype, quant)
  if quant is None:
    out = x.astype(dtype).reshape(out_spec.physical_compact_shape)
    return arg.ActivationWrapper(data=out, scale=None, spec=out_spec)

  q_x, scales = _quantize_activation(x, dtype, quant)
  payload_u32 = jax.lax.bitcast_convert_type(
      q_x.reshape(out_spec.logical_compact_shape).swapaxes(-2, -1), jnp.uint32
  )
  scales_u32 = jax.lax.bitcast_convert_type(
      scales.astype(jnp.float32), jnp.uint32
  )
  if isinstance(quant, spec_lib.LaneStridedQuantSpec):
    num_blocks = cols // quant.block_col_size
    payload_blocks = payload_u32.reshape(rows, num_blocks, -1, 128)
    scale_blocks = scales_u32[:, :, None, :]
    out_u32 = jnp.concatenate([payload_blocks, scale_blocks], axis=2).reshape(
        rows, -1, 128
    )
  else:
    out_u32 = jnp.concatenate([payload_u32, scales_u32], axis=1)
  out = jax.lax.bitcast_convert_type(out_u32, dtype).swapaxes(-2, -1)
  return arg.ActivationWrapper(data=out, scale=None, spec=out_spec)


def topk_reduce(
    rows: jax.Array, weights: jax.Array, out_dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Computes the weighted sum of each token's `top_k` rows."""
  num_tokens, topk = weights.shape
  w = weights.astype(jnp.float32).reshape(-1, 1)
  x = jnp.where(w != 0, rows.astype(jnp.float32), 0.0) * w
  return x.reshape(num_tokens, topk, -1).sum(axis=1).astype(out_dtype)


def local_pick_weights(
    topk_weights: jax.Array,
    topk_indices: jax.Array,
    expert_lo: jax.Array | int,
    num_local_experts: int,
) -> jax.Array:
  """Zeros out `topk_weights` for picks served by other EP shards."""
  local = jnp.logical_and(
      topk_indices >= expert_lo, topk_indices < expert_lo + num_local_experts
  )
  return jnp.where(local, topk_weights, 0)


def xla_output_reduce_unpack(
    rows_compact: jax.Array,
    topk_weights: jax.Array,
    topk_indices: jax.Array,
    group_offset: jax.Array,
    num_local_experts: int,
    *,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """Unpacks and reduces this shard's routed rows in pure XLA."""
  w_local = local_pick_weights(
      topk_weights, topk_indices, group_offset, num_local_experts
  )
  rows = rows_compact.reshape(layout_util.to_large_shape(rows_compact.shape))
  return topk_reduce(rows, w_local, out_dtype)


def _apply_act_fn(acc: jax.Array, fuse_act: str | None) -> jax.Array:
  """Applies a gated activation to `[..., gate | up]` columns."""
  if fuse_act is None:
    return acc
  gate, up = jnp.split(acc, 2, axis=-1)
  match fuse_act:
    case "silu":
      return jax.nn.silu(gate) * up
    case "gelu":
      return jax.nn.gelu(gate) * up
    case "gelu_tanh":
      return jax.nn.gelu(gate, approximate=True) * up
    case "swigluoai":
      gate = jnp.clip(gate, max=7.0)
      up = jnp.clip(up, min=-7.0, max=7.0)
      return (up + 1.0) * gate * jax.nn.sigmoid(1.702 * gate)
    case "silu_and_mul_with_clamp":
      gate = jnp.clip(gate, max=10.0)
      up = jnp.clip(up, min=-10.0, max=10.0)
      return jax.nn.silu(gate) * up
    case str() if fuse_act.startswith("situ:"):
      _, beta, linear_beta = fuse_act.split(":")
      gate = float(beta) * jnp.tanh(gate / float(beta)) * jax.nn.sigmoid(gate)
      if linear_beta != "none":
        up = float(linear_beta) * jnp.tanh(up / float(linear_beta))
      return gate * up
    case _:
      raise NotImplementedError(f"Unsupported activation function: {fuse_act}")


def _dequantize_block_scaled(
    w: jax.Array, scale: jax.Array, dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Dequantizes block-scaled `w` with `float8_e8m0fnu` `scale`."""
  del w, scale, dtype
  raise NotImplementedError(
      "Block-scaled matmul is not available in this build."
  )


def _dequantize(
    w: jax.Array, scale: jax.Array | None, dtype: jax.typing.DTypeLike
) -> jax.Array:
  """Dequantizes `w` with subchannel or block-scaled `scale` to `dtype`."""
  if scale is None:
    return w.astype(dtype)
  if scale.dtype == jnp.float8_e8m0fnu:
    return _dequantize_block_scaled(w, scale, dtype)
  g, num_blocks, _, n = scale.shape
  w_f32 = w.astype(jnp.float32).reshape(g, num_blocks, -1, n)
  return (w_f32 * scale.astype(jnp.float32)).reshape(g, -1, n).astype(dtype)


def _ragged_matmul(
    x: jax.Array,
    w: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
) -> jax.Array:
  """Computes grouped x @ w + bias in float32."""
  acc = jax.lax.ragged_dot(
      x,
      _dequantize(w.weight, w.scale, x.dtype),
      group_sizes,
      preferred_element_type=jnp.float32,
  )
  if w.bias is not None:
    ones = jnp.ones((x.shape[0], 1), dtype=jnp.float32)
    acc += jax.lax.ragged_dot(
        ones,
        w.bias.astype(jnp.float32),
        group_sizes,
        preferred_element_type=jnp.float32,
    )
  return acc


@jax.jit(static_argnames=("fuse_act", "out_dtype"))
def reference_gmm(
    x_sorted: jax.Array,
    w: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
    *,
    w2: arg.SingleWeightWrapper[jax.Array] | None = None,
    fuse_act: str | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Computes grouped matmul on sorted rows in pure XLA."""
  act = _apply_act_fn(_ragged_matmul(x_sorted, w, group_sizes), fuse_act)
  if w2 is not None:
    act = _ragged_matmul(act.astype(x_sorted.dtype), w2, group_sizes)
  return act.astype(x_sorted.dtype if out_dtype is None else out_dtype)


@jax.jit
def unfused_gather_gmm(
    x: jax.Array,
    w: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
    gather_indices: jax.Array,
) -> jax.Array:
  """Gathers rows and runs a grouped matmul as an unfused XLA baseline."""
  return reference_gmm(x[gather_indices], w, group_sizes, fuse_act="silu")


@jax.jit
def unfused_gmm_scatter(
    x_sorted: jax.Array,
    w: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
    sorted_to_flat: jax.Array,
) -> jax.Array:
  """Runs a grouped matmul and scatters rows as an unfused XLA baseline."""
  out = reference_gmm(x_sorted, w, group_sizes)
  mask = jnp.arange(out.shape[0]) < group_sizes.sum()
  out = jnp.where(mask[:, None], out, 0)
  return jnp.zeros_like(out).at[sorted_to_flat].set(out)


@jax.jit
def unfused_gather_gmm_gmm_scatter(
    x: jax.Array,
    w: arg.SingleWeightWrapper[jax.Array],
    w2: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
    gather_indices: jax.Array,
    sorted_to_flat: jax.Array,
) -> jax.Array:
  """Gathers, runs gate/up and down GMMs, and scatters as an XLA baseline."""
  out = reference_gmm(
      x[gather_indices], w, group_sizes, w2=w2, fuse_act="silu"
  )
  mask = jnp.arange(out.shape[0]) < group_sizes.sum()
  out = jnp.where(mask[:, None], out, 0)
  return jnp.zeros_like(out).at[sorted_to_flat].set(out)


def compute_topk(
    moe: helper_inputs.MoEInputs,
    shape: helper_shapes.MoEShape,
    *,
    fold_shared_expert: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Computes top-k weights and indices, appending a shared expert if folded."""
  weights, indices = helper_inputs.top_k(
      moe.gating_output, shape.top_k, renormalize=shape.renormalize
  )
  if not fold_shared_expert:
    return weights, indices

  assert moe.w_shared_gate is not None
  shared_logits = jnp.matmul(
      moe.hidden_states,
      moe.w_shared_gate,
      preferred_element_type=jnp.float32,
  )
  shared_weight = jax.nn.sigmoid(shared_logits).astype(weights.dtype)
  shared_index = jnp.full_like(indices[:, :1], moe.gating_output.shape[-1])
  return (
      jnp.concatenate([weights, shared_weight], axis=-1),
      jnp.concatenate([indices, shared_index], axis=-1),
  )


def _matmul(x: jax.Array, w: jax.Array, scale: jax.Array | None) -> jax.Array:
  """Computes `x @ w[0]` in `float32`, applying `scale` if set."""
  if scale is None:
    return jnp.matmul(x, w[0], preferred_element_type=jnp.float32)
  if scale.dtype == jnp.float8_e8m0fnu:
    w_deq = _dequantize_block_scaled(w[0], scale[0], x.dtype)
    return jnp.matmul(x, w_deq, preferred_element_type=jnp.float32)
  num_blocks = scale.shape[1]
  x_blocks = x.reshape(x.shape[0], num_blocks, -1).swapaxes(0, 1)
  w_blocks = w.reshape(num_blocks, -1, w.shape[-1])
  acc = jnp.matmul(x_blocks, w_blocks, preferred_element_type=jnp.float32)
  return (acc * scale[0]).sum(axis=0)


def shared_expert(
    x: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w_gate: jax.Array,
    *,
    activation: str,
) -> jax.Array:
  """Computes the dense shared-expert gated MLP output in pure XLA."""
  gate_up = _matmul(x, w1, w1_scale)
  act = _apply_act_fn(gate_up, activation).astype(x.dtype)
  down = _matmul(act, w2, w2_scale).astype(x.dtype)
  gate_logits = jnp.matmul(x, w_gate, preferred_element_type=jnp.float32)
  return down * jax.nn.sigmoid(gate_logits).astype(x.dtype)


@jax.jit(static_argnames=("shape", "fold_shared_expert"))
def reference_moe(
    moe: helper_inputs.MoEInputs,
    shape: helper_shapes.MoEShape,
    *,
    fold_shared_expert: bool = False,
) -> jax.Array:
  """Computes the full MoE layer output in pure XLA."""
  topk_weights, topk_indices = compute_topk(
      moe, shape, fold_shared_expert=fold_shared_expert
  )
  num_experts = moe.w1.shape[0]
  topk = topk_weights.shape[-1]
  flat = topk_indices.flatten()
  _, sorted_to_flat = jax.lax.sort_key_val(
      flat, jnp.arange(flat.size, dtype=jnp.int32), is_stable=True
  )
  group_sizes = jnp.bincount(flat, length=num_experts)

  x_sorted = moe.hidden_states[sorted_to_flat // topk]
  w1 = arg.SingleWeightWrapper.create(
      moe.w1, moe.w1_scale, moe.w1_bias, fused_gate_up=True
  )
  w2 = arg.SingleWeightWrapper.create(moe.w2, moe.w2_scale, moe.w2_bias)
  out_sorted = reference_gmm(
      x_sorted, w1, group_sizes, w2=w2, fuse_act=shape.activation
  )
  rows = jnp.zeros_like(out_sorted).at[sorted_to_flat].set(out_sorted)
  dtype = moe.hidden_states.dtype
  out = topk_reduce(rows, topk_weights.astype(dtype), dtype)
  if moe.w1_shared is not None:
    assert moe.w2_shared is not None and moe.w_shared_gate is not None
    out += shared_expert(
        moe.hidden_states,
        moe.w1_shared,
        moe.w2_shared,
        moe.w1_shared_scale,
        moe.w2_shared_scale,
        moe.w_shared_gate,
        activation=shape.activation,
    )
  return out
