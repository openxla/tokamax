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
"""Pure-XLA reference implementations for routing_moe tests."""

from collections.abc import Callable, Collection
import inspect
from typing import Any

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.combine import kernel as combine_kernel
from tokamax._src.ops.experimental.routing_moe.combine import plan as combine_plan
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.gmm import config as gmm_config
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as gmm_kernel
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib
from tokamax._src.ops.experimental.routing_moe.pack import kernel as pack_kernel
from tokamax._src.ops.experimental.routing_moe.pack import plan as pack_plan
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_bitcast
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes


def _params_match(
    ref_param: inspect.Parameter, kernel_param: inspect.Parameter
) -> bool:
  """Returns whether two parameters match in name, kind, default, and type."""
  same_default = ref_param.default is kernel_param.default or (
      type(ref_param.default) is type(kernel_param.default)
      and ref_param.default == kernel_param.default
  )
  return (
      ref_param.name == kernel_param.name
      and ref_param.kind == kernel_param.kind
      and same_default
      and ref_param.annotation == kernel_param.annotation
  )


def _strip_test_fields(
    ref_name: str,
    ref_params: tuple[inspect.Parameter, ...],
    test_field_set: set[str],
) -> tuple[inspect.Parameter, ...]:
  """Validates trailing keyword-only `test_field_set` and returns the rest."""
  if not test_field_set:
    return ref_params
  ref_names = tuple(p.name for p in ref_params)
  unknown = sorted(test_field_set - set(ref_names))
  if unknown:
    raise ValueError(f"Unknown test_fields {unknown} not on {ref_name}.")
  trailing = ref_params[-len(test_field_set) :]
  if {p.name for p in trailing} != test_field_set:
    raise ValueError(
        f"test_fields {sorted(test_field_set)} must appear at the end of"
        f" {ref_name}, got {ref_names}."
    )
  for p in trailing:
    if p.kind is not inspect.Parameter.KEYWORD_ONLY:
      raise ValueError(f"test_field {ref_name}.{p.name} must be keyword-only.")
    if p.default is inspect.Parameter.empty:
      raise ValueError(
          f"test_field {ref_name}.{p.name} must have a default value."
      )
  return ref_params[: -len(test_field_set)]


def _verify_reference_signature(
    ref_fn: Callable[..., Any],
    kernel_name: str,
    kernel_sig: inspect.Signature,
    test_field_set: set[str],
) -> None:
  """Verifies `ref_fn` matches `kernel_name` and `kernel_sig`."""
  ref_name = inspect.unwrap(ref_fn).__name__
  expected_name = f"reference_{kernel_name}"
  if ref_name != expected_name:
    raise ValueError(
        f"Reference of {kernel_name} must be named {expected_name!r}, got"
        f" {ref_name!r}."
    )

  ref_sig = inspect.signature(ref_fn)
  ref_params = tuple(ref_sig.parameters.values())
  checked_ref_params = _strip_test_fields(ref_name, ref_params, test_field_set)
  kernel_params = tuple(kernel_sig.parameters.values())
  if len(checked_ref_params) != len(kernel_params) or not all(
      _params_match(rp, kp)
      for rp, kp in zip(checked_ref_params, kernel_params, strict=True)
  ):
    raise ValueError(
        f"{ref_name} signature {ref_sig} must match {kernel_name} signature"
        f" {kernel_sig}."
    )
  if ref_sig.return_annotation != kernel_sig.return_annotation:
    raise ValueError(
        f"{ref_name} return annotation {ref_sig.return_annotation!r} must"
        f" match {kernel_name} return annotation"
        f" {kernel_sig.return_annotation!r}."
    )


def reference_of[F: Callable[..., Any]](
    kernel_fn: Callable[..., Any],
    *,
    test_fields: Collection[str] = (),
) -> Callable[[F], F]:
  """Verifies that a reference mirrors `kernel_fn`'s name and signature.

  Args:
    kernel_fn: Kernel entry point that the decorated reference implements.
    test_fields: Optional trailing keyword-only parameter names with defaults
      that exist only on the reference for testing.

  Returns:
    Decorator enforcing `reference_<kernel_fn>` naming and signature parity.

  Raises:
    ValueError: If the name, `test_fields`, parameters, or return type diverge.
  """
  kernel_name = inspect.unwrap(kernel_fn).__name__
  kernel_sig = inspect.signature(kernel_fn)
  kernel_names = set(kernel_sig.parameters)
  test_field_set = set(test_fields)
  if len(test_field_set) != len(test_fields):
    raise ValueError(f"Duplicate test_fields: {tuple(test_fields)}.")
  colliding = sorted(test_field_set & kernel_names)
  if colliding:
    raise ValueError(f"test_fields {colliding} already exist on {kernel_name}.")

  def decorator(ref_fn: F) -> F:
    _verify_reference_signature(ref_fn, kernel_name, kernel_sig, test_field_set)
    return ref_fn

  return decorator


def _pad_last(x: jax.Array, align: int, mode: str = "constant") -> jax.Array:
  """Pads a 2D array's last axis to a multiple of `align`."""
  padded = (x.shape[-1] + align - 1) // align * align
  return jnp.pad(x, ((0, 0), (0, padded - x.shape[-1])), mode=mode)


def _pad_scale_lanes(scales: jax.Array, lanes: int) -> jax.Array:
  """Pads `[rows, num_blocks]` scales to a multiple of `lanes` with lane 0."""
  num_blocks = scales.shape[-1]
  rem = num_blocks % lanes
  if rem == 0:
    return scales
  chunk_start = num_blocks - rem
  pad = jnp.broadcast_to(
      scales[:, chunk_start : chunk_start + 1], (scales.shape[0], lanes - rem)
  )
  return jnp.concatenate([scales, pad], axis=-1)


def _quantize_and_get_scales(
    grouped: jax.Array, dtype: jnp.dtype
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `grouped` along its last axis and returns `(q, scales)`."""
  if jnp.issubdtype(dtype, jnp.floating):
    dtype_max = float(jnp.finfo(dtype).max)
  else:
    dtype_max = float(jnp.iinfo(dtype).max)

  scales = jnp.max(jnp.abs(grouped), axis=-1, keepdims=True) / dtype_max
  inv_scales = jnp.where(scales == 0, 0, 1 / scales)
  q = (grouped * inv_scales).astype(dtype)

  return q, scales[..., 0]


def _quantize_activation(
    x: jax.Array,
    dtype: jnp.dtype,
    quant: spec_lib.QuantSpec,
    *,
    lanes: int,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes 2D `x` into `(q_x, f32[rows, scale_chunks, lanes])`."""
  rows, cols = x.shape
  match quant:
    case spec_lib.SubchannelQuantSpec(block_size=block_size):
      grouped = _pad_last(x, block_size).reshape(rows, -1, block_size)
      q, scales = _quantize_and_get_scales(grouped, dtype)
      scales = _pad_scale_lanes(scales, lanes)
    case spec_lib.LaneStridedQuantSpec(block_col_size=block_col_size):
      num_blocks = cols // block_col_size
      grouped = (
          x.astype(jnp.float32)
          .reshape(rows, num_blocks, -1, lanes)
          .swapaxes(2, 3)
      )
      q, scales = _quantize_and_get_scales(grouped, dtype)
      q = q.swapaxes(2, 3)

  q_x = q.reshape(rows, -1)[:, :cols]
  scales = scales.astype(jnp.float32).reshape(rows, -1, lanes)
  return q_x, scales


def _pack_activation(
    x: jax.Array,
    out_format: out_format_lib.ActivationFormatLike | None = None,
) -> arg.ActivationWrapper[jax.Array]:
  """Relayouts and optionally quantizes 2D `x` into 4D compact layout."""
  if x.ndim != 2:
    raise ValueError(f"Expected 2D input (batch_size, dim_size), got {x.shape}")
  rows, cols = x.shape
  resolved_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=x.dtype,
      default_quant=out_format_lib.ResolvedSubchannel(
          block_size=out_format_lib.tile_size
      ),
  )
  dtype = resolved_format.dtype
  quant = out_format_lib.to_quant_spec(
      resolved_format.quant, tile_col_size=cols
  )
  out_spec = spec_lib.ActivationSpec(rows, cols, dtype, quant)
  if quant is None:
    padded = _pad_last(x.astype(dtype), out_spec.padded_col_size)
    out = padded.reshape(out_spec.physical_compact_shape)
    return arg.ActivationWrapper(data=out, scale=None, spec=out_spec)

  lanes = out_spec.logical_compact_shape[-1]
  q_x, scales = _quantize_activation(x, dtype, quant, lanes=lanes)
  uint_dtype = layout_util.get_uint_dtype(dtype.itemsize)
  q_u = _pad_last(
      helper_bitcast.bitcast(q_x, uint_dtype), out_spec.padded_col_size
  )
  payload_u32 = helper_bitcast.bitcast(
      q_u.reshape(out_spec.logical_compact_shape).swapaxes(-2, -1), jnp.uint32
  )
  scales_u32 = helper_bitcast.bitcast(scales.astype(jnp.float32), jnp.uint32)
  if isinstance(quant, spec_lib.LaneStridedQuantSpec):
    num_blocks = cols // quant.block_col_size
    payload_blocks = payload_u32.reshape(rows, num_blocks, -1, lanes)
    scale_blocks = scales_u32[:, :, None, :]
    out_u32 = jnp.concatenate([payload_blocks, scale_blocks], axis=2).reshape(
        rows, -1, lanes
    )
  else:
    out_u32 = jnp.concatenate([payload_u32, scales_u32], axis=1)
  out_u = helper_bitcast.bitcast(out_u32, uint_dtype).swapaxes(-2, -1)
  out = helper_bitcast.bitcast(out_u, dtype)
  return arg.ActivationWrapper(data=out, scale=None, spec=out_spec)


@reference_of(pack_kernel.input_pack)
@jax.jit(
    static_argnames=("out_format", "plan", "rotation"),
    # XLA may upcast elementwise ops to FP32, which breaks bit-exact tests.
    compiler_options={"xla_allow_excess_precision": False},
)
def reference_input_pack(
    x: jax.Array,
    out_format: out_format_lib.ActivationFormatLike | None = None,
    *,
    plan: pack_plan.InputPackPlan | None = None,
    rotation: str | None = None,
) -> arg.ActivationWrapper[jax.Array]:
  """Relayouts 2D `x` to 4D compact layout in pure XLA."""
  del plan
  if rotation is not None:
    x = _block_scaled_test_utils().rotate_activations_reference(x, rotation)
  return _pack_activation(x, out_format)


def _unpack_lane_strided(
    x: arg.ActivationWrapper[jax.Array],
) -> tuple[jax.Array, jax.Array]:
  """Unpacks `LaneStrided` compact `x` into `(payload, scales)`."""
  spec = x.spec
  assert isinstance(spec.quant, spec_lib.LaneStridedQuantSpec)
  assert x.data.dtype.itemsize < 4
  rows, cols = spec.large_shape
  lanes = x.data.shape[-1]
  num_blocks = cols // spec.quant.block_col_size
  packing = layout_util.get_packing(x.data.dtype)
  # Reinterpret as raw bytes before slicing or transposing scale chunks.
  uint_dtype = layout_util.get_uint_dtype(x.data.dtype.itemsize)
  raw_u = helper_bitcast.bitcast(x.data, uint_dtype)
  blocks_u = raw_u.reshape(rows, num_blocks, -1, packing, lanes)
  scales = helper_bitcast.bitcast(
      blocks_u[:, :, -1].swapaxes(-2, -1), jnp.float32
  )
  payload = helper_bitcast.bitcast(blocks_u[:, :, :-1], x.data.dtype)
  return payload.reshape(rows, num_blocks, -1, lanes), scales


def _unpack_activation(x: arg.ActivationWrapper[jax.Array]) -> jax.Array:
  """Unpacks 4D compact `x` to 2D large layout, dequantizing inline scales."""
  if x.scale is not None:
    raise NotImplementedError(
        "Separate x.scale is not supported; pass scales inline in x.data."
    )
  spec = x.spec
  rows, cols = spec.large_shape
  if spec.quant is None:
    return x.data.reshape(rows, -1)[:, :cols]

  assert x.data.dtype.itemsize < 4

  match spec.quant:
    case spec_lib.LaneStridedQuantSpec():
      payload, scales = _unpack_lane_strided(x)
      return (payload.astype(jnp.float32) * scales[:, :, None, :]).reshape(
          rows, -1
      )[:, :cols]
    case spec_lib.SubchannelQuantSpec(block_size=block_size):
      # Reinterpret as raw bytes before slicing or transposing scale chunks.
      uint_dtype = layout_util.get_uint_dtype(x.data.dtype.itemsize)
      raw_u = helper_bitcast.bitcast(x.data, uint_dtype)
      scale_chunks = raw_u[:, spec.num_logical_chunks :]
      scales = helper_bitcast.bitcast(
          scale_chunks.swapaxes(-2, -1), jnp.float32
      )
      payload_f32 = (
          helper_bitcast.bitcast(
              raw_u[:, : spec.num_logical_chunks], x.data.dtype
          )
          .reshape(rows, -1)[:, :cols]
          .astype(jnp.float32)
      )
      num_blocks = (cols + block_size - 1) // block_size
      block_scales = scales.reshape(rows, -1)[:, :num_blocks]
      col_scales = jnp.repeat(block_scales, block_size, axis=1)[:, :cols]
      return payload_f32 * col_scales


def _topk_reduce(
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
  lo = jnp.asarray(expert_lo, dtype=jnp.int32).reshape(())
  local = jnp.logical_and(
      topk_indices >= lo, topk_indices < lo + num_local_experts
  )
  return jnp.where(local, topk_weights, 0)


def _compute_weighted_rows(
    rows: arg.ActivationWrapper[jax.Array],
    weights: jax.Array,
    num_tokens: int,
    topk: int,
    acc_dtype: jnp.dtype,
) -> jax.Array:
  """Unpacks `rows` according to its quant spec and multiplies by `weights`."""
  cols = rows.spec.col_size
  w = weights.astype(acc_dtype)
  zero = jnp.zeros((), dtype=acc_dtype)
  match rows.spec.quant:
    case None:
      row_acc = rows.data.reshape(num_tokens, topk, -1)[:, :, :cols].astype(
          acc_dtype
      )
      w_eff = w[:, :, None]
      return jnp.where(w_eff != 0, row_acc * w_eff, zero)
    case spec_lib.LaneStridedQuantSpec():
      payload, scales = _unpack_lane_strided(rows)
      num_blocks, block_rows, lanes = payload.shape[1:]
      payload_acc = payload.astype(acc_dtype).reshape(
          num_tokens, topk, num_blocks, block_rows, lanes
      )
      scales_acc = scales.astype(acc_dtype).reshape(
          num_tokens, topk, num_blocks, 1, lanes
      )
      w_eff = w[:, :, None, None, None]
      w_eff = jnp.where(w_eff != 0, w_eff * scales_acc, zero)
      return jnp.where(w_eff != 0, payload_acc * w_eff, zero).reshape(
          num_tokens, topk, -1
      )[:, :, :cols]
    case _:
      raise NotImplementedError(
          f"Unsupported quant spec for output_reduce_unpack: {rows.spec.quant}"
      )


@reference_of(combine_kernel.output_reduce_unpack)
@jax.jit(
    static_argnames=("num_local_experts", "out_dtype", "plan"),
    # XLA may upcast elementwise ops to FP32, which breaks bit-exact tests.
    compiler_options={"xla_allow_excess_precision": False},
)
def reference_output_reduce_unpack(
    rows: arg.ActivationWrapper[jax.Array],
    weights: jax.Array,
    topk_indices: jax.Array | None = None,
    group_offset: jax.Array | int | None = None,
    num_local_experts: int | None = None,
    *,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    plan: combine_plan.OutputReducePlan | None = None,
) -> jax.Array:
  """Unpacks and reduces top-k routed rows in pure XLA matching kernel acc."""
  if weights.ndim != 2:
    raise ValueError(f"weights must be 2D [T, K], got {weights.shape}")
  num_tokens, topk = weights.shape
  if rows.spec.row_size != num_tokens * topk:
    raise ValueError(
        f"weights must be [T, K] with T * K == {rows.spec.row_size}, got"
        f" {weights.shape}"
    )
  if rows.scale is not None:
    raise NotImplementedError(
        "Separate rows.scale is not supported; pass scales inline in rows.data."
    )
  if topk_indices is not None:
    if group_offset is None or num_local_experts is None:
      raise ValueError(
          "group_offset and num_local_experts are required when"
          " topk_indices is provided"
      )
    weights = local_pick_weights(
        weights, topk_indices, group_offset, num_local_experts
    )

  acc_dtype = (
      jnp.dtype(jnp.bfloat16)
      if plan is None or plan.acc_dtype is None
      else jnp.dtype(plan.acc_dtype)
  )
  weighted = _compute_weighted_rows(rows, weights, num_tokens, topk, acc_dtype)

  # Accumulate sequentially in acc_dtype to match the kernel's k-loop order.
  acc = weighted[:, 0]
  for k in range(1, topk):
    acc = acc + weighted[:, k]
  return acc.astype(out_dtype)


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


def _block_scaled_test_utils() -> Any:
  """Returns the internal block-scaled test utility module."""
  raise NotImplementedError(
      "Block-scaled matmul is not available in this build."
  )


def _dequantize_block_scaled(
    w: jax.Array,
    scale: jax.Array,
    dtype: jax.typing.DTypeLike,
    *,
    lhs_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Dequantizes block-scaled `w` with `float8_e8m0fnu` `scale`."""
  return _block_scaled_test_utils().dequantize_rhs(
      w, scale, dtype, lhs_dtype=lhs_dtype
  )


def _dequantize(
    w: jax.Array,
    scale: jax.Array | None,
    dtype: jax.typing.DTypeLike,
    global_scale: jax.Array | None = None,
    *,
    lhs_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Dequantizes `w` with subchannel or block-scaled `scale` to `dtype`."""
  if scale is None:
    return w.astype(dtype)
  if scale.dtype == jnp.float8_e8m0fnu:
    return _dequantize_block_scaled(w, scale, dtype, lhs_dtype=lhs_dtype)
  # [g, num_blocks // packing, packing, n] -> [g, num_blocks, 1, n].
  scale = scale.reshape(scale.shape[0], -1, 1, scale.shape[-1])
  g, num_blocks, _, n = scale.shape
  w_f32 = w.astype(jnp.float32).reshape(g, num_blocks, -1, n)
  w_f32 = (w_f32 * scale.astype(jnp.float32)).reshape(g, -1, n)
  if global_scale is not None:
    w_f32 *= global_scale
  return w_f32.astype(dtype)


def _ragged_matmul(
    x: jax.Array,
    w: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
    *,
    lhs_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Computes grouped x @ w + bias in float32."""
  acc = jax.lax.ragged_dot(
      x,
      _dequantize(
          w.weight, w.scale, x.dtype, w.global_scale, lhs_dtype=lhs_dtype
      ),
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


def _routing_mode(
    routing: arg.RoutingWrapper[jax.Array] | None,
) -> gmm_config.RoutingMode:
  """Resolves the routing mode from an optional routing wrapper."""
  if routing is None:
    return gmm_config.RoutingMode.DIRECT
  if routing.spec.remote_axis is None:
    return gmm_config.RoutingMode.LOCAL
  return gmm_config.RoutingMode.REMOTE


def _shifted_positions(size: int, row_start: jax.Array) -> jax.Array:
  """Returns cyclic row positions shifted left by `row_start`."""
  return (jnp.arange(size, dtype=jnp.int32) + row_start) % size


def _slice_local_groups(
    group_sizes: jax.Array,
    num_local_groups: int,
    group_offset: jax.Array | None,
) -> tuple[jax.Array, jax.Array | None]:
  """Slices this shard's group sizes and optional starting sorted row."""
  group_sizes_i32 = group_sizes.astype(jnp.int32)
  if group_offset is None or group_sizes_i32.size <= num_local_groups:
    return group_sizes_i32[:num_local_groups], None
  offset = jnp.asarray(group_offset, dtype=jnp.int32).reshape(())
  group_cum_sum = jnp.cumulative_sum(group_sizes_i32, include_initial=True)
  row_start = group_cum_sum[offset]
  local_group_sizes = jax.lax.dynamic_slice_in_dim(
      group_sizes_i32, offset, num_local_groups
  )
  return local_group_sizes, row_start


def _route_inputs(
    x_large: jax.Array,
    gather: arg.RoutingWrapper[jax.Array] | None,
    *,
    size_out_m: int,
    row_start: jax.Array | None,
) -> jax.Array:
  """Routes 2D `x_large` into shard-aligned sorted rows."""
  match _routing_mode(gather):
    case gmm_config.RoutingMode.DIRECT:
      if row_start is None or size_out_m == 0:
        return x_large
      return x_large[_shifted_positions(size_out_m, row_start)]
    case gmm_config.RoutingMode.LOCAL:
      assert gather is not None
      idx = gather.indices
      if row_start is not None and size_out_m > 0:
        idx = idx[_shifted_positions(size_out_m, row_start)]
      return x_large[idx]
    case mode:
      raise NotImplementedError(f"Unsupported input routing mode: {mode}.")


def _route_outputs(
    act: jax.Array,
    scatter: arg.RoutingWrapper[jax.Array] | None,
    *,
    local_rows: jax.Array,
    row_start: jax.Array | None,
) -> jax.Array:
  """Masks non-local rows and routes `act` according to `scatter`'s mode."""
  size_out_m = act.shape[0]
  valid = jnp.arange(size_out_m, dtype=jnp.int32) < local_rows
  act = jnp.where(valid[:, None], act, 0)
  out_mode = _routing_mode(scatter)
  match out_mode:
    case gmm_config.RoutingMode.DIRECT:
      if row_start is None or size_out_m == 0:
        return act
      src_idx = jnp.arange(size_out_m, dtype=jnp.int32) - row_start
      in_range = jnp.logical_and(src_idx >= 0, src_idx < local_rows)
      return jnp.where(
          in_range[:, None], act[jnp.clip(src_idx, 0, size_out_m - 1)], 0
      )
    case gmm_config.RoutingMode.LOCAL | gmm_config.RoutingMode.REMOTE:
      assert scatter is not None
      idx = scatter.indices
      if row_start is not None and size_out_m > 0:
        idx = idx[_shifted_positions(size_out_m, row_start)]
      dst_idx = jnp.where(valid, idx, size_out_m)
      out = jnp.zeros_like(act).at[dst_idx].set(act, mode="drop")
      if out_mode == gmm_config.RoutingMode.REMOTE:
        axis = scatter.spec.remote_axis
        assert axis is not None
        out = jax.lax.psum_scatter(
            out, axis_name=axis, scatter_dimension=0, tiled=True
        )
      return out
    case _:
      raise NotImplementedError(f"Unsupported output routing mode: {out_mode}.")


def _plan_fp4_lhs_dtypes(
    w: arg.SingleWeightWrapper[jax.Array],
    w2: arg.SingleWeightWrapper[jax.Array] | None,
    custom_plan: gmm_plan.RoutingGmmPlan | None,
) -> tuple[jax.typing.DTypeLike | None, jax.typing.DTypeLike | None]:
  """Returns planned LHS matmul dtypes for FP4 weights, if any."""
  if custom_plan is None:
    return None, None
  w1_lhs = (
      custom_plan.matmul_dtype if w.weight.dtype == jnp.float4_e2m1fn else None
  )
  w2_lhs = (
      custom_plan.w2_matmul_dtype
      if w2 is not None and w2.weight.dtype == jnp.float4_e2m1fn
      else None
  )
  return w1_lhs, w2_lhs


def _maybe_rotate(x: jax.Array, rotation: str | None) -> jax.Array:
  """Applies reference block-scaled activation rotation when requested."""
  if rotation is None:
    return x
  return _block_scaled_test_utils().rotate_activations_reference(x, rotation)


@reference_of(gmm_kernel.routing_gmm)
@jax.jit(
    static_argnames=(
        "fuse_act",
        "out_format",
        "custom_plan",
        "rotation",
        "w2_rotation",
    )
)
def reference_routing_gmm(
    x: arg.ActivationWrapper[jax.Array],
    w: arg.SingleWeightWrapper[jax.Array],
    group_sizes: jax.Array,
    *,
    w2: arg.SingleWeightWrapper[jax.Array] | None = None,
    row_group: jax.Array | None = None,
    group_offset: jax.Array | None = None,
    gather: arg.RoutingWrapper[jax.Array] | None = None,
    scatter: arg.RoutingWrapper[jax.Array] | None = None,
    fuse_act: str | None = None,
    out_format: out_format_lib.ActivationFormatLike | None = None,
    custom_plan: gmm_plan.RoutingGmmPlan | None = None,
    rotation: str | None = None,
    w2_rotation: str | None = None,
) -> arg.ActivationWrapper[jax.Array]:
  """Computes routed grouped matmul in pure XLA across routing modes."""
  w1_lhs_dtype, w2_lhs_dtype = _plan_fp4_lhs_dtypes(w, w2, custom_plan)
  gather_spec = None if gather is None else gather.spec
  scatter_spec = None if scatter is None else scatter.spec
  w2_spec = None if w2 is None else w2.spec
  size_ep = 1
  if scatter_spec is not None and scatter_spec.remote_axis is not None:
    size_ep = jax.lax.axis_size(scatter_spec.remote_axis)
  gmm_spec = gmm_spec_lib.RoutingGmmSpec(
      x=x.spec,
      w=w.spec,
      w2=w2_spec,
      gather=gather_spec,
      scatter=scatter_spec,
      num_global_groups=group_sizes.size,
      fuse_act=fuse_act,
      size_ep=size_ep,
      size_row_group=0 if row_group is None else row_group.size,
      rotation=rotation,
      w2_rotation=w2_rotation,
  )

  local_group_sizes, row_start = _slice_local_groups(
      group_sizes, gmm_spec.size_local_groups, group_offset
  )
  x_in = _route_inputs(
      _unpack_activation(x),
      gather,
      size_out_m=gmm_spec.size_out_m,
      row_start=row_start,
  )

  inter_dtype = gmm_plan.inter_dtype(x.spec)
  x_in = _maybe_rotate(x_in, rotation)
  act = _apply_act_fn(
      _ragged_matmul(x_in, w, local_group_sizes, lhs_dtype=w1_lhs_dtype),
      fuse_act,
  )
  if w2 is not None:
    act_in = _maybe_rotate(act.astype(inter_dtype), w2_rotation)
    act = _ragged_matmul(act_in, w2, local_group_sizes, lhs_dtype=w2_lhs_dtype)

  resolved_out_format = out_format_lib.ResolvedActivationFormat.create(
      out_format,
      default_dtype=inter_dtype,
      default_quant=out_format_lib.ResolvedLaneStrided(
          block_col_size=out_format_lib.tile_size
      ),
  )
  if resolved_out_format.quant is None:
    act = act.astype(resolved_out_format.dtype)

  out_large = _route_outputs(
      act, scatter, local_rows=local_group_sizes.sum(), row_start=row_start
  )
  return _pack_activation(out_large, resolved_out_format)


def compute_topk(
    moe: helper_inputs.MoEInputs,
    shape: helper_shapes.MoEShape,
    *,
    fold_shared_expert: bool = False,
    padded_ratio: float = 0.0,
    padded_prefix: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Computes top-k weights and indices, appending a shared expert if folded."""
  weights, indices = helper_inputs.top_k(
      moe.gating_output, shape.top_k, renormalize=shape.renormalize
  )
  if padded_ratio > 0.0:
    active = helper_inputs.active_token_mask(
        weights.shape[0], padded_ratio, prefix=padded_prefix
    )
    weights = jnp.where(active[:, None], weights, 0)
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


def _matmul(
    x: jax.Array,
    w: jax.Array,
    scale: jax.Array | None,
    *,
    lhs_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Computes `x @ w[0]` in `float32`, applying `scale` if set."""
  if scale is None:
    return jnp.matmul(x, w[0], preferred_element_type=jnp.float32)
  if scale.dtype == jnp.float8_e8m0fnu:
    w_deq = _dequantize_block_scaled(
        w[0], scale[0], x.dtype, lhs_dtype=lhs_dtype
    )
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
    w1_lhs_dtype: jax.typing.DTypeLike | None = None,
    w2_lhs_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Computes the dense shared-expert gated MLP output in pure XLA."""
  gate_up = _matmul(x, w1, w1_scale, lhs_dtype=w1_lhs_dtype)
  act = _apply_act_fn(gate_up, activation).astype(x.dtype)
  down = _matmul(act, w2, w2_scale, lhs_dtype=w2_lhs_dtype).astype(x.dtype)
  gate_logits = jnp.matmul(x, w_gate, preferred_element_type=jnp.float32)
  return down * jax.nn.sigmoid(gate_logits).astype(x.dtype)


@jax.jit(
    static_argnames=(
        "shape",
        "fold_shared_expert",
        "padded_ratio",
        "padded_prefix",
        "w1_lhs_dtype",
        "w2_lhs_dtype",
    )
)
def reference_moe(
    moe: helper_inputs.MoEInputs,
    shape: helper_shapes.MoEShape,
    *,
    fold_shared_expert: bool = False,
    padded_ratio: float = 0.0,
    padded_prefix: bool = False,
    w1_lhs_dtype: jax.typing.DTypeLike | None = None,
    w2_lhs_dtype: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Computes the full MoE layer output in pure XLA."""
  topk_weights, topk_indices = compute_topk(
      moe,
      shape,
      fold_shared_expert=fold_shared_expert,
      padded_ratio=padded_ratio,
      padded_prefix=padded_prefix,
  )
  num_experts = moe.w1.shape[0]
  topk = topk_weights.shape[-1]
  flat = topk_indices.flatten()
  _, sorted_to_flat = jax.lax.sort_key_val(
      flat, jnp.arange(flat.size, dtype=jnp.int32), is_stable=True
  )
  group_sizes = jnp.bincount(flat, length=num_experts)

  w1 = arg.SingleWeightWrapper.create(
      moe.w1, moe.w1_scale, moe.w1_bias, fused_gate_up=True
  )
  w2 = arg.SingleWeightWrapper.create(moe.w2, moe.w2_scale, moe.w2_bias)
  ref_plan = None
  if w1_lhs_dtype is not None or w2_lhs_dtype is not None:
    ref_plan = gmm_plan.RoutingGmmPlan(
        matmul_dtype=w1_lhs_dtype, w2_matmul_dtype=w2_lhs_dtype
    )
  rows = reference_routing_gmm(
      _pack_activation(moe.hidden_states),
      w1,
      group_sizes,
      w2=w2,
      gather=arg.RoutingWrapper.create(sorted_to_flat // topk),
      scatter=arg.RoutingWrapper.create(sorted_to_flat),
      fuse_act=shape.activation,
      custom_plan=ref_plan,
  )
  dtype = moe.hidden_states.dtype
  out = _topk_reduce(
      _unpack_activation(rows), topk_weights.astype(dtype), dtype
  )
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
        w1_lhs_dtype=w1_lhs_dtype,
        w2_lhs_dtype=w2_lhs_dtype,
    )
  return out
