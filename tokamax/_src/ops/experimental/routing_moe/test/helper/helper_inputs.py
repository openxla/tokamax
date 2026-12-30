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
"""Input generation and routing helpers shared across routing_moe tests."""

from collections.abc import Sequence
import dataclasses
import math
import statistics
from typing import Self

import jax
from jax.experimental import mesh_utils
from jax.experimental import topologies
import jax.numpy as jnp
import numpy as np
from tokamax._src import block_scaled as block_scaled_lib
from tokamax._src.ops.experimental.routing_moe.common import arg
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_bitcast
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_cases
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_shapes

Mesh = jax.sharding.Mesh


def mesh_devices(
    devices: Sequence[jax.Device] | None = None,
) -> list[jax.Device]:
  """Returns devices ordered so mesh neighbors are physical neighbors."""
  return sorted(
      jax.devices() if devices is None else devices,
      key=lambda x: (
          x.coords[0],
          (-1 if x.coords[0] % 2 else 1) * x.coords[1],
      ),
  )


def make_mesh(
    sharding: helper_cases.MoESharding = helper_cases.MoESharding(),
    *,
    devices: Sequence[jax.Device] | None = None,
) -> Mesh:
  """Creates a `(dp, ep, tp)` device mesh for `sharding`."""
  if devices is None:
    # Slice before sorting so sub-meshes stay within device IDs [0, num_cores).
    mesh_devs = mesh_devices(jax.devices()[: sharding.num_cores])
  else:
    mesh_devs = list(devices)[: sharding.num_cores]
  return Mesh(
      np.array(mesh_devs).reshape(sharding),
      axis_names=helper_cases.MESH_AXES,
  )


def make_ep_aot_inputs(
    *,
    topology_name: str,
    local_num_tokens: int,
    hidden: int = 512,
    w_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
) -> tuple[
    Mesh,
    jax.sharding.NamedSharding,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
    jax.ShapeDtypeStruct,
]:
  """Returns an EP mesh over `topology_name` and quantized MoE specs for AOT.

  Args:
    topology_name: TPU topology string (e.g. `"v6e=2x2"`).
    local_num_tokens: Tokens per EP shard.
    hidden: Hidden dimension size.
    w_dtype: Weight tensor dtype.

  Returns:
    Tuple `(mesh, ep_sharding, hidden_states, topk_weights, topk_indices, w1,
    w2, w1_scale, w2_scale)`.
  """
  topo = topologies.get_topology_desc(topology_name, platform="tpu")
  num_ep = len(topo.devices)
  mesh = Mesh(
      mesh_utils.create_device_mesh((num_ep,), topo.devices),
      ("ep",),
      (jax.sharding.AxisType.Auto,),
  )
  global_tokens = local_num_tokens * num_ep
  num_experts, topk, inter = num_ep * 2, 2, 256
  ep_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec("ep")
  )
  w_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec("ep", None, None)
  )
  scale_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec("ep", None, None, None)
  )

  hidden_states = jax.ShapeDtypeStruct(
      (global_tokens, hidden), jnp.bfloat16, sharding=ep_sharding
  )
  topk_weights = jax.ShapeDtypeStruct(
      (global_tokens, topk), jnp.float32, sharding=ep_sharding
  )
  topk_indices = jax.ShapeDtypeStruct(
      (global_tokens, topk), jnp.int32, sharding=ep_sharding
  )
  w1 = jax.ShapeDtypeStruct(
      (num_experts, hidden, inter * 2), w_dtype, sharding=w_sharding
  )
  w2 = jax.ShapeDtypeStruct(
      (num_experts, inter, hidden), w_dtype, sharding=w_sharding
  )
  w1_scale = jax.ShapeDtypeStruct(
      (num_experts, 1, 1, inter * 2), jnp.float32, sharding=scale_sharding
  )
  w2_scale = jax.ShapeDtypeStruct(
      (num_experts, 1, 1, hidden), jnp.float32, sharding=scale_sharding
  )
  return (
      mesh,
      ep_sharding,
      hidden_states,
      topk_weights,
      topk_indices,
      w1,
      w2,
      w1_scale,
      w2_scale,
  )


def _lognormal_popularity(
    key: jax.Array, num_experts: int, max_to_mean_load: float
) -> np.ndarray:
  """Returns long-tailed routing probabilities, one per expert.

  The probabilities are evenly spaced quantiles of `exp(sigma * Z)` for a
  standard normal `Z`, randomly assigned to experts, so a few experts are hot
  and a few are cold. Since `E[exp(sigma * Z)] = exp(sigma**2 / 2)`, the
  largest is about `exp(sigma * z_max - sigma**2 / 2)` times the mean, where
  `z_max` is the top quantile. `sigma` solves this for `max_to_mean_load`.

  Args:
    key: PRNG key for assigning probabilities to experts.
    num_experts: Number of routed experts.
    max_to_mean_load: Ratio of the largest probability to the mean.

  Returns:
    A `float64[num_experts]` array of probabilities that sums to 1.
  """
  normal = statistics.NormalDist()
  quantiles = (np.arange(num_experts) + 0.5) / num_experts
  z = np.array([normal.inv_cdf(q) for q in quantiles])
  z_max = z[-1]
  if max_to_mean_load <= 1.0 or 2 * math.log(max_to_mean_load) > z_max**2:
    raise ValueError(
        f"max_to_mean_load must be in (1, {math.exp(z_max**2 / 2):.4g}] for"
        f" {num_experts} experts. Got {max_to_mean_load}."
    )
  sigma = z_max - math.sqrt(z_max**2 - 2 * math.log(max_to_mean_load))
  p = np.exp(sigma * z)
  perm = np.asarray(jax.random.permutation(key, num_experts))
  return (p / p.sum())[perm]


def random_gating(
    key: jax.Array,
    num_tokens: int,
    num_experts: int,
    *,
    max_to_mean_load: float = 1.0,
    num_skipped: int = 0,
    force_expert: int | None = None,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """Generates router logits with optional expert load skew.

  By default, every expert is equally likely: logits are uniform in `[0, 1)`.

  Args:
    key: PRNG key.
    num_tokens: Number of tokens.
    num_experts: Number of routed experts.
    max_to_mean_load: Expected rows of the most-loaded expert over the mean rows
      per expert. Above 1, each token samples its experts without replacement,
      in proportion to long-tailed per-expert probabilities.
    num_skipped: Number of trailing experts that are never selected.
    force_expert: Expert that token 0 always selects.
    dtype: Logit dtype.

  Returns:
    `[num_tokens, num_experts]` router logits.
  """
  k_logits, k_popularity = jax.random.split(key)
  if max_to_mean_load == 1.0:
    gating_output = jax.random.uniform(
        k_logits, (num_tokens, num_experts), dtype=dtype
    )
  else:
    popularity = _lognormal_popularity(
        k_popularity, num_experts, max_to_mean_load
    )
    # Top-k of log probabilities plus Gumbel noise samples experts in
    # proportion to `popularity`, without replacement.
    gumbel = jax.random.gumbel(k_logits, (num_tokens, num_experts))
    gating_output = (jnp.log(popularity) + gumbel).astype(dtype)
  # Skipped experts go below and the forced expert above every other logit,
  # which is -1 and 2 for uniform logits.
  if num_skipped:
    skipped = jnp.minimum(-1.0, gating_output.min() - 1).astype(dtype)
    gating_output = gating_output.at[:, num_experts - num_skipped :].set(
        skipped
    )
  if force_expert is not None:
    forced = jnp.maximum(2.0, gating_output[0].max() + 1).astype(dtype)
    gating_output = gating_output.at[0, force_expert].set(forced)
  return gating_output


def top_k(
    gating_output: jax.Array, k: int, *, renormalize: bool = True
) -> tuple[jax.Array, jax.Array]:
  """Computes softmax top-k routing weights and expert indices."""
  weights = jax.nn.softmax(gating_output.astype(jnp.float32), axis=-1)
  weights, indices = jax.lax.top_k(weights, k=k)
  if renormalize:
    weights = weights / weights.sum(axis=-1, keepdims=True)
  return weights, indices.astype(jnp.int32)


def active_token_mask(
    num_tokens: int, padded_ratio: float, *, prefix: bool = False
) -> jax.Array:
  """Returns a `bool[num_tokens]` mask of active (non-padded) tokens.

  Args:
    num_tokens: Total number of tokens.
    padded_ratio: Fraction of tokens to mark inactive in `[0, 1]`.
    prefix: If True, mark the leading tokens active so trailing EP shards
      receive zero rows; otherwise spread active tokens evenly.
  """
  num_active = int(round(num_tokens * (1.0 - padded_ratio)))
  idx = jnp.arange(num_tokens, dtype=jnp.int32)
  if prefix:
    return idx < num_active
  return ((idx + 1) * num_active // num_tokens) > (
      idx * num_active // num_tokens
  )


def poison_inactive_rows(x: jax.Array, active: jax.Array) -> jax.Array:
  """Fills inactive rows of `x` (where `active` is False) with all-1s (NaN)."""
  dtype = x.dtype
  if not jnp.issubdtype(dtype, jnp.floating):
    raise ValueError(f"NaN poisoning requires floating dtype, got {dtype}.")
  if active.ndim != 1 or active.shape[0] != x.shape[0]:
    raise ValueError(
        f"active must have shape ({x.shape[0]},), got {active.shape}."
    )
  mask = active.reshape((x.shape[0],) + (1,) * (x.ndim - 1))
  if dtype.itemsize > 1:
    return jnp.where(mask, x, jnp.asarray(jnp.nan, dtype=dtype))
  uint_dtype = layout_util.get_uint_dtype(dtype.itemsize)
  raw = helper_bitcast.bitcast(x, uint_dtype)
  nan_bits = jnp.asarray(jnp.iinfo(uint_dtype).max, dtype=uint_dtype)
  poisoned = jnp.where(mask, raw, nan_bits)
  return helper_bitcast.bitcast(poisoned, dtype)


def balanced_topk_indices(
    key: jax.Array, num_tokens: int, topk: int, num_experts: int, ep_size: int
) -> jax.Array:
  """Generates top-k expert indices balanced evenly across `ep_size` shards."""
  num_local_experts = num_experts // ep_size
  gating_output = jax.random.uniform(
      key, (num_tokens, ep_size, num_local_experts)
  )
  _, local_indices = jax.lax.top_k(gating_output, topk // ep_size)
  shard_offsets = jnp.arange(ep_size)[:, None] * num_local_experts
  return (local_indices + shard_offsets).reshape(num_tokens, topk)


def resolve_quant_block_size(
    block_size: int | None,
    input_size: int,
    *,
    k_shards: int = 1,
    min_block_size: int = 256,
) -> int | None:
  """Returns a valid sub-channel block size for `input_size` across `k_shards`.

  Uses `block_size` when it divides the per-shard input width. Otherwise uses
  `gcd(per_shard, block_size)` when `block_size < min_block_size` or the GCD is
  at least `min_block_size`, and falls back to the full per-shard width
  otherwise so the result stays on the same side of `min_block_size` as
  `block_size`.

  Args:
    block_size: Requested sub-channel block size, or `None` for per-channel.
    input_size: Global contracting dimension size.
    k_shards: Number of shards splitting `input_size`.
    min_block_size: Boundary separating small VMEM-dequantized blocks from
      MXU-scaled blocks.

  Returns:
    A block size dividing `input_size // k_shards`, or `None` for per-channel.

  Raises:
    ValueError: If `k_shards < 1`, `k_shards` does not divide `input_size`,
      `block_size <= 0`, or `min_block_size <= 0`.
  """
  if k_shards < 1 or input_size % k_shards != 0:
    raise ValueError(
        f"k_shards={k_shards} must be >= 1 and divide input_size={input_size}."
    )
  if block_size is None:
    return None
  if block_size <= 0:
    raise ValueError(f"block_size must be positive. Got {block_size}.")
  if min_block_size <= 0:
    raise ValueError(
        f"min_block_size must be positive. Got {min_block_size}."
    )
  per_shard = input_size // k_shards
  if per_shard % block_size == 0:
    return block_size
  gcd = math.gcd(per_shard, block_size)
  if block_size < min_block_size or gcd >= min_block_size:
    return gcd
  return per_shard


def sub_channel_quantize(
    x: jax.Array,
    quant_dtype: jax.typing.DTypeLike,
    block_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `x` along its second-most-minor axis and returns `(q, scale)`."""
  if block_size is None:
    block_size = x.shape[-2]
  if jnp.issubdtype(quant_dtype, jnp.floating):
    dtype_max = float(jnp.finfo(quant_dtype).max)
  else:
    dtype_max = float(jnp.iinfo(quant_dtype).max)
  assert x.ndim >= 2 and x.shape[-2] % block_size == 0
  w_lst, scale_lst = [], []
  for i in range(0, x.shape[-2], block_size):
    y = x[:, i : i + block_size, :]
    abs_max = jnp.abs(y).max(axis=1, keepdims=True)
    scale = (abs_max / dtype_max).astype(jnp.float32)
    w_lst.append((y / scale).astype(quant_dtype))
    scale_lst.append(scale)
  return jnp.concat(w_lst, axis=1), jnp.concat(scale_lst, axis=1)[:, :, None]


def nvfp4_quantize(
    w: jax.Array, block_size: int = 16
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Quantizes `[group, k, n]` `w` to NVFP4 along k.

  Args:
    w: Weights to quantize.
    block_size: Number of k rows sharing one block scale.

  Returns:
    `(q, scale, global_scale)`: `float4_e2m1fn` `[group, k, n]` values,
    `float8_e4m3fn` `[group, k // block_size, n]` block scales and a float32
    `[group, 1, n]` per-output-channel global scale, with
    `x ~= q * scale * global_scale`.
  """
  e2m1_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
  e4m3_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
  group, k, n = w.shape
  w = w.astype(jnp.float32)
  global_scale = jnp.abs(w).max(axis=1, keepdims=True) / (e2m1_max * e4m3_max)
  global_scale = jnp.where(global_scale == 0, 1.0, global_scale)
  blocks = w.reshape(group, k // block_size, block_size, n)
  scale = jnp.abs(blocks).max(axis=2) / e2m1_max / global_scale
  scale = scale.astype(jnp.float8_e4m3fn)
  full_scale = scale.astype(jnp.float32)[:, :, None] * global_scale[:, None]
  full_scale = jnp.where(full_scale == 0, 1.0, full_scale)
  q = (blocks / full_scale).astype(jnp.float4_e2m1fn).reshape(group, k, n)
  packing = layout_util.get_packing(jnp.dtype(jnp.float8_e4m3fn))
  return q, scale.reshape(group, -1, packing, n), global_scale


def default_block_scaled_lhs_dtype(
    w_dtype: jax.typing.DTypeLike,
) -> jnp.dtype:
  """Returns the default FP8 LHS dtype for a block-scaled weight dtype."""
  resolved = jnp.dtype(w_dtype)
  if resolved in block_scaled_lib.FP4_DTYPES:
    return jnp.dtype(jnp.float8_e4m3fn)
  return resolved


@jax.jit(static_argnames=("quant_dtype", "k_shards", "lhs_dtype"))
def block_scaled_quantize(
    x: jax.Array,
    quant_dtype: jax.typing.DTypeLike,
    *,
    k_shards: int = 1,
    lhs_dtype: jax.typing.DTypeLike | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `x` into strided block-scaled data and `e8m0` scales.

  Args:
    x: Weight tensor of shape `[..., k, n]`.
    quant_dtype: Quantized weight dtype in `block_scaled.DTYPES`.
    k_shards: Number of shards along `k` to quantize independently.
    lhs_dtype: Optional FP8 LHS dtype selecting the block-scale layout. When
      `None`, defaults to `quant_dtype` (required when `quant_dtype` is FP4).

  Returns:
    A `(weights, scales)` tuple of quantized weights and `e8m0` scales.
  """
  if k_shards < 1 or x.shape[-2] % k_shards != 0:
    raise ValueError(
        f"k_shards={k_shards} must be >= 1 and divide k={x.shape[-2]}."
    )
  if k_shards == 1:
    return block_scaled_lib.quantize(x, quant_dtype, lhs_dtype=lhs_dtype)
  q_parts, scale_parts = zip(
      *(
          block_scaled_lib.quantize(part, quant_dtype, lhs_dtype=lhs_dtype)
          for part in jnp.split(x, k_shards, axis=-2)
      ),
      strict=True,
  )
  return (
      jnp.concatenate(q_parts, axis=-2),
      jnp.concatenate(scale_parts, axis=-2),
  )


def block_scaled_quantize_contiguous(
    x: jax.Array,
    quant_dtype: jax.typing.DTypeLike,
    *,
    block_size: int = 32,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Quantizes `x` in contiguous `block_size` blocks; returns `(q, s, deq)`."""
  del x, quant_dtype, block_size
  raise NotImplementedError(
      "Block-scaled matmul is not available in this build."
  )


def block_scaled_decontiguize_weight(
    w_q: jax.Array,
    w_scale: jax.Array,
    *,
    lhs_dtype: jax.typing.DTypeLike,
    fused_gate_up: bool = False,
    permute_output: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Converts contiguous `(w_q, w_scale)` via `decontiguize_rhs` (and output)."""
  w_q, w_scale = block_scaled_lib.decontiguize_rhs(
      w_q, w_scale, lhs_dtype=lhs_dtype
  )
  if not permute_output:
    return w_q, w_scale
  if not fused_gate_up:
    return block_scaled_lib.decontiguize_rhs_output(
        w_q, w_scale, lhs_dtype=lhs_dtype
    )
  parts = [
      block_scaled_lib.decontiguize_rhs_output(q, s, lhs_dtype=lhs_dtype)
      for q, s in zip(
          jnp.split(w_q, 2, axis=-1),
          jnp.split(w_scale, 2, axis=-1),
          strict=True,
      )
  ]
  return (
      jnp.concatenate([p[0] for p in parts], axis=-1),
      jnp.concatenate([p[1] for p in parts], axis=-1),
  )


@jax.jit(static_argnames=("shape", "dtype"))
def _random_normal(
    key: jax.Array,
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  return jax.random.normal(key, shape, dtype=dtype) / 10


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MoEInputs:
  """Every array one MoE layer call takes. Optional parts are None.

  Attributes:
    hidden_states: `[num_tokens, hidden]`.
    gating_output: `[num_tokens, num_experts]` router logits.
    w1: `[num_experts, hidden, 2 * intermediate]` gate and up weights.
    w2: `[num_experts, intermediate, hidden]` down weights.
    w1_scale: `[num_experts, num_blocks, 1, 2 * intermediate]` or block-scaled
      `[num_experts, scale_rows, 2 * intermediate]` scales of `w1`.
    w2_scale: `[num_experts, num_blocks, 1, hidden]` or block-scaled
      `[num_experts, scale_rows, hidden]` scales of `w2`.
    w1_bias: `[num_experts, 1, 2 * intermediate]`.
    w2_bias: `[num_experts, 1, hidden]`.
    w1_shared: `[1, hidden, 2 * intermediate]` shared expert gate/up.
    w2_shared: `[1, intermediate, hidden]` shared expert down.
    w1_shared_scale: Scales of `w1_shared`.
    w2_shared_scale: Scales of `w2_shared`.
    w_shared_gate: `[hidden, 1]` shared expert gate.
  """

  hidden_states: jax.Array
  gating_output: jax.Array
  w1: jax.Array
  w2: jax.Array
  w1_scale: jax.Array | None = None
  w2_scale: jax.Array | None = None
  w1_bias: jax.Array | None = None
  w2_bias: jax.Array | None = None
  w1_shared: jax.Array | None = None
  w2_shared: jax.Array | None = None
  w1_shared_scale: jax.Array | None = None
  w2_shared_scale: jax.Array | None = None
  w_shared_gate: jax.Array | None = None

  @classmethod
  def generate(
      cls,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      *,
      seed: int = 0,
      max_to_mean_load: float = 1.0,
      num_skipped: int = 0,
      force_expert: int | None = None,
      has_bias: bool = False,
  ) -> Self:
    """Generates unsharded, unquantized bfloat16 inputs for `shape`."""
    keys = jax.random.split(jax.random.key(seed), 8)
    e, h, i = shape.num_experts, shape.hidden_size, shape.intermediate_size
    dtype = jnp.bfloat16

    inputs = cls(
        hidden_states=jax.random.uniform(keys[0], (num_tokens, h), dtype) / 10,
        gating_output=random_gating(
            keys[1],
            num_tokens,
            e,
            max_to_mean_load=max_to_mean_load,
            num_skipped=num_skipped,
            force_expert=force_expert,
            dtype=dtype,
        ),
        w1=_random_normal(keys[3], (e, h, 2 * i)),
        w2=_random_normal(keys[4], (e, i, h)),
    )
    if shape.has_bias or has_bias:
      inputs = dataclasses.replace(
          inputs,
          w1_bias=_random_normal(keys[5], (e, 1, 2 * i)),
          w2_bias=_random_normal(keys[6], (e, 1, h)),
      )
    if shape.has_shared_expert:
      k1, k2, k3 = jax.random.split(keys[7], 3)
      inputs = dataclasses.replace(
          inputs,
          w1_shared=_random_normal(k1, (1, h, 2 * i)),
          w2_shared=_random_normal(k2, (1, i, h)),
          w_shared_gate=_random_normal(k3, (h, 1)),
      )
    return inputs

  @classmethod
  def generate_abstract(
      cls,
      shape: helper_shapes.MoEShape,
      num_tokens: int,
      *,
      has_bias: bool = False,
      quantize: bool = False,
      fold_shared: bool = False,
      w2_k_shards: int = 1,
      shared_w2_k_shards: int = 1,
  ) -> Self:
    """Returns abstract `MoEInputs` of `ShapeDtypeStruct`s via `eval_shape`."""

    def _build() -> Self:
      inputs = cls.generate(shape, num_tokens, has_bias=has_bias)
      if fold_shared:
        inputs = inputs.fold_shared_expert()
      if quantize and shape.w_dtype is not None:
        lhs_dtype = None
        if shape.w_block_scaled:
          lhs_dtype = default_block_scaled_lhs_dtype(shape.w_dtype)
        inputs = inputs.quantize(
            shape.w_dtype,
            shape.w_quant_block_size,
            block_scaled=shape.w_block_scaled,
            w2_k_shards=w2_k_shards,
            shared_w2_k_shards=shared_w2_k_shards,
            block_scaled_lhs_dtype=lhs_dtype,
        )
      return inputs

    return jax.eval_shape(_build)

  def fold_shared_expert(self) -> Self:
    """Appends the shared expert as expert `num_experts` of routed weights."""
    assert self.w1_shared is not None and self.w2_shared is not None
    return dataclasses.replace(
        self,
        w1=jnp.concatenate([self.w1, self.w1_shared], axis=0),
        w2=jnp.concatenate([self.w2, self.w2_shared], axis=0),
        w1_shared=None,
        w2_shared=None,
    )

  def quantize(
      self,
      w_dtype: jnp.dtype,
      block_size: int | None = None,
      *,
      block_scaled: bool = False,
      w2_k_shards: int = 1,
      shared_w2_k_shards: int = 1,
      block_scaled_lhs_dtype: jax.typing.DTypeLike | None = None,
  ) -> Self:
    """Quantizes every weight to `w_dtype` with attached scales.

    For sub-channel quantization, `w2` and `w2_shared` derive their block size
    per K-shard via `resolve_quant_block_size` when `block_size` does not divide
    the per-shard input width.

    Args:
      w_dtype: Target weight quantization dtype.
      block_size: Sub-channel quantization block size along the input dimension,
        or `None` for per-channel quantization.
      block_scaled: Whether to use block-scaled quantization instead of
        sub-channel quantization.
      w2_k_shards: Number of K-dimension shards for `w2`.
      shared_w2_k_shards: Number of K-dimension shards for `w2_shared`.
      block_scaled_lhs_dtype: Optional FP8 LHS dtype for block-scaled layout.
        When `None`, defaults to `w_dtype` (required for FP4 `w_dtype`).

    Returns:
      A copy of `self` with weights quantized to `w_dtype` and scales attached.

    Raises:
      ValueError: If `block_scaled` is `True` and `block_size` is not `None`.
    """
    if block_scaled and block_size is not None:
      raise ValueError("block_size cannot be set when block_scaled is True.")

    def _quant(
        w: jax.Array,
        *,
        k_shards: int = 1,
        derive_block_size: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
      if block_scaled:
        return block_scaled_quantize(
            w, w_dtype, k_shards=k_shards, lhs_dtype=block_scaled_lhs_dtype
        )
      quant_block_size = block_size
      if derive_block_size:
        quant_block_size = resolve_quant_block_size(
            block_size, w.shape[1], k_shards=k_shards
        )
      return sub_channel_quantize(w, w_dtype, quant_block_size)

    def _maybe_quant(
        w: jax.Array | None,
        *,
        k_shards: int = 1,
        derive_block_size: bool = False,
    ) -> tuple[jax.Array | None, jax.Array | None]:
      if w is None:
        return None, None
      return _quant(w, k_shards=k_shards, derive_block_size=derive_block_size)

    w1, w1_scale = _quant(self.w1)
    w2, w2_scale = _quant(
        self.w2, k_shards=w2_k_shards, derive_block_size=True
    )
    w1_shared, w1_shared_scale = _maybe_quant(self.w1_shared)
    w2_shared, w2_shared_scale = _maybe_quant(
        self.w2_shared,
        k_shards=shared_w2_k_shards,
        derive_block_size=True,
    )
    return dataclasses.replace(
        self,
        w1=w1,
        w2=w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_shared=w1_shared,
        w2_shared=w2_shared,
        w1_shared_scale=w1_shared_scale,
        w2_shared_scale=w2_shared_scale,
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Routing:
  """A top-k routing sorted by expert, and the slice one EP shard serves.

  Rows are `(token, pick)` pairs. Sorting them by expert gives the order the
  kernel computes in. The shard serves experts `[group_offset, group_offset +
  num_local_experts)`, which is the sorted-row range `[row_start, row_end)`.

  Attributes:
    topk_indices: `[num_tokens, topk]` expert of each pick.
    group_sizes: `[num_experts]` rows routed to each expert.
    row_group: `[num_rows]` expert of each sorted row.
    sorted_to_flat: `[num_rows]` flat `(token, pick)` slot of each sorted row.
    group_offset: Scalar int32 first expert of the shard.
    row_start: Scalar int32 first sorted row of the shard.
    row_end: Scalar int32 one past the last sorted row of the shard.
    num_local_experts: Experts per shard.
  """

  topk_indices: jax.Array
  group_sizes: jax.Array
  row_group: jax.Array
  sorted_to_flat: jax.Array
  group_offset: jax.Array
  row_start: jax.Array
  row_end: jax.Array
  num_local_experts: int = dataclasses.field(metadata=dict(static=True))

  @property
  def topk(self) -> int:
    """Number of selected experts per token."""
    return self.topk_indices.shape[1]

  @property
  def gather_indices(self) -> jax.Array:
    """Token index of each sorted row."""
    return self.sorted_to_flat // self.topk

  @property
  def local_group_sizes(self) -> jax.Array:
    """Row counts for the experts on this shard."""
    return jax.lax.dynamic_slice_in_dim(
        self.group_sizes, self.group_offset, self.num_local_experts
    )

  @property
  def sorted_rows(self) -> jax.Array:
    """Output rows written by the shard when output stays in sorted order."""
    return jnp.arange(int(self.row_start), int(self.row_end))

  @property
  def scattered_rows(self) -> jax.Array:
    """Output rows written by the shard when output is scattered by slot."""
    return self.sorted_to_flat[int(self.row_start) : int(self.row_end)]

  @property
  def gather(self) -> arg.RoutingWrapper[jax.Array]:
    """Routing wrapper for gathering token rows into sorted order."""
    return arg.RoutingWrapper.create(self.gather_indices)

  @property
  def scatter(self) -> arg.RoutingWrapper[jax.Array]:
    """Routing wrapper for scattering sorted rows back to flat slots."""
    return arg.RoutingWrapper.create(self.sorted_to_flat)

  @property
  def kernel_kwargs(self) -> dict[str, jax.Array]:
    """Group size and offset keyword arguments for `routing_gmm`."""
    return dict(
        group_sizes=self.group_sizes,
        group_offset=self.group_offset.reshape((1,)),
        row_group=self.row_group,
    )

  @classmethod
  def make_routing(
      cls,
      topk_indices: jax.Array,
      num_experts: int,
      *,
      group_offset: jax.Array | int = 0,
      num_local_experts: int | None = None,
  ) -> Self:
    """Sorts `topk_indices` by expert and locates the shard's row range."""
    if num_local_experts is None:
      num_local_experts = num_experts
    flat = topk_indices.flatten()
    row_group, sorted_to_flat = jax.lax.sort_key_val(
        flat, jnp.arange(flat.size, dtype=jnp.int32), is_stable=True
    )
    group_sizes = jnp.bincount(flat, length=num_experts)
    group_cum_sum = jnp.cumulative_sum(group_sizes, include_initial=True)
    offset = jnp.asarray(group_offset, dtype=jnp.int32)
    return cls(
        topk_indices=topk_indices,
        group_sizes=group_sizes,
        row_group=row_group,
        sorted_to_flat=sorted_to_flat,
        group_offset=offset,
        row_start=group_cum_sum[offset],
        row_end=group_cum_sum[offset + num_local_experts],
        num_local_experts=num_local_experts,
    )

  @classmethod
  def make_abstract(
      cls,
      num_tokens: int,
      topk: int,
      num_experts: int,
      *,
      group_offset: int = 0,
      num_local_experts: int | None = None,
  ) -> Self:
    """Returns abstract `Routing` of `ShapeDtypeStruct`s via `eval_shape`."""
    return jax.eval_shape(
        lambda topk_idx: cls.make_routing(
            topk_idx,
            num_experts,
            group_offset=group_offset,
            num_local_experts=num_local_experts,
        ),
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32),
    )
