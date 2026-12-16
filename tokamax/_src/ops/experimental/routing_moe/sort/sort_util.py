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
"""Shared array helpers for MoE routing sort backends."""

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib


def cast_to_safe_int32(
    keys: jax.Array, num_experts: int, *, needs_clamp: bool
) -> jax.Array:
  """Casts 1D integer `keys` to `int32`, clamping wider/unsigned out-of-range."""
  if needs_clamp:
    dtype = keys.dtype
    zero = jnp.asarray(0, dtype=dtype)
    sentinel = jnp.asarray(num_experts, dtype=dtype)
    in_bounds = (keys >= zero) & (keys <= sentinel)
    keys = jnp.where(in_bounds, keys, sentinel)
  return keys.astype(jnp.int32)


def clamp_routing_keys(keys: jax.Array, num_experts: int) -> jax.Array:
  """Maps keys outside `[0, num_experts]` to the sentinel `num_experts`."""
  in_bounds = (keys >= jnp.int32(0)) & (keys <= jnp.int32(num_experts))
  return jnp.where(in_bounds, keys, jnp.int32(num_experts))


def maybe_clamp_keys(
    keys: jax.Array, num_experts: int, *, keys_in_bounds: bool
) -> jax.Array:
  """Returns `keys` unchanged when `keys_in_bounds`, else clamps to `[0, E]`."""
  return keys if keys_in_bounds else clamp_routing_keys(keys, num_experts)


def pad_1d_keys(keys: jax.Array, target_rows: int, pad_key: int) -> jax.Array:
  """Pads 1D `int32` keys on the right to `target_rows` with `pad_key`."""
  return jnp.pad(
      keys,
      (0, target_rows - keys.shape[0]),
      constant_values=jnp.int32(pad_key),
  )


def compute_one_hot_histogram(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> jax.Array:
  """Computes exact `[0, num_experts)` counts via dense `one_hot`."""
  return jax.nn.one_hot(keys, cfg.spec.num_experts, dtype=jnp.int32).sum(axis=0)
