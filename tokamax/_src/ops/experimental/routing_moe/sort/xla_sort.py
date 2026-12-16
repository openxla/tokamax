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
"""Pure-XLA routing sort and trivial-shape fallbacks."""

import jax
from jax import lax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import sort_util
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


def sort_trivial(
    keys: jax.Array,
    spec: spec_lib.RoutingSortSpec,
    *,
    keys_in_bounds: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Handles `num_rows <= 1` without invoking the sort planner."""
  if spec.is_empty:
    empty = jnp.empty((0,), dtype=jnp.int32)
    return (
        empty if spec.need_row_group else None,
        empty,
        jnp.zeros((spec.num_experts,), dtype=jnp.int32),
    )
  sanitized = sort_util.maybe_clamp_keys(
      keys, spec.num_experts, keys_in_bounds=keys_in_bounds
  )
  group_sizes = jax.nn.one_hot(
      sanitized, spec.num_experts, dtype=jnp.int32
  ).sum(axis=0)
  return (
      sanitized if spec.need_row_group else None,
      jnp.zeros((1,), dtype=jnp.int32),
      group_sizes,
  )


def sort_xla(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
    *,
    keys_in_bounds: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Stably sorts `keys` via XLA and returns `(row_group, order, counts)`."""
  safe_keys = sort_util.maybe_clamp_keys(
      keys, cfg.spec.num_experts, keys_in_bounds=keys_in_bounds
  )
  row_group, order = lax.sort_key_val(
      safe_keys, jnp.arange(cfg.spec.num_rows, dtype=jnp.int32), is_stable=True
  )
  return (
      row_group if cfg.spec.need_row_group else None,
      order,
      sort_util.compute_one_hot_histogram(safe_keys, cfg),
  )
