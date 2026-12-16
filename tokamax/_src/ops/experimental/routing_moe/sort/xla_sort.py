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
"""Pure-XLA routing sort, SparseCore-aligned sort, and histogram helpers."""

import typing

import jax
from jax import lax
from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.sort import sort_util
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


def compute_factored_mxu_histogram(
    keys: jax.Array,
    spec: spec_lib.RoutingSortSpec,
    *,
    lo_bits: int | None = None,
) -> jax.Array:
  """Computes exact `int32` counts via sqrt-factored `bfloat16` MXU dot."""
  num_experts = spec.num_experts
  if spec.has_empty_histogram:
    return jnp.zeros((num_experts,), dtype=jnp.int32)
  if lo_bits is None:
    lo_bits = spec.default_factored_mxu_lo_bits
  lo_size = 1 << lo_bits
  hi_size = pl.cdiv(num_experts, lo_size)
  valid = (keys >= jnp.int32(0)) & (keys < jnp.int32(num_experts))
  hi = jnp.where(
      valid, lax.shift_right_logical(keys, jnp.int32(lo_bits)), jnp.int32(-1)
  )
  lo = keys & jnp.int32(lo_size - 1)
  lhs = jax.nn.one_hot(hi, hi_size, dtype=jnp.bfloat16)
  rhs = jax.nn.one_hot(lo, lo_size, dtype=jnp.bfloat16)
  counts = lax.dot_general(
      lhs, rhs, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
  ).astype(jnp.int32)
  return counts.reshape((-1,))[:num_experts]


def compute_histogram(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> jax.Array:
  """Computes exact `[0, num_experts)` counts using the planned backend."""
  match cfg.plan.histogram_backend:
    case plan_lib.RoutingHistogramBackend.ONE_HOT:
      return sort_util.compute_one_hot_histogram(keys, cfg)
    case plan_lib.RoutingHistogramBackend.FACTORED_MXU:
      return compute_factored_mxu_histogram(
          keys, cfg.spec, lo_bits=cfg.factored_mxu_lo_bits
      )
    case _:
      typing.assert_never(cfg.plan.histogram_backend)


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


def sort_xla_sc_aligned(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
    *,
    keys_in_bounds: bool = False,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Pads `keys` to `cfg.sc_padded_rows` so XLA offloads 1D sort to SC."""
  num_rows = cfg.spec.num_rows
  num_experts = cfg.spec.num_experts
  target_rows = cfg.sc_padded_rows
  safe_keys = sort_util.maybe_clamp_keys(
      keys, num_experts, keys_in_bounds=keys_in_bounds
  )
  # Stable sort keeps trailing num_experts padding after all real rows.
  if cfg.sc_needs_pad:
    keys_pad = sort_util.pad_1d_keys(safe_keys, target_rows, num_experts)
  else:
    keys_pad = safe_keys
  row_group_pad, order_pad = lax.sort_key_val(
      keys_pad, jnp.arange(target_rows, dtype=jnp.int32), is_stable=True
  )
  return (
      row_group_pad[:num_rows] if cfg.spec.need_row_group else None,
      order_pad[:num_rows],
      compute_histogram(keys, cfg),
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
      compute_histogram(safe_keys, cfg),
  )
