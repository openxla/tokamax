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
"""MoE routing sort and expert-count kernels for TPU."""

import typing

import jax
from jax import lax
# Keep jax.experimental.pallas for tokamax's jax>=0.12.0 compatibility.
from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib


def _validate_keys_1d(keys: jax.Array) -> None:
  """Validates that `keys` is a 1D array."""
  if keys.ndim != 1:
    raise ValueError(
        f"routing_sort expects 1D topk_indices_flat, got {keys.shape}."
    )


def _validate_factored_mxu_rows(num_rows: int) -> None:
  """Validates that `num_rows` stays within exact `float32` counting range."""
  max_exact = plan_lib.max_exact_f32_count()
  if num_rows > max_exact:
    raise ValueError(
        f"FACTORED_MXU supports num_rows <= {max_exact}, got {num_rows}."
    )


def _cast_to_safe_int32(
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


def _clamp_routing_keys(keys: jax.Array, num_experts: int) -> jax.Array:
  """Maps keys outside `[0, num_experts]` to the sentinel `num_experts`."""
  in_bounds = (keys >= jnp.int32(0)) & (keys <= jnp.int32(num_experts))
  return jnp.where(in_bounds, keys, jnp.int32(num_experts))


def _pad_1d_keys(keys: jax.Array, target_rows: int, pad_key: int) -> jax.Array:
  """Pads 1D `int32` keys on the right to `target_rows` with `pad_key`."""
  return jnp.pad(
      keys,
      (0, target_rows - keys.shape[0]),
      constant_values=jnp.int32(pad_key),
  )


def histogram_factored_mxu(
    keys: jax.Array,
    num_experts: int,
    *,
    lo_bits: int | None = None,
) -> jax.Array:
  """Exact `int32` expert histogram via sqrt-factored `bfloat16` MXU dot.

  Args:
    keys: 1D integer expert IDs; values outside `[0, num_experts)` are ignored.
    num_experts: Number of global routed experts `E`.
    lo_bits: Optional low-digit bit width, or `None` to split `E` evenly.

  Returns:
    1D `int32` array of shape `(num_experts,)` with per-expert counts.

  Raises:
    ValueError: If `keys` is not 1D integer, `num_experts` is out of range, or
      `keys.shape[0]` exceeds `max_exact_f32_count()`.
  """
  _validate_keys_1d(keys)
  num_rows = keys.shape[0]
  _validate_factored_mxu_rows(num_rows)
  spec = spec_lib.RoutingSortSpec.create(
      num_rows=num_rows,
      num_experts=num_experts,
      in_dtype=keys.dtype,
      need_row_group=False,
  )
  if spec.has_empty_histogram:
    return jnp.zeros((num_experts,), dtype=jnp.int32)
  keys = _cast_to_safe_int32(
      keys, num_experts, needs_clamp=spec.needs_int32_clamp
  )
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


def _compute_histogram(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
) -> jax.Array:
  """Computes exact `[0, num_experts)` counts using the planned backend."""
  match cfg.plan.histogram_backend:
    case plan_lib.RoutingHistogramBackend.ONE_HOT:
      return jax.nn.one_hot(keys, cfg.spec.num_experts, dtype=jnp.int32).sum(
          axis=0
      )
    case plan_lib.RoutingHistogramBackend.FACTORED_MXU:
      return histogram_factored_mxu(
          keys, cfg.spec.num_experts, lo_bits=cfg.factored_mxu_lo_bits
      )
    case _:
      typing.assert_never(cfg.plan.histogram_backend)


def _sort_xla_sc_aligned(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
    *,
    keys_in_bounds: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Pads `keys` to `cfg.sc_padded_rows` so XLA offloads 1D sort to SC."""
  num_rows = cfg.spec.num_rows
  num_experts = cfg.spec.num_experts
  target_rows = cfg.sc_padded_rows
  safe_keys = keys if keys_in_bounds else _clamp_routing_keys(keys, num_experts)
  # Stable sort keeps trailing num_experts padding after all real rows.
  if cfg.sc_needs_pad:
    keys_pad = _pad_1d_keys(safe_keys, target_rows, num_experts)
  else:
    keys_pad = safe_keys
  row_group_pad, order_pad = lax.sort_key_val(
      keys_pad, jnp.arange(target_rows, dtype=jnp.int32), is_stable=True
  )
  return row_group_pad[:num_rows], order_pad[:num_rows]


def _maybe_clamp_keys(
    keys: jax.Array, num_experts: int, *, keys_in_bounds: bool
) -> jax.Array:
  """Returns `keys` unchanged when `keys_in_bounds`, else clamps to `[0, E]`."""
  return keys if keys_in_bounds else _clamp_routing_keys(keys, num_experts)


def _sort_trivial(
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
  sanitized = _maybe_clamp_keys(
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


def _sort_xla(
    keys: jax.Array,
    cfg: config_lib.RoutingSortConfig,
    *,
    keys_in_bounds: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Stably sorts `keys` via XLA and returns `(row_group, order, counts)`."""
  safe_keys = _maybe_clamp_keys(
      keys, cfg.spec.num_experts, keys_in_bounds=keys_in_bounds
  )
  row_group, order = lax.sort_key_val(
      safe_keys, jnp.arange(cfg.spec.num_rows, dtype=jnp.int32), is_stable=True
  )
  return (
      row_group if cfg.spec.need_row_group else None,
      order,
      _compute_histogram(safe_keys, cfg),
  )


def routing_sort(
    topk_indices_flat: jax.Array,
    num_experts: int,
    *,
    need_row_group: bool = True,
    keys_in_bounds: bool = False,
    plan: plan_lib.RoutingSortPlan | None = None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Stably sorts MoE routing indices and computes per-expert counts.

  Args:
    topk_indices_flat: 1D integer expert IDs in `[0, num_experts]`, where
      `num_experts` marks inactive rows. Values outside `[0, num_experts]` are
      clamped to `num_experts` unless `keys_in_bounds=True`.
    num_experts: Number of global routed experts `E` (`0 <= E <= 2^31 - 1`).
    need_row_group: Whether to return sorted keys (`row_group`). When `False`,
      the first element of the returned tuple is `None`.
    keys_in_bounds: Whether the caller guarantees all elements already lie in
      `[0, num_experts]`, letting XLA sort paths skip redundant clamping.
    plan: Optional execution plan overrides, or `None` for hardware-derived
      defaults.
    tpu_info: Target TPU hardware info, or `None` to query the active TPU device
      (falling back to XLA on non-TPU hosts).

  Returns:
    `(row_group, order, group_sizes)` with sorted keys (or `None` when
    `need_row_group=False`), stable gather indices, and per-expert counts of
    shape `(num_experts,)`.

  Raises:
    ValueError: If `topk_indices_flat` is not 1D integer, `num_experts` is out
      of range, or `plan` is invalid for the input shape.
  """
  _validate_keys_1d(topk_indices_flat)
  spec = spec_lib.RoutingSortSpec.create(
      num_rows=topk_indices_flat.shape[0],
      num_experts=num_experts,
      in_dtype=topk_indices_flat.dtype,
      need_row_group=need_row_group,
  )
  if keys_in_bounds:
    keys = topk_indices_flat.astype(jnp.int32)
  else:
    keys = _cast_to_safe_int32(
        topk_indices_flat, num_experts, needs_clamp=spec.needs_int32_clamp
    )
  if spec.is_trivial:
    return _sort_trivial(keys, spec, keys_in_bounds=keys_in_bounds)

  if tpu_info is None:
    tpu_info = plan_lib.get_active_tpu_info()
  resolved_plan = plan_lib.ResolvedRoutingSortPlan.create(
      plan, spec=spec, tpu_info=tpu_info
  )
  cfg = config_lib.RoutingSortConfig.create(
      spec=spec, plan=resolved_plan, tpu_info=tpu_info
  )

  match cfg.plan.sort_backend:
    case plan_lib.RoutingSortBackend.SPARSECORE_ALIGNED:
      row_group, order = _sort_xla_sc_aligned(
          keys, cfg, keys_in_bounds=keys_in_bounds
      )
      return (
          row_group if need_row_group else None,
          order,
          _compute_histogram(keys, cfg),
      )
    case plan_lib.RoutingSortBackend.XLA:
      return _sort_xla(keys, cfg, keys_in_bounds=keys_in_bounds)
    case _:
      typing.assert_never(cfg.plan.sort_backend)
