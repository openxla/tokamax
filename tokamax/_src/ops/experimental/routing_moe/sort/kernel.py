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
"""Entry point and dispatcher for MoE routing sort kernels on TPU."""

import typing

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.sort import config as config_lib
from tokamax._src.ops.experimental.routing_moe.sort import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.sort import sort_util
from tokamax._src.ops.experimental.routing_moe.sort import spec as spec_lib
from tokamax._src.ops.experimental.routing_moe.sort import xla_sort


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


@jax.jit(static_argnames=("num_experts", "lo_bits"))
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
  keys = sort_util.cast_to_safe_int32(
      keys, num_experts, needs_clamp=spec.needs_int32_clamp
  )
  return xla_sort.compute_factored_mxu_histogram(keys, spec, lo_bits=lo_bits)


@jax.jit(
    static_argnames=(
        "num_experts",
        "need_row_group",
        "keys_in_bounds",
        "plan",
        "tpu_info",
    )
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
    keys = sort_util.cast_to_safe_int32(
        topk_indices_flat, num_experts, needs_clamp=spec.needs_int32_clamp
    )
  if spec.is_trivial:
    return xla_sort.sort_trivial(keys, spec, keys_in_bounds=keys_in_bounds)

  if tpu_info is None:
    tpu_info = extended_tpu_info.get_active_tpu_info()
  resolved_plan = plan_lib.ResolvedRoutingSortPlan.create(
      plan, spec=spec, tpu_info=tpu_info
  )
  cfg = config_lib.RoutingSortConfig.create(
      spec=spec, plan=resolved_plan, tpu_info=tpu_info
  )

  match cfg.plan.sort_backend:
    case plan_lib.RoutingSortBackend.SPARSECORE_ALIGNED:
      return xla_sort.sort_xla_sc_aligned(
          keys, cfg, keys_in_bounds=keys_in_bounds
      )
    case plan_lib.RoutingSortBackend.XLA:
      return xla_sort.sort_xla(keys, cfg, keys_in_bounds=keys_in_bounds)
    case _:
      typing.assert_never(cfg.plan.sort_backend)
