# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Shared helpers for linear softmax cross-entropy loss implementations."""

from typing import overload

import jax
import jax.numpy as jnp
from jaxtyping import Array, Integer  # pylint: disable=g-importing-member,g-multiple-import

type AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
type NumValidRows = Integer[Array, ""] | Integer[Array, "1"] | int | None
type AbstractNumValidRows = (
    Integer[Array | AbstractArray, ""]
    | Integer[Array | AbstractArray, "1"]
    | int
    | None
)


@overload
def validate_and_clamp_num_valid_rows(
    num_valid_rows: NumValidRows,
) -> NumValidRows:
  ...


@overload
def validate_and_clamp_num_valid_rows(
    num_valid_rows: AbstractNumValidRows,
) -> AbstractNumValidRows:
  ...


def validate_and_clamp_num_valid_rows(
    num_valid_rows: AbstractNumValidRows,
) -> AbstractNumValidRows:
  """Validates `num_valid_rows` and clamps Python ints to int32 without alloc.

  Args:
    num_valid_rows: Optional scalar or shape `(1,)` integer array (concrete or
      abstract), or Python `int`. Passing `None` disables row masking.

  Returns:
    `None` if `num_valid_rows` is `None`, a Python `int` clamped to the `int32`
    range, or the validated array-like input unchanged.

  Raises:
    ValueError: If `num_valid_rows` does not have an integer dtype or is not a
      scalar or shape `(1,)` array.
  """
  if num_valid_rows is None:
    return None
  if isinstance(num_valid_rows, bool):
    raise ValueError("num_valid_rows must have an integer dtype, got bool.")
  if isinstance(num_valid_rows, int):
    int32_info = jnp.iinfo(jnp.int32)
    return max(int32_info.min, min(num_valid_rows, int32_info.max))
  try:
    dtype_attr = num_valid_rows.dtype
    shape_attr = num_valid_rows.shape
  except AttributeError as err:
    raise ValueError(
        "num_valid_rows must have an integer dtype, got"
        f" {type(num_valid_rows).__name__}."
    ) from err
  dtype = jnp.dtype(dtype_attr)
  if not jnp.issubdtype(dtype, jnp.integer):
    raise ValueError(f"num_valid_rows must have an integer dtype, got {dtype}.")
  if shape_attr not in ((), (1,)):
    raise ValueError(
        "num_valid_rows must be a scalar or shape (1,) integer array, got"
        f" shape {shape_attr}."
    )
  return num_valid_rows


def normalize_num_valid_rows(
    num_valid_rows: NumValidRows,
    *,
    max_value: int | None = None,
) -> Integer[Array, ""] | None:
  """Validates and normalizes `num_valid_rows` to a scalar `int32` array.

  Wide integer inputs (e.g. Python `int`, `uint32`, `int64`) are clamped to the
  `int32` range before casting so values never wrap around.

  Args:
    num_valid_rows: Optional scalar or shape `(1,)` integer array, or Python
      `int`. Passing `None` disables row masking.
    max_value: Optional inclusive upper bound. When provided, clips the result
      to `[0, max_value]`; when `None`, preserves signed `int32` bounds.

  Returns:
    A scalar `int32` JAX array, or `None` if `num_valid_rows` is `None`.

  Raises:
    ValueError: If `num_valid_rows` does not have an integer dtype or is not a
      scalar or shape `(1,)` array.
  """
  validated = validate_and_clamp_num_valid_rows(num_valid_rows)
  if validated is None:
    return None
  if isinstance(validated, int):
    if max_value is not None:
      validated = max(0, min(validated, max_value))
    return jnp.int32(validated)
  raw = jnp.reshape(jnp.asarray(validated), ())
  raw_info = jnp.iinfo(raw.dtype)
  int32_info = jnp.iinfo(jnp.int32)
  if raw_info.max > int32_info.max:
    raw = jnp.minimum(raw, jnp.asarray(int32_info.max, dtype=raw.dtype))
  if raw_info.min < int32_info.min:
    raw = jnp.maximum(raw, jnp.asarray(int32_info.min, dtype=raw.dtype))
  result = raw.astype(jnp.int32)
  if max_value is not None:
    result = jnp.clip(result, jnp.int32(0), jnp.int32(max_value))
  return result


def divide_by_num_valid_rows(
    numerator: jax.Array, nv: Integer[Array, ""]
) -> jax.Array:
  """Divides `numerator` by `nv`, returning 0.0 of `numerator.dtype` if `nv <= 0`."""
  return jnp.where(
      nv > 0,
      numerator / jnp.maximum(nv, 1).astype(numerator.dtype),
      jnp.zeros((), dtype=numerator.dtype),
  )
