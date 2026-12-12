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
"""Shared bit-exact and tolerance assertions for routing_moe tests."""

import chex
import jax
import jax.numpy as jnp
import numpy as np


@jax.jit
def _all_close_on_device(
    actual: jax.Array, expected: jax.Array, rtol: float, atol: float
) -> jax.Array:
  """Evaluates `jnp.allclose` on device in at least `float32`."""
  dtype = jnp.result_type(actual, expected, jnp.float32)
  return jnp.allclose(
      actual.astype(dtype),
      expected.astype(dtype),
      rtol=rtol,
      atol=atol,
      equal_nan=True,
  )


def _as_uint(x: jax.Array | np.ndarray) -> np.ndarray:
  """Returns a contiguous host unsigned-int view of `x`'s raw bits."""
  arr = np.asarray(x)
  if arr.ndim > 0 and not arr.flags.c_contiguous:
    arr = np.ascontiguousarray(arr)
  match arr.dtype.itemsize:
    case 1:
      uint_dtype = np.uint8
    case 2:
      uint_dtype = np.uint16
    case 4:
      uint_dtype = np.uint32
    case 8:
      uint_dtype = np.uint64
    case size:
      raise ValueError(
          f"Unsupported element size {size} for dtype {arr.dtype}."
      )
  return arr.view(uint_dtype)


def assert_bit_exact(actual: chex.ArrayTree, expected: chex.ArrayTree) -> None:
  """Asserts identical pytree structure, shapes, dtypes, and raw bits.

  Compares leaves as same-width unsigned integers via `chex` so that signed
  zeros (`+0.0` vs `-0.0`) are distinguished and identical NaN bit patterns
  (such as `0xFF` bytes inside embedded scale chunks) compare equal.

  Args:
    actual: Actual array or pytree of arrays.
    expected: Expected array or pytree of arrays.
  """
  chex.assert_trees_all_equal_shapes_and_dtypes(actual, expected)
  chex.assert_trees_all_equal(
      jax.tree.map(_as_uint, actual),
      jax.tree.map(_as_uint, expected),
      strict=True,
  )


def assert_close(
    actual: chex.ArrayTree | float | int,
    expected: chex.ArrayTree | float | int,
    *,
    rtol: float = 1e-6,
    atol: float = 0.0,
) -> None:
  """Asserts leaves are close within `rtol` and `atol` via `chex`.

  Args:
    actual: Actual array, scalar, or pytree of arrays.
    expected: Expected array, scalar, or pytree of arrays.
    rtol: Relative tolerance.
    atol: Absolute tolerance.
  """
  if (
      isinstance(actual, jax.Array)
      and isinstance(expected, jax.Array)
      and jnp.issubdtype(actual.dtype, jnp.inexact)
      and jax.typeof(actual) == jax.typeof(expected)
      and _all_close_on_device(actual, expected, rtol, atol)
  ):
    return
  actual_tree: chex.ArrayTree = (
      np.asarray(actual) if isinstance(actual, (int, float)) else actual
  )
  expected_tree: chex.ArrayTree = (
      np.asarray(expected) if isinstance(expected, (int, float)) else expected
  )
  chex.assert_trees_all_close(actual_tree, expected_tree, rtol=rtol, atol=atol)
