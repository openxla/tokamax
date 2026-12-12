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
"""Base class and reference implementation for the Sort operator."""

import dataclasses
from typing import Any, override

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Real  # pylint: disable=g-multiple-import,g-importing-member  # jaxtyping convention.
from tokamax._src import jaxtyping
from tokamax._src.ops import op

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
type Residuals = jax.Array | None


def index_dtype_for_axis(n: Any) -> jax.typing.DTypeLike:
  """Returns an integer index dtype covering `[0, n)` for VJP residuals."""
  if isinstance(n, int):
    if n <= 0x80000000:
      return jnp.int32
    if n <= 0x100000000:
      return jnp.uint32
    if jax.config.jax_enable_x64:
      return jnp.int64
    raise NotImplementedError(
        f"Sort VJP requires jax_enable_x64=True for axis length N={n} > 2^32."
    )
  # Symbolic (non-`int`) axis lengths default to `int32` (`n <= 2^31`).
  return jnp.int32


def needs_vjp_residuals(x: jax.Array, return_residuals: bool) -> bool:
  """Returns True when `x` needs permutation indices for backward scatter."""
  if not return_residuals or not jnp.issubdtype(x.dtype, jnp.inexact):
    return False
  if any(isinstance(d, int) and d == 0 for d in x.shape):
    return False
  if isinstance(x.shape[-1], int) and x.shape[-1] <= 1:
    return False
  return True


def vjp(
    residuals: Residuals,
    out: jax.Array,
    dout: jax.Array,
    x: jax.Array,
    *,
    is_stable: bool = False,
    num_keys: int = 1,
) -> dict[str, jax.Array]:
  """Scatters sorted-output cotangents `dout` back to unsorted `x` positions.

  For equal keys, `is_stable=True` routes cotangents deterministically by
  arrival order, whereas `is_stable=False` routes arbitrarily within each
  equal-key group. Sorting is piecewise-linear, so higher-order derivatives are
  zero.

  Args:
    residuals: Permutation indices from the forward pass, or `None` when the
      sort is empty, length `<= 1`, or non-inexact.
    out: Forward sorted output (unused).
    dout: Output cotangent array matching `out`.
    x: Forward input array.
    is_stable: Forward stability flag (unused; encoded in `residuals`).
    num_keys: Number of sort keys (unused).

  Returns:
    Mapping `{"x": dx}` with input cotangents scattered back to `x`'s layout.
  """
  del out, is_stable, num_keys
  # `residuals` is None only for non-inexact (`float0`), empty-batch, or `n<=1`
  # inputs, where the sort permutation is empty or the identity.
  if dout.dtype == jax.dtypes.float0 or residuals is None:
    return {"x": dout}
  batch_dims = tuple(range(x.ndim - 1))
  dnums = jax.lax.ScatterDimensionNumbers(
      update_window_dims=(),
      inserted_window_dims=(x.ndim - 1,),
      scatter_dims_to_operand_dims=(x.ndim - 1,),
      operand_batching_dims=batch_dims,
      scatter_indices_batching_dims=batch_dims,
  )
  dx = jax.lax.scatter_add(
      jnp.zeros_like(dout),
      residuals[..., None],
      dout,
      dimension_numbers=dnums,
      unique_indices=True,
      mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
  )
  return {"x": dx}


@dataclasses.dataclass(frozen=True)
class Sort[C](op.Op[Any, jax.Array, Residuals, C, Any]):
  """Tokamax operator base class for high-performance sorting.

  Computes ascending sort along the last dimension of the input array. The base
  implementation executes pure-JAX `jax.lax.sort` (which on TPU is subject to
  float-compare DAZ on subnormals, unlike the Pallas TPU subclasses).
  """

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(self, "vjp", vjp)

  @jaxtyping.jaxtyped
  def bind(
      self,
      x: (
          Real[Array | AbstractArray, "... n"]
          | Bool[Array | AbstractArray, "... n"]
      ),
      *,
      is_stable: bool = False,
      num_keys: int = 1,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates sort arguments and binds them for operator dispatch.

    Args:
      x: Input array sorted along its last axis (`x.shape[-1] > 0`; leading
        batch dimensions may be `0`).
      is_stable: If True, preserves relative arrival order of equal keys.
      num_keys: Number of sort keys (currently only `1` is supported).
      return_residuals: If True, returns sort permutation indices for VJP when
        `x` is inexact, non-empty, and has `x.shape[-1] > 1` (else `None`).

    Returns:
      Bound operator arguments ready for lowering or autotuning.

    Raises:
      NotImplementedError: If `num_keys != 1`.
      ValueError: If `x` is 0D or the sort dimension `x.shape[-1]` is empty.
    """
    if num_keys != 1:
      raise NotImplementedError(
          f"Only num_keys=1 is currently supported, got {num_keys}."
      )
    if x.ndim == 0:
      raise ValueError("Input `x` must have at least one dimension, got 0D.")
    if isinstance(x.shape[-1], int) and x.shape[-1] <= 0:
      raise ValueError(f"Last dimension must be positive, got {x.shape[-1]}.")
    return super().bind(
        x=x,
        is_stable=is_stable,
        num_keys=num_keys,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      x: Real[Array, "... n"] | Bool[Array, "... n"],
      *,
      is_stable: bool = False,
      num_keys: int = 1,
      return_residuals: bool = False,
      config: C | None = None,
  ) -> tuple[jax.Array, Residuals]:
    del config
    if not needs_vjp_residuals(x, return_residuals):
      sorted_x = jax.lax.sort(
          [x], dimension=-1, is_stable=is_stable, num_keys=num_keys
      )[0]
      return sorted_x, None
    idx_dtype = index_dtype_for_axis(x.shape[-1])
    iota = jax.lax.broadcasted_iota(idx_dtype, x.shape, x.ndim - 1)
    sorted_x, idx = jax.lax.sort(
        [x, iota], dimension=-1, is_stable=is_stable, num_keys=num_keys
    )
    return sorted_x, idx
