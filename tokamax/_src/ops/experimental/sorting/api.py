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
"""Public functional API for Sort operator."""

from collections.abc import Callable, Sequence
from typing import Literal
import immutabledict
import jax
from jaxtyping import Array, Bool, Real  # pylint: disable=g-multiple-import,g-importing-member  # jaxtyping convention.
from tokamax._src.ops.experimental.sorting import base

type Implementation = Literal["mosaic_tpu_vmem", "mosaic_tpu_hbm", "xla"]

# Just above the 1M VMEM ceiling (`1M < N < 6M` unstable, `1M < N < 3M` stable),
# XLA's built-in sort has lower fixed setup overhead than 3-pass HBM sample
# sort. Default dispatch routes that window to `"xla"` while allowing explicit
# `implementation="mosaic_tpu_hbm"` calls for supported 1D `N > 1M` inputs.
# Defined locally rather than imported from `vmem_utils` to avoid an eager
# Pallas TPU import on non-TPU platforms.
_VMEM_MAX_ELEMS = 1_048_576
_HBM_STABLE_CROSSOVER_ELEMS = 3_145_728
_HBM_UNSTABLE_CROSSOVER_ELEMS = 6_291_456

_implementations = dict(xla=base.Sort())

try:
  from tokamax._src.ops.experimental.sorting import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]  # Optional TPU backend.

  _implementations["mosaic_tpu_vmem"] = (
      pallas_mosaic_tpu.PallasMosaicTpuVmemSort()
  )
  _implementations["mosaic_tpu_hbm"] = (
      pallas_mosaic_tpu.PallasMosaicTpuHbmSort()
  )
except ImportError:
  pass

IMPLEMENTATIONS = immutabledict.immutabledict(_implementations)


def _select_default_implementations(
    x: jax.Array, *, is_stable: bool
) -> tuple[str, ...]:
  """Selects the default implementation fallback order for input `x`."""
  if "mosaic_tpu_vmem" not in IMPLEMENTATIONS or x.ndim == 0:
    return ("xla",)
  n = x.shape[-1]
  if not isinstance(n, int):
    return ("xla",)
  if n <= _VMEM_MAX_ELEMS:
    # XLA's vectorized batched sort has lower launch overhead than per-row
    # `vmap`/packed kernels on short rows (`n <= 2,048`).
    is_vmapped = isinstance(getattr(x, "batch_dim", None), int)
    if (x.ndim > 1 or is_vmapped) and n <= 2048:
      return ("xla",)
    return ("mosaic_tpu_vmem", "xla")
  hbm_crossover = (
      _HBM_STABLE_CROSSOVER_ELEMS
      if is_stable
      else _HBM_UNSTABLE_CROSSOVER_ELEMS
  )
  if x.ndim == 1 and n >= hbm_crossover:
    return ("mosaic_tpu_hbm", "xla")
  return ("xla",)


def sort(
    x: Real[Array, "... n"] | Bool[Array, "... n"],
    *,
    is_stable: bool = False,
    num_keys: int = 1,
    implementation: (
        Implementation
        | Sequence[Implementation | Callable[..., jax.Array]]
        | None
    ) = None,
) -> jax.Array:
  """Sorts an array in ascending order along its last dimension.

  Args:
    x: Input array of real or boolean dtype (`x.ndim >= 1`, `x.shape[-1] > 0`).
      TPU Pallas backends accelerate `float32`, `bfloat16`, and `int32`; other
      dtypes fall back to `"xla"`.
    is_stable: If True, preserves relative arrival order of equal elements.
    num_keys: Number of sort keys (currently only `1` is supported).
    implementation: Explicit implementation name (`"mosaic_tpu_vmem"`,
      `"mosaic_tpu_hbm"`, or `"xla"`), or a non-empty sequence of names or
      custom callables tried in order until one succeeds. When `None`, chooses
      a default candidate sequence from `(x.ndim, x.shape[-1], is_stable)` and
      falls back to `"xla"` on `NotImplementedError` (e.g., non-TPU device,
      unsupported dtype, non-1D direct HBM call, or insufficient VMEM).

  Returns:
    Sorted array with identical shape and dtype as `x`.

  Raises:
    ValueError: If `implementation` is an empty sequence or unknown name, or if
      `x` is 0D or has an empty sort dimension (`x.shape[-1] == 0`).
    NotImplementedError: If `num_keys != 1` or no candidate implementation
      supports `x`.
  """
  if implementation is None:
    impl_seq = _select_default_implementations(x, is_stable=is_stable)
  elif isinstance(implementation, str):
    impl_seq = (implementation,)
  else:
    impl_seq = implementation
    if not impl_seq:
      raise ValueError("implementation must not be an empty sequence.")

  errors = []
  for impl in impl_seq:
    if isinstance(impl, str):
      if impl not in IMPLEMENTATIONS:
        raise ValueError(f"Unsupported implementation: {impl}")
      impl_fn = IMPLEMENTATIONS[impl]
    else:
      impl_fn = impl

    try:
      return impl_fn(x, is_stable=is_stable, num_keys=num_keys)
    except NotImplementedError as e:
      if len(impl_seq) == 1:
        raise
      errors.append(e)

  raise NotImplementedError(
      f"No supported sorting implementation found for shape {x.shape} and"
      f" dtype {x.dtype}. Errors: {errors}"
  )
