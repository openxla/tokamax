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
"""Pallas/Mosaic TPU operator implementations for Sort."""

import dataclasses
from typing import ClassVar, override

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Real  # pylint: disable=g-multiple-import,g-importing-member  # jaxtyping convention.
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.sorting import base
from tokamax._src.ops.experimental.sorting import hbm_pivots
from tokamax._src.ops.experimental.sorting import hbm_sample_sort
from tokamax._src.ops.experimental.sorting import transpose_planar_sort
from tokamax._src.ops.experimental.sorting import vmem_utils


def _is_tpu_device(device: jax.Device | None) -> bool:
  """Returns True when `device` (or the default JAX device if `None`) is TPU."""
  if device is None:
    devices = jax.devices()
    if not devices:
      return False
    device = devices[0]
  return device.platform == "tpu"


def _validate_common_sort_inputs(
    x: jax.Array, *, num_keys: int, op_name: str
) -> None:
  """Validates `num_keys` and element `dtype` shared by TPU sort operators."""
  if num_keys != 1:
    raise NotImplementedError(f"Only num_keys=1 is supported, got {num_keys}.")
  if x.dtype not in (jnp.float32, jnp.bfloat16, jnp.int32):
    raise NotImplementedError(
        f"{op_name} only supports float32, bfloat16, and int32, got {x.dtype}."
    )


def _fwd_with_exact_residuals(
    x: jax.Array, *, is_stable: bool
) -> tuple[jax.Array, jax.Array]:
  """Computes DAZ-free `(sorted_x, permutation_idx)` via XLA for `jax.vjp`."""
  # Pallas kernels sort 1-word keys without payload indices, so VJP delegates to
  # XLA `jax.lax.sort` on `int32` order-preserving keys (`float32`/`bfloat16`).
  # XLA TPU stable sort fails with UNIMPLEMENTED above `2^31 - 1` elements.
  if is_stable and x.shape[-1] > 0x7FFFFFFF:
    raise NotImplementedError(
        "Stable VJP sort is not supported for axis length > 2^31 - 1"
        f" (got {x.shape[-1]})."
    )
  idx_dtype = base.index_dtype_for_axis(x.shape[-1])
  iota = jax.lax.broadcasted_iota(idx_dtype, x.shape, x.ndim - 1)
  is_bf16 = x.dtype == jnp.bfloat16
  f32_bits = vmem_utils.bf16_to_f32_bits(x) if is_bf16 else x
  # Canonicalize `-0.0 -> +0.0` in the sort key so IEEE-754 equal zeros tie and
  # break in arrival order while `f32_bits` payload preserves exact sign bits.
  keys = vmem_utils.to_signed_sortable_i32(
      f32_bits, jnp.float32, canonicalize_neg_zero=True, is_pad=False
  )
  _, sorted_vals, idx = jax.lax.sort(
      [keys, f32_bits, iota], dimension=-1, is_stable=is_stable, num_keys=1
  )
  sorted_x = (
      vmem_utils.f32_to_bf16_bits(sorted_vals) if is_bf16 else sorted_vals
  )
  return sorted_x, idx


def _run_vmem_sort_nd(x_work: jax.Array, *, is_stable: bool) -> jax.Array:
  """Sorts 1D or batched ND `float32`/`int32` arrays via `transpose_planar`."""
  n = x_work.shape[-1]
  if x_work.size == 0 or n <= 1:
    return x_work
  if x_work.ndim == 1:
    return transpose_planar_sort.pallas_transpose_planar_sort_vmem(
        x_work, is_stable=is_stable
    )
  flat_x = x_work.reshape(-1, n)
  if n <= vmem_utils.VREG_LANES:
    sorted_flat = transpose_planar_sort.pallas_batched_sort_rows_128_vmem(
        flat_x, is_stable=is_stable
    )
  elif (
      is_stable
      and x_work.dtype == jnp.float32
      and n > transpose_planar_sort.TIER0_MAX_ELEMS
  ):
    # Hoist `lax.cond` outside `vmap` (`vmap` lowers `cond` to eager `select`,
    # which would run `exact_fallback_sort` on clean batches).
    # `x_work.dtype == jnp.float32` covers both `float32` & widened `bf16`.
    sort_with_flag = (
        transpose_planar_sort.pallas_transpose_planar_sort_vmem_with_flag
    )
    sorted_flat, flags = jax.vmap(
        lambda row: sort_with_flag(row, is_stable=True)
    )(flat_x)
    sorted_flat = jax.lax.cond(
        jnp.any(flags != jnp.int32(0)),
        lambda: vmem_utils.exact_fallback_sort(
            flat_x, dimension=-1, is_stable=True
        ),
        lambda: sorted_flat,
    )
  else:
    sorted_flat = jax.vmap(
        lambda row: transpose_planar_sort.pallas_transpose_planar_sort_vmem(
            row, is_stable=is_stable
        )
    )(flat_x)
  return sorted_flat.reshape(x_work.shape)


def _vmem_sort_with_batched_vmap(
    x_work: jax.Array, *, is_stable: bool
) -> jax.Array:
  """Forwards `jax.vmap` batch axes straight into `_run_vmem_sort_nd`."""

  @jax.custom_batching.custom_vmap
  def _run(arr: jax.Array) -> jax.Array:
    return _run_vmem_sort_nd(arr, is_stable=is_stable)

  @_run.def_vmap
  def _run_vmap(axis_size, in_batched, arr):
    del axis_size
    (is_batched,) = in_batched
    return _run(arr), is_batched

  return _run(x_work)


def _hbm_sort_with_sequential_vmap(
    x: jax.Array, *, is_stable: bool
) -> jax.Array:
  """Runs 1D `hbm_sample_sort`, mapping `jax.vmap` axes via `jax.lax.map`."""
  is_bf16 = x.dtype == jnp.bfloat16

  @jax.custom_batching.custom_vmap
  def _run(arr: jax.Array) -> jax.Array:
    x_work = vmem_utils.bf16_to_f32_bits(arr) if is_bf16 else arr
    out = hbm_sample_sort.hbm_sample_sort(x_work, is_stable=is_stable)
    return vmem_utils.f32_to_bf16_bits(out) if is_bf16 else out

  @_run.def_vmap
  def _run_vmap(axis_size, in_batched, arr):
    del axis_size
    (is_batched,) = in_batched
    if not is_batched:
      return _run(arr), False
    return jax.lax.map(_run, arr), True

  return _run(x)


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuVmemSort(base.Sort[op.NullConfig]):
  """In-VMEM Pallas TPU Sort operator (`N <= 1M` elements).

  Supports 1D and batched ND (`jax.vmap`) inputs of `float32`, `bfloat16`
  (widened losslessly to 32-bit), and `int32` with `num_keys=1` and static
  shapes (`supports_symbolic_shapes = False`). Forward passes execute via
  `transpose_planar_sort`; `jax.vjp` delegates to DAZ-free XLA key/index sort
  until Pallas kernels carry payload indices natively. Raises
  `NotImplementedError` above `1,048,576` elements so callers can fall back to
  out-of-core HBM sorting or XLA.
  """

  supports_symbolic_shapes: ClassVar[bool] = False

  @override
  def supported_on(self, device: jax.Device | None) -> bool:
    return _is_tpu_device(device)

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      x: Real[Array, "... n"] | Bool[Array, "... n"],
      *,
      is_stable: bool = False,
      num_keys: int = 1,
      return_residuals: bool = False,
      config: op.NullConfig | None = None,
  ) -> tuple[jax.Array, base.Residuals]:
    del config
    _validate_common_sort_inputs(
        x, num_keys=num_keys, op_name="PallasMosaicTpuVmemSort"
    )
    n = x.shape[-1]
    if n > vmem_utils.VMEM_MAX_ELEMS:
      raise NotImplementedError(
          f"PallasMosaicTpuVmemSort only supports N <= 1M elements (got N={n})."
          " Use mosaic_tpu_hbm for larger inputs."
      )
    if x.size == 0 or n <= 1:
      return x, None
    if base.needs_vjp_residuals(x, return_residuals):
      return _fwd_with_exact_residuals(x, is_stable=is_stable)

    # Losslessly shift `bfloat16` into the top 16 bits of `float32` so the
    # conversion does not flush subnormals or quiet NaNs. Subnormals survive
    # end-to-end; NaN signs/payloads survive for `is_stable=True`, Tier 0
    # (`n <= 1,024` or batched `n <= 128`), and `jax.vjp`/`jax.grad` primals,
    # while plain `is_stable=False` with `n > 1,024` canonicalizes NaNs to
    # `+qNaN` (`0x7FC00000` / `0x7FC0`), except `float32` `0x7FFFFFFF` (which
    # shares the padding sentinel bit pattern and remains intact at the tail).
    is_bf16 = x.dtype == jnp.bfloat16
    x_work = vmem_utils.bf16_to_f32_bits(x) if is_bf16 else x
    out = _vmem_sort_with_batched_vmap(x_work, is_stable=is_stable)
    return (vmem_utils.f32_to_bf16_bits(out) if is_bf16 else out), None


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuHbmSort(base.Sort[op.NullConfig]):
  """Out-of-core Pallas TPU HBM Sort (`1M < N <= 32B`).

  Supports 1D static-shape inputs (`x.ndim == 1`, `num_keys=1`) of `float32`,
  `bfloat16` (widened losslessly to 32-bit before sorting), and `int32` on TPUs
  with `>= 20 MiB` usable VMEM, dynamically capped by
  `max_hbm_sort_elems_for_vmem()`. Plain `is_stable=False` canonicalizes
  `float32`/`bfloat16` NaNs to `+qNaN` (`0x7FC00000` / `0x7FC0`), except
  `float32` `0x7FFFFFFF` (kept intact at the NaN tail); `is_stable=True` and
  `jax.vjp` primals preserve raw NaN bits. Mapped `jax.vmap` axes execute
  sequentially row-by-row via `jax.lax.map` (including across
  `jax.vmap(jax.jit(...))`); direct ND inputs (`x.ndim != 1`) raise
  `NotImplementedError`. Forward passes execute via `hbm_sample_sort`; `jax.vjp`
  delegates to DAZ-free XLA key/index sort (`N <= 2^31 - 1` stable;
  `jax_enable_x64=True` required above `2^32` unstable).
  """

  supports_symbolic_shapes: ClassVar[bool] = False

  @override
  def supported_on(self, device: jax.Device | None) -> bool:
    return _is_tpu_device(device)

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      x: Real[Array, "... n"] | Bool[Array, "... n"],
      *,
      is_stable: bool = False,
      num_keys: int = 1,
      return_residuals: bool = False,
      config: op.NullConfig | None = None,
  ) -> tuple[jax.Array, base.Residuals]:
    del config
    _validate_common_sort_inputs(
        x, num_keys=num_keys, op_name="PallasMosaicTpuHbmSort"
    )
    if x.ndim != 1:
      raise NotImplementedError(
          f"PallasMosaicTpuHbmSort only supports 1D inputs, got {x.shape}."
      )
    n = x.shape[-1]
    if n <= vmem_utils.VMEM_MAX_ELEMS:
      raise NotImplementedError(
          f"PallasMosaicTpuHbmSort requires N > 1M elements (got N={n})."
          " Use mosaic_tpu_vmem for smaller inputs."
      )
    if n > hbm_pivots.MAX_SUPER_CASCADE_ELEMS:
      raise NotImplementedError(
          "PallasMosaicTpuHbmSort supports at most"
          f" {hbm_pivots.MAX_SUPER_CASCADE_ELEMS} elements, got N={n}."
      )
    hbm_pivots.validate_hbm_vmem_capacity()
    max_n = hbm_sample_sort.max_hbm_sort_elems_for_vmem()
    if n > max_n:
      raise NotImplementedError(
          f"PallasMosaicTpuHbmSort supports at most {max_n} elements on this"
          f" device's VMEM, got N={n}."
      )
    if base.needs_vjp_residuals(x, return_residuals):
      return _fwd_with_exact_residuals(x, is_stable=is_stable)
    return _hbm_sort_with_sequential_vmap(x, is_stable=is_stable), None
