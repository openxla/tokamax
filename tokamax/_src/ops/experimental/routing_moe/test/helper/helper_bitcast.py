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
"""Bit-exact Pallas bitcast kernel executable on both TPU and CPU."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import layout_util


def _bitcast_same_width_local(x: jax.Array, dst_dtype: jnp.dtype) -> jax.Array:
  """Bitcasts `x` on a single device or inside `shard_map`."""
  if x.dtype == dst_dtype:
    return x
  if x.ndim < 2:
    # Mosaic TPU memref bitcast requires rank >= 2, and reshaping a 1D fp8
    # array to 2D triggers an XLA relayout copy that canonicalizes 0xFF -> 0x7F.
    raise ValueError(
        f"Bit-exact bitcast requires rank >= 2, got shape {x.shape}."
    )
  if x.size == 0:
    return jax.lax.bitcast_convert_type(x, dst_dtype)

  def tpu_bitcast(arr: jax.Array) -> jax.Array:
    @pl.kernel(
        out_type=jax.ShapeDtypeStruct(
            arr.shape,
            dst_dtype,
            manual_axis_type=jax.typeof(arr).manual_axis_type,
        ),
        mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
        scratch_types=dict(sem_ref=pltpu.SemaphoreType.DMA),
        name=f"bitcast_{arr.dtype.name}_to_{dst_dtype.name}",
    )
    def dma_copy(x_ref, out_ref, *, sem_ref):
      pltpu.async_copy(x_ref.bitcast(out_ref.dtype), out_ref, sem_ref).wait()

    return dma_copy(arr)

  return jax.lax.platform_dependent(
      x,
      tpu=tpu_bitcast,
      default=lambda arr: jax.lax.bitcast_convert_type(arr, dst_dtype),
  )


def _bitcast_same_width(x: jax.Array, dst_dtype: jnp.dtype) -> jax.Array:
  """Bitcasts `x` to same-bitwidth `dst_dtype` without NaN canonicalization."""
  if (
      not isinstance(x, jax.core.Tracer)
      and isinstance(x.sharding, jax.sharding.NamedSharding)
      and not x.sharding.mesh.empty
  ):
    # Wrap shard_map in jit to avoid eager squeeze copies that canonicalize FP8
    # NaN bits.
    return jax.jit(
        jax.shard_map(
            lambda arr: _bitcast_same_width_local(arr, dst_dtype),
            mesh=x.sharding.mesh,
            in_specs=x.sharding.spec,
            out_specs=x.sharding.spec,
            check_vma=True,
        ),
        out_shardings=x.sharding,
    )(x)
  return _bitcast_same_width_local(x, dst_dtype)


def bitcast(x: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
  """Bitcasts `x` to `dtype` with `jax.lax.bitcast_convert_type` semantics.

  On TPU, same-bitwidth reinterpretation runs as an HBM-to-HBM DMA Pallas
  kernel so XLA never canonicalizes FP8 NaN bit patterns (0xFF -> 0x7F). On CPU
  and other backends, `jax.lax.bitcast_convert_type` is already bit-exact.

  Args:
    x: Input array of rank >= 2 (rank >= 3 when widening to a wider dtype) with
      a 1-, 2-, or 4-byte dtype.
    dtype: Target 1-, 2-, or 4-byte dtype.

  Returns:
    Array reinterpreted as `dtype` with identical underlying bit patterns.
  """
  dst_dtype = jnp.dtype(dtype)
  src_dtype = x.dtype
  if src_dtype == dst_dtype:
    return x
  if src_dtype.itemsize == dst_dtype.itemsize:
    return _bitcast_same_width(x, dst_dtype)

  src_uint = layout_util.get_uint_dtype(src_dtype.itemsize)
  dst_uint = layout_util.get_uint_dtype(dst_dtype.itemsize)
  u_src = _bitcast_same_width(x, src_uint)
  u_dst = jax.lax.bitcast_convert_type(u_src, dst_uint)
  return _bitcast_same_width(u_dst, dst_dtype)
