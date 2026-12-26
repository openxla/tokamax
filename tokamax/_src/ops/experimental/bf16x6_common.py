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
"""Shared three-limb BF16x6 schedule, splitting, and SM90 WGMMA primitives."""

from typing import Final

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl
from jax.pallas import mosaic_gpu as gpu

from tokamax._src import gpu_utils

LIMBS: Final[int] = 3
# Ascending magnitude order preserves low-order residuals inside the FP32 tile.
TERMS: Final[tuple[tuple[int, int], ...]] = (
  (2, 0),
  (1, 1),
  (0, 2),
  (1, 0),
  (0, 1),
  (0, 0),
)
_WARPGROUP_THREADS: Final[int] = 128
_MAX_REGS_PER_THREAD: Final[int] = 256
_REG_GRANULARITY: Final[int] = 8


def terms(count: int) -> tuple[tuple[int, int], ...]:
  """Returns ascending-magnitude BF16 limb product pairs for 4, 5, or 6 rounds."""
  if type(count) is not int or count not in (4, 5, 6):
    raise ValueError("Expected 4, 5, or 6 BF16 products.")
  return tuple(
    pair
    for pair in TERMS
    if sum(pair) < 2
    or pair == (1, 1)
    or count == 6
    or (count == 5 and pair == (2, 0))
  )


def validate_producer_registers(groups: int, memory_registers: int) -> None:
  """Validates Hopper warpgroup register redistribution budget."""
  # Three warpgroups enter at 168 regs each (504 total); 32/240/240 exceeds 504.
  if (
    type(memory_registers) is not int
    or memory_registers not in (24, 32, 40)
    or (groups == 2 and memory_registers == 32)
  ):
    raise ValueError("Unsupported producer register budget.")


def compute_wg_registers(groups: int, memory_registers: int) -> int:
  """Computes per-thread register allocation for compute warpgroups on SM90."""
  validate_producer_registers(groups, memory_registers)
  regs_per_wg_slot = gpu_utils.NUM_REGISTERS_PER_SM // _WARPGROUP_THREADS
  per_group = (regs_per_wg_slot - memory_registers) // groups
  aligned = (per_group // _REG_GRANULARITY) * _REG_GRANULARITY
  return min(_MAX_REGS_PER_THREAD, aligned)


def tma_swizzle_transforms(
  minor_dim: int, itemsize: int
) -> tuple[gpu.TilingTransform, gpu.SwizzleTransform]:
  """Returns Hopper TMA 8-row tiling and swizzle transforms for minor_dim."""
  swizzle_bytes = gpu.find_swizzle(minor_dim * itemsize * 8)
  swizzle_elems = swizzle_bytes // itemsize
  return (
    gpu.TilingTransform((8, swizzle_elems)),
    gpu.SwizzleTransform(swizzle_bytes),
  )


def split_bf16_limbs(
  x: jax.Array, *, explicit: bool = False
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Splits an FP32 array into three round-to-nearest-even BF16 limbs.

  When `explicit=True` (outside Pallas kernels), `lax.reduce_precision` is used
  so XLA's excess-precision simplification cannot fold `f32 -> bf16 -> f32` into
  the identity and zero out the mid/lo residuals.
  """
  if explicit:
    # Keep hi and mid in f32 after reduce_precision to avoid redundant casts.
    hi_f32 = lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)
    rem = x - hi_f32
    mid_f32 = lax.reduce_precision(rem, exponent_bits=8, mantissa_bits=7)
    lo_f32 = lax.reduce_precision(
      rem - mid_f32, exponent_bits=8, mantissa_bits=7
    )
    return (
      hi_f32.astype(jnp.bfloat16),
      mid_f32.astype(jnp.bfloat16),
      lo_f32.astype(jnp.bfloat16),
    )

  hi = x.astype(jnp.bfloat16)
  rem = x - hi.astype(jnp.float32)
  mid = rem.astype(jnp.bfloat16)
  lo = (rem - mid.astype(jnp.float32)).astype(jnp.bfloat16)
  return hi, mid, lo


def issue_wgmma_schedule(
  acc, a_limbs, b_limbs, schedule, *, transpose_rhs: bool = False
) -> None:
  """Issues scheduled BF16 WGMMA products into a Hopper FP32 accumulator."""
  for lhs_limb, rhs_limb in schedule:
    rhs = (
      b_limbs[rhs_limb].transpose((1, 0))
      if transpose_rhs
      else b_limbs[rhs_limb]
    )
    gpu.wgmma(acc, a_limbs[lhs_limb], rhs)


def matmul_bf16_schedule(
  a_limbs, b_limbs, tile_shape, schedule, *, transpose_rhs: bool = False
):
  """Accumulates scheduled BF16 products in a fresh zero-initialized FP32 tile."""

  def _compute(acc):
    issue_wgmma_schedule(
      acc, a_limbs, b_limbs, schedule, transpose_rhs=transpose_rhs
    )
    return acc[...]

  return pl.run_scoped(_compute, gpu.ACC(tile_shape, jnp.float32))
