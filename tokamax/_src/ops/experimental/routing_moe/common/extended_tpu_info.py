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
"""Extended TPU hardware info, memory budgets, and capability queries."""

import dataclasses
from typing import Self

import jax
from jax import sharding
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util


def fits_in(src: jnp.dtype, dst: jnp.dtype) -> bool:
  """Returns whether every value of `src` is exact in `dst`."""
  if jnp.issubdtype(dst, jnp.integer):
    if not jnp.issubdtype(src, jnp.integer):
      return False
    s, d = jnp.iinfo(src), jnp.iinfo(dst)
    return s.min >= d.min and s.max <= d.max
  d = jnp.finfo(dst)
  if jnp.issubdtype(src, jnp.integer):
    s = jnp.iinfo(src)
    # A float with `nmant` mantissa bits (+1 implicit leading bit) represents
    # every consecutive integer exactly up to 2 ** (nmant + 1).
    max_exact_int = 2 ** (d.nmant + 1)
    max_abs = max(abs(s.min), s.max)
    return (
        s.min >= float(d.min)
        and s.max <= float(d.max)
        and max_abs <= max_exact_int
    )
  s = jnp.finfo(src)
  return (
      d.nmant >= s.nmant
      and float(d.min) <= float(s.min)
      and float(d.max) >= float(s.max)
      and float(d.smallest_subnormal) <= float(s.smallest_subnormal)
  )


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class ExtendedTpuInfo:
  """TPU hardware info extended with routing_moe budgets and capabilities.

  Attributes:
    tpu_info: Underlying JAX `pltpu.TpuInfo` for the target TensorCore.
  """

  tpu_info: pltpu.TpuInfo

  @classmethod
  def from_chip(
      cls, chip_version: pltpu.ChipVersion, num_cores: int = 1
  ) -> Self:
    """Returns `ExtendedTpuInfo` for an explicit chip version and core count."""
    return cls(pltpu.get_tpu_info_for_chip(chip_version, num_cores))

  @property
  def chip_version(self) -> object:
    """The TPU chip version identifier."""
    return self.tpu_info.chip_version

  @property
  def generation(self) -> int:
    """The numeric TPU generation."""
    return self.tpu_info.generation

  @property
  def num_cores(self) -> int:
    """The number of logical TensorCores per device."""
    return self.tpu_info.num_cores

  @property
  def num_lanes(self) -> int:
    """The number of lanes per vector register."""
    return self.tpu_info.num_lanes

  @property
  def num_sublanes(self) -> int:
    """The number of sublanes per vector register."""
    return self.tpu_info.num_sublanes

  @property
  def mxu_column_size(self) -> int:
    """The MXU systolic array column width."""
    return self.tpu_info.mxu_column_size

  @property
  def vmem_capacity_bytes(self) -> int:
    """The raw per-core VMEM capacity in bytes."""
    return self.tpu_info.vmem_capacity_bytes

  @property
  def smem_capacity_bytes(self) -> int:
    """The raw per-core SMEM capacity in bytes."""
    return self.tpu_info.smem_capacity_bytes

  @property
  def hbm_capacity_bytes(self) -> int:
    """The per-core HBM capacity in bytes."""
    return self.tpu_info.hbm_capacity_bytes

  @property
  def mem_bw_bytes_per_second(self) -> int:
    """Per-core HBM bandwidth in bytes per second."""
    return self.tpu_info.mem_bw_bytes_per_second

  def mxu_ops_per_second(
      self,
      lhs_dtype: jax.typing.DTypeLike,
      rhs_dtype: jax.typing.DTypeLike,
  ) -> int:
    """Peak per-core MXU ops/s for `lhs_dtype @ rhs_dtype`."""
    lhs_dtype = jnp.dtype(lhs_dtype)
    rhs_dtype = jnp.dtype(rhs_dtype)
    bits = max(
        jax.dtypes.itemsize_bits(lhs_dtype),
        jax.dtypes.itemsize_bits(rhs_dtype),
    )
    both_int = jnp.issubdtype(lhs_dtype, jnp.integer) and jnp.issubdtype(
        rhs_dtype, jnp.integer
    )
    if bits <= 4 and self.tpu_info.int4_ops_per_second:
      # TODO: Use `tpu_info.fp4_ops_per_second` once `pltpu.TpuInfo`
      # exposes it instead of reusing `int4_ops_per_second` for 4-bit floats.
      if both_int or self.is_dtype_supported(jnp.float4_e2m1fn):
        return self.tpu_info.int4_ops_per_second
    if bits <= 8:
      rate = (
          self.tpu_info.int8_ops_per_second
          if both_int
          else self.tpu_info.fp8_ops_per_second
      )
      if rate:
        return rate
    return self.tpu_info.bf16_ops_per_second

  @property
  def num_vmem_banks(self) -> int:
    """The number of VMEM memory banks."""
    return 32

  @property
  def word_bytes(self) -> int:
    """The byte width of one vector register lane element."""
    return 4

  @property
  def sublane_bytes(self) -> int:
    """The byte size of one vector register sublane."""
    return self.word_bytes * self.num_lanes

  def get_sublane_tiling(self, dtype: jax.typing.DTypeLike) -> int:
    """Returns the hardware 2nd-minor sublane tiling for `dtype`."""
    resolved_dtype = jnp.dtype(dtype)
    if self.generation > 8:
      bitwidth = jax.dtypes.itemsize_bits(resolved_dtype)
      return self.num_sublanes * (32 // bitwidth)
    return self.tpu_info.get_sublane_tiling(resolved_dtype)

  @property
  def vmem_reserved_bytes(self) -> int:
    """Top-of-VMEM bytes reserved by XLA before scoped kernel allocation."""
    # XLA carves out top-of-VMEM regions before allocating scoped kernel VMEM:
    # - TPU <= 7: 16 `(num_sublanes, num_lanes)` f32 chunks (64 KiB on v5p-7x)
    #   for compiler overlay register spills.
    # - TPU >= 8: SparseCore subcore SPMEM mirrored in TensorCore VMEM (e.g.
    #   2 MiB on 8i, 8 MiB on 8t).
    if self.generation >= 8:
      sc = self.tpu_info.sparse_core
      if sc is None:
        return 0
      return sc.num_cores * sc.num_subcores * sc.vmem_capacity_bytes
    return 16 * self.num_sublanes * self.sublane_bytes

  @property
  def vmem_budget_bytes(self) -> int:
    """TensorCore VMEM bytes allocatable to a kernel after XLA reserves."""
    return self.vmem_capacity_bytes - self.vmem_reserved_bytes

  @property
  def smem_budget_bytes(self) -> int:
    """SMEM bytes allocatable to a kernel without spilling sregs to HBM."""
    # XLA gives a custom call this fraction of SMEM by default
    # (xla_tpu_impure_smem_callee_ratio); the caller keeps the rest. Past this
    # split, sreg spill slots go to HBM and kernels run much slower. Under
    # dynamic SMEM negotiation the kernel gets at least as much, so this static
    # budget stays safe (only conservative).
    callee_ratio = 0.6
    # Left for sreg spill slots, the compiler's own SMEM, and Mosaic rounding
    # each kernel SMEM buffer up to 512 B (a few KiB at most).
    reserved_bytes = 32 * 1024
    return int(callee_ratio * self.smem_capacity_bytes) - reserved_bytes

  @property
  def supports_block_scaled(self) -> bool:
    """Whether this chip supports hardware block-scaled matmul."""
    return self.chip_version == pltpu.ChipVersion.TPU_8T or self.generation > 8

  @property
  def sparse_core(self):
    """SparseCore hardware info for this chip, or None if absent."""
    # JAX exposes TPU 8i's non-SC collective engine through
    # TpuInfo.sparse_core.
    if self.chip_version == pltpu.ChipVersion.TPU_8I:
      return None
    return self.tpu_info.sparse_core

  def is_dtype_supported(self, dtype: jax.typing.DTypeLike) -> bool:
    """Returns whether this chip has hardware support for `dtype`."""
    if jnp.dtype(dtype) == jnp.float4_e2m1fn:
      return self.generation >= 7
    return True

  def is_matmul_supported(
      self,
      lhs_dtype: jax.typing.DTypeLike,
      rhs_dtype: jax.typing.DTypeLike,
  ) -> bool:
    """Returns whether the MXU natively supports `lhs_dtype @ rhs_dtype`."""
    return self.tpu_info.is_matmul_supported(lhs_dtype, rhs_dtype)

  def preferred_quantized_matmul_dtype(
      self, w_dtype: jax.typing.DTypeLike
  ) -> jnp.dtype | None:
    """Returns the narrowest MXU activation dtype for quantized `w_dtype`.

    Args:
      w_dtype: Storage dtype of the quantized weight tensor.

    Returns:
      The narrowest activation dtype supported by the MXU for `w_dtype`, or
      None if `w_dtype` or a compatible 8-bit activation dtype is not supported
      on this chip.
    """
    w_dtype = jnp.dtype(w_dtype)
    if not self.is_dtype_supported(w_dtype):
      return None
    # Unless explicitly specified, only 8-bit activations are considered rather
    # than 4-bit due to numeric instability.
    # TODO: Pick the fastest valid 8-bit candidate dynamically
    # using `mxu_ops_per_second` once available.
    for dtype in (
        jnp.float8_e4m3fn,
        jnp.int8,
        jnp.float8_e4m3b11fnuz,
        jnp.float8_e5m2,
    ):
      dtype = jnp.dtype(dtype)
      if self.is_matmul_supported(dtype, w_dtype) or (
          fits_in(w_dtype, dtype) and self.is_matmul_supported(dtype, dtype)
      ):
        return dtype
    return None


def get_extended_tpu_info(
    mesh: sharding.Mesh | sharding.AbstractMesh | None = None,
) -> ExtendedTpuInfo:
  """Returns `ExtendedTpuInfo` for the active TPU device or `mesh`.

  Args:
    mesh: Optional mesh whose `abstract_device` is used when no abstract device
      is currently active.
  """
  if (
      mesh is not None
      and sharding.get_abstract_mesh().abstract_device is None
      and (abstract_device := mesh.abstract_mesh.abstract_device) is not None
  ):
    with sharding.use_abstract_mesh(
        sharding.AbstractMesh((), (), abstract_device=abstract_device)
    ):
      return ExtendedTpuInfo(pltpu.get_tpu_info())
  return ExtendedTpuInfo(pltpu.get_tpu_info())
