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
"""Mosaic TPU Pallas VJP op for jagged HSTU attention."""

import dataclasses
import itertools
import math
from typing import Annotated, Any, ClassVar, override

import immutabledict
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.experimental.jagged_hstu import base
from tokamax._src.ops.experimental.jagged_hstu import bwd_kernel
from tokamax._src.ops.experimental.jagged_hstu import common

type Key = immutabledict.immutabledict[str, Any]

DEFAULT_BLOCK = 512
_AUTOTUNE_BLOCK_SIZES = (128, 256, 512)
_HEURISTICS_BLOCKS = (640, DEFAULT_BLOCK, 256, 128)


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Tiling configuration for Mosaic TPU fused jagged HSTU backward.

  Attributes:
    block_q: Query tile rows per step (positive multiple of 128).
    block_k: Key/value tile rows per step (positive multiple of 128).
    chunk_rows: Optional key rows staged per chunk (positive multiple of
      `lcm(block_q, block_k)`). If `None`, automatically chooses the largest
      chunk fitting in VMEM.
    vmem_limit_bytes: Optional Mosaic VMEM limit override in bytes. If `None`,
      uses `common.default_vmem_limit_bytes()` (90% of hardware VMEM capacity).
  """

  block_q: Annotated[int, pydantic.Field(multiple_of=128, gt=0)] = DEFAULT_BLOCK
  block_k: Annotated[int, pydantic.Field(multiple_of=128, gt=0)] = DEFAULT_BLOCK
  chunk_rows: Annotated[int, pydantic.Field(multiple_of=128, gt=0)] | None = (
      None
  )
  vmem_limit_bytes: Annotated[int, pydantic.Field(gt=0)] | None = None

  def __post_init__(self):
    if self.chunk_rows is not None:
      unit = math.lcm(self.block_q, self.block_k)
      if self.chunk_rows % unit:
        raise ValueError(
            f"chunk_rows={self.chunk_rows} must be a multiple of"
            f" lcm(block_q, block_k)={unit}."
        )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class PallasMosaicTpuJaggedHstuAttentionVjp(
    base.JaggedHstuAttentionVjp[Config, Key]
):
  """Mosaic TPU Pallas backward implementation for jagged HSTU attention."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  @override
  @common.in_32bit_index_mode
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      residuals: None,
      out: Float[Array, "T H Dv"] | None,
      dout: Float[Array, "T H Dv"],
      q: Float[Array, "T H Dqk"],
      k: Float[Array, "T H Dqk"],
      v: Float[Array, "T H Dv"],
      seq_offsets: Int[Array, "B_plus_1"],
      num_targets: Int[Array, "B"] | None,
      *,
      max_seq_len: int,
      scale: float,
      inv_n: float | Float[Array, ""],
      return_residuals: bool,
      config: Config,
  ) -> tuple[base.JaggedHstuAttentionGrads, None]:
    del residuals, out
    if return_residuals:
      raise NotImplementedError("`return_residuals` not supported in VJP.")
    if not common.is_bf16_qkv(q, k, v):
      raise NotImplementedError(
          "Native Mosaic TPU jagged HSTU backward requires bf16 Q/K/V."
      )
    seq_offsets = jnp.asarray(seq_offsets)
    resolved_targets = base.resolve_num_targets(num_targets, seq_offsets)
    dq, dk, dv = bwd_kernel.native_jagged_hstu_attention_backward(
        dout,
        q,
        k,
        v,
        seq_offsets,
        resolved_targets,
        jnp.asarray(inv_n, dtype=jnp.float32),
        max_seq_len=max_seq_len,
        alpha=scale,
        block_k=config.block_k,
        block_q=config.block_q,
        chunk_rows=config.chunk_rows,
        vmem_limit_bytes=config.vmem_limit_bytes,
    )
    return base.JaggedHstuAttentionGrads(q=dq, k=dk, v=dv), None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    q = ba.arguments["q"]
    k = ba.arguments["k"]
    v = ba.arguments["v"]
    if not common.is_bf16_qkv(q, k, v):
      raise NotImplementedError(
          "Native Mosaic TPU jagged HSTU backward requires bf16 Q/K/V."
      )
    _, num_heads, dqk = q.shape
    _, _, dv_dim = v.shape
    max_seq_len = ba.arguments["max_seq_len"]
    # Validate TPU availability before the VMEM fallback loop so non-TPU
    # ValueErrors are not converted into NotImplementedError.
    vmem_limit_bytes = common.default_vmem_limit_bytes()
    if max_seq_len < 256:
      blocks = _HEURISTICS_BLOCKS[3:]
    elif max_seq_len <= 512:
      blocks = _HEURISTICS_BLOCKS[2:]
    elif max_seq_len <= 640:
      blocks = _HEURISTICS_BLOCKS
    else:
      blocks = _HEURISTICS_BLOCKS[1:]
    last_error: ValueError | None = None
    for block in blocks:
      try:
        chunk_rows, _ = bwd_kernel.resolve_backward_tiling(
            max_seq_len,
            block_q=block,
            block_k=block,
            num_heads=num_heads,
            dqk=dqk,
            dv_dim=dv_dim,
            dtype=q.dtype,
            vmem_limit_bytes=vmem_limit_bytes,
        )
      except ValueError as e:
        last_error = e
      else:
        return Config(block_q=block, block_k=block, chunk_rows=chunk_rows)
    raise NotImplementedError(str(last_error)) from last_error

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    q = ba.arguments["q"]
    k = ba.arguments["k"]
    v = ba.arguments["v"]
    if not common.is_bf16_qkv(q, k, v):
      return set()
    _, num_heads, dqk = q.shape
    _, _, dv_dim = v.shape
    max_seq_len = ba.arguments["max_seq_len"]
    vmem_limit_bytes = common.default_vmem_limit_bytes()
    configs = set()
    max_block = max(max_seq_len, 128)
    candidates = [
        (block_q, block_k)
        for block_q, block_k in itertools.product(
            _AUTOTUNE_BLOCK_SIZES, _AUTOTUNE_BLOCK_SIZES
        )
        if max(block_q, block_k) <= max_block
    ]
    if max_seq_len > 512:
      candidates.append((640, 640))
    for block_q, block_k in candidates:
      try:
        chunk_rows, _ = bwd_kernel.resolve_backward_tiling(
            max_seq_len,
            block_q=block_q,
            block_k=block_k,
            num_heads=num_heads,
            dqk=dqk,
            dv_dim=dv_dim,
            dtype=q.dtype,
            vmem_limit_bytes=vmem_limit_bytes,
        )
      except ValueError:
        continue
      configs.add(
          Config(block_q=block_q, block_k=block_k, chunk_rows=chunk_rows)
      )
    return configs

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "tpu" and pltpu.get_tpu_info().generation >= 5
