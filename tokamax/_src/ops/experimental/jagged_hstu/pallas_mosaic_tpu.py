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
"""Mosaic TPU Pallas forward op for jagged HSTU attention."""

import dataclasses
import itertools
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
from tokamax._src.ops.experimental.jagged_hstu import common
from tokamax._src.ops.experimental.jagged_hstu import fwd_kernel
from tokamax._src.ops.experimental.jagged_hstu import pallas_mosaic_tpu_vjp

type Key = immutabledict.immutabledict[str, Any]

DEFAULT_BLOCK = 512
_AUTOTUNE_BLOCK_SIZES = (128, 256, 512, 640)


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Tiling configuration for Mosaic TPU fused jagged HSTU forward.

  Attributes:
    block_q: Query tile rows per step (positive multiple of 128).
    block_k: Key/value tile rows per step (positive multiple of 128).
    chunk_rows: Optional query rows staged per chunk (positive multiple of
      `block_q`). If `None`, automatically chooses balanced chunks fitting in
      VMEM.
    bf16_tanh_silu: When True, evaluates SiLU in bf16 via `h + h * tanh(h)`
      (`h = (0.5 * alpha * scores).astype(bf16)`) instead of f32 tanh SiLU.
      Trades precision on negative scores (`[-10, -2]`) for ~1% to 3% lower
      forward latency; keep `False` by default. `pallas_mosaic_tpu_vjp` still
      recomputes SiLU in f32 via `jax.nn.sigmoid`, so enabling this adds a
      small forward/backward SiLU mismatch on negative scores.
    vmem_limit_bytes: Optional Mosaic VMEM limit override in bytes. If `None`,
      uses `common.default_vmem_limit_bytes()` (90% of hardware VMEM capacity).
  """

  block_q: Annotated[int, pydantic.Field(multiple_of=128, gt=0)] = DEFAULT_BLOCK
  block_k: Annotated[int, pydantic.Field(multiple_of=128, gt=0)] = DEFAULT_BLOCK
  chunk_rows: Annotated[int, pydantic.Field(multiple_of=128, gt=0)] | None = (
      None
  )
  bf16_tanh_silu: bool = False
  vmem_limit_bytes: Annotated[int, pydantic.Field(gt=0)] | None = None

  def __post_init__(self):
    if self.chunk_rows is not None and self.chunk_rows % self.block_q:
      raise ValueError(
          f"chunk_rows={self.chunk_rows} must be a multiple of"
          f" block_q={self.block_q}."
      )


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuJaggedHstuAttention(base.JaggedHstuAttention[Config, Key]):
  """Mosaic TPU Pallas forward implementation for jagged HSTU attention."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(
          self,
          "vjp",
          pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp(
              bypass_device_check=self.bypass_device_check
          ),
      )

  @override
  @common.in_32bit_index_mode
  @jaxtyping.jaxtyped
  def _fwd(
      self,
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
  ) -> tuple[Float[Array, "T H Dv"], None]:
    del return_residuals
    if not common.is_bf16_qkv(q, k, v):
      raise NotImplementedError(
          "Native Mosaic TPU jagged HSTU forward requires bf16 Q/K/V."
      )
    seq_offsets = jnp.asarray(seq_offsets)
    resolved_targets = base.resolve_num_targets(num_targets, seq_offsets)
    out = fwd_kernel.native_jagged_hstu_attention(
        q,
        k,
        v,
        seq_offsets,
        resolved_targets,
        max_seq_len,
        scale,
        inv_n,
        config.block_k,
        config.block_q,
        config.chunk_rows,
        bf16_tanh_silu=config.bf16_tanh_silu,
        vmem_limit_bytes=config.vmem_limit_bytes,
    )
    return out, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    q = ba.arguments["q"]
    k = ba.arguments["k"]
    v = ba.arguments["v"]
    if not common.is_bf16_qkv(q, k, v):
      raise NotImplementedError(
          "Native Mosaic TPU jagged HSTU forward requires bf16 Q/K/V."
      )
    _, num_heads, dqk = q.shape
    _, _, dv_dim = v.shape
    max_seq_len = ba.arguments["max_seq_len"]
    num_sequences = ba.arguments["seq_offsets"].shape[0] - 1
    vmem_limit_bytes = common.default_vmem_limit_bytes()
    if max_seq_len < 256:
      blocks = (128,)
    elif max_seq_len < 512:
      blocks = (256, 128)
    elif max_seq_len == 512 or 640 < max_seq_len <= 2048:
      blocks = (DEFAULT_BLOCK, 256, 128)
    else:
      blocks = (640, DEFAULT_BLOCK, 256, 128)
    last_error: ValueError | None = None
    for block in blocks:
      try:
        chunk_rows = fwd_kernel.fused_forward_chunk_rows(
            max_seq_len,
            block_q=block,
            block_k=block,
            num_heads=num_heads,
            dqk=dqk,
            dv_dim=dv_dim,
            dtype=q.dtype,
            vmem_limit_bytes=vmem_limit_bytes,
        )
        fwd_kernel.check_fused_forward_smem(
            num_sequences, common.cdiv(max_seq_len, chunk_rows)
        )
      except ValueError as e:
        last_error = e
        continue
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
    num_sequences = ba.arguments["seq_offsets"].shape[0] - 1
    vmem_limit_bytes = common.default_vmem_limit_bytes()
    configs = set()
    allow_single_640 = 512 < max_seq_len <= 640
    max_block = max(max_seq_len, 128)
    for block_q, block_k in itertools.product(
        _AUTOTUNE_BLOCK_SIZES, _AUTOTUNE_BLOCK_SIZES
    ):
      if max(block_q, block_k) > max_block and not (
          allow_single_640 and block_q == block_k == 640
      ):
        continue
      try:
        chunk_rows = fwd_kernel.fused_forward_chunk_rows(
            max_seq_len,
            block_q=block_q,
            block_k=block_k,
            num_heads=num_heads,
            dqk=dqk,
            dv_dim=dv_dim,
            dtype=q.dtype,
            vmem_limit_bytes=vmem_limit_bytes,
        )
        fwd_kernel.check_fused_forward_smem(
            num_sequences, common.cdiv(max_seq_len, chunk_rows)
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
