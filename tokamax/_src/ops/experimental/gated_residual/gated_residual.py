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
"""Pallas Mosaic TPU kernels for gated-residual hyper-connections."""

# Dimensions.
#   T   tokens
#   S   hyper-connection streams (hc_count)
#   D   per-stream hidden size
#   SD  flattened stream hidden size (S * D)
#   R   low-rank gate bottleneck
#   tt  tile extent of T seen by the kernel body

from collections.abc import Callable
import dataclasses
import functools
from typing import Self

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping


def _tpu_limits() -> tuple[int, int, int, int, int]:
  """Returns `(vmem_limit_bytes, sublane, f32_sublane, lanes, num_cores)`."""
  info = pltpu.get_tpu_info()
  vmem_limit = min(56 * 1024 * 1024, int(info.vmem_capacity_bytes * 0.9))
  sublane = max(16, int(info.get_sublane_tiling(jnp.bfloat16)))
  f32_sublane = int(info.get_sublane_tiling(jnp.float32))
  return (
      vmem_limit,
      sublane,
      f32_sublane,
      int(info.num_lanes),
      int(info.num_cores),
  )


def _select_token_block(
    num_tokens: int,
    *,
    default_block: int,
    token_block_size: int | None,
    sublane: int,
    num_cores: int,
    vmem_limit_bytes: int,
    vmem_need: Callable[[int], int],
) -> tuple[int, int, int]:
  """Picks `(token_block, padded_tokens, kernel_vmem_bytes)` fitting in VMEM."""
  if token_block_size is not None:
    if token_block_size < 1 or token_block_size % sublane != 0:
      raise ValueError(
          f"token_block_size ({token_block_size}) must be a positive multiple"
          f" of {sublane}."
      )
    target = token_block_size
  else:
    target = default_block
    if num_cores > 1 and num_tokens >= sublane * num_cores:
      min_tokens_per_core = 128
      per_core = pl.cdiv(pl.cdiv(num_tokens, num_cores), sublane) * sublane
      target = min(target, max(min_tokens_per_core, per_core))
  token_block = min(target, pl.cdiv(num_tokens, sublane) * sublane)
  while token_block > sublane and vmem_need(token_block) > vmem_limit_bytes:
    token_block = max(sublane, pl.cdiv(token_block // 2, sublane) * sublane)
  if (need := vmem_need(token_block)) > vmem_limit_bytes:
    raise NotImplementedError(
        f"Tile size {token_block} requires {need} bytes, exceeding VMEM limit"
        f" ({vmem_limit_bytes} bytes)."
    )
  # Add 512 KiB headroom for minor compiler spill overhead.
  kernel_vmem = min(vmem_limit_bytes, need + 512 * 1024)
  # A single tile covering the full token axis needs no outer pad or slice;
  # Mosaic allows block_shape[0] == shape[0] without sublane alignment.
  if num_tokens <= token_block:
    return num_tokens, num_tokens, kernel_vmem
  return (
      token_block,
      pl.cdiv(num_tokens, token_block) * token_block,
      kernel_vmem,
  )


def _pad_rows(x: jax.Array, padded_tokens: int) -> jax.Array:
  pad = padded_tokens - x.shape[0]
  return x if pad == 0 else jnp.pad(x, ((0, pad), (0, 0)))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GatedResidualWeights:
  """Load-time prepared weights for `gated_residual_mix_pallas`."""

  w_norm: jax.Array  # float32[1, S * D], holding 1.0 + hc_norm
  w_down: jax.Array  # bfloat16[R, S * D]
  w_up_t: jax.Array  # bfloat16[R, S * D], transposed from checkpoint [S * D, R]
  w_inject: jax.Array | None = None  # bfloat16[S, S * D] or None

  @classmethod
  def prepare(
      cls,
      hc_norm: jax.Array,  # [SD]
      w_down: jax.Array,  # [R, SD]
      w_up: jax.Array,  # [SD, R]
      w_inject: jax.Array | None = None,  # [S, SD] or None
      *,
      hc_count: int = 4,  # S
  ) -> Self:
    """Formats checkpoint weights once at load time.

    Transposes `w_up` from `(S * D, R)` to `(R, S * D)` so the minor axis stays
    lane-aligned and avoids a runtime relayout copy when `R % 128 != 0`.
    """
    if hc_count < 1:
      raise ValueError(f"hc_count must be >= 1, got {hc_count}.")
    if w_down.ndim != 2:
      raise ValueError(f"w_down must be 2D, got shape {w_down.shape}.")
    low_rank, hc_hidden = w_down.shape
    if hc_hidden % hc_count != 0:
      raise ValueError(f"{hc_hidden=} must be divisible by {hc_count=}.")
    for name, arr, want in (
        ("hc_norm", hc_norm, (hc_hidden,)),
        ("w_up", w_up, (hc_hidden, low_rank)),
        ("w_inject", w_inject, (hc_count, hc_hidden)),
    ):
      if arr is not None and arr.shape != want:
        raise ValueError(f"{name} must have shape {want}, got {arr.shape}.")
    return cls(
        # GemmaRMSNorm scales by 1 + w in f32; keep 2D [1, SD] for lane-aligned
        # column slicing and broadcasting over [tt, D] tiles.
        w_norm=(hc_norm.astype(jnp.float32) + 1.0).reshape(1, hc_hidden),
        w_down=w_down.astype(jnp.bfloat16),
        w_up_t=w_up.T.astype(jnp.bfloat16),
        w_inject=None if w_inject is None else w_inject.astype(jnp.bfloat16),
    )


def _mix_kernel(
    # Inputs.
    x_ref,  # [tt, SD] bf16, one token tile
    w_norm_ref,  # [1, SD] f32, full array (resident)
    w_down_ref,  # [R, SD] bf16, full array (resident)
    w_up_t_ref,  # [R, SD] bf16, full array (resident)
    w_inject_ref,  # [S, SD] bf16 or None, full array (resident)
    # Outputs.
    out_ref,  # [tt, D] bf16, one token tile
    inj_ref,  # [tt, S] f32 or None, one token tile
    # Scratch.
    x_norm_ref,  # [tt, SD] bf16, per-tile normalized streams
    *,
    hc_count: int,
    hidden_size: int,
    rms_norm_eps: float,
) -> None:
  """Computes one token tile of `mix` and optional `inject_weight`."""
  tt, _ = x_ref.shape
  low_rank, _ = w_down_ref.shape
  down_acc = jnp.zeros((tt, low_rank), dtype=jnp.float32)
  inj_acc = (
      jnp.zeros((tt, hc_count), dtype=jnp.float32)
      if w_inject_ref is not None
      else None
  )

  for s in range(hc_count):
    col = slice(s * hidden_size, (s + 1) * hidden_size)
    x_s = x_ref[:, col].astype(jnp.float32)
    var = jnp.mean(x_s * x_s, axis=-1, keepdims=True)
    xn_s = (
        x_s * jax.lax.rsqrt(var + rms_norm_eps) * w_norm_ref[:, col]
    ).astype(jnp.bfloat16)
    x_norm_ref[:, col] = xn_s
    down_acc = down_acc + jax.lax.dot_general(
        xn_s,
        w_down_ref[:, col],
        (((1,), (1,)), ((), ())),  # xn_s @ w_down_s.T
        preferred_element_type=jnp.float32,
    )
    if w_inject_ref is not None:
      assert inj_acc is not None
      inj_acc = inj_acc + jax.lax.dot_general(
          xn_s,
          w_inject_ref[:, col],
          (((1,), (1,)), ((), ())),  # xn_s @ w_inject_s.T
          preferred_element_type=jnp.float32,
      )

  inv_s = 1.0 / hc_count
  down = jax.nn.silu(down_acc * inv_s).astype(jnp.bfloat16)
  if inj_ref is not None:
    assert inj_acc is not None
    inj_ref[...] = 2.0 * jax.nn.sigmoid(inj_acc * inv_s)

  out_acc = jnp.zeros((tt, hidden_size), dtype=jnp.float32)
  for s in range(hc_count):
    col = slice(s * hidden_size, (s + 1) * hidden_size)
    up_s = jax.lax.dot_general(
        down,
        w_up_t_ref[:, col],
        (((1,), (0,)), ((), ())),  # down @ w_up_t_s
        preferred_element_type=jnp.float32,
    )
    out_acc = out_acc + jax.nn.sigmoid(up_s) * x_norm_ref[:, col].astype(
        jnp.float32
    )
  out_ref[...] = (out_acc * inv_s).astype(out_ref.dtype)


@jaxtyping.jaxtyped
def gated_residual_mix_pallas(
    x: Float[Array, "T SD"],
    weights: GatedResidualWeights,
    *,
    hc_count: int = 4,
    rms_norm_eps: float = 1e-6,
    token_block_size: int | None = None,
) -> tuple[Float[Array, "T D"], Float[Array, "T S"] | None]:
  """Fused Pallas TPU `mix` returning `(block_input, inject_weight)`.

  `block_input` is `bfloat16[T, D]`. `inject_weight` is `float32[T, S]`, or
  `None` when `weights.w_inject` is `None`.
  """
  vmem_limit, sublane, f32_sublane, lanes, num_cores = _tpu_limits()
  num_tokens, hc_hidden = x.shape
  if x.dtype != jnp.bfloat16:
    raise NotImplementedError(f"x must be bfloat16, got {x.dtype}.")
  if num_tokens < 1 or hc_count < 1:
    raise ValueError(
        f"Expected T >= 1 and hc_count >= 1, got {num_tokens}, {hc_count}."
    )
  if hc_hidden % hc_count != 0:
    raise ValueError(f"{hc_hidden=} must be divisible by {hc_count=}.")
  hidden_size = hc_hidden // hc_count
  if hidden_size % lanes != 0:
    raise NotImplementedError(
        f"hidden_size ({hidden_size}) must be a multiple of {lanes}."
    )
  if weights.w_down.ndim != 2 or weights.w_down.shape[0] < 1:
    raise ValueError(
        f"w_down must be non-empty 2D, got shape {weights.w_down.shape}."
    )
  low_rank, _ = weights.w_down.shape
  if low_rank % f32_sublane != 0:
    raise NotImplementedError(
        f"w_down low_rank ({low_rank}) must be a multiple of {f32_sublane}."
    )
  for name, arr, want_shape, want_dtype in (
      ("w_norm", weights.w_norm, (1, hc_hidden), jnp.float32),
      ("w_down", weights.w_down, (low_rank, hc_hidden), jnp.bfloat16),
      ("w_up_t", weights.w_up_t, (low_rank, hc_hidden), jnp.bfloat16),
      ("w_inject", weights.w_inject, (hc_count, hc_hidden), jnp.bfloat16),
  ):
    if arr is not None and (arr.shape != want_shape or arr.dtype != want_dtype):
      raise ValueError(
          f"{name} must be {jnp.dtype(want_dtype)} {want_shape}, got"
          f" {arr.dtype} {arr.shape}."
      )
  has_inject = weights.w_inject is not None

  # Keep weights resident in VMEM across token tiles to avoid re-reading them
  # per tile. Qwen3.8-Flash-Next (S=4, D=2560, R=320) is ~13.1 MiB tiled, which
  # fits within the 56 MiB VMEM limit regardless of T.
  weight_bytes = (
      2 * pl.cdiv(low_rank, sublane) * sublane * hc_hidden * 2
      + f32_sublane * hc_hidden * 4
      + (
          pl.cdiv(hc_count, sublane) * sublane * hc_hidden * 2
          if has_inject
          else 0
      )
  )
  if weight_bytes >= vmem_limit:
    raise NotImplementedError(
        f"Resident weights ({weight_bytes} bytes) exceed VMEM limit"
        f" ({vmem_limit} bytes)."
    )

  def _vmem_need(tt: int) -> int:
    io_bytes = 2 * (
        tt * hc_hidden * 2
        + tt * hidden_size * 2
        + (tt * pl.cdiv(hc_count, lanes) * lanes * 4 if has_inject else 0)
    )
    scratch_bytes = tt * hc_hidden * 2
    transient_bytes = 2 * (
        tt * hidden_size * 4 * 3 + tt * pl.cdiv(low_rank, lanes) * lanes * 4
    )
    return weight_bytes + io_bytes + scratch_bytes + transient_bytes

  tt, padded_tokens, kernel_vmem = _select_token_block(
      num_tokens,
      default_block=256,
      token_block_size=token_block_size,
      sublane=sublane,
      num_cores=num_cores,
      vmem_limit_bytes=vmem_limit,
      vmem_need=_vmem_need,
  )
  x_pad = _pad_rows(x, padded_tokens)

  def resident(shape: tuple[int, int]) -> pl.BlockSpec:
    return pl.BlockSpec(shape, lambda _: (0, 0))

  block_in, inj = pl.pallas_call(
      functools.partial(
          _mix_kernel,
          hc_count=hc_count,
          hidden_size=hidden_size,
          rms_norm_eps=rms_norm_eps,
      ),
      grid=(padded_tokens // tt,),
      in_specs=(
          pl.BlockSpec((tt, hc_hidden), lambda i: (i, 0)),
          resident((1, hc_hidden)),
          resident((low_rank, hc_hidden)),
          resident((low_rank, hc_hidden)),
          resident((hc_count, hc_hidden)) if has_inject else None,
      ),
      out_specs=(
          pl.BlockSpec((tt, hidden_size), lambda i: (i, 0)),
          pl.BlockSpec((tt, hc_count), lambda i: (i, 0))
          if has_inject
          else None,
      ),
      out_shape=(
          jax.ShapeDtypeStruct((padded_tokens, hidden_size), jnp.bfloat16),
          jax.ShapeDtypeStruct((padded_tokens, hc_count), jnp.float32)
          if has_inject
          else None,
      ),
      scratch_shapes=(pltpu.VMEM((tt, hc_hidden), jnp.bfloat16),),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          vmem_limit_bytes=kernel_vmem,
      ),
      name=f"gated_residual_mix_t{num_tokens}_bt{tt}",
  )(x_pad, weights.w_norm, weights.w_down, weights.w_up_t, weights.w_inject)

  if padded_tokens != num_tokens:
    block_in = block_in[:num_tokens]
    inj = None if inj is None else inj[:num_tokens]
  return block_in, inj


def _combine_kernel(
    # Inputs.
    block_out_ref,  # [tt, D] bf16, one token tile
    x_ref,  # [tt, SD] bf16, one token tile
    inj_ref,  # [tt, S] f32, one token tile
    # Outputs.
    out_ref,  # [tt, SD] bf16, one token tile
    *,
    hc_count: int,
    hidden_size: int,
) -> None:
  """Injects one token tile of `block_output` into all residual streams."""
  blk = block_out_ref[...].astype(jnp.float32)
  inj = inj_ref[...]
  for s in range(hc_count):
    col = slice(s * hidden_size, (s + 1) * hidden_size)
    res_s = x_ref[:, col].astype(jnp.float32)
    out_ref[:, col] = (res_s + blk * inj[:, s : s + 1]).astype(out_ref.dtype)


@jaxtyping.jaxtyped
def gated_residual_combine_pallas(
    block_output: Float[Array, "T D"],
    x: Float[Array, "T SD"],
    inject_weight: Float[Array, "T S"],
    *,
    token_block_size: int | None = None,
) -> Float[Array, "T SD"]:
  """Pallas TPU `combine` injecting `block_output` back into `x`."""
  vmem_limit, sublane, _, lanes, num_cores = _tpu_limits()
  num_tokens, hidden_size = block_output.shape
  inj_tokens, hc_count = inject_weight.shape
  hc_hidden = hc_count * hidden_size
  if x.dtype != jnp.bfloat16 or block_output.dtype != jnp.bfloat16:
    raise NotImplementedError(
        "x and block_output must be bfloat16, got"
        f" {x.dtype} and {block_output.dtype}."
    )
  if inject_weight.dtype != jnp.float32:
    raise NotImplementedError(
        f"inject_weight must be float32, got {inject_weight.dtype}."
    )
  if num_tokens < 1 or hc_count < 1:
    raise ValueError(
        f"Expected T >= 1 and hc_count >= 1, got {num_tokens}, {hc_count}."
    )
  if inj_tokens != num_tokens:
    raise ValueError(
        f"inject_weight must have shape ({num_tokens}, {hc_count}), got"
        f" {inject_weight.shape}."
    )
  if x.shape != (num_tokens, hc_hidden):
    raise ValueError(
        f"x must have shape ({num_tokens}, {hc_hidden}), got {x.shape}."
    )
  if hidden_size % lanes != 0:
    raise NotImplementedError(
        f"hidden_size ({hidden_size}) must be a multiple of {lanes}."
    )

  def _vmem_need(tt: int) -> int:
    io_bytes = 2 * (
        tt * hidden_size * 2
        + 2 * tt * hc_hidden * 2
        + tt * pl.cdiv(hc_count, lanes) * lanes * 4
    )
    return io_bytes + 2 * (tt * hidden_size * 4 * 2)

  tt, padded_tokens, kernel_vmem = _select_token_block(
      num_tokens,
      default_block=128,
      token_block_size=token_block_size,
      sublane=sublane,
      num_cores=num_cores,
      vmem_limit_bytes=vmem_limit,
      vmem_need=_vmem_need,
  )

  out = pl.pallas_call(
      functools.partial(
          _combine_kernel, hc_count=hc_count, hidden_size=hidden_size
      ),
      grid=(padded_tokens // tt,),
      in_specs=(
          pl.BlockSpec((tt, hidden_size), lambda i: (i, 0)),
          pl.BlockSpec((tt, hc_hidden), lambda i: (i, 0)),
          pl.BlockSpec((tt, hc_count), lambda i: (i, 0)),
      ),
      out_specs=pl.BlockSpec((tt, hc_hidden), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((padded_tokens, hc_hidden), jnp.bfloat16),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          vmem_limit_bytes=kernel_vmem,
      ),
      name=f"gated_residual_combine_t{num_tokens}_bt{tt}",
  )(
      _pad_rows(block_output, padded_tokens),
      _pad_rows(x, padded_tokens),
      _pad_rows(inject_weight, padded_tokens),
  )
  return out if padded_tokens == num_tokens else out[:num_tokens]
