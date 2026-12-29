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
"""Pallas Mosaic TPU kernels for causal depthwise 1D convolution."""

# Dimensions.
#   B   batch size
#   S   sequence length (ns * ts)
#   C   channel count (nc * tc)
#   K   depthwise convolution kernel width (1 <= K <= 8)
#   ts  tile extent of S (block_s)
#   tc  tile extent of C (block_c)
#   ns  grid extent along S (S // ts)
#   nc  grid extent along C (C // tc)

from typing import Any, Literal

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

MAX_KERNEL_SIZE = 8


def tpu_tile_shape() -> tuple[int, int]:
  """Returns `(num_sublanes, num_lanes)` from active TPU info, or `(8, 128)`."""
  try:
    info = pltpu.get_tpu_info()
    return info.num_sublanes, info.num_lanes
  except (ValueError, RuntimeError):
    return 8, 128


def tpu_sublane_tiling(dtype: jnp.dtype) -> int:
  """Returns sublane tiling alignment along S for `dtype`."""
  try:
    info = pltpu.get_tpu_info()
    return int(info.get_sublane_tiling(dtype))
  except (ValueError, RuntimeError):
    return tpu_tile_shape()[0]


def _output_manual_axis_type(
    *arrays: jax.Array | None,
) -> jax.sharding.ManualAxisType | None:
  """Derives output ManualAxisType for `jax.shard_map(..., check_vma=True)`."""
  varying: set[Any] = set()
  found = False
  for arr in arrays:
    if arr is None:
      continue
    mat = getattr(jax.typeof(arr), "manual_axis_type", None)
    if mat is None:
      continue
    found = True
    if mat.unreduced or mat.reduced:
      raise NotImplementedError(
          "Mosaic TPU causal_conv1d does not support unreduced/reduced VMA"
          " axes."
      )
    varying.update(mat.varying)
  if not found:
    return None
  return jax.sharding.ManualAxisType(varying=frozenset(varying))


def _prepare_inputs(
    x: jax.Array,
    kernel: jax.Array,
    mask: jax.Array | None,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array | None, int]:
  """Casts inputs and broadcasts kernel and mask to TPU lane shapes."""
  sublanes, lanes = tpu_tile_shape()
  x_d = jnp.asarray(x, dtype)
  batch, seq_len, _ = x_d.shape
  w_f32 = jnp.asarray(kernel, dtype)[:, 0, :].astype(jnp.float32)
  k_size, channels = w_f32.shape
  w_pad = jnp.broadcast_to(w_f32[:, None, :], (k_size, sublanes, channels))
  if mask is None:
    mask_2d = None
  else:
    mask_2d = jnp.broadcast_to(
        (mask != 0)[:, :, None].astype(jnp.bfloat16),
        (batch, seq_len, lanes),
    )
  return x_d, w_pad, mask_2d, k_size


def _apply_mask_tile(val: jax.Array, mask_ref) -> jax.Array:
  _, tc = val.shape
  _, lanes = mask_ref.shape
  mask_tile = jnp.tile(mask_ref[...] != 0, (1, tc // lanes))
  return jnp.where(mask_tile, val, 0.0)


def _fwd_pallas(
    x_d: jax.Array,
    w_pad: jax.Array,
    mask_2d: jax.Array | None,
    *,
    k_size: int,
    ts: int,
    tc: int,
    activation: Literal["silu"] | None,
    c_offset_blocks: int,
    num_c_out: int,
    interpret: Any,
) -> jax.Array:
  """Streams forward causal depthwise conv1d over (ts, tc) VMEM tiles."""
  sublanes, lanes = tpu_tile_shape()
  batch, seq_len, _ = x_d.shape
  ns = seq_len // ts
  roll_fn = jnp.roll if interpret else pltpu.roll
  out_mat = _output_manual_axis_type(x_d, w_pad, mask_2d)

  def _fwd_body(
      # Inputs.
      x_ref,  # [ts, tc] dtype
      w_ref,  # [K, sublanes, tc] f32  broadcast across TPU sublanes
      mask_ref,  # [ts, lanes] bf16 | None
      # Outputs.
      y_ref,  # [ts, tc] dtype
      # Scratch.
      halo_scratch,  # [sublanes, tc] f32     persists across the S grid axis
  ):
    s_i = pl.program_id(2)
    tile_s, tile_c = x_ref.shape
    tap_count, tile_sublanes, _ = w_ref.shape
    num_sublane_blocks = tile_s // tile_sublanes

    @pl.when(s_i == 0)
    def _():
      halo_scratch[...] = jnp.zeros((tile_sublanes, tile_c), jnp.float32)

    x_f32 = x_ref[...].astype(jnp.float32)
    halo = halo_scratch[...]
    halo_scratch[...] = x_f32[tile_s - tile_sublanes :, :]
    cur = jnp.concatenate([halo, x_f32], axis=0)
    acc = (
        cur[tile_sublanes:, :].reshape(
            num_sublane_blocks, tile_sublanes, tile_c
        )
        * w_ref[tap_count - 1][None, :, :]
    )
    for lag in range(1, tap_count):
      cur = roll_fn(cur, 1, 0)
      acc = acc + (
          cur[tile_sublanes:, :].reshape(
              num_sublane_blocks, tile_sublanes, tile_c
          )
          * w_ref[tap_count - 1 - lag][None, :, :]
      )
    acc_2d = acc.reshape(tile_s, tile_c)
    if activation == "silu":
      # Round through x_ref.dtype before SiLU to match the XLA reference op.
      out = jax.nn.silu(acc_2d.astype(x_ref.dtype).astype(jnp.float32))
      if mask_ref is not None:
        out = _apply_mask_tile(out, mask_ref)
      y_ref[...] = out.astype(y_ref.dtype)
    elif mask_ref is not None:
      y_ref[...] = _apply_mask_tile(acc_2d, mask_ref).astype(y_ref.dtype)
    else:
      y_ref[...] = acc_2d.astype(y_ref.dtype)

  if mask_2d is not None:

    def _fwd_kernel(
        # Inputs.
        x_ref,  # [ts, tc] dtype
        w_ref,  # [K, sublanes, tc] f32
        mask_ref,  # [ts, lanes] bf16
        # Outputs.
        y_ref,  # [ts, tc] dtype
        # Scratch.
        halo_scratch,  # [sublanes, tc] f32
    ):
      _fwd_body(x_ref, w_ref, mask_ref, y_ref, halo_scratch)

  else:

    def _fwd_kernel(
        # Inputs.
        x_ref,  # [ts, tc] dtype
        w_ref,  # [K, sublanes, tc] f32
        # Outputs.
        y_ref,  # [ts, tc] dtype
        # Scratch.
        halo_scratch,  # [sublanes, tc] f32
    ):
      _fwd_body(x_ref, w_ref, None, y_ref, halo_scratch)

  in_specs = [
      pl.BlockSpec(
          (None, ts, tc),
          lambda b_i, c_i, s_i: (b_i, s_i, c_i + c_offset_blocks),
      ),
      pl.BlockSpec(
          (k_size, sublanes, tc),
          lambda b_i, c_i, s_i: (0, 0, c_i + c_offset_blocks),
      ),
  ]
  call_args: tuple[jax.Array, ...] = (x_d, w_pad)
  if mask_2d is not None:
    in_specs.append(
        pl.BlockSpec((None, ts, lanes), lambda b_i, c_i, s_i: (b_i, s_i, 0))
    )
    call_args = (x_d, w_pad, mask_2d)

  kernel_name = (
      "causal_conv1d_silu_fwd" if activation == "silu" else "causal_conv1d_fwd"
  )
  return pl.pallas_call(
      _fwd_kernel,
      out_shape=jax.ShapeDtypeStruct(
          (batch, seq_len, num_c_out * tc),
          x_d.dtype,
          manual_axis_type=out_mat,
      ),
      grid=(batch, num_c_out, ns),
      in_specs=in_specs,
      out_specs=pl.BlockSpec(
          (None, ts, tc), lambda b_i, c_i, s_i: (b_i, s_i, c_i)
      ),
      scratch_shapes=[pltpu.VMEM((sublanes, tc), jnp.float32)],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary")
      ),
      interpret=interpret,
      name=kernel_name,
  )(*call_args)


def causal_conv1d_fwd_pallas(
    x: jax.Array,
    kernel: jax.Array,
    *,
    activation: Literal["silu"] | None,
    split_sizes: tuple[int, ...] | None,
    mask: jax.Array | None,
    masked_splits: tuple[bool, ...] | None,
    dtype: jnp.dtype,
    block_s: int,
    block_c: int,
    interpret: Any = False,
) -> jax.Array | tuple[jax.Array, ...]:
  """Runs the Pallas Mosaic TPU forward causal depthwise 1D convolution."""
  _, _, channels = x.shape
  if split_sizes is not None:
    apply_flags = (
        masked_splits
        if masked_splits is not None
        else (mask is not None,) * len(split_sizes)
    )
  else:
    apply_flags = ()
  need_mask = mask is not None and (split_sizes is None or any(apply_flags))
  x_d, w_pad, mask_2d, k_size = _prepare_inputs(
      x, kernel, mask if need_mask else None, dtype
  )
  fwd_kw = {
      "k_size": k_size,
      "ts": block_s,
      "tc": block_c,
      "activation": activation,
      "interpret": interpret,
  }
  if split_sizes is None:
    return _fwd_pallas(
        x_d,
        w_pad,
        mask_2d,
        c_offset_blocks=0,
        num_c_out=channels // block_c,
        **fwd_kw,
    )

  outputs = []
  c_offset_blocks = 0
  for size, apply_m in zip(split_sizes, apply_flags, strict=True):
    num_c_out = size // block_c
    split_mask = mask_2d if apply_m else None
    outputs.append(
        _fwd_pallas(
            x_d,
            w_pad,
            split_mask,
            c_offset_blocks=c_offset_blocks,
            num_c_out=num_c_out,
            **fwd_kw,
        )
    )
    c_offset_blocks += num_c_out
  return tuple(outputs)
