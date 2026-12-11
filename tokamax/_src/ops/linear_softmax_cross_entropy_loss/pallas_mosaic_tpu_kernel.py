# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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

"""Linear Cross-Entropy kernel implementation."""

import dataclasses
import functools
import math
from typing import Literal, Sequence, overload
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import jaxtyping as jt
from tokamax._src import precision as precision_lib

Array = jt.Array
Integer = jt.Integer
Real = jt.Real
Scalar = jt.Scalar

partial = functools.partial
reduce = functools.reduce

_LOG2E: float = 1.4426950408889634
_LN2: float = 0.6931471805599453


@dataclasses.dataclass(frozen=True)
class Config:
  """The configuration specific for the Pallas Mosaic TPU kernel.

  Attributes:
    b_block_size: The block size for the batch dimension.
    h_block_size: The block size for the hidden dimension.
    v_block_size: The block size for the vocabulary dimension.
    buffer_count: The buffer count configuration for input/output buffering. Can
      be an integer or a tuple of (input_buffer_count, output_buffer_count).
  """

  b_block_size: int = 1024
  h_block_size: int = 512
  v_block_size: int = 2048
  buffer_count: tuple[int, int] | int = (2, 2)


def _safe_input_output_buffer_count(
    requested: tuple[int, int] | int,
    revisit_distance: int | None,
) -> tuple[int, int] | int:
  """Returns safe buffer count avoiding emit_pipeline read-after-write hazards.

  In Pallas emit_pipeline (third_party/py/jax/_src/pallas/mosaic/pipeline.py),
  each grid step executes copy_in, wait_in, body, copy_out, wait_out. When an
  input_output BufferedRef has output buffering (out_count > 1), copy_out is
  asynchronous and awaited out_count - 1 steps later. If the same HBM block is
  revisited, copy_in prefetches it in_count - 1 steps before the visit.
  Consequently, visits must be at least in_count + out_count - 1 grid steps
  apart (the rule stated by emit_pipeline's make_output_bref).

  If revisit_distance is shorter than this threshold, pipelined writeback
  causes an HBM read-after-write hazard where stale data is prefetched. In
  that case, we fall back to (min(in_count, revisit_distance), 1): with out=1
  the write-back is synchronous, and in <= revisit_distance guarantees the
  prefetch is issued after the previous visit's write-back.

  Args:
    requested: Requested buffer count, either an (in, out) pair or single int.
    revisit_distance: Steps between successive visits to the same HBM block, or
      None if visited once, or 1 if visited on consecutive steps.

  Returns:
    Safe buffer count: requested if safe, or (min(in, revisit_distance), 1).
  """
  if isinstance(requested, int):
    in_count, out_count = requested, 1
  else:
    in_count, out_count = requested

  if (
      revisit_distance is None
      or revisit_distance == 1
      or revisit_distance >= in_count + out_count - 1
  ):
    return requested
  return (min(in_count, revisit_distance), 1)


def _w_grad_revisit_distance(
    num_b_blocks: int,
    num_h_blocks: int,
    num_v_blocks_per_core: int,
) -> int | None:
  """Returns minimum grid steps between revisits to the same `w_grad` slice."""
  # When num_h_blocks > 1 (not single_w_h1), out_specs[1] maps both v_step == 0
  # and v_step == 1 to this core's first V block, num_h_blocks steps apart.
  # Even though v_step == 0 writes nothing, its write-back can overlap the
  # re-fetch for v_step == 1 unless revisit_distance accounts for num_h_blocks.
  if num_h_blocks > 1:
    return num_h_blocks
  if num_b_blocks > 1:
    return num_v_blocks_per_core
  return None


def _calculate_grad_bytes_per_elem(
    buffer_count: tuple[int, int] | int,
) -> int:
  """Calculates VMEM gradient bytes per element based on buffer count."""
  input_buffer_count, output_buffer_count = (
      (buffer_count, 1) if isinstance(buffer_count, int) else buffer_count
  )
  total_buffers = input_buffer_count + output_buffer_count - 1
  return total_buffers * 4 + 4


def _effective_vmem_dtype(dtype: jax.typing.DTypeLike) -> jnp.dtype:
  """Returns the input dtype held in VMEM (float16 is upcast to float32)."""
  dt = jnp.dtype(dtype)
  return jnp.dtype(jnp.float32) if dt == jnp.float16 else dt


def _calculate_fwd_vmem_bytes(
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    dtype: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    *,
    w_dtype: jax.typing.DTypeLike | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> int:
  """Calculates VMEM memory usage in bytes for the forward kernel."""
  x_dtype_bytes = _effective_vmem_dtype(dtype).itemsize
  w_dtype_bytes = _effective_vmem_dtype(
      dtype if w_dtype is None else w_dtype
  ).itemsize
  h_alloc = 1 << (h_block_size - 1).bit_length()
  tpu_precision = _resolve_tpu_precision(precision)
  # Multi-pass contraction (bf16x3 / fp32) activates only when at least one
  # operand is float32 and spills extra f32 operand/split tiles to VMEM.
  if tpu_precision == jax.lax.Precision.DEFAULT or (
      x_dtype_bytes < 4 and w_dtype_bytes < 4
  ):
    precision_bytes = 0
  elif tpu_precision == jax.lax.Precision.HIGH:
    precision_bytes = (b_block_size * h_alloc + h_alloc * v_block_size) * 4
  else:
    precision_bytes = 2 * (b_block_size * h_alloc + h_alloc * v_block_size) * 4
  return (
      # x tile (B, H) in input dtype (double buffered for pallas_call input)
      2 * b_block_size * h_alloc * x_dtype_bytes
      # labels (8 bytes), lse (8 bytes), and loss (8 bytes) tiles (double
      # buffered for pallas_call inputs/outputs, 24 bytes per batch elem total)
      + 2 * 3 * 4 * b_block_size
      # w tile (H, V) in weight dtype (double buffered for pallas_call input)
      + 2 * h_alloc * v_block_size * w_dtype_bytes
      # logits/xw tile (B, V) in float32 accumulator:
      # 4 simultaneous (B, V) float32 buffers (16 bytes/elem):
      # xw_tiled, labels_one_hot, diff = xw_tiled - max, and exp(diff).
      + 4 * b_block_size * v_block_size * 4
      + precision_bytes
  )


def _is_single_w_h1(h_dim: int, h_block_size: int, generation: int) -> bool:
  """Returns whether the backward kernel fuses single-H-block weight reads."""
  return math.ceil(h_dim / h_block_size) == 1 and generation >= 7


def _calculate_bwd_vmem_bytes(
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    dtype: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    buffer_count: tuple[int, int] | int = (2, 2),
    *,
    w_dtype: jax.typing.DTypeLike | None = None,
    single_w_h1: bool = False,
    compute_w_grad: bool = True,
    precision: jax.lax.PrecisionLike = None,
) -> int:
  """Calculates VMEM memory usage in bytes for the backward kernel."""
  x_dtype_bytes = _effective_vmem_dtype(dtype).itemsize
  w_dtype_bytes = _effective_vmem_dtype(
      dtype if w_dtype is None else w_dtype
  ).itemsize
  h_alloc = 1 << (h_block_size - 1).bit_length()
  # Single-buffered output fallback uses at most grad_bytes per element.
  grad_bytes = _calculate_grad_bytes_per_elem(buffer_count)
  if single_w_h1:
    # Fused single-H-block backward pipeline (num_h_blocks == 1 on Gen7+ TPUs):
    # output-only x_grad, single double-buffered w tile (no w_vm1), and 1
    # explicit xw_scratch slot plus 1 live float32 stack buffer in compute_s.
    out_buf_count = (
        buffer_count if isinstance(buffer_count, int) else buffer_count[1]
    )
    x_grad_bytes = out_buf_count * 4 + 4
    w_in_bytes = 2 * w_dtype_bytes
    xw_scratch_slots = 2
  else:
    x_grad_bytes = grad_bytes
    w_in_bytes = 4 * w_dtype_bytes
    xw_scratch_slots = 3
  w_grad_bytes = grad_bytes if compute_w_grad else 0
  tpu_precision = _resolve_tpu_precision(precision)
  # In backward, s (B, V) is always float32, so multi-pass contractions
  # activate even for bf16 x/w (Mosaic upcasts bf16 operands to f32) and
  # HIGHEST (bf16x6 / fp32) spills software-split f32 operand tiles to VMEM.
  if tpu_precision == jax.lax.Precision.DEFAULT:
    precision_bytes = 0
  elif tpu_precision == jax.lax.Precision.HIGH:
    precision_bytes = (
        b_block_size * v_block_size * 4
        + (4 - x_dtype_bytes) * b_block_size * h_alloc
        + (4 - w_dtype_bytes) * h_alloc * v_block_size
    )
  else:
    precision_bytes = (
        2 * b_block_size * v_block_size
        + h_alloc * v_block_size
        + b_block_size * h_alloc
    ) * 4
  return (
      # (B, H) shapes:
      # x tile (B, H) in input dtype (double buff for in_specs: 2 * dt)
      # + x_grad tile accumulator (B, H) in float32
      # + dot_general intermediate result in accumulate_x_grad (float32: 4B)
      b_block_size * h_alloc * (2 * x_dtype_bytes + x_grad_bytes)
      # (B) shapes:
      # labels (8 bytes), lse (8 bytes), and dout (8 bytes) tiles (all double
      # buffered for in_specs inputs, 24 bytes per batch elem total)
      + 2 * 3 * 4 * b_block_size
      # (H, V) shapes:
      # w tiles (1 or 2 double-buffered in_specs tiles)
      # + w_grad tile accumulator (H, V) in float32 (total_buffers * 4B)
      # + dot_general intermediate result in accumulate_w_grad (float32: 4B)
      + h_alloc * v_block_size * (w_in_bytes + w_grad_bytes)
      # (B, V) shapes:
      # explicit xw_scratch_ref buffers (1 slot when single_w_h1, else 2)
      # + 1 simultaneous float32 stack buffer during compute_s.
      + xw_scratch_slots * b_block_size * v_block_size * 4
      + precision_bytes
      # Compiler stack, descriptor, and 2D layout alignment padding (~384KB)
      + 384 * 1024
  )


_REFERENCE_LARGE_VOCAB_VMEM_BYTES: int = 64 * 1024 * 1024


def _get_vmem_limit_bytes(fraction: float = 0.90) -> int:
  return int(fraction * pltpu.get_tpu_info().vmem_capacity_bytes)


def _max_vmem_v_block(
    vmem_for_v,
    vmem_limit_bytes: int,
    num_lanes: int,
) -> int:
  """Returns the largest lane-aligned V block fitting `vmem_limit_bytes`."""
  fixed_bytes = vmem_for_v(0)
  if vmem_limit_bytes <= fixed_bytes:
    return num_lanes
  per_v_bytes = vmem_for_v(1) - fixed_bytes
  max_v = (vmem_limit_bytes - fixed_bytes) // per_v_bytes
  return max(num_lanes, (max_v // num_lanes) * num_lanes)


def _get_heuristic_config(
    b_dim: int,
    h_dim: int,
    v_dim: int,
    *,
    is_bwd: bool = False,
    dtype: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    w_dtype: jax.typing.DTypeLike | None = None,
    vmem_limit_bytes: int | None = None,
    buffer_count: tuple[int, int] | int = (2, 2),
    compute_w_grad: bool = True,
    precision: jax.lax.PrecisionLike = None,
) -> Config:
  """Calculates heuristic config based on VMEM size, dtype, and divisibility."""
  x_dtype = _effective_vmem_dtype(dtype)
  eff_w_dtype = _effective_vmem_dtype(dtype if w_dtype is None else w_dtype)
  if vmem_limit_bytes is None:
    vmem_limit_bytes = _get_vmem_limit_bytes()

  tpu_info = pltpu.get_tpu_info()
  num_lanes = tpu_info.num_lanes

  def calc_vmem_fn(b: int, h: int, v: int) -> int:
    if is_bwd:
      return _calculate_bwd_vmem_bytes(
          b,
          h,
          v,
          dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
          w_dtype=eff_w_dtype,
          buffer_count=buffer_count,
          single_w_h1=_is_single_w_h1(h_dim, h, tpu_info.generation),
          compute_w_grad=compute_w_grad,
          precision=precision,
      )
    return _calculate_fwd_vmem_bytes(
        b,
        h,
        v,
        dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
        w_dtype=eff_w_dtype,
        precision=precision,
    )

  # 1. Choose b_block_size and h_block_size.
  min_b_block_size = tpu_info.num_sublanes * num_lanes
  b_candidates = [
      b
      for b in range(
          min_b_block_size, max(min_b_block_size + 1, b_dim + 1), num_lanes
      )
      if b_dim % b == 0
  ]
  if b_candidates:
    b_block_size = b_candidates[0]
  else:
    b_block_size = min_b_block_size

  raw_h_dim_max = tpu_info.mxu_column_size * tpu_info.num_mxus
  h_dim_max = max(num_lanes, (raw_h_dim_max // num_lanes) * num_lanes)
  h_candidates = [
      h
      for h in range(num_lanes, max(num_lanes + 1, h_dim + 1), num_lanes)
      if h_dim % h == 0
  ]
  if h_candidates:
    h_block_size = min(
        h_candidates,
        key=lambda x: (
            0 if (x & (x - 1)) == 0 else 1,
            abs(x - h_dim_max),
        ),
    )
  else:
    if h_dim < h_dim_max:
      h_candidates_non_div = [
          h for h in range(num_lanes, h_dim_max + 1, num_lanes) if h >= h_dim
      ]
      if h_candidates_non_div:
        h_block_size = min(
            h_candidates_non_div,
            key=lambda x: (
                0 if (x & (x - 1)) == 0 else 1,
                x,
            ),
        )
      else:
        h_block_size = h_dim_max
    else:
      h_block_size = h_dim_max

  if is_bwd and math.ceil(h_dim / h_block_size) == 2:
    h_one_block = int(math.ceil(h_dim / num_lanes) * num_lanes)
    min_v_trial = 4 * num_lanes
    if calc_vmem_fn(b_block_size, h_one_block, min_v_trial) <= vmem_limit_bytes:
      h_block_size = h_one_block
    else:
      h_block_size = max(
          num_lanes, int(math.ceil(h_dim / 4 / num_lanes) * num_lanes)
      )

  # 3. Choose v_block_size: as large as possible to fit VMEM.
  max_v_vmem_aligned = _max_vmem_v_block(
      lambda v: calc_vmem_fn(b_block_size, h_block_size, v),
      vmem_limit_bytes,
      num_lanes,
  )
  max_v_aligned = max(
      num_lanes,
      min((v_dim // num_lanes) * num_lanes, max_v_vmem_aligned),
  )

  max_cores = tpu_info.num_cores

  def is_mc_compatible(v: int) -> bool:
    if max_cores <= 1:
      return True
    return math.ceil(v_dim / v) % max_cores == 0

  # Priority order: (1) divisor + multi-core compatible, (2) multi-core
  # compatible, (3) divisor, (4) largest lane-aligned multiple fitting VMEM.
  fitting_v = [
      v
      for v in range(max_v_aligned, num_lanes - 1, -num_lanes)
      if calc_vmem_fn(b_block_size, h_block_size, v) <= vmem_limit_bytes
  ]
  v_block_size = num_lanes
  for pred in (
      lambda v: v_dim % v == 0 and is_mc_compatible(v),
      is_mc_compatible,
      lambda v: v_dim % v == 0,
      lambda _: True,
  ):
    match = next((v for v in fitting_v if pred(v)), None)
    if match is not None:
      v_block_size = match
      break

  return Config(
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
      buffer_count=buffer_count,
  )


def get_heuristic_fwd_config(
    b_dim: int,
    h_dim: int,
    v_dim: int,
    dtype: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    vmem_limit_bytes: int | None = None,
    *,
    w_dtype: jax.typing.DTypeLike | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Config:
  """Returns heuristic config for forward pass based on VMEM size and dtype."""
  x_dtype = _effective_vmem_dtype(dtype)
  eff_w_dtype = _effective_vmem_dtype(dtype if w_dtype is None else w_dtype)
  cfg = _get_heuristic_config(
      b_dim,
      h_dim,
      v_dim,
      is_bwd=False,
      dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
      w_dtype=eff_w_dtype,
      vmem_limit_bytes=vmem_limit_bytes,
      precision=precision,
  )
  if vmem_limit_bytes is None:
    bt, ht, vt = _select_effective_fwd_blocks(
        b_dim=b_dim,
        h_dim=h_dim,
        v_dim=v_dim,
        dtype_bytes=x_dtype.itemsize,
        w_dtype_bytes=eff_w_dtype.itemsize,
        b_block_size=cfg.b_block_size,
        h_block_size=cfg.h_block_size,
        v_block_size=cfg.v_block_size,
        precision=precision,
    )
    vmem_cap = _get_vmem_limit_bytes(fraction=0.95)
    if (
        _calculate_fwd_vmem_bytes(
            bt,
            ht,
            vt,
            dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
            w_dtype=eff_w_dtype,
            precision=precision,
        )
        <= vmem_cap
    ):
      return Config(b_block_size=bt, h_block_size=ht, v_block_size=vt)
  return cfg


def get_heuristic_bwd_config(
    b_dim: int,
    h_dim: int,
    v_dim: int,
    dtype: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    vmem_limit_bytes: int | None = None,
    buffer_count: tuple[int, int] | int = (2, 2),
    *,
    w_dtype: jax.typing.DTypeLike | None = None,
    compute_w_grad: bool = True,
    precision: jax.lax.PrecisionLike = None,
) -> Config:
  """Returns heuristic config for backward pass based on VMEM size and dtype."""
  x_dtype = _effective_vmem_dtype(dtype)
  eff_w_dtype = _effective_vmem_dtype(dtype if w_dtype is None else w_dtype)
  cfg = _get_heuristic_config(
      b_dim,
      h_dim,
      v_dim,
      is_bwd=True,
      dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
      w_dtype=eff_w_dtype,
      vmem_limit_bytes=vmem_limit_bytes,
      buffer_count=buffer_count,
      compute_w_grad=compute_w_grad,
      precision=precision,
  )
  if vmem_limit_bytes is None:
    bt, ht, vt = _select_effective_bwd_blocks(
        b_dim=b_dim,
        h_dim=h_dim,
        v_dim=v_dim,
        dtype_bytes=x_dtype.itemsize,
        w_dtype_bytes=eff_w_dtype.itemsize,
        b_block_size=cfg.b_block_size,
        h_block_size=cfg.h_block_size,
        v_block_size=cfg.v_block_size,
        buffer_count=cfg.buffer_count,
        compute_w_grad=compute_w_grad,
        precision=precision,
    )
    tpu_info = pltpu.get_tpu_info()
    vmem_cap = _get_vmem_limit_bytes(fraction=0.95)
    single_w_h1 = _is_single_w_h1(h_dim, ht, tpu_info.generation)
    if (
        _calculate_bwd_vmem_bytes(
            bt,
            ht,
            vt,
            dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
            w_dtype=eff_w_dtype,
            buffer_count=buffer_count,
            single_w_h1=single_w_h1,
            compute_w_grad=compute_w_grad,
            precision=precision,
        )
        <= vmem_cap
    ):
      return Config(
          b_block_size=bt,
          h_block_size=ht,
          v_block_size=vt,
          buffer_count=buffer_count,
      )
  return cfg


def _supports_large_vocab_heuristic(
    tpu_info: pltpu.TpuInfo,
    b_dim: int,
    v_dim: int,
) -> bool:
  """Returns whether 64 MiB large-vocabulary hardware-fit tiling applies."""
  return (
      tpu_info.vmem_capacity_bytes == _REFERENCE_LARGE_VOCAB_VMEM_BYTES
      and b_dim >= 1024
      and v_dim >= 65536
      and tpu_info.num_lanes == 128
      and tpu_info.num_sublanes * tpu_info.num_lanes <= 1024
  )


def _pick_aligned_v_block(
    v_dim: int,
    max_vt: int,
    min_vt: int,
    num_lanes: int,
    max_cores: int,
) -> int:
  """Selects the largest lane-aligned V block compatible with core count."""
  vt_hi = (min(v_dim, max_vt) // num_lanes) * num_lanes
  vt_lo = max(num_lanes, (min_vt // num_lanes) * num_lanes)
  if max_cores > 1:
    for cand in range(vt_hi, vt_lo - 1, -num_lanes):
      if math.ceil(v_dim / cand) % max_cores == 0:
        return cand
  return max(num_lanes, vt_hi)


def _select_effective_fwd_blocks(
    *,
    b_dim: int,
    h_dim: int,
    v_dim: int,
    dtype_bytes: int,
    w_dtype_bytes: int | None = None,
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    precision: jax.lax.PrecisionLike = None,
) -> tuple[int, int, int]:
  """Selects VMEM-derived forward block sizes for large-vocabulary inputs."""
  tpu_info = pltpu.get_tpu_info()
  if not _supports_large_vocab_heuristic(tpu_info, b_dim, v_dim):
    return b_block_size, h_block_size, v_block_size

  num_lanes = tpu_info.num_lanes
  gen = tpu_info.generation
  max_cores = tpu_info.num_cores
  eff_w_bytes = dtype_bytes if w_dtype_bytes is None else w_dtype_bytes
  is_16bit = dtype_bytes == 2 and eff_w_bytes == 2
  x_vmem_dtype = jnp.dtype(jnp.bfloat16 if dtype_bytes == 2 else jnp.float32)
  w_vmem_dtype = jnp.dtype(jnp.bfloat16 if eff_w_bytes == 2 else jnp.float32)
  bt = 1024

  max_ht = 4096 if is_16bit else 2048
  if h_dim <= max_ht and (h_dim <= 512 or h_dim % num_lanes == 0):
    ht = pl.align_to(h_dim, num_lanes)
  else:
    multi_h_max = max_ht if (gen >= 7 and is_16bit) else 2048
    ht = next(
        (
            cand
            for cand in range(multi_h_max, num_lanes - 1, -num_lanes)
            if h_dim % cand == 0
        ),
        num_lanes,
    )
    if ht < 512 and h_dim >= 1024:
      ht = 1024

  ref_vmem = tpu_info.vmem_capacity_bytes
  vmem_vt = _max_vmem_v_block(
      lambda v: _calculate_fwd_vmem_bytes(
          bt,
          ht,
          v,
          dtype=x_vmem_dtype,  # pyrefly: ignore[bad-argument-type]
          w_dtype=w_vmem_dtype,
          precision=precision,
      ),
      int(0.88 * ref_vmem),
      num_lanes,
  )
  if ht <= 512:
    max_vt = vmem_vt
  elif gen >= 7:
    max_vt = min(vmem_vt, 2048 if (ht <= 2048 and is_16bit) else 1024)
  else:
    base_vt = 2048 if ht <= 1024 else (1024 if ht <= 2560 else 512)
    max_vt = min(vmem_vt, base_vt if is_16bit else max(512, base_vt // 2))

  split_v = (
      max_cores > 1
      and (math.ceil(b_dim / bt) % max_cores != 0)
      and (math.ceil(v_dim / max_vt) >= max_cores)
  )
  vt = _pick_aligned_v_block(
      v_dim, max_vt, 512, num_lanes, max_cores if split_v else 1
  )
  return bt, ht, vt


def _select_effective_bwd_blocks(
    *,
    b_dim: int,
    h_dim: int,
    v_dim: int,
    dtype_bytes: int,
    w_dtype_bytes: int | None = None,
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    buffer_count: tuple[int, int] | int,
    compute_w_grad: bool = True,
    precision: jax.lax.PrecisionLike = None,
) -> tuple[int, int, int]:
  """Selects VMEM-derived backward block sizes for large-vocabulary inputs."""
  tpu_info = pltpu.get_tpu_info()
  if (
      not _supports_large_vocab_heuristic(tpu_info, b_dim, v_dim)
      or buffer_count == 1
      or buffer_count == (1, 1)
  ):
    return b_block_size, h_block_size, v_block_size

  num_lanes = tpu_info.num_lanes
  max_cores = tpu_info.num_cores
  eff_w_bytes = dtype_bytes if w_dtype_bytes is None else w_dtype_bytes
  is_16bit = dtype_bytes == 2 and eff_w_bytes == 2
  x_vmem_dtype = jnp.dtype(jnp.bfloat16 if dtype_bytes == 2 else jnp.float32)
  w_vmem_dtype = jnp.dtype(jnp.bfloat16 if eff_w_bytes == 2 else jnp.float32)

  if h_dim <= 512:
    ht = pl.align_to(h_dim, num_lanes)
  else:
    ht = next(
        (c for c in (512, 256) if h_dim % c == 0 and h_dim // c != 2),
        512 if math.ceil(h_dim / 512) != 2 else h_block_size,
    )

  single_h = math.ceil(h_dim / ht) == 1
  single_w_h1 = _is_single_w_h1(h_dim, ht, tpu_info.generation)
  vmem_cap = _get_vmem_limit_bytes(fraction=0.95)
  ref_vmem = tpu_info.vmem_capacity_bytes

  def vmem_vt_for(
      bt_cand: int,
      limit_bytes: int,
      *,
      fused: bool = single_w_h1,
  ) -> int:
    return _max_vmem_v_block(
        lambda v: _calculate_bwd_vmem_bytes(
            bt_cand,
            ht,
            v,
            dtype=x_vmem_dtype,  # pyrefly: ignore[bad-argument-type]
            w_dtype=w_vmem_dtype,
            buffer_count=buffer_count,
            single_w_h1=fused,
            compute_w_grad=compute_w_grad,
            precision=precision,
        ),
        limit_bytes,
        num_lanes,
    )

  if single_h:
    b2048_cap = (1536 if ht <= 256 else 1024) + (
        num_lanes if max_cores > 1 else 0
    )
    b2048_vmem_vt = vmem_vt_for(2048, vmem_cap)
    min_b2048_vt = 1024 if is_16bit else b2048_cap
    use_b2048 = b2048_vmem_vt >= min_b2048_vt and (
        (b_dim % 2048 == 0 and (max_cores > 1 or b_dim == 2048))
        if ht <= 256
        else (b_dim > 1024 and is_16bit)
    )
    bt = 2048 if use_b2048 else 1024
    if bt == 2048:
      max_vt = min(b2048_vmem_vt, b2048_cap)
    else:
      b1024_cap = 3072 if ht <= 256 else 2048
      max_vt = min(vmem_vt_for(1024, int(0.90 * ref_vmem)), b1024_cap)
  else:
    bt = 1024 if (b_dim % 2048 != 0 and b_dim < 3 * 2048) else 2048
    tile_cap = (2048 if ht <= 256 else 1536) if bt == 1024 else 1024
    max_vt = min(vmem_vt_for(bt, int(0.95 * ref_vmem), fused=False), tile_cap)

  vt = _pick_aligned_v_block(v_dim, max_vt, 512, num_lanes, max_cores)
  return bt, ht, vt


def validate_inputs(
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
) -> None:
  """Validates the inputs to the kernels.

  Validate inputs and raise ValueError if the inputs are invalid.

  Args:
    x: The last layer output in the dimension of (B, H) where B is the batch
      dimension, and H is the hidden dimension.
    labels: The ground truth label index in the dimension of (B,).
    w: The linear projection weight matrix in the dimension of (H, V) where V is
      the dimension of the output logits aka vocabulary size.
    b_block_size: The batch block size.
    h_block_size: The hidden block size.
    v_block_size: The vocabulary block size.

  Raises:
    ValueError: If the inputs are invalid.
  """
  tpu_info = pltpu.get_tpu_info()
  num_lanes = tpu_info.num_lanes
  if b_block_size <= 0 or b_block_size % num_lanes != 0:
    raise ValueError(
        f"b_block_size must be a positive multiple of {num_lanes}, got"
        f" {b_block_size}."
    )
  if h_block_size <= 0 or h_block_size % num_lanes != 0:
    raise ValueError(
        f"h_block_size must be a positive multiple of {num_lanes}, got"
        f" {h_block_size}."
    )
  if v_block_size <= 0 or v_block_size % num_lanes != 0:
    raise ValueError(
        f"v_block_size must be a positive multiple of {num_lanes}, got"
        f" {v_block_size}."
    )

  if labels.shape[0] != x.shape[0]:
    raise ValueError(
        f"Batch dimension mismatch: labels batch dimension ({labels.shape[0]})"
        f" != x batch dimension ({x.shape[0]})."
    )

  if x.shape[-1] != w.shape[0]:
    raise ValueError(
        f"Hidden dimension mismatch: x hidden dimension ({x.shape[-1]}) !="
        f" w hidden dimension ({w.shape[0]})."
    )

  num_sublanes = tpu_info.num_sublanes
  if w.shape[0] % num_sublanes != 0:
    raise ValueError(
        f"The hidden dimension of w must be a multiple of {num_sublanes}, got"
        f" {w.shape[0]}."
    )


def _mask_rows_and_cols(
    val: jax.Array,
    *,
    mask_rows: bool | jax.Array = False,
    rem_rows: int = 0,
    mask_cols: bool | jax.Array = False,
    rem_cols: int = 0,
) -> jax.Array:
  """Zeros out-of-bounds tail rows and/or columns of a 2D array."""
  zero = jnp.zeros((), dtype=val.dtype)
  if rem_rows:
    row_idx = jax.lax.broadcasted_iota(
        jnp.int32, (val.shape[0], 1), dimension=0
    )
    val = jnp.where(mask_rows & (row_idx >= rem_rows), zero, val)
  if rem_cols:
    col_idx = jax.lax.broadcasted_iota(
        jnp.int32, (1, val.shape[1]), dimension=1
    )
    val = jnp.where(mask_cols & (col_idx >= rem_cols), zero, val)
  return val


def _is_last_block(index: jax.Array | int, num_blocks: int) -> bool | jax.Array:
  """Returns whether `index` is the final block along an axis."""
  return True if num_blocks == 1 else (index == num_blocks - 1)


def _read_masked_x(
    x_ref,
    *,
    b_index,
    h_index,
    num_b_blocks: int,
    num_h_blocks: int,
    rem_b: int,
    rem_h: int,
    num_valid_rows: jax.Array | None = None,
) -> jax.Array:
  """Reads an `x` tile and zeros out-of-bounds tail rows/columns."""
  x_val = x_ref[...]
  if num_valid_rows is not None:
    b_block_size = x_val.shape[0]
    row_idx = jax.lax.broadcasted_iota(
        jnp.int32, (b_block_size, 1), dimension=0
    )
    x_val = jnp.where(
        (b_index * b_block_size + row_idx) >= num_valid_rows,
        jnp.zeros((), dtype=x_val.dtype),
        x_val,
    )
    if rem_h:
      x_val = _mask_rows_and_cols(
          x_val,
          mask_cols=_is_last_block(h_index, num_h_blocks),
          rem_cols=rem_h,
      )
  elif rem_b or rem_h:
    x_val = _mask_rows_and_cols(
        x_val,
        mask_rows=_is_last_block(b_index, num_b_blocks),
        rem_rows=rem_b,
        mask_cols=_is_last_block(h_index, num_h_blocks),
        rem_cols=rem_h,
    )
  return x_val


def _read_masked_w(
    w_ref,
    *,
    h_index,
    v_index,
    num_h_blocks: int,
    num_v_blocks_unpadded: int,
    rem_h: int,
    rem_v: int,
) -> jax.Array:
  """Reads a `w` tile and zeros out-of-bounds tail rows/columns."""
  w_val = w_ref[...]
  if rem_h or rem_v:
    w_val = _mask_rows_and_cols(
        w_val,
        mask_rows=_is_last_block(h_index, num_h_blocks),
        rem_rows=rem_h,
        mask_cols=v_index >= num_v_blocks_unpadded - 1,
        rem_cols=rem_v,
    )
  return w_val


def _resolve_tpu_precision(
    precision: jax.lax.PrecisionLike,
) -> jax.lax.Precision:
  """Resolves a PrecisionLike to a TPU MXU precision tier."""
  # TODO: Pallas-MTPU doesn't support `DotAlgorithmPreset`.
  canon = precision_lib.canonicalize_precision(precision)
  # DotAlgorithm is a NamedTuple (a tuple subclass), so reject it before
  # unpacking a 2-tuple of Precision values.
  if isinstance(canon, jax.lax.DotAlgorithm):
    raise NotImplementedError(
        f"Precision {precision!r} is not supported by the Pallas Mosaic TPU"
        " linear softmax cross-entropy kernel."
    )
  if isinstance(canon, tuple):
    p0, p1 = canon
    if p0 != p1:
      raise NotImplementedError(
          f"Mismatched operand precisions are not supported on TPU: {canon}"
      )
    return p0
  match canon:
    case (
        jax.lax.DotAlgorithmPreset.DEFAULT
        | jax.lax.DotAlgorithmPreset.BF16_BF16_F32
    ):
      return jax.lax.Precision.DEFAULT
    case jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3:
      return jax.lax.Precision.HIGH
    case (
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
        | jax.lax.DotAlgorithmPreset.F32_F32_F32
    ):
      return jax.lax.Precision.HIGHEST
    case _:
      raise NotImplementedError(
          f"Precision {precision!r} is not supported by the Pallas Mosaic TPU"
          " linear softmax cross-entropy kernel."
      )


def _dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: jax.lax.DotDimensionNumbers,
    *,
    precision: jax.lax.Precision,
    preferred_element_type: jax.typing.DTypeLike,
) -> jax.Array:
  """Executes `jax.lax.dot_general` with Mosaic TPU precision compatibility.

  Mosaic's multi-pass contraction (`bf16x3` / `fp32`) in `LowerToLLO` requires
  both operands to be `float32`. Older JAX releases (e.g. 0.12.x) do not yet
  strip `precision` for `bf16 x bf16` matmuls or upcast mixed `bf16` operands
  in the Pallas Mosaic lowering rule, so handle both here.

  Args:
    lhs: Left-hand matrix operand.
    rhs: Right-hand matrix operand.
    dimension_numbers: Contraction and batch dimension numbers.
    precision: Resolved TPU MXU precision tier.
    preferred_element_type: Preferred accumulation/output dtype.

  Returns:
    Result of `jax.lax.dot_general`.
  """
  if precision != jax.lax.Precision.DEFAULT:
    if lhs.dtype != jnp.float32 and rhs.dtype != jnp.float32:
      precision = jax.lax.Precision.DEFAULT
    else:
      if lhs.dtype == jnp.bfloat16:
        lhs = lhs.astype(jnp.float32)
      if rhs.dtype == jnp.bfloat16:
        rhs = rhs.astype(jnp.float32)
  return jax.lax.dot_general(
      lhs,
      rhs,
      dimension_numbers=dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
  )


def _clamp_python_int_num_valid_rows(
    num_valid_rows: Integer[Array, ""] | Integer[Array, "1"] | int | None,
) -> Integer[Array, ""] | Integer[Array, "1"] | int | None:
  """Clamps wide Python ints before `@jax.jit` argument conversion."""
  if isinstance(num_valid_rows, bool):
    raise ValueError("num_valid_rows must have an integer dtype, got bool.")
  if isinstance(num_valid_rows, int):
    int32_info = jnp.iinfo(jnp.int32)
    return max(int32_info.min, min(num_valid_rows, int32_info.max))
  return num_valid_rows


def _prepare_num_valid_rows(
    num_valid_rows: Integer[Array, ""] | Integer[Array, "1"] | int | None,
) -> Integer[Array, "1"] | None:
  """Validates and normalizes `num_valid_rows` to an `int32[1]` array."""
  if num_valid_rows is None:
    return None
  int32_info = jnp.iinfo(jnp.int32)
  if isinstance(num_valid_rows, int) and not isinstance(num_valid_rows, bool):
    clamped = max(int32_info.min, min(num_valid_rows, int32_info.max))
    return jnp.array([clamped], dtype=jnp.int32)
  raw = jnp.asarray(num_valid_rows)
  if not jnp.issubdtype(raw.dtype, jnp.integer):
    raise ValueError(
        f"num_valid_rows must have an integer dtype, got {raw.dtype}."
    )
  if raw.ndim > 1 or raw.size != 1:
    raise ValueError(
        "num_valid_rows must be a scalar or shape (1,) integer array, got"
        f" shape {raw.shape}."
    )
  raw_info = jnp.iinfo(raw.dtype)
  if raw_info.max > int32_info.max:
    raw = jnp.minimum(raw, jnp.asarray(int32_info.max, dtype=raw.dtype))
  if raw_info.min < int32_info.min:
    raw = jnp.maximum(raw, jnp.asarray(int32_info.min, dtype=raw.dtype))
  return jnp.reshape(raw.astype(jnp.int32), (1,))


@jax.named_scope("calculate_xw_tiled")
def calculate_xw_tiled(
    x_ref,
    w_ref,
    xw_tiled,
    b_index,
    h_index,
    v_index,
    num_b_blocks,
    num_h_blocks,
    b_dim,
    h_dim,
    v_dim,
    preferred_element_type: jnp.dtype,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    num_valid_rows: jax.Array | None = None,
):
  """Calculates xw_tiled += x@w for forward/backward kernel common logic."""
  b_block_size, h_block_size, v_block_size = (
      x_ref.shape[0],
      x_ref.shape[1],
      w_ref.shape[1],
  )
  rem_b = b_dim % b_block_size
  rem_h = h_dim % h_block_size
  rem_v = v_dim % v_block_size
  num_v_blocks_unpadded = math.ceil(v_dim / v_block_size)

  x_val = _read_masked_x(
      x_ref,
      b_index=b_index,
      h_index=h_index,
      num_b_blocks=num_b_blocks,
      num_h_blocks=num_h_blocks,
      rem_b=rem_b,
      rem_h=rem_h,
      num_valid_rows=num_valid_rows,
  )
  w_val = _read_masked_w(
      w_ref,
      h_index=h_index,
      v_index=v_index,
      num_h_blocks=num_h_blocks,
      num_v_blocks_unpadded=num_v_blocks_unpadded,
      rem_h=rem_h,
      rem_v=rem_v,
  )

  if num_h_blocks == 1:
    xw_tiled[...] = _dot_general(
        x_val,
        w_val,
        dimension_numbers=(((1,), (0,)), ((), ())),
        precision=precision,
        preferred_element_type=preferred_element_type,
    )
  else:

    @pl.when(h_index == 0)
    def zero_xw():
      xw_tiled[...] = jnp.zeros_like(xw_tiled)

    xw_tiled[...] += _dot_general(
        x_val,
        w_val,
        dimension_numbers=(((1,), (0,)), ((), ())),
        precision=precision,
        preferred_element_type=preferred_element_type,
    )


def _bytes(tensor: jt.Array | jax.ShapeDtypeStruct) -> int:
  """Computes total bytes of a tensor or ShapeDtypeStruct."""
  return math.prod(tensor.shape) * jnp.dtype(tensor.dtype).itemsize


def linear_softmax_cross_entropy_loss_fwd_cost_estimate(
    x: Real[Array, "B H"] | jax.ShapeDtypeStruct,
    labels: Integer[Array, "B"] | jax.ShapeDtypeStruct,
    w: Real[Array, "H V"] | jax.ShapeDtypeStruct,
    out_type: Sequence[jax.ShapeDtypeStruct] | None = None,
) -> pl.CostEstimate:
  """Calculates the theoretical hardware cost estimate for the forward pass kernel.

  This provides an accurate model of computational (FLOPs), transcendental,
  and memory bandwidth (bytes accessed) costs for profilers and runtime cost
  models
  (e.g., XProf / HLO CostAnalysis).

  FLOPs Breakdown:
    1. Logit Projection Matmul (X @ W):
       - Input X: (B, H), Weight W: (H, V)
       - Standard matmul FLOPs: 2 * B * H * V (1 multiply + 1 accumulate per
       element).
    2. Online LogSumExp Accumulation (jax.nn.logsumexp across V blocks):
       - Maximum subtraction: B * V ops
       - Exponentiation: B * V ops (tracked in transcendentals)
       - Reduction sum: B * V ops
       - Logarithm of sum: B ops (tracked in transcendentals)
       - Running logaddexp combining blocks: 2 * B * V ops
       - Total elementwise reduction FLOPs: 2 * B * V.
    3. Sparse Target Loss Reduction:
       - Target extraction / one-hot subtraction: B ops
       - Total loss FLOPs: B.

    Total FLOPs = 2 * B * H * V + 2 * B * V + B.

  Transcendental Operations Breakdown:
    - Exponentiation (exp) in logsumexp across vocabulary V: B * V ops.
    - Logarithm (log) in logsumexp per batch element: B ops.
    Total Transcendentals = B * V + B.

  HBM Memory Traffic Breakdown:
    - Inputs read from HBM:
      - Activations x: B * H * sizeof(dtype_x)
      - Labels: B * sizeof(dtype_labels)
      - Weights w: H * V * sizeof(dtype_w)
    - Outputs written to HBM:
      - Loss: B * sizeof(float32) (4 bytes)
      - LSE: B * sizeof(float32) (4 bytes)
    Total Bytes Accessed = sum(input_bytes) + sum(output_bytes).

  Args:
    x: Input activation tensor or ShapeDtypeStruct with shape (B, H).
    labels: Target label tensor or ShapeDtypeStruct with shape (B,).
    w: Weight projection tensor or ShapeDtypeStruct with shape (H, V).
    out_type: Optional sequence of output ShapeDtypeStructs for loss and LSE.

  Returns:
    A `pl.CostEstimate` object containing flops, transcendentals, and
    bytes_accessed.
  """
  b_dim = x.shape[0]
  h_dim = x.shape[1]
  v_dim = w.shape[1]

  matmul_flops = 2 * b_dim * h_dim * v_dim
  reduction_flops = 2 * b_dim * v_dim + b_dim
  total_flops = matmul_flops + reduction_flops

  transcendentals = b_dim * v_dim + b_dim

  inputs = [x, labels, w]
  input_bytes = sum(_bytes(t) for t in inputs)
  if out_type is not None:
    output_bytes = sum(_bytes(t) for t in out_type)
  else:
    output_bytes = 2 * b_dim * 4

  return pl.CostEstimate(
      flops=int(total_flops),
      transcendentals=int(transcendentals),
      bytes_accessed=int(input_bytes + output_bytes),
  )


def linear_softmax_cross_entropy_loss_bwd_cost_estimate(
    dout: Real[Array, ""] | Real[Array, "B"] | jax.ShapeDtypeStruct,
    x: Real[Array, "B H"] | jax.ShapeDtypeStruct,
    labels: Integer[Array, "B"] | jax.ShapeDtypeStruct,
    w: Real[Array, "H V"] | jax.ShapeDtypeStruct,
    lse: Real[Array, "B"] | jax.ShapeDtypeStruct,
    out_type: Sequence[jax.ShapeDtypeStruct] | None = None,
    compute_w_grad: bool = True,
) -> pl.CostEstimate:
  """Calculates the theoretical hardware cost estimate for the backward pass kernel.

  This accounts for forward logit recomputation, dense softmax derivative
  computation
  with in-kernel target subtraction, and backward matrix multiplications for
  activation
  and weight gradients.

  FLOPs Breakdown:
    1. Forward Logit Recomputation (X @ W):
       - Input X: (B, H), Weight W: (H, V)
       - Matmul FLOPs: 2 * B * H * V.
    2. Dense Softmax Probability & Target Subtraction (compute_s):
       - Subtract LSE from logits: (XW - LSE): B * V ops
       - Exponentiation: exp(XW - LSE): B * V ops (tracked in transcendentals)
       - In-kernel target subtraction and gradient scaling:
         S = (prob - 1.0) * dout for target, prob * dout for non-targets: 2 * B
         * V ops.
       - Total elementwise FLOPs: 3 * B * V.
    3. Weight Gradient Matrix Multiplication (W_grad = X^T @ S):
       - Transposed activations X^T: (H, B), Softmax derivatives S: (B, V)
       - Output W_grad: (H, V)
       - Matmul FLOPs: 2 * B * H * V (omitted when compute_w_grad is False).
    4. Activation Gradient Matrix Multiplication (X_grad = S @ W^T):
       - Softmax derivatives S: (B, V), Transposed weights W^T: (V, H)
       - Output X_grad: (B, H)
       - Matmul FLOPs: 2 * B * H * V.

    Total FLOPs = (6 if compute_w_grad else 4) * B * H * V + 3 * B * V.

  Transcendental Operations Breakdown:
    - Exponentiation (exp) in softmax probabilities: B * V ops.
    Total Transcendentals = B * V.

  HBM Memory Traffic Breakdown:
    - Inputs read from HBM:
      - Upstream gradient dout: dout.size * sizeof(dtype_dout)
      - Activations x: B * H * sizeof(dtype_x)
      - Labels: B * sizeof(dtype_labels)
      - Weights w: H * V * sizeof(dtype_w)
      - Forward LSE: B * sizeof(dtype_lse)
    - Outputs written to HBM:
      - Activation gradients x_grad: (num_cores * B_aligned * H_aligned) or (B *
      H) * 4 bytes
      - Weight gradients w_grad: (H_aligned * V_aligned) * 4 bytes (omitted
      when compute_w_grad is False)
    Total Bytes Accessed = sum(input_bytes) + sum(output_bytes).

  Args:
    dout: Upstream gradient tensor or ShapeDtypeStruct.
    x: Input activation tensor or ShapeDtypeStruct with shape (B, H).
    labels: Target label tensor or ShapeDtypeStruct with shape (B,).
    w: Weight projection tensor or ShapeDtypeStruct with shape (H, V).
    lse: Forward log-sum-exp tensor or ShapeDtypeStruct with shape (B,).
    out_type: Optional sequence of output ShapeDtypeStructs for x_grad and
      w_grad.
    compute_w_grad: Whether weight gradients are computed.

  Returns:
    A `pl.CostEstimate` object containing flops, transcendentals, and
    bytes_accessed.
  """
  b_dim = x.shape[0]
  h_dim = x.shape[1]
  v_dim = w.shape[1]

  matmul_flops = (3 if compute_w_grad else 2) * (2 * b_dim * h_dim * v_dim)
  softmax_flops = 3 * b_dim * v_dim
  total_flops = matmul_flops + softmax_flops

  transcendentals = b_dim * v_dim

  inputs = [dout, x, labels, w, lse]
  input_bytes = sum(_bytes(t) for t in inputs)
  if out_type is not None:
    output_bytes = sum(_bytes(t) for t in out_type)
  else:
    output_bytes = (
        b_dim * h_dim + (h_dim * v_dim if compute_w_grad else 0)
    ) * 4

  return pl.CostEstimate(
      flops=int(total_flops),
      transcendentals=int(transcendentals),
      bytes_accessed=int(input_bytes + output_bytes),
  )


def linear_softmax_cross_entropy_loss_forward_pallas_kernel(
    x,
    labels,
    w,
    *,
    reduction: Literal["sum", "mean", "none"],
    h_dim: int,
    v_dim: int,
    preferred_element_type: jnp.dtype,
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: Integer[Array, "1"] | None = None,
) -> tuple[Real[Scalar, ""] | Real[Array, "B"], Real[Array, "B"]]:
  """Pallas kernel for the forward pass of Linear Softmax Cross-Entropy Loss.

  This kernel uses a block-wise algorithm on all B, H and V dimensions. The B
  and H dimensions can be accumulated linearly. The accumulation
  on V dimension is using the log linearity of log-sum-exp and log-softmax.
  The kernel will return both loss and additionally the log-sum-exp for the
  backward pass. However the x@w won't be returned to avoid additional buffer so
  backward pass
  will need to re-compute x@w. Overall, this kernel will keep all the
  intermediate buffers in VMEM without logits HBM materialization.

  Args:
    x: Input activations `x` (b_dim, h_dim).
    labels: One-hot encoded labels (b_dim, v_dim).
    w: LM Head projection weights `w` (h_dim, v_dim).
    reduction: The reduction method ("sum", "mean" or "none") for the loss
      accumulation.
    h_dim: Hidden dimension size.
    v_dim: Vocabulary dimension size.
    preferred_element_type: Preferred element type for computation.
    b_block_size: Block size for batch dimension.
    h_block_size: Block size for hidden dimension.
    v_block_size: Block size for vocabulary dimension.
    precision: Precision used for matrix multiplications. If `None`, uses
      `jax.config.jax_default_matmul_precision` if set, or
      `jax.lax.Precision.DEFAULT` otherwise.
    num_valid_rows: Optional runtime `int32[1]` array. Rows at index `>=
      num_valid_rows` are masked to zero and trailing row blocks starting at or
      past `num_valid_rows` are skipped via a dynamic pipeline grid.

  Returns:
    A tuple of (loss, lse).
  """
  has_nv = num_valid_rows is not None
  tpu_precision = _resolve_tpu_precision(precision)
  prec_suffix = (
      ""
      if tpu_precision == jax.lax.Precision.DEFAULT
      else f"_{tpu_precision.name.lower()}"
  )
  nv_suffix = "_nv" if has_nv else ""
  b_dim = x.shape[0]
  num_b_blocks = math.ceil(b_dim / b_block_size)
  num_h_blocks = math.ceil(h_dim / h_block_size)
  num_v_blocks = math.ceil(v_dim / v_block_size)
  max_cores = pltpu.get_tpu_info().num_cores
  split_v_across_cores = (
      max_cores > 1
      and (num_b_blocks % max_cores != 0)
      and (num_v_blocks >= max_cores)
  )
  num_v_blocks_padded = (
      int(math.ceil(num_v_blocks / max_cores) * max_cores)
      if split_v_across_cores
      else num_v_blocks
  )
  num_v_blocks_per_core = (
      num_v_blocks_padded // max_cores if split_v_across_cores else num_v_blocks
  )

  logical_out_type = [
      jax.ShapeDtypeStruct(shape=(b_dim,), dtype=jnp.float32),
      jax.ShapeDtypeStruct(shape=(b_dim,), dtype=jnp.float32),
  ]
  if split_v_across_cores:
    kernel_out_type = [
        jax.ShapeDtypeStruct(shape=(max_cores, b_dim), dtype=jnp.float32),
        jax.ShapeDtypeStruct(shape=(max_cores, b_dim), dtype=jnp.float32),
    ]
  else:
    kernel_out_type = logical_out_type
  get_b_ds = lambda i: pl.ds(
      i * b_block_size, jnp.minimum(b_block_size, b_dim - i * b_block_size)
  )

  cost_estimate = linear_softmax_cross_entropy_loss_fwd_cost_estimate(
      x=x,
      labels=labels,
      w=w,
      out_type=logical_out_type,
  )

  @pl.kernel(
      out_type=kernel_out_type,
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=max_cores),
      scratch_types=(
          pltpu.VMEM((b_block_size, v_block_size), dtype=jnp.float32),
      ),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=_get_vmem_limit_bytes(fraction=0.95),
          disable_bounds_checks=True,
      ),
      cost_estimate=cost_estimate,
      name=(
          f"lce_fwd_bt_{b_block_size}_ht_{h_block_size}_vt_{v_block_size}"
          f"{prec_suffix}{nv_suffix}"
      ),
  )
  def fwd_kernel(
      x_hbm_ref,
      labels_hbm_ref,
      w_hbm_ref,
      *rest_refs,
  ):
    c_index = jax.lax.axis_index("core") if split_v_across_cores else 0
    if has_nv:
      nv_smem_ref, loss_hbm_ref, lse_hbm_ref, xw_tiled_ref = rest_refs
      nv = jnp.minimum(
          jnp.maximum(nv_smem_ref[0], jnp.int32(0)), jnp.int32(b_dim)
      )
      num_active_b_blocks = (nv + jnp.int32(b_block_size - 1)) // jnp.int32(
          b_block_size
      )
    else:
      loss_hbm_ref, lse_hbm_ref, xw_tiled_ref = rest_refs
      nv = None
      num_active_b_blocks = num_b_blocks

    def fwd_pipeline(
        step,
        x_ref,
        labels_ref,
        w_ref,
        loss_ref,
        lse_ref,
        xw_tiled,
    ):
      b_index, v_step, h_index = step.index
      v_index = (
          c_index * num_v_blocks_per_core + v_step
          if split_v_across_cores
          else v_step
      )

      @pl.when(jnp.logical_and(v_step == 0, h_index == 0))
      @jax.named_scope("init_lse")
      def init_lse():
        lse_ref[...] = jnp.full_like(lse_ref, -jnp.inf)
        loss_ref[...] = jnp.zeros_like(loss_ref)

      def run_active_v_step():
        calculate_xw_tiled(
            x_ref,
            w_ref,
            xw_tiled,
            b_index=b_index,
            h_index=h_index,
            v_index=v_index,
            num_b_blocks=num_b_blocks,
            num_h_blocks=num_h_blocks,
            b_dim=b_dim,
            h_dim=h_dim,
            v_dim=v_dim,
            preferred_element_type=preferred_element_type,
            precision=tpu_precision,
            num_valid_rows=nv,
        )

        @pl.when(h_index == num_h_blocks - 1)
        @jax.named_scope("accumulate_loss")
        def accumulate_loss():
          rem_b = b_dim % b_block_size
          rem_v = v_dim % v_block_size
          labels_raw = labels_ref[...]
          if rem_v:
            labels_raw = jnp.where(labels_raw < v_dim, labels_raw, -1)
          labels_adjusted = labels_raw - v_index * v_block_size
          oob_b = False
          if nv is not None:
            oob_b = (
                b_index * b_block_size
                + jax.lax.broadcasted_iota(
                    jnp.int32, (b_block_size,), dimension=0
                )
            ) >= nv
            labels_adjusted = jnp.where(oob_b, -1, labels_adjusted)
          elif rem_b:
            is_b_last = _is_last_block(b_index, num_b_blocks)
            oob_b = is_b_last & (
                jax.lax.broadcasted_iota(
                    jnp.int32, (b_block_size,), dimension=0
                )
                >= rem_b
            )
            labels_adjusted = jnp.where(oob_b, -1, labels_adjusted)

          col_idx = jax.lax.broadcasted_iota(
              jnp.int32, (1, v_block_size), dimension=1
          )
          xw_val = xw_tiled[...]
          tgt_sum = jnp.sum(
              jnp.where(col_idx == labels_adjusted[:, None], xw_val, 0.0),
              axis=-1,
          )
          if rem_v:
            is_v_last = _is_last_block(v_index, num_v_blocks)
            xw_val = jnp.where(is_v_last & (col_idx >= rem_v), -jnp.inf, xw_val)

          m_2d = jnp.max(xw_val, axis=-1, keepdims=True)
          m_safe_2d = jnp.where(jnp.isfinite(m_2d), m_2d, 0.0)
          sum_exp2 = jnp.sum(jnp.exp2((xw_val - m_safe_2d) * _LOG2E), axis=-1)
          lse_block = m_safe_2d[:, 0] + jnp.log2(sum_exp2) * _LN2

          if nv is not None or rem_b:
            lse_block = jnp.where(oob_b, -jnp.inf, lse_block)

          loss_ref[...] -= tgt_sum
          lse_prev = lse_ref[...]
          lse_max = jnp.maximum(lse_prev, lse_block)
          lse_max_safe = jnp.where(jnp.isfinite(lse_max), lse_max, 0.0)
          lse_ref[...] = (
              lse_max_safe
              + jnp.log2(
                  jnp.exp2((lse_prev - lse_max_safe) * _LOG2E)
                  + jnp.exp2((lse_block - lse_max_safe) * _LOG2E)
              )
              * _LN2
          )

      if num_v_blocks_padded > num_v_blocks:

        @pl.when(v_index < num_v_blocks)
        def run_unpadded_v():
          run_active_v_step()

      else:
        run_active_v_step()

      def perform_loss_reduction():
        loss_val = loss_ref[...] + lse_ref[...]
        if nv is not None:
          row_idx = jax.lax.broadcasted_iota(
              jnp.int32, loss_val.shape, dimension=0
          )
          valid = (b_index * b_block_size + row_idx) < nv
          loss_ref[...] = jnp.where(valid, loss_val, 0.0)
          lse_ref[...] = jnp.where(valid, lse_ref[...], 0.0)
        else:
          loss_ref[...] = loss_val

      if not split_v_across_cores:
        pl.when(
            jnp.logical_and(
                v_index == num_v_blocks - 1, h_index == num_h_blocks - 1
            )
        )(perform_loss_reduction)

    get_h_ds = lambda k: pl.ds(
        k * h_block_size, jnp.minimum(h_block_size, h_dim - k * h_block_size)
    )

    def get_v_ds(j):
      j_clamped = (
          jnp.minimum(j, num_v_blocks - 1)
          if num_v_blocks_padded > num_v_blocks
          else j
      )
      return pl.ds(
          j_clamped * v_block_size,
          jnp.minimum(v_block_size, v_dim - j_clamped * v_block_size),
      )

    if split_v_across_cores:
      loss_out_spec = pl.BlockSpec(
          (None, pl.BoundedSlice(b_block_size)),
          lambda i, j, k: (c_index, get_b_ds(i)),
          memory_space=pltpu.VMEM,
      )
      lse_out_spec = pl.BlockSpec(
          (None, pl.BoundedSlice(b_block_size)),
          lambda i, j, k: (c_index, get_b_ds(i)),
          memory_space=pltpu.VMEM,
      )
      w_in_spec = pl.BlockSpec(
          (pl.BoundedSlice(h_block_size), pl.BoundedSlice(v_block_size)),
          lambda i, j, k: (
              get_h_ds(k),
              get_v_ds(c_index * num_v_blocks_per_core + j),
          ),
          memory_space=pltpu.VMEM,
      )
    else:
      loss_out_spec = pl.BlockSpec(
          (pl.BoundedSlice(b_block_size),),
          lambda i, j, k: (get_b_ds(i),),
          memory_space=pltpu.VMEM,
      )
      lse_out_spec = pl.BlockSpec(
          (pl.BoundedSlice(b_block_size),),
          lambda i, j, k: (get_b_ds(i),),
          memory_space=pltpu.VMEM,
      )
      w_in_spec = pl.BlockSpec(
          (pl.BoundedSlice(h_block_size), pl.BoundedSlice(v_block_size)),
          lambda i, j, k: (get_h_ds(k), get_v_ds(j)),
          memory_space=pltpu.VMEM,
      )

    pltpu.emit_pipeline(
        fwd_pipeline,
        grid=(num_active_b_blocks, num_v_blocks_per_core, num_h_blocks),
        in_specs=[
            pl.BlockSpec(
                (pl.BoundedSlice(b_block_size), pl.BoundedSlice(h_block_size)),
                lambda i, j, k: (get_b_ds(i), get_h_ds(k)),
                memory_space=pltpu.VMEM,
            ),
            pl.BlockSpec(
                (pl.BoundedSlice(b_block_size),),
                lambda i, j, k: (get_b_ds(i),),
                memory_space=pltpu.VMEM,
            ),
            w_in_spec,
        ],
        out_specs=[
            loss_out_spec,
            lse_out_spec,
        ],
        core_axis_name=None if split_v_across_cores else "core",
        dimension_semantics=(
            pltpu.PARALLEL,
            pltpu.ARBITRARY,
            pltpu.ARBITRARY,
        ),
        _explicit_indices=True,
    )(
        x_hbm_ref,
        labels_hbm_ref,
        w_hbm_ref,
        loss_hbm_ref,
        lse_hbm_ref,
        scratches=(xw_tiled_ref,),
    )

    if has_nv:
      num_skipped_b_blocks = jnp.int32(num_b_blocks) - num_active_b_blocks

      def zero_tail_pipeline(step, loss_ref, lse_ref):
        del step
        loss_ref[...] = jnp.zeros_like(loss_ref)
        lse_ref[...] = jnp.zeros_like(lse_ref)

      if split_v_across_cores:
        zero_tail_spec = pl.BlockSpec(
            (None, pl.BoundedSlice(b_block_size)),
            lambda i: (
                c_index,
                get_b_ds(
                    jnp.minimum(num_active_b_blocks + i, num_b_blocks - 1)
                ),
            ),
            memory_space=pltpu.VMEM,
        )
      else:
        zero_tail_spec = pl.BlockSpec(
            (pl.BoundedSlice(b_block_size),),
            lambda i: (
                get_b_ds(
                    jnp.minimum(num_active_b_blocks + i, num_b_blocks - 1)
                ),
            ),
            memory_space=pltpu.VMEM,
        )
      pltpu.emit_pipeline(
          zero_tail_pipeline,
          grid=(num_skipped_b_blocks,),
          out_specs=[zero_tail_spec, zero_tail_spec],
          core_axis_name=None if split_v_across_cores else "core",
          dimension_semantics=(pltpu.PARALLEL,),
          _explicit_indices=True,
      )(loss_hbm_ref, lse_hbm_ref)

  if num_valid_rows is not None:
    nv_kernel_args = (
        pltpu.with_memory_space_constraint(
            num_valid_rows, memory_space=pltpu.SMEM
        ),
    )
  else:
    nv_kernel_args = ()
  if split_v_across_cores:
    # pylint: disable-next=unpacking-non-sequence
    neg_tgt_per_core, lse_per_core = fwd_kernel(x, labels, w, *nv_kernel_args)
    lse = jax.scipy.special.logsumexp(lse_per_core, axis=0)
    loss = jnp.sum(neg_tgt_per_core, axis=0) + lse
    if num_valid_rows is not None:
      nv_clamped = jnp.clip(num_valid_rows[0], jnp.int32(0), jnp.int32(b_dim))
      valid_b = jnp.arange(b_dim, dtype=jnp.int32) < nv_clamped
      lse = jnp.where(valid_b, lse, jnp.float32(0.0))
      loss = jnp.where(valid_b, loss, jnp.float32(0.0))
  else:
    # pylint: disable-next=unpacking-non-sequence
    loss, lse = fwd_kernel(x, labels, w, *nv_kernel_args)
  if reduction == "sum":
    return jnp.sum(loss), lse
  elif reduction == "mean":
    if num_valid_rows is not None:
      nv = jnp.clip(num_valid_rows[0], jnp.int32(0), jnp.int32(b_dim))
      return (
          jnp.where(
              nv > 0,
              jnp.sum(loss) / jnp.maximum(nv, 1).astype(loss.dtype),
              jnp.array(0.0, dtype=loss.dtype),
          ),
          lse,
      )
    return jnp.mean(loss), lse
  else:
    return loss, lse


@partial(
    jax.jit,
    static_argnames=[
        "b_block_size",
        "h_block_size",
        "v_block_size",
        "reduction",
        "preferred_element_type",
        "precision",
    ],
)
def _linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu_jit(
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    b_block_size: int = 1024,
    h_block_size: int = 512,
    v_block_size: int = 2048,
    reduction: Literal["sum", "mean", "none"] = "sum",
    preferred_element_type: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
) -> tuple[Real[Scalar, ""] | Real[Array, "B"], Real[Array, "B"]]:
  """Jitted Pallas Mosaic TPU forward implementation."""
  validate_inputs(
      x,
      labels,
      w,
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
  )
  num_valid_rows_arr = _prepare_num_valid_rows(num_valid_rows)

  if x.dtype == jnp.float16:
    x = x.astype(preferred_element_type)
  if w.dtype == jnp.float16:
    w = w.astype(preferred_element_type)

  _, h_dim = x.shape
  v_dim = w.shape[1]

  # Constrain the memory spaces for x, labels, and w to prevent OOB accesses
  # that occur when the memory spaces is placed in VMEM.
  x = pltpu.with_memory_space_constraint(x, memory_space=pltpu.HBM)
  labels = pltpu.with_memory_space_constraint(labels, memory_space=pltpu.HBM)
  w = pltpu.with_memory_space_constraint(w, memory_space=pltpu.HBM)

  # Forward
  loss, lse = linear_softmax_cross_entropy_loss_forward_pallas_kernel(
      x,
      labels,
      w,
      reduction=reduction,
      h_dim=h_dim,
      v_dim=v_dim,
      preferred_element_type=preferred_element_type,
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
      precision=precision,
      num_valid_rows=num_valid_rows_arr,
  )
  return loss, lse


def linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu(
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    b_block_size: int = 1024,
    h_block_size: int = 512,
    v_block_size: int = 2048,
    reduction: Literal["sum", "mean", "none"] = "sum",
    preferred_element_type: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
) -> tuple[Real[Scalar, ""] | Real[Array, "B"], Real[Array, "B"]]:
  """The pallas kernel implementation of linear softmax cross-entropy loss.

  This implementation is chunking the x, labels and w in all B, H and V
  dimensions so it can fit in the TPU VMEM, resulting in almost 0 additional
  buffer overhead. The V dimension chunking is non-linear so this kernel uses
  online softmax algorithm to chunk.

  Args:
    x: The last layer output in the dimension of (B, H) where B is the batch and
      H is the hidden dimension.
    labels: The ground truth labels index in the dimension of (B,)
    w: The linear projection weight matrix in the dimension of (H, V) where V is
      the dimension of the output logits aka vocabulary size.
    b_block_size: The batch block size.
    h_block_size: The hidden block size.
    v_block_size: The vocabulary block size.
    reduction: The reduction method ("sum", "mean" or "none") for the loss
      accumulation.
    preferred_element_type: Preferred element type for computation.
    precision: Precision used for matrix multiplications. If `None`, uses
      `jax.config.jax_default_matmul_precision` if set, or
      `jax.lax.Precision.DEFAULT` otherwise.
    num_valid_rows: Optional runtime integer scalar (or shape `(1,)` array)
      giving the count of valid leading rows in `[0, num_valid_rows)`. Changing
      its value does not recompile. Trailing row blocks starting at or past
      `num_valid_rows` are skipped inside the kernel, padded rows receive exact
      zeros for `loss` and `lse`, and `reduction="mean"` averages over
      `num_valid_rows` (returning `0.0` when `num_valid_rows <= 0`). `None` or a
      value `>= B` produces the full result.

  Returns:
    The loss in scalar and the log-sum-exp of the used for backward pass.

  Raises:
    ValueError: If the invalid configuration is provided.
  """
  return _linear_softmax_cross_entropy_loss_fwd_pallas_mosaic_tpu_jit(
      x,
      labels,
      w,
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
      reduction=reduction,
      preferred_element_type=preferred_element_type,
      precision=precision,
      num_valid_rows=_clamp_python_int_num_valid_rows(num_valid_rows),
  )


@overload
def linear_softmax_cross_entropy_loss_backward_pallas_kernel(
    dout: Real[Array, "B"] | Real[Array, "1"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    lse: Real[Array, "B"],
    *,
    b_dim: int,
    h_dim: int,
    v_dim: int,
    preferred_element_type: jnp.dtype,
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    buffer_count: tuple[int, int] | int = ...,
    dout_is_scalar: bool = ...,
    compute_w_grad: Literal[True] = ...,
    precision: jax.lax.PrecisionLike = ...,
    num_valid_rows: Integer[Array, "1"] | None = ...,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]]:
  ...


@overload
def linear_softmax_cross_entropy_loss_backward_pallas_kernel(
    dout: Real[Array, "B"] | Real[Array, "1"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    lse: Real[Array, "B"],
    *,
    b_dim: int,
    h_dim: int,
    v_dim: int,
    preferred_element_type: jnp.dtype,
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    buffer_count: tuple[int, int] | int = ...,
    dout_is_scalar: bool = ...,
    compute_w_grad: Literal[False],
    precision: jax.lax.PrecisionLike = ...,
    num_valid_rows: Integer[Array, "1"] | None = ...,
) -> Real[Array, "B H"]:
  ...


@overload
def linear_softmax_cross_entropy_loss_backward_pallas_kernel(
    dout: Real[Array, "B"] | Real[Array, "1"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    lse: Real[Array, "B"],
    *,
    b_dim: int,
    h_dim: int,
    v_dim: int,
    preferred_element_type: jnp.dtype,
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    buffer_count: tuple[int, int] | int = ...,
    dout_is_scalar: bool = ...,
    compute_w_grad: bool = ...,
    precision: jax.lax.PrecisionLike = ...,
    num_valid_rows: Integer[Array, "1"] | None = ...,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]] | Real[Array, "B H"]:
  ...


def linear_softmax_cross_entropy_loss_backward_pallas_kernel(
    dout: Real[Array, "B"] | Real[Array, "1"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    lse: Real[Array, "B"],
    *,
    b_dim: int,
    h_dim: int,
    v_dim: int,
    preferred_element_type: jnp.dtype,
    b_block_size: int,
    h_block_size: int,
    v_block_size: int,
    buffer_count: tuple[int, int] | int = (2, 2),
    dout_is_scalar: bool = False,
    compute_w_grad: bool = True,
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: Integer[Array, "1"] | None = None,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]] | Real[Array, "B H"]:
  """Pallas kernel for the backward pass of Linear Softmax Cross-Entropy Loss.

  Args:
    dout: Gradient of the loss, shape (b_dim,) in HBM or (1,) in SMEM.
    x: Input activations `x` (b_dim, h_dim).
    labels: Ground truth labels (b_dim,).
    w: LM Head projection weights `w` (h_dim, v_dim).
    lse: Log-sum-exp accumulator per batch item (b_dim,).
    b_dim: Batch dimension size.
    h_dim: Hidden dimension size.
    v_dim: Vocabulary dimension size.
    preferred_element_type: Preferred element type for computation.
    b_block_size: Block size for batch dimension.
    h_block_size: Block size for hidden dimension.
    v_block_size: Block size for vocabulary dimension.
    buffer_count: The buffer count configuration for input/output buffering.
    dout_is_scalar: Whether `dout` is a `(1,)` scalar tensor in SMEM.
    compute_w_grad: When False, omit the `w_grad` output, skip `x^T @ s` and its
      HBM traffic, and return `x_grad` alone.
    precision: Precision used for matrix multiplications. If `None`, uses
      `jax.config.jax_default_matmul_precision` if set, or
      `jax.lax.Precision.DEFAULT` otherwise.
    num_valid_rows: Optional runtime `int32[1]` array. Trailing row blocks
      starting at or past `num_valid_rows` are skipped via a dynamic pipeline
      grid; rows `>= num_valid_rows` receive exact zero `x_grad` and contribute
      zero to `w_grad`.

  Returns:
    A tuple of `(x_grad, w_grad)`, or `x_grad` when `compute_w_grad` is False.
  """
  has_nv = num_valid_rows is not None
  tpu_precision = _resolve_tpu_precision(precision)
  prec_suffix = (
      ""
      if tpu_precision == jax.lax.Precision.DEFAULT
      else f"_{tpu_precision.name.lower()}"
  )
  nv_suffix = "_nv" if has_nv else ""
  num_b_blocks = math.ceil(b_dim / b_block_size)
  num_h_blocks = math.ceil(h_dim / h_block_size)
  num_v_blocks_unpadded = math.ceil(v_dim / v_block_size)
  num_v_blocks = num_v_blocks_unpadded
  max_cores = pltpu.get_tpu_info().num_cores
  if max_cores > 1:
    if num_v_blocks % max_cores != 0:
      num_v_blocks = int(math.ceil(num_v_blocks / max_cores) * max_cores)
    num_cores = max_cores
  else:
    num_cores = 1
  num_v_blocks_per_core = num_v_blocks // num_cores
  single_w_h1 = _is_single_w_h1(
      h_dim, h_block_size, pltpu.get_tpu_info().generation
  )
  num_v_steps = (
      num_v_blocks_per_core if single_w_h1 else (num_v_blocks_per_core + 1)
  )
  use_exact_w_grad = num_v_blocks == num_v_blocks_unpadded

  out_type = [
      jax.ShapeDtypeStruct((num_cores, b_dim, h_dim), dtype=jnp.float32),
  ]
  if compute_w_grad:
    out_type.append(
        jax.ShapeDtypeStruct(
            (
                h_dim,
                v_dim if use_exact_w_grad else num_v_blocks * v_block_size,
            ),
            dtype=jnp.float32,
        )
    )
  cost_dout = (
      jax.ShapeDtypeStruct((b_dim,), dtype=dout.dtype)
      if dout_is_scalar
      else dout
  )
  cost_out_type = [out_type[0]]
  if compute_w_grad:
    cost_out_type.append(
        jax.ShapeDtypeStruct(
            (h_dim, num_v_blocks * v_block_size), dtype=jnp.float32
        )
    )
  cost_estimate = linear_softmax_cross_entropy_loss_bwd_cost_estimate(
      dout=cost_dout,
      x=x,
      labels=labels,
      w=w,
      lse=lse,
      out_type=cost_out_type,
      compute_w_grad=compute_w_grad,
  )

  @pl.kernel(
      out_type=out_type,
      mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=num_cores),
      scratch_types=(
          pltpu.VMEM(
              (1 if single_w_h1 else 2, b_block_size, v_block_size),
              dtype=jnp.float32,
          ),
      ),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=_get_vmem_limit_bytes(fraction=0.95),
          disable_bounds_checks=True,
      ),
      cost_estimate=cost_estimate,
      name=(
          f"lce_bwd{'' if compute_w_grad else '_dx'}_bt_{b_block_size}"
          f"_ht_{h_block_size}_vt_{v_block_size}_cores_{num_cores}"
          f"{prec_suffix}{nv_suffix}"
      ),
  )
  def bwd_kernel(
      dout_hbm_ref,
      x_hbm_ref,
      labels_hbm_ref,
      w_hbm_ref,
      lse_hbm_ref,
      *rest_refs,
  ):
    if has_nv:
      nv_smem_ref, x_grad_hbm_ref, *tail_refs = rest_refs
      nv = jnp.minimum(
          jnp.maximum(nv_smem_ref[0], jnp.int32(0)), jnp.int32(b_dim)
      )
      num_active_b_blocks = (nv + jnp.int32(b_block_size - 1)) // jnp.int32(
          b_block_size
      )
    else:
      x_grad_hbm_ref, *tail_refs = rest_refs
      nv = None
      num_active_b_blocks = num_b_blocks
    if compute_w_grad:
      w_grad_hbm_ref, xw_scratch_ref = tail_refs
      w_grad_hbm_refs = (w_grad_hbm_ref,)
    else:
      (xw_scratch_ref,) = tail_refs
      w_grad_hbm_refs = ()
    c_index = jax.lax.axis_index("core")
    grid = (
        num_active_b_blocks,
        num_v_steps,
        num_h_blocks,
    )
    get_b_ds = lambda i: pl.ds(
        i * b_block_size, jnp.minimum(b_block_size, b_dim - i * b_block_size)
    )
    get_h_ds = lambda k: pl.ds(
        k * h_block_size, jnp.minimum(h_block_size, h_dim - k * h_block_size)
    )

    def get_v_ds_w(j: jax.Array | int) -> pl.Slice:
      j_clamped = jnp.minimum(j, num_v_blocks_unpadded - 1)
      return pl.ds(
          j_clamped * v_block_size,
          jnp.minimum(v_block_size, v_dim - j_clamped * v_block_size),
      )

    def get_v_ds_w_grad(j: jax.Array | int) -> pl.Slice:
      if use_exact_w_grad:
        return get_v_ds_w(j)
      return pl.ds(j * v_block_size, v_block_size)

    def get_w_v_h_index(j: jax.Array | int, k: jax.Array | int):
      if num_h_blocks == 1:
        return k
      return jnp.where(j < num_v_blocks_per_core, k, num_h_blocks - 1)

    core_in_specs = [
        pl.BlockSpec(
            (pl.BoundedSlice(b_block_size), pl.BoundedSlice(h_block_size)),
            lambda i, j, k: (get_b_ds(i), get_h_ds(k)),
            memory_space=pltpu.VMEM,
        ),
        pl.BlockSpec(
            (pl.BoundedSlice(b_block_size),),
            lambda i, j, k: (get_b_ds(i),),
            memory_space=pltpu.VMEM,
        ),
        pl.BlockSpec(
            (pl.BoundedSlice(h_block_size), pl.BoundedSlice(v_block_size)),
            lambda i, j, k: (
                get_h_ds(get_w_v_h_index(j, k)),
                get_v_ds_w(
                    c_index * num_v_blocks_per_core
                    + jnp.minimum(j, num_v_blocks_per_core - 1),
                ),
            ),
            memory_space=pltpu.VMEM,
        ),
    ]
    if not single_w_h1:
      core_in_specs.append(
          pl.BlockSpec(
              (
                  pl.BoundedSlice(h_block_size),
                  pl.BoundedSlice(v_block_size),
              ),
              lambda i, j, k: (
                  get_h_ds(k),
                  get_v_ds_w(
                      c_index * num_v_blocks_per_core + jnp.maximum(0, j - 1),
                  ),
              ),
              memory_space=pltpu.VMEM,
          )
      )
    core_in_specs.append(
        pl.BlockSpec(
            (pl.BoundedSlice(b_block_size),),
            lambda i, j, k: (get_b_ds(i),),
            memory_space=pltpu.VMEM,
        )
    )
    if dout_is_scalar:
      in_specs = core_in_specs
    else:
      in_specs = [
          pl.BlockSpec(
              (pl.BoundedSlice(b_block_size),),
              lambda i, j, k: (get_b_ds(i),),
              memory_space=pltpu.VMEM,
          ),
          *core_in_specs,
      ]

    out_specs = [
        pl.BlockSpec(
            (
                None,
                pl.BoundedSlice(b_block_size),
                pl.BoundedSlice(h_block_size),
            ),
            lambda i, j, k: (c_index, get_b_ds(i), get_h_ds(k)),
            memory_space=pltpu.VMEM,
        ),
    ]
    if compute_w_grad:
      out_specs.append(
          pl.BlockSpec(
              (pl.BoundedSlice(h_block_size), pl.BoundedSlice(v_block_size)),
              lambda i, j, k: (
                  get_h_ds(k),
                  get_v_ds_w_grad(
                      c_index * num_v_blocks_per_core
                      + (j if single_w_h1 else jnp.maximum(0, j - 1))
                  ),
              ),
              memory_space=pltpu.VMEM,
          )
      )
    out_only_buf_count = (
        buffer_count if isinstance(buffer_count, int) else buffer_count[1]
    )
    if num_h_blocks == 1:
      x_grad_alloc = pltpu.BufferedRef.output(
          out_specs[0],
          jnp.float32,
          buffer_count=1 if num_b_blocks == 1 else out_only_buf_count,
      )
    else:
      x_grad_alloc = pltpu.BufferedRef.input_output(
          out_specs[0],
          jnp.float32,
          buffer_count=_safe_input_output_buffer_count(
              buffer_count, num_h_blocks
          ),
      )
    core_in_dtypes = (
        [x.dtype, labels.dtype, w.dtype, lse.dtype]
        if single_w_h1
        else [x.dtype, labels.dtype, w.dtype, w.dtype, lse.dtype]
    )
    in_dtypes = (
        core_in_dtypes if dout_is_scalar else [dout.dtype, *core_in_dtypes]
    )
    inner_allocs = [
        *(
            pltpu.BufferedRef.input(spec, dt)
            for spec, dt in zip(in_specs, in_dtypes)
        ),
        x_grad_alloc,
    ]
    if compute_w_grad:
      if num_b_blocks == 1 and num_h_blocks == 1:
        w_grad_alloc = pltpu.BufferedRef.output(
            out_specs[1],
            jnp.float32,
            buffer_count=(
                1 if num_v_blocks_per_core == 1 else out_only_buf_count
            ),
        )
      else:
        w_grad_revisit = _w_grad_revisit_distance(
            num_b_blocks, num_h_blocks, num_v_blocks_per_core
        )
        w_grad_alloc = pltpu.BufferedRef.input_output(
            out_specs[1],
            jnp.float32,
            buffer_count=_safe_input_output_buffer_count(
                buffer_count, w_grad_revisit
            ),
        )
      inner_allocs.append(w_grad_alloc)

    def bwd_pipeline(step, *refs):
      if dout_is_scalar:
        dout_ref = None
        rest = refs
      else:
        dout_ref, *rest = refs
      if single_w_h1:
        x_ref, labels_ref, w_v_ref, lse_ref, x_grad_ref, *tail_refs = rest
        w_vm1_ref = w_v_ref
      else:
        (
            x_ref,
            labels_ref,
            w_v_ref,
            w_vm1_ref,
            lse_ref,
            x_grad_ref,
            *tail_refs,
        ) = rest
      if compute_w_grad:
        w_grad_ref, xw_scratch_ref = tail_refs
      else:
        w_grad_ref = None
        (xw_scratch_ref,) = tail_refs
      b_index, v_step, h_index = step.index
      global_v = c_index * num_v_blocks_per_core + v_step
      v_vm1 = jnp.maximum(0, v_step - 1)
      global_v_vm1 = c_index * num_v_blocks_per_core + v_vm1
      v_buf_idx = 0 if single_w_h1 else (v_step % 2)
      vm1_buf_idx = 0 if single_w_h1 else (1 - v_buf_idx)

      rem_b = b_dim % b_block_size
      rem_h = h_dim % h_block_size
      rem_v = v_dim % v_block_size

      def get_clean_x():
        return _read_masked_x(
            x_ref,
            b_index=b_index,
            h_index=h_index,
            num_b_blocks=num_b_blocks,
            num_h_blocks=num_h_blocks,
            rem_b=rem_b,
            rem_h=rem_h,
            num_valid_rows=nv,
        )

      def get_clean_w_v():
        return _read_masked_w(
            w_v_ref,
            h_index=h_index,
            v_index=global_v,
            num_h_blocks=num_h_blocks,
            num_v_blocks_unpadded=num_v_blocks_unpadded,
            rem_h=rem_h,
            rem_v=rem_v,
        )

      @jax.named_scope("compute_s")
      def compute_s():
        lse_val = lse_ref[...]
        labels_adjusted = labels_ref[...] - global_v * v_block_size
        dout_val = dout_hbm_ref[0] if dout_ref is None else dout_ref[...]

        col_idx = jax.lax.broadcasted_iota(
            jnp.int32, (1, v_block_size), dimension=1
        )
        scale = dout_val if dout_is_scalar else dout_val[:, None]
        prob = jnp.exp2((xw_scratch_ref[v_buf_idx] - lse_val[:, None]) * _LOG2E)
        s_val = (
            jnp.where(col_idx == labels_adjusted[:, None], prob - 1.0, prob)
            * scale
        )
        if nv is not None:
          row_idx = jax.lax.broadcasted_iota(
              jnp.int32, (b_block_size, 1), dimension=0
          )
          s_val = jnp.where(
              (b_index * b_block_size + row_idx) >= nv, 0.0, s_val
          )
        elif rem_b:
          # Mask in 2D via _mask_rows_and_cols to zero OOB batch rows (including
          # any NaN/inf from garbage OOB lse/dout entries) without an
          # unsupported Mosaic 1D->2D i1 reshape.
          s_val = _mask_rows_and_cols(
              s_val,
              mask_rows=_is_last_block(b_index, num_b_blocks),
              rem_rows=rem_b,
          )
        if rem_v or num_v_blocks > num_v_blocks_unpadded:
          oob_v = (global_v * v_block_size + col_idx) >= v_dim
          s_val = jnp.where(oob_v, 0.0, s_val)
        xw_scratch_ref[v_buf_idx] = s_val

      if single_w_h1:
        if num_v_blocks_per_core > 1 or num_v_blocks > num_v_blocks_unpadded:

          @pl.when(v_step == 0)
          def zero_x_grad_h1():
            x_grad_ref[...] = jnp.zeros_like(x_grad_ref)

        def _fused_h1_step():
          if w_grad_ref is not None and num_b_blocks > 1:

            @pl.when(b_index == 0)
            def zero_w_grad_h1():
              w_grad_ref[...] = jnp.zeros_like(w_grad_ref)

          x_clean = get_clean_x()
          w_clean = get_clean_w_v()
          with jax.named_scope("calculate_xw"):
            xw_scratch_ref.at[0][...] = _dot_general(
                x_clean,
                w_clean,
                dimension_numbers=(((1,), (0,)), ((), ())),
                precision=tpu_precision,
                preferred_element_type=preferred_element_type,
            )
          compute_s()
          s_cur = xw_scratch_ref.at[0][...]
          if w_grad_ref is not None:
            if num_b_blocks == 1:
              w_grad_ref[...] = _dot_general(
                  x_clean,
                  s_cur,
                  (((0,), (0,)), ((), ())),
                  precision=tpu_precision,
                  preferred_element_type=jnp.float32,
              )
            else:
              w_grad_ref[...] += _dot_general(
                  x_clean,
                  s_cur,
                  (((0,), (0,)), ((), ())),
                  precision=tpu_precision,
                  preferred_element_type=jnp.float32,
              )
          if (
              num_v_blocks_per_core == 1
              and num_v_blocks == num_v_blocks_unpadded
          ):
            x_grad_ref[...] = _dot_general(
                s_cur,
                w_clean,
                (((1,), (1,)), ((), ())),
                precision=tpu_precision,
                preferred_element_type=jnp.float32,
            )
          else:
            x_grad_ref[...] += _dot_general(
                s_cur,
                w_clean,
                (((1,), (1,)), ((), ())),
                precision=tpu_precision,
                preferred_element_type=jnp.float32,
            )

        if num_v_blocks > num_v_blocks_unpadded:

          @pl.when(global_v < num_v_blocks_unpadded)
          def _run_fused_h1():
            _fused_h1_step()

        else:
          _fused_h1_step()
        return
      if num_h_blocks == 1:
        with jax.named_scope("calculate_xw"):
          xw_scratch_ref.at[v_buf_idx][...] = _dot_general(
              get_clean_x(),
              get_clean_w_v(),
              dimension_numbers=(((1,), (0,)), ((), ())),
              precision=tpu_precision,
              preferred_element_type=preferred_element_type,
          )
        compute_s()
      else:
        active_fwd = v_step < num_v_blocks_per_core
        if num_v_blocks > num_v_blocks_unpadded:
          active_fwd = active_fwd & (global_v < num_v_blocks_unpadded)

        @pl.when(active_fwd)
        @jax.named_scope("calculate_xw")
        def run_fwd_recompute():
          @pl.when(h_index == 0)
          def zero_bwd_xw():
            xw_scratch_ref.at[v_buf_idx][...] = jnp.zeros_like(
                xw_scratch_ref.at[v_buf_idx]
            )

          xw_scratch_ref.at[v_buf_idx][...] += _dot_general(
              get_clean_x(),
              get_clean_w_v(),
              dimension_numbers=(((1,), (0,)), ((), ())),
              precision=tpu_precision,
              preferred_element_type=preferred_element_type,
          )

        @pl.when(active_fwd & (h_index == num_h_blocks - 1))
        def run_compute_s():
          compute_s()

      @pl.when(v_step > 0)
      @jax.named_scope("bwd_grads")
      def bwd_grads():
        if num_v_blocks_per_core > 1 or num_v_blocks > num_v_blocks_unpadded:

          @pl.when(v_step == 1)
          def zero_x_grad():
            x_grad_ref[...] = jnp.zeros_like(x_grad_ref)

        def compute_valid_grads():
          if w_grad_ref is not None and num_b_blocks > 1:

            @pl.when(b_index == 0)
            def zero_w_grad():
              w_grad_ref[...] = jnp.zeros_like(w_grad_ref)

          w_vm1_val = _read_masked_w(
              w_vm1_ref,
              h_index=h_index,
              v_index=global_v_vm1,
              num_h_blocks=num_h_blocks,
              num_v_blocks_unpadded=num_v_blocks_unpadded,
              rem_h=rem_h,
              rem_v=rem_v,
          )

          if w_grad_ref is not None:
            if num_b_blocks == 1:
              w_grad_ref[...] = _dot_general(
                  get_clean_x(),
                  xw_scratch_ref.at[vm1_buf_idx][...],
                  (((0,), (0,)), ((), ())),
                  precision=tpu_precision,
                  preferred_element_type=jnp.float32,
              )
            else:
              w_grad_ref[...] += _dot_general(
                  get_clean_x(),
                  xw_scratch_ref.at[vm1_buf_idx][...],
                  (((0,), (0,)), ((), ())),
                  precision=tpu_precision,
                  preferred_element_type=jnp.float32,
              )

          if (
              num_v_blocks_per_core == 1
              and num_v_blocks == num_v_blocks_unpadded
          ):
            x_grad_ref[...] = _dot_general(
                xw_scratch_ref.at[vm1_buf_idx][...],
                w_vm1_val,
                (((1,), (1,)), ((), ())),
                precision=tpu_precision,
                preferred_element_type=jnp.float32,
            )
          else:
            x_grad_ref[...] += _dot_general(
                xw_scratch_ref.at[vm1_buf_idx][...],
                w_vm1_val,
                (((1,), (1,)), ((), ())),
                precision=tpu_precision,
                preferred_element_type=jnp.float32,
            )

        if num_v_blocks > num_v_blocks_unpadded:

          @pl.when(global_v_vm1 < num_v_blocks_unpadded)
          def run_valid_grads():
            compute_valid_grads()

        else:
          compute_valid_grads()

    pipeline_hbm_args = (
        (() if dout_is_scalar else (dout_hbm_ref,))
        + (x_hbm_ref, labels_hbm_ref, w_hbm_ref)
        + (() if single_w_h1 else (w_hbm_ref,))
        + (lse_hbm_ref, x_grad_hbm_ref)
        + w_grad_hbm_refs
    )

    def run_pipeline(allocations):
      pltpu.emit_pipeline(
          bwd_pipeline,
          grid=grid,
          in_specs=in_specs,
          out_specs=out_specs,
          dimension_semantics=(
              pltpu.PARALLEL,
              pltpu.ARBITRARY,
              pltpu.ARBITRARY,
          ),
          _explicit_indices=True,
      )(
          *pipeline_hbm_args,
          scratches=(xw_scratch_ref,),
          allocations=allocations,
      )

    pl.run_scoped(run_pipeline, inner_allocs)

    if has_nv:
      num_skipped_b_blocks = jnp.int32(num_b_blocks) - num_active_b_blocks

      def zero_x_grad_tail(step, x_grad_ref):
        del step
        x_grad_ref[...] = jnp.zeros_like(x_grad_ref)

      pltpu.emit_pipeline(
          zero_x_grad_tail,
          grid=(num_skipped_b_blocks, num_h_blocks),
          out_specs=[
              pl.BlockSpec(
                  (
                      None,
                      pl.BoundedSlice(b_block_size),
                      pl.BoundedSlice(h_block_size),
                  ),
                  lambda i, k: (
                      c_index,
                      get_b_ds(
                          jnp.minimum(num_active_b_blocks + i, num_b_blocks - 1)
                      ),
                      get_h_ds(k),
                  ),
                  memory_space=pltpu.VMEM,
              )
          ],
          dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
          _explicit_indices=True,
      )(x_grad_hbm_ref)

      if compute_w_grad:
        w_grad_zero_v_blocks = jnp.where(
            num_active_b_blocks == 0,
            jnp.int32(num_v_blocks_per_core),
            jnp.int32(0),
        )

        def zero_w_grad(step, w_grad_ref):
          del step
          w_grad_ref[...] = jnp.zeros_like(w_grad_ref)

        pltpu.emit_pipeline(
            zero_w_grad,
            grid=(w_grad_zero_v_blocks, num_h_blocks),
            out_specs=[
                pl.BlockSpec(
                    (
                        pl.BoundedSlice(h_block_size),
                        pl.BoundedSlice(v_block_size),
                    ),
                    lambda j, k: (
                        get_h_ds(k),
                        get_v_ds_w_grad(c_index * num_v_blocks_per_core + j),
                    ),
                    memory_space=pltpu.VMEM,
                )
            ],
            dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
            _explicit_indices=True,
        )(*w_grad_hbm_refs)

  if num_valid_rows is not None:
    nv_kernel_args = (
        pltpu.with_memory_space_constraint(
            num_valid_rows, memory_space=pltpu.SMEM
        ),
    )
  else:
    nv_kernel_args = ()
  outs = bwd_kernel(dout, x, labels, w, lse, *nv_kernel_args)
  x_grad_blocks = outs[0]
  x_grad = (
      x_grad_blocks[0] if num_cores == 1 else jnp.sum(x_grad_blocks, axis=0)
  )
  if not compute_w_grad:
    return x_grad
  w_grad = outs[1]
  if w_grad.shape[1] != v_dim:
    w_grad = w_grad[:, :v_dim]
  return x_grad, w_grad


@partial(
    jax.jit,
    static_argnames=[
        "b_block_size",
        "h_block_size",
        "v_block_size",
        "reduction",
        "preferred_element_type",
        "buffer_count",
        "compute_w_grad",
        "precision",
    ],
)
def _linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu_jit(
    dout: Real[Scalar, ""] | Real[Array, "B"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    b_block_size: int = 1024,
    h_block_size: int = 512,
    v_block_size: int = 2048,
    reduction: Literal["sum", "mean", "none"] = "sum",
    preferred_element_type: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    buffer_count: tuple[int, int] | int = (2, 2),
    compute_w_grad: bool = True,
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]] | Real[Array, "B H"]:
  """Jitted Pallas Mosaic TPU backward implementation."""
  validate_inputs(
      x,
      labels,
      w,
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
  )
  num_valid_rows_arr = _prepare_num_valid_rows(num_valid_rows)

  if preferred_element_type is None:
    preferred_element_type = jnp.dtype(jnp.float32)  # pyrefly: ignore[bad-assignment]
  lse = lse.astype(preferred_element_type)

  if x.dtype == jnp.float16:
    x = x.astype(preferred_element_type)
  if w.dtype == jnp.float16:
    w = w.astype(preferred_element_type)

  b_dim = x.shape[0]
  dout_is_scalar = reduction in ("sum", "mean")
  if reduction == "sum":
    dout_arg = jnp.reshape(
        jnp.asarray(dout, dtype=preferred_element_type), (1,)
    )
    dout_arg = pltpu.with_memory_space_constraint(
        dout_arg, memory_space=pltpu.SMEM
    )
  elif reduction == "mean":
    dout_scalar = jnp.asarray(dout, dtype=preferred_element_type)
    if num_valid_rows_arr is not None:
      nv = jnp.clip(num_valid_rows_arr[0], jnp.int32(0), jnp.int32(b_dim))
      scale = jnp.where(
          nv > 0,
          dout_scalar / jnp.maximum(nv, 1).astype(preferred_element_type),
          jnp.array(0.0, dtype=preferred_element_type),
      )
    else:
      scale = dout_scalar / b_dim
    dout_arg = jnp.reshape(scale, (1,))
    dout_arg = pltpu.with_memory_space_constraint(
        dout_arg, memory_space=pltpu.SMEM
    )
  else:
    dout_arg = jnp.asarray(dout, dtype=preferred_element_type)
    dout_arg = pltpu.with_memory_space_constraint(
        dout_arg, memory_space=pltpu.HBM
    )

  h_dim = x.shape[-1]
  v_dim = w.shape[1]

  # Constrain the memory spaces for x and w to prevent OOB accesses that occur
  # when the memory spaces is placed in VMEM.
  x = pltpu.with_memory_space_constraint(x, memory_space=pltpu.HBM)
  w = pltpu.with_memory_space_constraint(w, memory_space=pltpu.HBM)

  # Backward
  if compute_w_grad:
    x_grad, w_grad = linear_softmax_cross_entropy_loss_backward_pallas_kernel(
        dout_arg,
        x,
        labels,
        w,
        lse,
        b_dim=b_dim,
        h_dim=h_dim,
        v_dim=v_dim,
        preferred_element_type=preferred_element_type,
        b_block_size=b_block_size,
        h_block_size=h_block_size,
        v_block_size=v_block_size,
        buffer_count=buffer_count,
        dout_is_scalar=dout_is_scalar,
        compute_w_grad=True,
        precision=precision,
        num_valid_rows=num_valid_rows_arr,
    )
    return (x_grad, w_grad)

  return linear_softmax_cross_entropy_loss_backward_pallas_kernel(
      dout_arg,
      x,
      labels,
      w,
      lse,
      b_dim=b_dim,
      h_dim=h_dim,
      v_dim=v_dim,
      preferred_element_type=preferred_element_type,
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
      buffer_count=buffer_count,
      dout_is_scalar=dout_is_scalar,
      compute_w_grad=False,
      precision=precision,
      num_valid_rows=num_valid_rows_arr,
  )


@overload
def linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
    dout: Real[Scalar, ""] | Real[Array, "B"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    b_block_size: int = ...,
    h_block_size: int = ...,
    v_block_size: int = ...,
    reduction: Literal["sum", "mean", "none"] = ...,
    preferred_element_type: jnp.dtype = ...,  # pyrefly: ignore[bad-function-definition]
    buffer_count: tuple[int, int] | int = ...,
    compute_w_grad: Literal[True] = ...,
    precision: jax.lax.PrecisionLike = ...,
    num_valid_rows: Integer[Array, ""] | Integer[Array, "1"] | int | None = ...,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]]:
  ...


@overload
def linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
    dout: Real[Scalar, ""] | Real[Array, "B"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    b_block_size: int = ...,
    h_block_size: int = ...,
    v_block_size: int = ...,
    reduction: Literal["sum", "mean", "none"] = ...,
    preferred_element_type: jnp.dtype = ...,  # pyrefly: ignore[bad-function-definition]
    buffer_count: tuple[int, int] | int = ...,
    compute_w_grad: Literal[False],
    precision: jax.lax.PrecisionLike = ...,
    num_valid_rows: Integer[Array, ""] | Integer[Array, "1"] | int | None = ...,
) -> Real[Array, "B H"]:
  ...


@overload
def linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
    dout: Real[Scalar, ""] | Real[Array, "B"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    b_block_size: int = ...,
    h_block_size: int = ...,
    v_block_size: int = ...,
    reduction: Literal["sum", "mean", "none"] = ...,
    preferred_element_type: jnp.dtype = ...,  # pyrefly: ignore[bad-function-definition]
    buffer_count: tuple[int, int] | int = ...,
    compute_w_grad: bool = ...,
    precision: jax.lax.PrecisionLike = ...,
    num_valid_rows: Integer[Array, ""] | Integer[Array, "1"] | int | None = ...,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]] | Real[Array, "B H"]:
  ...


def linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu(
    dout: Real[Scalar, ""] | Real[Array, "B"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    b_block_size: int = 1024,
    h_block_size: int = 512,
    v_block_size: int = 2048,
    reduction: Literal["sum", "mean", "none"] = "sum",
    preferred_element_type: jnp.dtype = jnp.float32,  # pyrefly: ignore[bad-function-definition]
    buffer_count: tuple[int, int] | int = (2, 2),
    compute_w_grad: bool = True,
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]] | Real[Array, "B H"]:
  """Pallas kernel implementation of Linear Softmax Cross-Entropy Loss backward.

  Computes dense Softmax gradients and applies sparse target label subtraction
  in-place inside Pallas Mosaic TPU kernel.

  Args:
    dout: The output's gradient of the Linear Cross-Entropy kernel. Since the
      output is loss, the gradient is usually 1.0 when reduction is "sum" or
      "mean", or shape (B,) when reduction is "none".
    lse: The log-sum-exp of the from the forward pass residuals.
    x: The last layer output in the dimension of (B, H) where B is the batch
      dimension, and H is the hidden dimension.
    labels: The ground truth labels index in the dimension of (B,).
    w: The linear projection weight matrix in the dimension of (H, V) where V is
      the dimension of the output logits aka vocabulary size.
    b_block_size: The block size for the batch dimension.
    h_block_size: The block size for the hidden dimension.
    v_block_size: The block size for the vocabulary dimension.
    reduction: The reduction method for the cross entropy loss. Can be set to
      "sum", "mean" or "none" explicitly.
    preferred_element_type: Preferred element type for computation.
    buffer_count: The buffer count configuration for input/output buffering.
    compute_w_grad: When False, skip weight gradient computation and return
      `x_grad` alone.
    precision: Precision used for matrix multiplications. If `None`, uses
      `jax.config.jax_default_matmul_precision` if set, or
      `jax.lax.Precision.DEFAULT` otherwise.
    num_valid_rows: Optional runtime integer scalar (or shape `(1,)` array)
      giving the count of valid leading rows in `[0, num_valid_rows)`. Changing
      its value does not recompile. Trailing row blocks starting at or past
      `num_valid_rows` are skipped inside the kernel, rows `>= num_valid_rows`
      receive exact zero `x_grad` and contribute zero to `w_grad`, and
      `reduction="mean"` scales by `1 / num_valid_rows` (`0.0` when
      `num_valid_rows <= 0`). `None` or a value `>= B` produces the full result.

  Returns:
    The tuple `(x_grad, w_grad)`, or `x_grad` when `compute_w_grad` is False.
  """
  return _linear_softmax_cross_entropy_loss_bwd_pallas_mosaic_tpu_jit(
      dout,
      lse,
      x,
      labels,
      w,
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
      reduction=reduction,
      preferred_element_type=preferred_element_type,
      buffer_count=buffer_count,
      compute_w_grad=compute_w_grad,
      precision=precision,
      num_valid_rows=_clamp_python_int_num_valid_rows(num_valid_rows),
  )
