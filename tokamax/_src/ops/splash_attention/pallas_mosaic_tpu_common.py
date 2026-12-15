# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Common utilities for Pallas Mosaic TPU Splash Attention."""

import math
from typing import Any, Final
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.splash_attention import base
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib

NUM_LANES: Final[int] = 128


def _padded_row_bytes(x: Any) -> int:
  padded_dim = math.ceil(x.shape[-1] / NUM_LANES) * NUM_LANES
  return padded_dim * jnp.dtype(x.dtype).itemsize


def max_row_bytes(q: Any, v: Any) -> int:
  """Returns the max padded row byte width between q and v."""
  return max(_padded_row_bytes(q), _padded_row_bytes(v))


def has_bool_mask(mask: Any) -> bool:
  """Returns whether mask requires boolean mask blocks."""
  if isinstance(mask, (jax.Array, np.ndarray, base.AbstractArray)):
    return True
  if isinstance(mask, base.Mask):
    return (
        mask.bool_mask is not None
        or mask.window_size is not None
        or mask.chunk_size is not None
    )
  if isinstance(mask, mask_lib.Mask):
    return not isinstance(mask, (mask_lib.CausalMask, mask_lib.FullMask))
  return False


def is_causal_zero_offset(mask: Any) -> bool:
  """Returns whether mask has an offset or not."""
  if isinstance(mask, mask_lib.CausalMask):
    return mask.offset == 0
  return (
      isinstance(mask, base.Mask)
      and mask.is_causal
      and mask.offset == 0
      and mask.bool_mask is None
      and mask.window_size is None
      and mask.chunk_size is None
  )


def tpu_generation() -> int:
  """Returns the current TPU generation."""
  try:
    return getattr(pltpu.get_tpu_info(), "generation", 0)
  except ValueError:
    return 0


def max_vmem_tile(q: Any, v: Any, mask: Any) -> int:
  """Returns the max sequence tile size fitting inputs within TPU VMEM."""
  row_bytes = max_row_bytes(q, v)
  bool_mask = has_bool_mask(mask)
  if tpu_generation() >= 7:
    if not bool_mask and row_bytes <= 512:
      return 2048
    elif bool_mask and row_bytes > 512:
      return 512
    else:
      return 1024
  return 1024 if not bool_mask and row_bytes <= 256 else 512


def vjp_max_vmem_tile(
    q: Any,
    k: Any,
    v: Any,
    mask: Any,
    dropout_rate: float,
) -> int:
  """Returns the max VJP sequence tile size for the given inputs."""
  max_tile = max_vmem_tile(q, v, mask)
  # Without diag_band_skip (disabled under dropout), 2048x2048 causal tiles
  # visit excess upper-triangle diagonal area on s<=8192 sequences.
  if (
      is_causal_zero_offset(mask)
      and dropout_rate > 0.0
      and 2048 < q.shape[-2] <= 8192
      and 2048 < k.shape[-2] <= 8192
  ):
    return min(max_tile, 1024)
  return max_tile


def largest_divisor_tile(
    seq_len: int, max_tile: int, step: int = NUM_LANES
) -> int:
  """Returns the largest multiple of step that is <= max_tile and divides seq_len."""
  start = (min(seq_len, max_tile) // step) * step
  for tile in range(start, 0, -step):
    if seq_len % tile == 0:
      return tile
  return NUM_LANES


def kv_compute_tile(
    block_q: int,
    block_kv: int,
    qk_budget: int,
    row_bytes: int,
    dropout_rate: float,
) -> int:
  """Returns the largest block_kv divisor fitting within the budget."""
  if dropout_rate > 0.0:
    qk_budget //= 2
  max_compute = min(block_kv, 1024, max(NUM_LANES, qk_budget // block_q))
  return largest_divisor_tile(block_kv, max_compute)


def fwd_tiles(
    q: Any,
    k: Any,
    v: Any,
    mask: Any,
    dropout_rate: float,
) -> tuple[int, int, int]:
  """Returns (block_q, block_kv, block_kv_compute) for forward pass."""
  max_tile = max_vmem_tile(q, v, mask)
  block_q = largest_divisor_tile(q.shape[-2], max_tile)
  block_kv = largest_divisor_tile(k.shape[-2], max_tile)
  bkv_compute = kv_compute_tile(
      block_q, block_kv, max_tile * 512, max_row_bytes(q, v), dropout_rate
  )
  return block_q, block_kv, bkv_compute


def vjp_compute_tiles(
    q: Any,
    k: Any,
    v: Any,
    mask: Any,
    dropout_rate: float,
) -> tuple[int, int, int]:
  """Returns default (block_q_dkv, block_kv_dkv, block_kv_dkv_compute) for VJP."""
  tpu_gen = tpu_generation()
  max_tile = vjp_max_vmem_tile(q, k, v, mask, dropout_rate)
  block_q = largest_divisor_tile(q.shape[-2], max_tile)
  block_kv = largest_divisor_tile(k.shape[-2], max_tile)
  vjp_qk_budget = (
      max_tile * 512 if (tpu_gen >= 7 or max_tile >= 1024) else 512 * 256
  )
  bkv_compute = kv_compute_tile(
      block_q, block_kv, vjp_qk_budget, max_row_bytes(q, v), dropout_rate
  )
  return block_q, block_kv, bkv_compute


def dropout_block_sizes(
    q: Any,
    k: Any,
    v: Any,
    mask: Any,
    dropout_rate: float,
) -> tuple[int, int] | tuple[None, None]:
  """Returns dropout block sizes that can be shared between fwd and vjp."""
  if dropout_rate <= 0.0:
    return None, None
  fwd_bq, _, fwd_bkv_compute = fwd_tiles(q, k, v, mask, dropout_rate)
  vjp_bq, _, vjp_bkv_compute = vjp_compute_tiles(q, k, v, mask, dropout_rate)
  return math.gcd(fwd_bq, vjp_bq), math.gcd(fwd_bkv_compute, vjp_bkv_compute)


def is_gen5_dropout(v: Any, dropout_rate: float) -> bool:
  """Returns whether TPU gen < 6 wide-V dropout compute capping applies."""
  return (
      dropout_rate > 0.0
      and _padded_row_bytes(v) > 256
      and 0 < tpu_generation() < 6
  )


def autotuning_tile_bounds(
    q: Any, k: Any, v: Any, mask: Any
) -> tuple[int, int, int]:
  """Returns `(min_q_tile, min_kv_tile, max_tile)` for autotuning."""
  row_bytes = max_row_bytes(q, v)
  has_bool = has_bool_mask(mask)
  cap = 1024 if (row_bytes <= 256 and not has_bool) else 512
  # On TPU gen < 6 (v5e/v5p), 2048-token tiles with row_bytes > 256 (e.g.
  # bf16 d_qk=192/256) sit on the scoped VMEM cliff and can OOM once forward
  # residuals stay live inside a combined VJP graph.
  gen5_wide_row = 0 < tpu_generation() < 6 and row_bytes > 256
  max_tile = 1024 if (row_bytes > 512 or has_bool or gen5_wide_row) else 2048
  return math.gcd(q.shape[-2], cap), math.gcd(k.shape[-2], cap), max_tile
