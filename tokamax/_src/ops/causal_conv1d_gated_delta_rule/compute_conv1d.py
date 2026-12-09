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

"""Pure array causal Conv1D kernels for GDN and KDA."""

# Dimensions.
# B: sequence tile size.
# C: chunk size (tokens per tile).
# D: combined QKV feature dimension.
# K: convolution kernel width.
# K_prev: convolution state history rows (K - 1).
# W: speculative checkpoint window size.

from collections.abc import Callable

import jax
import jax.numpy as jnp
from tokamax._src.ops.causal_conv1d_gated_delta_rule import config


def causal_conv1d(
    real_sizes: jax.Array,  # [seq]
    lhs: jax.Array,  # [seq, chunk, q, dim_size]
    conv_weight: jax.Array,  # [prev_kernel_size, 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
  """Perform causal Conv1D. Returns Conv1D output and convolution states.

  States are [seq, window_size, prev_kernel_size, q, dim_size]: checkpoint
  w holds the last prev_kernel_size inputs ending at token
  `chunk_size - window_size + w`, clamped to the last real token, i.e. the
  state a sequence resuming right after that token must start from.
  """

  assert lhs.ndim == 4

  out_list = []

  for c_idx in range(cfg.chunk_size):
    out = jnp.zeros((cfg.seq_tile_size, 1, cfg.dim_size), jnp.float32)

    end_idx = c_idx + cfg.prev_kernel_size
    start_idx = 1 + end_idx - cfg.kernel_size
    for k_idx in range(cfg.kernel_size):
      lhs_curr = lhs[:, start_idx + k_idx]
      out += lhs_curr * conv_weight[k_idx : k_idx + 1]

    if conv_bias is not None:
      out += conv_bias.reshape(1, 1, -1)

    out_list.append(out)

  out_array = jnp.stack(out_list, axis=1)
  return out_array, select_conv_state(real_sizes, lhs, cfg)


def select_conv_state(
    real_sizes: jax.Array,  # [seq]
    lhs: jax.Array,  # [seq, prev_kernel_size + chunk, 1, dim_size]
    cfg: config.GDNConfig,
) -> jax.Array:
  """Selects per-window convolution states clamped to `real_sizes`."""
  real_sizes_reshaped = real_sizes.reshape(-1, 1, 1, 1)
  state_list = []
  for w_idx in range(cfg.window_size):
    last_row = 1 + cfg.chunk_size - cfg.window_size + w_idx
    # Checkpoint of sequences whose last real token is at or past this
    # window position; shorter ones are picked by the masking loop below.
    new_conv_state = lhs[:, last_row : last_row + cfg.prev_kernel_size]
    for c_idx in range(1, last_row):
      new_conv_state = jnp.where(
          c_idx == real_sizes_reshaped,
          lhs[:, c_idx : c_idx + cfg.prev_kernel_size],
          new_conv_state,
      )
    state_list.append(new_conv_state)
  return jnp.stack(state_list, axis=1)


def causal_conv1d_2d_silu_strip(
    qkv_strip_2d: jax.Array,  # [C, D_strip]
    prev_conv_strip: jax.Array,  # [K_prev, 1, D_strip]
    weight_strip: jax.Array,  # [K, 1, D_strip]
    bias_strip: jax.Array | None,  # [D_strip]
    cfg: config.GDNConfig,
    roll_fn: Callable[[jax.Array, int, int], jax.Array] = jnp.roll,
) -> jax.Array:
  """Computes 2D (C, D_strip) causal Conv1D + SiLU in pure VPU fp32.

  Args:
    qkv_strip_2d: Input strip of shape `[C, D_strip]`.
    prev_conv_strip: Previous convolution state of shape `[K_prev, 1, D_strip]`.
    weight_strip: Convolution weights of shape `[K, 1, D_strip]`.
    bias_strip: Optional convolution bias of shape `[D_strip]`.
    cfg: GDN kernel configuration.
    roll_fn: Row-rolling primitive (defaults to `jnp.roll`).

  Returns:
    Post-SiLU convolution output of shape `[C, D_strip]`.
  """
  chunk_size, _ = qkv_strip_2d.shape
  kernel_size = cfg.kernel_size
  prev_kernel_size = cfg.prev_kernel_size

  tap = qkv_strip_2d
  conv_out = tap * weight_strip[kernel_size - 1]
  if kernel_size > 1:
    is_row_zero = jax.lax.broadcasted_iota(jnp.int32, (chunk_size, 1), 0) == 0
    for lag in range(1, kernel_size):
      rolled = roll_fn(tap, 1, 0)
      prev_row = prev_conv_strip[prev_kernel_size - lag]
      tap = jnp.where(is_row_zero, prev_row, rolled)
      weight_idx = kernel_size - 1 - lag
      conv_out = conv_out + tap * weight_strip[weight_idx]

  if bias_strip is not None:
    conv_out = conv_out + bias_strip[None, :]

  return jax.nn.silu(conv_out)
