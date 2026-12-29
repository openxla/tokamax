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
"""Shared test helpers for causal depthwise 1D convolution tests."""

import jax
import jax.numpy as jnp


def make_inputs(
    *,
    batch: int,
    seq_len: int,
    channels: int,
    kernel_size: int = 4,
    x_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    w_dtype: jax.typing.DTypeLike | None = None,
    with_mask: bool = False,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """Creates random `(x, kernel, mask)` test inputs."""
  if w_dtype is None:
    w_dtype = x_dtype
  k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
  x = jax.random.normal(k1, (batch, seq_len, channels), dtype=x_dtype)
  kernel = jax.random.normal(k2, (kernel_size, 1, channels), dtype=w_dtype)
  mask = jax.random.bernoulli(k3, 0.75, (batch, seq_len)) if with_mask else None
  return x, kernel, mask


def make_cotangents(
    *,
    batch: int,
    seq_len: int,
    channels: int,
    split_sizes: tuple[int, ...] | None,
    dtype: jax.typing.DTypeLike,
    seed: int = 100,
) -> jax.Array | tuple[jax.Array, ...]:
  """Creates random output cotangents matching `split_sizes`."""
  key = jax.random.PRNGKey(seed)
  if split_sizes is None:
    return jax.random.normal(key, (batch, seq_len, channels), dtype=dtype)
  keys = jax.random.split(key, len(split_sizes))
  return tuple(
      jax.random.normal(k, (batch, seq_len, s), dtype=dtype)
      for k, s in zip(keys, split_sizes, strict=True)
  )
