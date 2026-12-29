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
"""Causal depthwise 1D convolution benchmark argument specifications."""

from typing import Final

import jax
import jax.numpy as jnp
from tokamax._src.autotuning import arg_spec

ShapeDtype = jax.ShapeDtypeStruct


def _make_argspec(
    *,
    name: str,
    batch: int,
    seq_len: int,
    channels: int,
    kernel_size: int = 4,
    activation: str | None = "silu",
    split_sizes: tuple[int, ...] | None = None,
    with_mask: bool = False,
    masked_splits: tuple[bool, ...] | None = None,
    tags: tuple[arg_spec.Tag, ...] = (),
) -> arg_spec.ArgSpec:
  """Makes an argspec for causal_conv1d."""
  args = {
      "x": ShapeDtype((batch, seq_len, channels), jnp.bfloat16),
      "kernel": ShapeDtype((kernel_size, 1, channels), jnp.bfloat16),
      "activation": activation,
      "split_sizes": split_sizes,
      "mask": ShapeDtype((batch, seq_len), jnp.bool_) if with_mask else None,
      "masked_splits": masked_splits if with_mask else None,
      "dtype": jnp.bfloat16,
  }
  return arg_spec.ArgSpec(
      args=args,
      project="qwen3_5",
      name=name,
      tags=tags,
  )


ARG_SPECS: Final[tuple[arg_spec.ArgSpec, ...]] = (
    _make_argspec(
        name="35b_split_qkv_b8_s8192",
        batch=8,
        seq_len=8192,
        channels=8192,
        split_sizes=(2048, 2048, 4096),
        with_mask=True,
        masked_splits=(False, True, True),
        tags=("primary",),
    ),
    _make_argspec(
        name="122b_split_qkv_b4_s8192",
        batch=4,
        seq_len=8192,
        channels=12288,
        split_sizes=(2048, 2048, 8192),
        with_mask=True,
        masked_splits=(False, True, True),
        tags=("primary",),
    ),
    _make_argspec(
        name="unsplit_silu_b8_s8192_c8192",
        batch=8,
        seq_len=8192,
        channels=8192,
        split_sizes=None,
        with_mask=False,
        tags=("primary",),
    ),
)
