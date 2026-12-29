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
"""Autotuning and benchmark argument specs for jagged HSTU attention."""

import math
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.autotuning import arg_spec

_DEFAULT_HEADS = 4
_DEFAULT_DQK = 128
_DEFAULT_DV = 128
_DEFAULT_TARGET_SIZE = 20


class HashableNPArray(np.ndarray):
  """Hashable numpy array for use as an `ArgSpec` argument."""

  def __new__(cls, input_array: Any) -> "HashableNPArray":
    return np.asarray(input_array).view(cls)

  def __hash__(self) -> int:
    return hash((self.tobytes(), self.shape, self.dtype))

  def __eq__(self, other: Any) -> bool:  # pyrefly: ignore[bad-override]
    return (
        isinstance(other, np.ndarray)
        and self.shape == other.shape
        and self.dtype == other.dtype
        and bool(np.array_equal(self, other))
    )


def build_arg_spec(
    *,
    name: str,
    lengths: np.ndarray,
    num_targets: np.ndarray,
    max_seq_len: int,
    heads: int = _DEFAULT_HEADS,
    dqk: int = _DEFAULT_DQK,
    dv: int = _DEFAULT_DV,
    tags: tuple[arg_spec.Tag, ...] = (),
) -> arg_spec.ArgSpec:
  """Packages sequence lengths and target counts into an `ArgSpec`."""
  seq_offsets = np.concatenate(
      (np.zeros((1,), dtype=np.int32), np.cumsum(lengths, dtype=np.int32))
  )
  total_tokens = int(seq_offsets[-1])
  q_spec = jax.ShapeDtypeStruct((total_tokens, heads, dqk), jnp.bfloat16)
  v_spec = jax.ShapeDtypeStruct((total_tokens, heads, dv), jnp.bfloat16)
  return arg_spec.ArgSpec(
      args=dict(
          q=q_spec,
          k=q_spec,
          v=v_spec,
          seq_offsets=HashableNPArray(seq_offsets),
          num_targets=HashableNPArray(num_targets.astype(np.int32)),
          max_seq_len=max_seq_len,
          scale=1.0 / math.sqrt(dqk),
          inv_n=1.0 / max_seq_len,
      ),
      project="jagged_hstu",
      name=name,
      tags=tags,
  )


def _make_jagged_spec(
    *,
    name: str,
    batch_size: int,
    max_seq_len: int,
    seq_sparsity: float,
    heads: int = _DEFAULT_HEADS,
    dqk: int = _DEFAULT_DQK,
    dv: int = _DEFAULT_DV,
    target_size: int = _DEFAULT_TARGET_SIZE,
    seed: int = 1001,
    tags: tuple[arg_spec.Tag, ...] = (),
) -> arg_spec.ArgSpec:
  """Builds a deterministic jagged HSTU `ArgSpec` with realistic offsets."""
  rng = np.random.default_rng(seed + max_seq_len)
  if seq_sparsity >= 1.0:
    lengths = np.full((batch_size,), max_seq_len, dtype=np.int32)
  else:
    low = max(1, int((2.0 * seq_sparsity - 1.0) * max_seq_len))
    lengths = rng.integers(
        low, max_seq_len + 1, size=(batch_size,), dtype=np.int32
    )

  raw_targets = rng.integers(
      1, target_size + 1, size=(batch_size,), dtype=np.int32
  )
  num_targets = np.minimum(raw_targets, lengths).astype(np.int32)

  return build_arg_spec(
      name=name,
      lengths=lengths,
      num_targets=num_targets,
      max_seq_len=max_seq_len,
      heads=heads,
      dqk=dqk,
      dv=dv,
      tags=tags,
  )


ARG_SPECS: Final[tuple[arg_spec.ArgSpec, ...]] = (
    _make_jagged_spec(
        name="jagged_b64_n512",
        batch_size=64,
        max_seq_len=512,
        seq_sparsity=0.51,
        tags=("primary", "ci_tests"),
    ),
    _make_jagged_spec(
        name="jagged_b64_n1024",
        batch_size=64,
        max_seq_len=1024,
        seq_sparsity=0.51,
        tags=("primary", "ci_tests"),
    ),
    _make_jagged_spec(
        name="jagged_b64_n2048",
        batch_size=64,
        max_seq_len=2048,
        seq_sparsity=0.51,
    ),
    _make_jagged_spec(
        name="jagged_b64_n4096",
        batch_size=64,
        max_seq_len=4096,
        seq_sparsity=0.51,
        tags=("primary",),
    ),
    _make_jagged_spec(
        name="uniform_b33_n2048",
        batch_size=33,
        max_seq_len=2048,
        seq_sparsity=1.0,
    ),
    _make_jagged_spec(
        name="jagged_b16_n8192",
        batch_size=16,
        max_seq_len=8192,
        seq_sparsity=0.51,
    ),
    _make_jagged_spec(
        name="jagged_b8_n12288",
        batch_size=8,
        max_seq_len=12288,
        seq_sparsity=0.51,
    ),
    _make_jagged_spec(
        name="jagged_b8_n16384",
        batch_size=8,
        max_seq_len=16384,
        seq_sparsity=0.51,
        tags=("primary",),
    ),
)
