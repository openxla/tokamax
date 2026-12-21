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
"""Training SparseMLA benchmark and autotuning argument specifications."""

import math
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src import numerics
from tokamax._src.autotuning import arg_spec

ShapeDtype = jax.ShapeDtypeStruct


class _DistinctTopKInitializer(jax.ShapeDtypeStruct, numerics.ArrayInitializer):
  """Initializes `[B, T, K]` int32 indices with distinct keys per query row.

  Attributes:
    num_keys: Upper bound `S` for sampled key indices in `[0, num_keys)`.
    sorted_rows: Whether each query's sampled keys are sorted ascending.
  """

  def __init__(
      self,
      shape: tuple[int, int, int],
      num_keys: int,
      *,
      sorted_rows: bool = True,
  ):
    if num_keys <= 0 or not (0 <= shape[2] <= num_keys):
      raise ValueError(
          f"Expected 0 <= k <= num_keys and num_keys > 0, got k={shape[2]},"
          f" num_keys={num_keys}."
      )
    jax.ShapeDtypeStruct.__init__(self, shape, jnp.int32)
    self.num_keys = num_keys
    self.sorted_rows = sorted_rows

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, _DistinctTopKInitializer):
      return False
    return (
        self.num_keys == other.num_keys
        and self.sorted_rows == other.sorted_rows
        and jax.ShapeDtypeStruct.__eq__(self, other)
    )

  def __hash__(self) -> int:
    return hash(
        (jax.ShapeDtypeStruct.__hash__(self), self.num_keys, self.sorted_rows)
    )

  def __call__(self, rng: np.random.Generator) -> np.ndarray:
    b, t, k = self.shape
    # Use modular strided offsets for large shapes so host init stays fast
    # while guaranteeing distinct keys in [0, num_keys) per query.
    if b * t * k >= 1024 * 1024:
      starts = rng.integers(0, self.num_keys, size=(b, t, 1), dtype=np.int32)
      stride = 1 if self.num_keys <= k else max(1, (self.num_keys // k) | 1)
      while math.gcd(stride, self.num_keys) != 1:
        stride += 1
      offsets = np.arange(k, dtype=np.int32)[None, None, :] * stride
      out = (starts + offsets) % self.num_keys
      if self.sorted_rows:
        out.sort(axis=-1)
      return out.astype(np.int32, copy=False)

    out = np.empty((b, t, k), dtype=np.int32)
    for bi in range(b):
      for qi in range(t):
        row = rng.choice(self.num_keys, size=k, replace=False).astype(np.int32)
        if self.sorted_rows:
          row.sort()
        out[bi, qi] = row
    return out


def _make_training_argspec(
    *,
    batch_size: int = 1,
    q_len: int,
    kv_len: int,
    num_heads: int = 128,
    topk: int = 2048,
    d_nope: int = 512,
    d_rope: int = 64,
    split_q: bool = False,
    with_sinks: bool = True,
    q_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    primary: bool = False,
    name: str | None = None,
) -> arg_spec.ArgSpec:
  """Makes a training SparseMLA `ArgSpec` with distinct top-k indices."""
  if d_rope == 0 and split_q:
    raise ValueError("split_q requires d_rope > 0.")
  if name is None:
    q_mode = "nope" if d_rope == 0 else ("split" if split_q else "unified")
    name = (
        f"train_b{batch_size}_t{q_len}_s{kv_len}_h{num_heads}"
        f"_k{topk}_d{d_nope}_{d_rope}_{q_mode}"
    )
  tags: tuple[arg_spec.Tag, ...] = ("primary",) if primary else ()
  q_dim = d_nope if split_q else d_nope + d_rope
  args = {
      "q": ShapeDtype((batch_size, q_len, num_heads, q_dim), q_dtype),
      "k_nope": ShapeDtype((batch_size, kv_len, d_nope), q_dtype),
      "topk_indices": _DistinctTopKInitializer(
          (batch_size, q_len, topk), kv_len, sorted_rows=True
      ),
      "q_rope": (
          ShapeDtype((batch_size, q_len, num_heads, d_rope), q_dtype)
          if split_q
          else None
      ),
      "k_rope": (
          ShapeDtype((batch_size, kv_len, d_rope), q_dtype)
          if d_rope > 0
          else None
      ),
      "attention_sinks": (
          ShapeDtype((num_heads,), jnp.float32) if with_sinks else None
      ),
      "sm_scale": 1.0 / math.sqrt(d_nope + d_rope),
      "topk_is_sorted": True,
  }
  return arg_spec.ArgSpec(
      args=args,
      project="training",
      name=name,
      tags=tags,
  )


ARG_SPECS: Final[tuple[arg_spec.ArgSpec, ...]] = (
    # Compact smoke shapes (suitable for unit tests and quick autotuning).
    _make_training_argspec(
        q_len=16,
        kv_len=256,
        num_heads=8,
        topk=64,
        d_nope=256,
        d_rope=64,
        split_q=False,
    ),
    _make_training_argspec(
        q_len=16,
        kv_len=256,
        num_heads=8,
        topk=64,
        d_nope=512,
        d_rope=64,
        split_q=True,
    ),
    _make_training_argspec(
        q_len=16,
        kv_len=256,
        num_heads=8,
        topk=64,
        d_nope=256,
        d_rope=0,
        split_q=False,
    ),
    # Production DSA Stage-2 long-context shapes (32K - 256K).
    _make_training_argspec(
        q_len=4096,
        kv_len=32768,
        num_heads=128,
        topk=2048,
        d_nope=512,
        d_rope=64,
        split_q=True,
        primary=True,
    ),
    _make_training_argspec(
        q_len=4096,
        kv_len=65536,
        num_heads=128,
        topk=2048,
        d_nope=512,
        d_rope=64,
        split_q=True,
        primary=True,
    ),
    _make_training_argspec(
        q_len=8192,
        kv_len=131072,
        num_heads=128,
        topk=2048,
        d_nope=512,
        d_rope=64,
        split_q=True,
        primary=True,
    ),
    _make_training_argspec(
        q_len=8192,
        kv_len=262144,
        num_heads=128,
        topk=2048,
        d_nope=512,
        d_rope=64,
        split_q=True,
        primary=True,
    ),
    _make_training_argspec(
        q_len=8192,
        kv_len=262144,
        num_heads=128,
        topk=2048,
        d_nope=512,
        d_rope=64,
        split_q=False,
    ),
    _make_training_argspec(
        q_len=32768,
        kv_len=32768,
        num_heads=64,
        topk=512,
        d_nope=512,
        d_rope=0,
        split_q=False,
    ),
    _make_training_argspec(
        q_len=32768,
        kv_len=32768,
        num_heads=32,
        topk=512,
        d_nope=512,
        d_rope=0,
        split_q=False,
    ),
    _make_training_argspec(
        q_len=32768,
        kv_len=32768,
        num_heads=16,
        topk=512,
        d_nope=512,
        d_rope=0,
        split_q=False,
    ),
    _make_training_argspec(
        q_len=32768,
        kv_len=32768,
        num_heads=8,
        topk=512,
        d_nope=512,
        d_rope=0,
        split_q=False,
    ),
)
