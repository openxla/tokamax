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
"""Shared fp32 reference helpers for jagged HSTU tests and benchmarks."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.jagged_hstu import base


def pack_dense_output(
    dense: jax.Array,
    lengths: Sequence[int],
) -> jax.Array:
  """Packs a dense `[B, H, N, D]` attention output into `[T, H, D]`."""
  non_empty = [
      dense[index, :, :length, :].transpose(1, 0, 2)
      for index, length in enumerate(lengths)
      if length > 0
  ]
  if not non_empty:
    return jnp.zeros((0, dense.shape[1], dense.shape[3]), dtype=dense.dtype)
  return jnp.concatenate(non_empty, axis=0)


def fp32_reference_fwd_and_bwd(
    q_bf16: jax.Array,
    k_bf16: jax.Array,
    v_bf16: jax.Array,
    do_bf16: jax.Array,
    offsets: jax.Array,
    targets: jax.Array,
    lengths: Sequence[int],
    *,
    max_seq_len: int,
    alpha: float,
    inv_n: float,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
  """Computes exact IEEE fp32 forward and VJP gradients on bf16 inputs."""
  q_f32 = q_bf16.astype(jnp.float32)
  k_f32 = k_bf16.astype(jnp.float32)
  v_f32 = v_bf16.astype(jnp.float32)
  do_f32 = do_bf16.astype(jnp.float32)

  with jax.default_matmul_precision("float32"):

    def fwd_fn(q_: jax.Array, k_: jax.Array, v_: jax.Array) -> jax.Array:
      dense = base.jagged_hstu_attention_reference(
          q_, k_, v_, offsets, targets, max_seq_len, alpha, inv_n
      )
      return pack_dense_output(dense, lengths)

    out_f32, pullback = jax.vjp(fwd_fn, q_f32, k_f32, v_f32)
    dq_f32, dk_f32, dv_f32 = pullback(do_f32)

  return (
      np.asarray(out_f32, dtype=np.float32),
      (
          np.asarray(dq_f32, dtype=np.float32),
          np.asarray(dk_f32, dtype=np.float32),
          np.asarray(dv_f32, dtype=np.float32),
      ),
  )


def fp32_reference_fwd_and_bwd_per_sequence(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    do: jax.Array,
    lengths: Sequence[int],
    num_targets: Sequence[int],
    *,
    alpha: float,
    inv_n: float,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
  """Runs `fp32_reference_fwd_and_bwd` one sequence at a time."""
  outputs = []
  grad_parts = []
  begin = 0
  for length, targets in zip(lengths, num_targets, strict=True):
    if length == 0:
      continue
    rows = slice(begin, begin + length)
    out_seq, gradients = fp32_reference_fwd_and_bwd(
        q[rows],
        k[rows],
        v[rows],
        do[rows],
        jnp.asarray([0, length], dtype=jnp.int32),
        jnp.asarray([targets], dtype=jnp.int32),
        [length],
        max_seq_len=length,
        alpha=alpha,
        inv_n=inv_n,
    )
    outputs.append(out_seq)
    grad_parts.append(gradients)
    begin += length
  if not outputs:
    return (
        np.zeros((0, q.shape[1], v.shape[2]), dtype=np.float32),
        (
            np.zeros((0, q.shape[1], q.shape[2]), dtype=np.float32),
            np.zeros((0, k.shape[1], k.shape[2]), dtype=np.float32),
            np.zeros((0, v.shape[1], v.shape[2]), dtype=np.float32),
        ),
    )
  out = np.concatenate(outputs, axis=0)
  dq, dk, dv = (
      np.concatenate(grads, axis=0) for grads in zip(*grad_parts, strict=True)
  )
  return out, (dq, dk, dv)
