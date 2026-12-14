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
"""Test inputs and float64 NumPy oracles for the indexer KD ops."""

from typing import Any

import jax.numpy as jnp
import numpy as np

_EPS = 1e-8


def _segments(rng: np.random.Generator, n: int, num_segments: int):
  cuts = np.sort(rng.choice(np.arange(1, n), num_segments - 1, replace=False))
  return np.searchsorted(cuts, np.arange(n), side="right").astype(np.int32)


def make_dense_inputs(
    *,
    T: int,
    S: int,
    H: int,
    C: int,
    J: int,
    D: int,
    batch: tuple[int, ...] = (),
    dtype: Any = jnp.float32,
    num_segments: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
  """Random inputs with bottom-right aligned queries."""
  rng = np.random.default_rng(seed)
  # Scaled so that both softmaxes are neither flat nor one-hot.
  arrays = dict(
      q_abs=rng.standard_normal((*batch, T, H, C)) * (2.0 / np.sqrt(C)),
      latents=rng.standard_normal((*batch, S, C)),
      qi=rng.standard_normal((*batch, T, J, D)) * (2.0 / np.sqrt(D)),
      w=rng.standard_normal((*batch, T, J)) * (2.0 / np.sqrt(J)),
      k=rng.standard_normal((*batch, S, D)),
  )
  out = {name: jnp.asarray(x, dtype) for name, x in arrays.items()}
  if num_segments > 1:
    kv_seg = np.stack([
        _segments(rng, S, num_segments)
        for _ in range(int(np.prod(batch, dtype=np.int64)))
    ]).reshape(*batch, S)
    out["q_segment_ids"] = jnp.asarray(kv_seg[..., S - T :])
    out["kv_segment_ids"] = jnp.asarray(kv_seg)
  return out


def _softmax(x: np.ndarray) -> np.ndarray:
  e = np.exp(x - x.max(axis=-1, keepdims=True))
  return e / e.sum(axis=-1, keepdims=True)


def _row_kl(q_abs, latents, qi, w, k) -> float:
  """KL of one query over the given keys (rows of `latents` and `k`)."""
  if latents.shape[0] == 0:
    return 0.0
  H = q_abs.shape[0]
  z = q_abs @ latents.T  # [H, n]
  p = _softmax(z).sum(axis=0) / (H + _EPS)
  score = (np.maximum(qi @ k.T, 0.0) * w[:, None]).sum(axis=0)
  q = _softmax(score)
  return float(np.sum(p * (np.log(p + _EPS) - np.log(q + _EPS))))


def _f64(x):
  return None if x is None else np.asarray(x, np.float64)


def dense_oracle(
    q_abs, latents, qi, w, k, q_segment_ids=None, kv_segment_ids=None
) -> np.ndarray:
  """Float64 dense KD loss `[*B, T]` with default query positions."""
  q_abs, latents, qi, w, k = map(_f64, (q_abs, latents, qi, w, k))
  *batch, T, _, _ = q_abs.shape
  S = latents.shape[-2]
  num = int(np.prod(batch, dtype=np.int64))
  def flat(x):
    return x.reshape(num, *x.shape[len(batch) :])
  q_abs, latents, qi, w, k = map(flat, (q_abs, latents, qi, w, k))
  if q_segment_ids is None:
    q_seg, kv_seg = np.zeros((num, T)), np.zeros((num, S))
  else:
    q_seg = flat(np.asarray(q_segment_ids))
    kv_seg = flat(np.asarray(kv_segment_ids))
  out = np.zeros((num, T))
  for b in range(num):
    for t in range(T):
      vis = (np.arange(S) <= t + S - T) & (kv_seg[b] == q_seg[b, t])
      out[b, t] = _row_kl(
          q_abs[b, t], latents[b][vis], qi[b, t], w[b, t], k[b][vis]
      )
  return out.reshape(*batch, T)
