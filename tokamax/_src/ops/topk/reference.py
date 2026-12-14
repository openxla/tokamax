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
"""Pure JAX reference implementation for TopK operator."""

import functools
import jax
import jax.numpy as jnp


@functools.partial(
    jax.jit,
    static_argnames=("k", "return_scores", "ordered", "shape"),
)
def topk(
    scores: jax.Array,
    k: int,
    row_lengths: jax.Array | None = None,
    *,
    return_scores: bool = False,
    ordered: bool = False,
    shape: tuple[int, int] | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Pure JAX reference implementation for TopK.

  Args:
    scores: Input scores of shape (b, n) (or any shape holding b * n elements
      when `shape=(b, n)` is set), with float32 dtype or int32 holding raw
      float32 bits.
    k: Number of top elements to select per row.
    row_lengths: Optional int32 array of shape (b,) specifying the effective
      length of each row. Defaults to n for all rows. Positions at or beyond
      row_lengths and -inf scores are never selected.
    return_scores: If True, also returns the selected scores as int32 raw
      float32 bits (-inf bits in padded slots).
    ordered: If True, the indices of each row are ascending, a tie at the k-th
      score keeps the lowest columns, and -0.0 ties with +0.0 (and is returned
      as +0.0). Otherwise the order and the tie-breaking are unspecified.
    shape: If set to (b, n), scores may have any shape holding b * n elements
      and is read as those rows in row-major order.

  Returns:
    Top-k column indices of shape (b, k) with int32 dtype, -1 suffix-padded
    when fewer than k eligible elements exist. If return_scores is True,
    returns (indices, scores_bits) where scores_bits has shape (b, k) and
    int32 dtype.
  """
  if scores.dtype not in (jnp.float32, jnp.int32):
    raise ValueError(f"scores must be f32 or i32, got {scores.dtype}")
  if shape is not None:
    if (
        len(shape) != 2
        or shape[0] < 0
        or shape[1] < 0
        or scores.size != shape[0] * shape[1]
    ):
      raise ValueError(f"scores of shape {scores.shape} do not hold {shape=}")
    scores = scores.reshape(shape)
  if scores.ndim != 2:
    raise ValueError(f"scores must be 2D, got {scores.shape}")

  b, n = scores.shape
  scores_f32 = (
      jax.lax.bitcast_convert_type(scores, jnp.float32)
      if scores.dtype == jnp.int32
      else scores
  )

  if row_lengths is None:
    eff_lengths = jnp.full((b,), n, dtype=jnp.int32)
  else:
    eff_lengths = jnp.clip(row_lengths.astype(jnp.int32), 0, n)

  cols = jnp.arange(n, dtype=jnp.int32)[None, :]
  valid = (cols < eff_lengths[:, None]) & (scores_f32 > -jnp.inf)
  masked_scores = jnp.where(valid, scores_f32, -jnp.inf)

  top_vals, top_idx = jax.lax.top_k(masked_scores, k)
  if ordered:
    # Only the k-th value of lax.top_k is used: the columns it returns for
    # equal scores are not relied on, so the tie is resolved by column here.
    kth = top_vals[:, k - 1 :]
    above = masked_scores > kth
    tied = valid & (masked_scores == kth)
    quota = k - jnp.sum(above, axis=1, keepdims=True, dtype=jnp.int32)
    tie_rank = jnp.cumsum(tied, axis=1, dtype=jnp.int32)
    selected = above | (tied & (tie_rank <= quota))
    # Unselected columns map to n, so the k smallest keys are the selected
    # columns in ascending order followed by n in the empty slots.
    top_idx = -jax.lax.top_k(-jnp.where(selected, cols, n), k)[0]
    live = top_idx < n
    top_vals = jnp.take_along_axis(
        masked_scores, jnp.where(live, top_idx, 0), axis=1
    )
    top_vals = jnp.where(top_vals == 0.0, 0.0, top_vals)
    top_vals = jnp.where(live, top_vals, -jnp.inf)
  indices = jnp.where(
      top_vals > -jnp.inf, top_idx.astype(jnp.int32), jnp.int32(-1)
  )
  if return_scores:
    scores_bits = jax.lax.bitcast_convert_type(top_vals, jnp.int32)
    return indices, scores_bits
  return indices
