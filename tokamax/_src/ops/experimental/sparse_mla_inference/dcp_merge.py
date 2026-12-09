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
"""In-kernel DCP LSE merge helpers shared with fused sparse MLA exchange."""

from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

LANES = 128
# Merge mode: rows per merged chunk (one bf16 sublane tile).
MERGE_CHUNK_ROWS = 16


def merge_sender_rows(num_cores: int) -> int:
  """Returns sender count padded to whole 8-row sublane tiles."""
  return -(-num_cores // 8) * 8


def merge_weights(recv_ref, w_ref, *, num_cores, word_row, tl, rolled=False):
  """Computes split hi/lo softmax merge weights from received LSE words."""
  n = num_cores
  vdim = recv_ref.shape[-1]
  senders = merge_sender_rows(n)
  if 2 * senders > LANES:
    raise ValueError(
        f"merge_weights needs 2 * merge_sender_rows(num_cores) <= {LANES},"
        f" got num_cores={n} (senders={senders})"
    )
  if tl > LANES:
    raise ValueError(f"merge_weights needs tl <= {LANES}, got {tl}")
  head0 = word_row // MERGE_CHUNK_ROWS * MERGE_CHUNK_ROWS
  sub = lax.broadcasted_iota(jnp.int32, (senders, LANES), 0)
  lse = jnp.full((senders, LANES), -jnp.inf, jnp.float32)

  def take_sender(w, lse):
    head = recv_ref[w, pl.ds(head0, MERGE_CHUNK_ROWS), :].astype(jnp.int32)
    words = head[word_row - head0 : word_row - head0 + 1]
    lo = pltpu.roll(words, vdim - tl, 1)
    bits = lax.shift_left(words, jnp.int32(16)) | (lo & 0xFFFF)
    row = lax.bitcast_convert_type(bits, jnp.float32)[:, :LANES]
    return jnp.where(sub == w, jnp.broadcast_to(row, lse.shape), lse)

  if rolled:
    lse = lax.fori_loop(0, n, take_sender, lse)
  else:
    for w in range(n):
      lse = take_sender(w, lse)
  finite = jnp.isfinite(lse)
  shift = jnp.max(jnp.where(finite, lse, -jnp.inf), axis=0, keepdims=True)
  shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
  weights = jnp.where(finite, jnp.exp(lse - shift), 0.0)
  denom = jnp.sum(weights, axis=0, keepdims=True)
  weights = weights / jnp.where(denom > 0, denom, 1.0)
  w_hi = weights.astype(jnp.bfloat16).astype(jnp.float32)
  w_lo = weights - w_hi
  pad = jnp.zeros((LANES - 2 * senders, LANES), jnp.float32)
  w_ref[...] = jnp.concatenate([w_hi, w_lo, pad], axis=0).T


def merge_chunk(
    recv_ref, w_ref, chunk, live, *, num_cores, part_row, rolled=False
):
  """Merges one MERGE_CHUNK_ROWS chunk of received BF16 partial outputs."""
  n = num_cores
  senders = merge_sender_rows(n)
  if 2 * senders > LANES:
    raise ValueError(
        f"merge_chunk needs 2 * merge_sender_rows(num_cores) <= {LANES},"
        f" got num_cores={n} (senders={senders})"
    )
  start = chunk * MERGE_CHUNK_ROWS
  vdim = recv_ref.shape[-1]
  dynamic = not isinstance(chunk, int)
  if rolled or dynamic:
    start = pl.multiple_of(start, MERGE_CHUNK_ROWS)
  cols = w_ref[pl.ds(start, MERGE_CHUNK_ROWS), :]

  def column(lane):
    if rolled:
      return pltpu.roll(cols, lax.rem(LANES - lane, LANES), 1)[:, :1]
    return cols[:, lane : lane + 1]

  def add_sender(k, acc):
    acc_hi, acc_lo = acc
    first = part_row + start
    if rolled or dynamic:
      first = pl.multiple_of(first, MERGE_CHUNK_ROWS)
    words = recv_ref[k, pl.ds(first, MERGE_CHUNK_ROWS), :]
    part = pltpu.bitcast(words, jnp.bfloat16)
    part = jnp.where(jnp.isnan(part), jnp.bfloat16(0), part).astype(jnp.float32)
    acc_hi = acc_hi + part * column(k)
    acc_lo = acc_lo + part * column(senders + k)
    return acc_hi, acc_lo

  acc = (
      jnp.zeros((MERGE_CHUNK_ROWS, vdim), jnp.float32),
      jnp.zeros((MERGE_CHUNK_ROWS, vdim), jnp.float32),
  )
  if rolled:
    acc_hi, acc_lo = lax.fori_loop(0, n, add_sender, acc)
  else:
    for k in range(n):
      acc = add_sender(k, acc)
    acc_hi, acc_lo = acc
  row = lax.broadcasted_iota(jnp.int32, acc_hi.shape, 0) + start
  merged = jnp.where(row < live, acc_hi + acc_lo, 0.0)
  return merged.astype(jnp.bfloat16)
