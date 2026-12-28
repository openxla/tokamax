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
"""Base class for Lightning Indexer operator."""

import dataclasses
from typing import Any, override

import jax
from jaxtyping import Array, BFloat16, Float, Int, UInt8  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.lightning_indexer import reference
from tokamax._src.ops.lightning_indexer.kernel import config as kernel_config

KVLayout = kernel_config.KVLayout
AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
# `uint8`: FP8 keys + per-token UE8M0 scales, 4 per 32-bit word.
# `bfloat16`: unscaled keys, 2 per 32-bit word.
CacheKV = UInt8[Array, "P _ 4 _"] | BFloat16[Array, "P _ 2 _"]
AbstractCacheKV = (
    UInt8[Array | AbstractArray, "P _ 4 _"]
    | BFloat16[Array | AbstractArray, "P _ 2 _"]
)


@dataclasses.dataclass(frozen=True)
class LightningIndexer[C](
    op.Op[Any, jax.Array | tuple[jax.Array, jax.Array], None, C, Any]
):
  """Tokamax base operator for Lightning Indexer retrieval.

  The score of compressed KV position `j` for query token `t` is
  `s_j * sum_h w[t, h] * relu(q[t, h] . key_j)`, where `s_j` is the per-token
  UE8M0 scale of `uint8` caches (1 for `bfloat16` caches) and `w` is
  `indexer_weights` (1 for every head when None).

  A query token at position `pos` sees compressed positions
  `[0, pos // compression_ratio]`, or only the completed blocks
  `[0, (pos + 1) // compression_ratio)` with `complete_blocks_only=True`.
  With `sorted=False` each row holds the same indices in an unspecified order
  (still followed by the `-1` padding).
  """

  @override
  @jaxtyping.jaxtyped
  def bind(
      self,
      q: Float[Array | AbstractArray, "T H D"],
      indexer_weights: Float[Array | AbstractArray, "T H"] | None,
      cache_kv: AbstractCacheKV,
      seq_lens: Int[Array | np.ndarray | AbstractArray, "B"],
      page_indices: Int[Array | np.ndarray | AbstractArray, "_"],
      cu_q_lens: Int[Array | np.ndarray | AbstractArray, "_"],
      distribution: Int[Array | np.ndarray | AbstractArray, "3"],
      *,
      k: int,
      compression_ratio: int = 1,
      kv_layout: KVLayout | str = KVLayout.HEAD_ALONG_SUBLANE,
      cp_size: int = 1,
      cp_rank: Int[Array | AbstractArray, ""] | int = 0,
      interleave_size: int = 1,
      return_scores: bool = False,
      uniform_q_len: int | None = None,
      complete_blocks_only: bool = False,
      sorted: bool = True,  # pylint: disable=redefined-builtin
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates input shapes and binds arguments for Lightning Indexer."""
    if k <= 0:
      raise ValueError(f"k must be positive, got {k}.")
    if (
        compression_ratio < 1
        or (compression_ratio & (compression_ratio - 1)) != 0
    ):
      raise ValueError("compression_ratio must be a power of 2.")
    if cp_size < 1:
      raise ValueError(f"cp_size must be >= 1, got {cp_size}.")
    if cp_size > 1 and interleave_size % compression_ratio != 0:
      raise ValueError(
          f"interleave_size ({interleave_size}) must be a multiple of "
          f"compression_ratio ({compression_ratio})."
      )
    if cu_q_lens.shape[0] != seq_lens.shape[0] + 1:
      raise ValueError(
          f"cu_q_lens length ({cu_q_lens.shape[0]}) must be"
          f" seq_lens length ({seq_lens.shape[0]}) + 1."
      )
    if page_indices.shape[0] % seq_lens.shape[0] != 0:
      raise ValueError(
          f"page_indices length ({page_indices.shape[0]}) must be divisible by"
          f" max_num_seqs ({seq_lens.shape[0]})."
      )
    kv_layout = KVLayout.parse(kv_layout)

    return super().bind(
        q=q,
        indexer_weights=indexer_weights,
        cache_kv=cache_kv,
        seq_lens=seq_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        k=k,
        compression_ratio=compression_ratio,
        kv_layout=kv_layout,
        cp_size=cp_size,
        cp_rank=cp_rank,
        interleave_size=interleave_size,
        return_scores=return_scores,
        uniform_q_len=uniform_q_len,
        complete_blocks_only=complete_blocks_only,
        sorted=sorted,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q: Float[Array, "T H D"],
      indexer_weights: Float[Array, "T H"] | None,
      cache_kv: CacheKV,
      seq_lens: Int[Array, "B"],
      page_indices: Int[Array, "_"],
      cu_q_lens: Int[Array, "_"],
      distribution: Int[Array, "3"],
      *,
      k: int,
      compression_ratio: int = 1,
      kv_layout: KVLayout | str = KVLayout.HEAD_ALONG_SUBLANE,
      cp_size: int = 1,
      cp_rank: Int[Array, ""] | int = 0,
      interleave_size: int = 1,
      return_scores: bool = False,
      uniform_q_len: int | None = None,
      complete_blocks_only: bool = False,
      sorted: bool = True,  # pylint: disable=redefined-builtin
      return_residuals: bool = False,
      config: C,
  ) -> tuple[jax.Array | tuple[jax.Array, jax.Array], None]:
    del return_residuals, config
    out = reference.lightning_indexer(
        q=q,
        indexer_weights=indexer_weights,
        cache_kv=cache_kv,
        seq_lens=seq_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        k=k,
        compression_ratio=compression_ratio,
        kv_layout=kv_layout,
        cp_size=cp_size,
        cp_rank=cp_rank,
        interleave_size=interleave_size,
        return_scores=return_scores,
        uniform_q_len=uniform_q_len,
        complete_blocks_only=complete_blocks_only,
        sorted=sorted,
    )
    return out, None
