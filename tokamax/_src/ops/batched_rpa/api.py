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
"""Public functional and operator API for Batched Ragged Paged Attention."""

from collections.abc import Callable, Sequence
from typing import Any, Literal
import immutabledict
import jax
from tokamax._src.ops.batched_rpa import base
from tokamax._src.ops.batched_rpa.kernel import configs

Implementation = Literal["mosaic_tpu", "reference"]
AttentionScope = configs.AttentionScope
BlockSizes = configs.BlockSizes
KVLayout = configs.KVLayout
RpaCase = configs.RpaCase

_IMPLEMENTATIONS: dict[str, base.BatchedRpa] = dict(reference=base.BatchedRpa())

try:
  from tokamax._src.ops.batched_rpa import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

  _IMPLEMENTATIONS["mosaic_tpu"] = pallas_mosaic_tpu.PallasTpuBatchedRpa()
except ImportError:
  pass

_DEFAULT_IMPLEMENTATIONS: tuple[str, ...] = (
    ("mosaic_tpu", "reference")
    if "mosaic_tpu" in _IMPLEMENTATIONS
    else ("reference",)
)

IMPLEMENTATIONS: immutabledict.immutabledict[str, base.BatchedRpa] = (
    immutabledict.immutabledict(_IMPLEMENTATIONS)
)
del _IMPLEMENTATIONS


def _normalize_implementations(
    implementation: (
        Implementation
        | Callable[..., Any]
        | Sequence[Implementation | Callable[..., Any]]
        | None
    ),
) -> tuple[str | Callable[..., Any], ...]:
  """Normalizes an implementation argument into a non-empty sequence."""
  if implementation is None:
    return _DEFAULT_IMPLEMENTATIONS
  if isinstance(implementation, str) or callable(implementation):
    return (implementation,)
  implementations = tuple(implementation)
  if not implementations:
    raise ValueError("`implementation` must not be an empty sequence.")
  return implementations


def batched_ragged_paged_attention(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    attention_sink: jax.Array | None = None,
    *,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    mask_value: float | None = None,
    use_per_token_scale: bool = False,
    per_token_scale_dtype: Any = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    dynamic_k_scale: jax.Array | None = None,
    dynamic_v_scale: jax.Array | None = None,
    chunk_prefill_size: int | None = None,
    decode_block_sizes: BlockSizes | None = None,
    prefill_block_sizes: BlockSizes | None = None,
    vmem_limit_bytes: int | None = None,
    debug_mode: bool = False,
    out_dtype: Any = None,
    use_causal_mask: bool = True,
    skip_kv_update: bool = False,
    kv_layout: KVLayout | str = KVLayout.HEAD_ALONG_SUBLANE,
    decode_query_size: int = 1,
    cp_group_size: int | None = None,
    cp_rank: jax.Array | None = None,
    attention_scope: AttentionScope | str = AttentionScope.FULL,
    return_lse: bool = False,
    quantize_p: bool = False,
    decode_only: bool = False,
    implementation: (
        Implementation
        | Callable[..., Any]
        | Sequence[Implementation | Callable[..., Any]]
        | None
    ) = None,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
  """Computes batched ragged paged attention using the selected implementation."""
  implementations = _normalize_implementations(implementation)
  kwargs = dict(
      queries=queries,
      keys=keys,
      values=values,
      kv_cache=kv_cache,
      kv_lens=kv_lens,
      page_indices=page_indices,
      cu_q_lens=cu_q_lens,
      distribution=distribution,
      attention_sink=attention_sink,
      sm_scale=sm_scale,
      sliding_window=sliding_window,
      soft_cap=soft_cap,
      mask_value=mask_value,
      use_per_token_scale=use_per_token_scale,
      per_token_scale_dtype=per_token_scale_dtype,
      q_scale=q_scale,
      k_scale=k_scale,
      v_scale=v_scale,
      dynamic_k_scale=dynamic_k_scale,
      dynamic_v_scale=dynamic_v_scale,
      chunk_prefill_size=chunk_prefill_size,
      decode_block_sizes=decode_block_sizes,
      prefill_block_sizes=prefill_block_sizes,
      vmem_limit_bytes=vmem_limit_bytes,
      debug_mode=debug_mode,
      out_dtype=out_dtype,
      use_causal_mask=use_causal_mask,
      skip_kv_update=skip_kv_update,
      kv_layout=kv_layout,
      decode_query_size=decode_query_size,
      cp_group_size=cp_group_size,
      cp_rank=cp_rank,
      attention_scope=attention_scope,
      return_lse=return_lse,
      quantize_p=quantize_p,
      decode_only=decode_only,
  )

  errors = []
  for impl in implementations:
    if isinstance(impl, str):
      if impl not in IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation: {impl}. You may need to add a dependency"
            " on the corresponding backend."
        )
      impl_fn = IMPLEMENTATIONS[impl]
    else:
      impl_fn = impl

    try:
      return impl_fn(**kwargs)
    except NotImplementedError as e:
      if len(implementations) == 1:
        raise
      errors.append(e)

  raise ExceptionGroup("all implementations failed", errors)


ragged_paged_attention = batched_ragged_paged_attention
