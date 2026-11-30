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
"""Base class and interface for Batched Ragged Paged Attention (bRPA)."""

import dataclasses
from typing import Any, ClassVar, TypeVar
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, Shaped, UInt  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.batched_rpa import reference
from tokamax._src.ops.batched_rpa.kernel.configs import AttentionScope
from tokamax._src.ops.batched_rpa.kernel.configs import BlockSizes
from tokamax._src.ops.batched_rpa.kernel.configs import KVLayout
from tokamax._src.ops.batched_rpa.kernel.configs import RpaCase
from typing_extensions import override

_Config = TypeVar("_Config")

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray | np.ndarray


def _validate_head_dims(
    head_dim: int, kv_head_dim: int, keys_dtype: Any
) -> None:
  """Validates head dimension compatibility between Q and KV."""
  if keys_dtype == jnp.uint8:
    if kv_head_dim != head_dim // 2:
      raise ValueError(
          f"Packed uint8 KV head dim must be head_dim // 2 ({head_dim // 2}),"
          f" got {kv_head_dim} (head_dim={head_dim})"
      )
  elif head_dim != kv_head_dim:
    raise ValueError(
        f"Head dim mismatch: query head_dim={head_dim} vs"
        f" kv_head_dim={kv_head_dim}"
    )


@dataclasses.dataclass(frozen=True)
class BatchedRpa(op.Op[Any, Any, None, _Config, Any]):
  """Batched Ragged Paged Attention (bRPA) base operator.

  Supports batched multi-head and grouped-query attention for mixed prefill and
  decode workloads with ragged sequence lengths and paged KV cache.
  """

  supports_batched_args_capture: ClassVar[bool] = False

  @jaxtyping.jaxtyped
  def bind(
      self,
      queries: Float[
          Array | AbstractArray, "total_q_tokens num_q_heads head_dim"
      ],
      keys: (
          Float[Array | AbstractArray, "total_q_tokens num_kv_heads k_head_dim"]
          | Int[Array | AbstractArray, "total_q_tokens num_kv_heads k_head_dim"]
          | UInt[
              Array | AbstractArray, "total_q_tokens num_kv_heads k_head_dim"
          ]
      ),
      values: (
          Float[Array | AbstractArray, "total_q_tokens num_kv_heads v_head_dim"]
          | Int[Array | AbstractArray, "total_q_tokens num_kv_heads v_head_dim"]
          | UInt[
              Array | AbstractArray, "total_q_tokens num_kv_heads v_head_dim"
          ]
      ),
      kv_cache: Shaped[Array | AbstractArray, "..."],
      kv_lens: Int[Array | AbstractArray, "max_num_seqs"],
      page_indices: Int[Array | AbstractArray, "total_page_indices"],
      cu_q_lens: Int[Array | AbstractArray, "max_num_seqs_plus_one"],
      distribution: Int[Array | AbstractArray, "3"],
      attention_sink: Float[Array | AbstractArray, "num_q_heads"] | None = None,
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
      dynamic_k_scale: Shaped[Array | AbstractArray, "..."] | None = None,
      dynamic_v_scale: Shaped[Array | AbstractArray, "..."] | None = None,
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
      subspace_k_rot_dim: int | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates structural dimensions and binds input arguments."""
    _, num_q_heads, head_dim = queries.shape
    _, num_kv_heads, k_head_dim = keys.shape
    v_head_dim = values.shape[2]
    effective_subspace = (
        subspace_k_rot_dim
        if subspace_k_rot_dim is not None
        else (k_head_dim if k_head_dim < v_head_dim else None)
    )
    if effective_subspace is not None:
      if keys.shape[:2] != values.shape[:2]:
        raise ValueError(f"Keys {keys.shape[:2]} != Values {values.shape[:2]}")
      if k_head_dim != effective_subspace or v_head_dim != head_dim:
        raise ValueError(
            "Subspace-RPA head dim mismatch: expected k_head_dim="
            f"{effective_subspace} and v_head_dim={head_dim}, got"
            f" {k_head_dim=} and {v_head_dim=}"
        )
    else:
      _validate_head_dims(head_dim, k_head_dim, keys.dtype)
      assert (
          keys.shape == values.shape
      ), f"Keys {keys.shape} != Values {values.shape}"
    assert num_q_heads % num_kv_heads == 0, (
        f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads"
        f" ({num_kv_heads})"
    )
    assert (
        cu_q_lens.shape[0] == kv_lens.shape[0] + 1
    ), "cu_q_lens must have len(kv_lens) + 1"
    if attention_sink is not None:
      assert attention_sink.shape == (num_q_heads,), (
          f"attention_sink shape {attention_sink.shape} must match"
          f" (num_q_heads,)=({num_q_heads},)"
      )

    return super().bind(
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
        subspace_k_rot_dim=subspace_k_rot_dim,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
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
      subspace_k_rot_dim: int | None = None,
      return_residuals: bool = False,
      config: _Config | None = None,
  ) -> tuple[
      tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array], None
  ]:
    """Invokes standard reference implementation."""
    del config, return_residuals
    ref_res = reference.batched_ragged_paged_attention_reference(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        attention_sink=attention_sink,
        use_causal_mask=use_causal_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        mask_value=mask_value,
        out_dtype=out_dtype,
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
        decode_query_size=decode_query_size,
        skip_kv_update=skip_kv_update,
        kv_layout=kv_layout,
        cp_group_size=cp_group_size,
        cp_rank=cp_rank,
        attention_scope=attention_scope,
        return_lse=return_lse,
        quantize_p=quantize_p,
        subspace_k_rot_dim=subspace_k_rot_dim,
    )
    if return_lse:
      return (ref_res[0], ref_res[1], ref_res[2]), None
    return (ref_res[0], ref_res[1]), None
