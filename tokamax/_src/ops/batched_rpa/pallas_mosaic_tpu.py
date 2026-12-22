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
"""Tokamax operator wrapper for Pallas Mosaic TPU Batched RPA."""

import itertools
import math
from typing import Annotated, Any, ClassVar
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.batched_rpa import base
from tokamax._src.ops.batched_rpa.kernel import configs as rpa_configs
from tokamax._src.ops.batched_rpa.kernel import scheduler as rpa_scheduler
from tokamax._src.ops.batched_rpa.kernel import scheduler_cp as rpa_scheduler_cp
from tokamax._src.ops.batched_rpa.kernel import wrapper as rpa_wrapper
from typing_extensions import override


def _build_scheduler_and_extra_scalars(
    cp_group_size: int | None,
    cp_rank: jax.Array | None,
    attention_scope: base.AttentionScope,
) -> tuple[Any, tuple[jax.Array, ...]]:
  """Builds execution scheduler and extra scalars for RPA."""
  if cp_group_size is not None:
    if cp_rank is None:
      raise ValueError("cp_rank must be provided when cp_group_size is set")
    if attention_scope == base.AttentionScope.CACHE_ONLY:
      scheduler = rpa_scheduler_cp.StripedCacheScheduler(
          cp_group_size=cp_group_size
      )
    elif attention_scope == base.AttentionScope.NEW_TOKENS_ONLY:
      scheduler = rpa_scheduler_cp.StripedNewTokensScheduler(
          cp_group_size=cp_group_size
      )
    else:
      raise ValueError(
          "Context Parallel does not support AttentionScope.FULL where"
          " cache is sharded but current tokens is sequential"
      )
    extra_scalars = (jnp.reshape(cp_rank, (1,)),)
    return scheduler, extra_scalars

  if cp_rank is not None:
    raise ValueError("cp_group_size must be set when cp_rank is provided")
  if attention_scope != base.AttentionScope.FULL:
    raise ValueError(
        f"attention_scope={attention_scope} requires cp_group_size to be set"
    )
  return rpa_scheduler.BaseScheduler(), ()


def _next_pow2(n: int) -> int:
  return 1 << (max(1, n) - 1).bit_length()


@pydantic.dataclasses.dataclass(frozen=True)
class Config:
  """Autotuning parameters for Batched RPA Mosaic TPU kernel.

  The 6 block-size fields must be either all `None` (delegating to the kernel's
  `tuning.select_block_sizes()`) or all set.

  Attributes:
    prefill_bq_sz: Query block size for prefill/mixed sequences, or `None` to
      use kernel heuristics.
    prefill_bq_c_sz: Causal query block size for prefill/mixed sequences, or
      `None` to use kernel heuristics.
    decode_bkv_sz: KV block size for decode sequences, or `None` to use kernel
      heuristics.
    prefill_bkv_sz: KV block size for prefill/mixed sequences, or `None` to use
      kernel heuristics.
    decode_batch_size: Number of decode sequences processed per block, or `None`
      to use kernel heuristics.
    prefill_batch_size: Number of prefill/mixed sequences processed per block,
      or `None` to use kernel heuristics.
  """

  # Prefill block tuning
  prefill_bq_sz: Annotated[int, pydantic.Field(gt=0, multiple_of=16)] | None = (
      None
  )
  prefill_bq_c_sz: (
      Annotated[int, pydantic.Field(gt=0, multiple_of=16)] | None
  ) = None
  # KV tile configuration (separate for decode and prefill)
  decode_bkv_sz: (
      Annotated[int, pydantic.Field(gt=0, multiple_of=128)] | None
  ) = None
  prefill_bkv_sz: (
      Annotated[int, pydantic.Field(gt=0, multiple_of=128)] | None
  ) = None
  # Batch sizes (decode uses bq_sz=decode_query_size, bq_c_sz=decode_query_size)
  decode_batch_size: Annotated[int, pydantic.Field(gt=0)] | None = None
  prefill_batch_size: Annotated[int, pydantic.Field(gt=0)] | None = None

  def __post_init__(self):
    block_fields = (
        self.prefill_bq_sz,
        self.prefill_bq_c_sz,
        self.decode_bkv_sz,
        self.prefill_bkv_sz,
        self.decode_batch_size,
        self.prefill_batch_size,
    )
    if not (
        all(field is None for field in block_fields)
        or all(field is not None for field in block_fields)
    ):
      raise ValueError(
          "Block-size fields (prefill_bq_sz, prefill_bq_c_sz, decode_bkv_sz,"
          " prefill_bkv_sz, decode_batch_size, prefill_batch_size) must be"
          " either all None or all set."
      )
    if (
        self.prefill_bq_c_sz is not None
        and self.prefill_bq_sz is not None
        and self.prefill_bq_c_sz > self.prefill_bq_sz
    ):
      raise ValueError(
          f"{self.prefill_bq_c_sz=} cannot be greater than"
          f" {self.prefill_bq_sz=}."
      )

  def to_block_sizes(
      self, decode_query_size: int
  ) -> tuple[rpa_configs.BlockSizes | None, rpa_configs.BlockSizes | None]:
    """Returns `(decode, prefill)` BlockSizes, or `(None, None)` when unset."""
    if (
        self.prefill_bq_sz is None
        or self.prefill_bq_c_sz is None
        or self.decode_bkv_sz is None
        or self.prefill_bkv_sz is None
        or self.decode_batch_size is None
        or self.prefill_batch_size is None
    ):
      return None, None
    return (
        rpa_configs.BlockSizes(
            bq_sz=decode_query_size,
            bq_c_sz=decode_query_size,
            bkv_sz=self.decode_bkv_sz,
            batch_size=self.decode_batch_size,
        ),
        rpa_configs.BlockSizes(
            bq_sz=self.prefill_bq_sz,
            bq_c_sz=self.prefill_bq_c_sz,
            bkv_sz=self.prefill_bkv_sz,
            batch_size=self.prefill_batch_size,
        ),
    )


def _parse_kv_layout(
    kv_layout: base.KVLayout | str | None,
) -> base.KVLayout:
  """Resolves `kv_layout` to a `KVLayout` enum."""
  if kv_layout is None:
    return base.KVLayout.HEAD_ALONG_SUBLANE
  if isinstance(kv_layout, base.KVLayout):
    return kv_layout
  try:
    return base.KVLayout[kv_layout]
  except KeyError:
    return base.KVLayout(kv_layout)


def _bkv_choices_for_shape(
    kv_cache: Any,
    page_indices: Any,
    num_seqs: int,
    kv_layout: base.KVLayout,
    base_choices: tuple[int, ...],
) -> tuple[int, ...]:
  """Caps and page-aligns `bkv_sz` candidates for the given input shapes."""
  if kv_cache is None or page_indices is None:
    return base_choices
  page_size = (
      kv_cache.shape[4]
      if kv_layout == base.KVLayout.SEQ_ALONG_LANE
      else kv_cache.shape[1]
  )
  pages_per_seq = page_indices.shape[0] // max(1, num_seqs)
  max_bkv = _next_pow2(pages_per_seq * page_size)
  choices = tuple(bkv for bkv in base_choices if bkv <= max_bkv) or (
      base_choices[0],
  )
  if page_size > 0:
    aligned = tuple(bkv for bkv in choices if bkv % page_size == 0)
    choices = aligned or (math.lcm(256, page_size),)
  return choices


class PallasTpuBatchedRpa(base.BatchedRpa[Config]):
  """Tokamax operator wrapper for Batched Ragged Paged Attention on TPU."""

  config_cls: ClassVar[type[Config]] = Config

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
      decode_block_sizes: base.BlockSizes | None = None,
      prefill_block_sizes: base.BlockSizes | None = None,
      vmem_limit_bytes: int | None = None,
      debug_mode: bool = False,
      out_dtype: Any = None,
      use_causal_mask: bool = True,
      skip_kv_update: bool = False,
      kv_layout: base.KVLayout | str = base.KVLayout.HEAD_ALONG_SUBLANE,
      decode_query_size: int = 1,
      cp_group_size: int | None = None,
      cp_rank: jax.Array | None = None,
      attention_scope: base.AttentionScope | str = base.AttentionScope.FULL,
      return_lse: bool = False,
      quantize_p: bool = False,
      decode_only: bool = False,
      return_residuals: bool = False,
      config: Config | None = None,
  ) -> tuple[
      tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array], None
  ]:
    del return_residuals
    assert config is not None, "Config must be supplied."

    if isinstance(attention_scope, base.AttentionScope):
      effective_attention_scope = attention_scope
    elif isinstance(attention_scope, str):
      try:
        effective_attention_scope = base.AttentionScope[attention_scope]
      except KeyError:
        effective_attention_scope = base.AttentionScope(attention_scope)
    else:
      effective_attention_scope = base.AttentionScope.FULL

    effective_kv_layout = _parse_kv_layout(kv_layout)

    cfg_decode_block_sizes, cfg_prefill_block_sizes = config.to_block_sizes(
        decode_query_size
    )
    if decode_block_sizes is None:
      decode_block_sizes = cfg_decode_block_sizes
    if prefill_block_sizes is None:
      prefill_block_sizes = cfg_prefill_block_sizes

    scheduler, extra_scalars = _build_scheduler_and_extra_scalars(
        cp_group_size=cp_group_size,
        cp_rank=cp_rank,
        attention_scope=effective_attention_scope,
    )

    result = rpa_wrapper.ragged_paged_attention(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        attention_sink=attention_sink,
        scheduler=scheduler,
        extra_scalars=extra_scalars,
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
        skip_kv_update=skip_kv_update,
        kv_layout=effective_kv_layout,
        decode_query_size=decode_query_size,
        return_lse=return_lse,
        quantize_p=quantize_p,
        decode_only=decode_only,
    )

    if return_lse:
      return (result[0], result[1], result[2]), None  # pyrefly: ignore[bad-index] # https://github.com/jax-ml/jax/pull/14688
    return (result[0], result[1]), None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    """Delegates tile selection to the kernel's `select_block_sizes`."""
    del ba
    return Config()

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    """Search space for autotuning configurations across TPU generations."""
    args = ba.arguments
    queries = args.get("queries")
    kv_cache = args.get("kv_cache")
    kv_lens = args.get("kv_lens")
    page_indices = args.get("page_indices")
    kv_layout = _parse_kv_layout(
        args.get("kv_layout", base.KVLayout.HEAD_ALONG_SUBLANE)
    )

    prefill_bq_choices = (64, 128, 256)
    bkv_choices = (256, 512, 1024, 2048)
    decode_bs_choices = (4, 8)
    prefill_bs_choices = (1, 2)

    if queries is not None:
      max_bq = _next_pow2(queries.shape[0])
      prefill_bq_choices = (
          tuple(bq for bq in prefill_bq_choices if bq <= max_bq)
          or (prefill_bq_choices[0],)
      )

    if kv_lens is not None:
      num_seqs = kv_lens.shape[0]
      max_bs = _next_pow2(num_seqs)
      decode_bs_choices = (
          tuple(bs for bs in decode_bs_choices if bs <= max_bs)
          or (min(decode_bs_choices[0], max(1, num_seqs)),)
      )
      prefill_bs_choices = tuple(
          bs for bs in prefill_bs_choices if bs <= max_bs
      )
      bkv_choices = _bkv_choices_for_shape(
          kv_cache, page_indices, num_seqs, kv_layout, bkv_choices
      )

    if args.get("decode_only"):
      prefill_bq_choices = (prefill_bq_choices[0],)
      prefill_bkv_choices = (bkv_choices[0],)
      prefill_bs_choices = (prefill_bs_choices[0],)
    else:
      prefill_bkv_choices = bkv_choices

    configs = itertools.product(
        prefill_bq_choices,
        bkv_choices,
        prefill_bkv_choices,
        decode_bs_choices,
        prefill_bs_choices,
    )
    return {
        Config(
            prefill_bq_sz=prefill_bq,
            prefill_bq_c_sz=min(64, prefill_bq),
            decode_bkv_sz=decode_bkv,
            prefill_bkv_sz=prefill_bkv,
            decode_batch_size=decode_bs,
            prefill_batch_size=prefill_bs,
        )
        for prefill_bq, decode_bkv, prefill_bkv, decode_bs, prefill_bs in (
            configs
        )
        if decode_bkv >= prefill_bkv
    }

  @override
  def supported_on(self, device: jax.Device) -> bool:
    """Checks device hardware compatibility."""
    return device.platform == "tpu" and pltpu.get_tpu_info().generation >= 5
