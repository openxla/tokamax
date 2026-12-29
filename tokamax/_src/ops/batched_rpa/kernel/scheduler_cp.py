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
"""Context Parallel (CP) schedulers expressed via plain-data `PageOwnership`."""

from collections.abc import Sequence
import dataclasses
from typing import ClassVar

import jax
import jax.numpy as jnp
from tokamax._src.ops.batched_rpa.kernel import configs
from tokamax._src.ops.batched_rpa.kernel import paging
from tokamax._src.ops.batched_rpa.kernel import scheduler
from tokamax._src.ops.batched_rpa.kernel import utils


@dataclasses.dataclass(frozen=True)
class CPScheduler(scheduler.BaseScheduler):
  """Base class for page-striped Context Parallel (CP) schedulers.

  Expects `extra_scalars=(cp_rank,)` where `cp_rank` is an `int32[1]` array
  giving the rank of the current device in the CP group.

  Attributes:
    cp_group_size: Number of devices in the CP group.
  """

  cp_group_size: int

  def get_cp_group_size(self) -> int:
    return self.cp_group_size

  def _get_cp_rank(
      self, extra: Sequence[jax.Array] | Sequence[jax.Ref]
  ) -> jax.Array:
    if not extra:
      raise ValueError(
          f"{type(self).__name__} requires `extra_scalars=(cp_rank,)`."
      )
    return extra[0][0]


@dataclasses.dataclass(frozen=True)
class StripedCacheScheduler(CPScheduler):
  """Attends only to this rank's pre-compacted local KV cache pages."""

  scope: ClassVar[configs.AttentionScope] = configs.AttentionScope.CACHE_ONLY

  def get_kv_lens(
      self,
      kv_lens: jax.Array,
      q_lens: jax.Array,
      page_size: int = 1,
      extra_scalars: Sequence[jax.Array] = (),
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    cp_rank = self._get_cp_rank(extra_scalars)
    global_cache_lens = kv_lens - q_lens
    local_cache_lens = utils.cp_local_cache_len(
        global_cache_lens, self.cp_group_size, cp_rank, page_size
    )
    return local_cache_lens, jnp.zeros_like(q_lens), local_cache_lens


DECODE_WINDOW_BKV_SZ = 512
DEFAULT_DECODE_PARTITION_BKV = 4096
_DECODE_WINDOW_MAX_QUERY_SIZE = 8
_DECODE_WINDOW_PAGE_SIZES = (128, 256)


@dataclasses.dataclass(frozen=True)
class StripedNewTokensScheduler(CPScheduler):
  """Attends to new tokens and writes back only pages owned by `cp_rank`.

  For causal `SEQ_ALONG_LANE` decode with small query blocks (`<= 8` tokens)
  and `page_size in (128, 256)`, this scheduler can run with a `512`-token
  physical KV window while preserving a wider logical KV partition
  (`decode_partition_bkv`, defaulting to `4096`). Each logical tile `j`
  covering `[L, L + P)` (`L = j * P`) selects the page-aligned window origin
  `O = clip(floor(max(kv_cache_len, L) / p) * p, L, L + P - 512)`, keeping the
  logical tile partition and online-softmax split points identical to a
  `P`-token tile while bounding RMW cache fetches and compute to 512 tokens.

  Attributes:
    cp_group_size: Number of devices in the CP group.
    decode_partition_bkv: Logical KV partition width preserved when running
      eligible `DECODE` passes with `bkv_sz == 512`. Set to `None` to disable
      partition-preserving windowing.
  """

  scope: ClassVar[configs.AttentionScope] = (
      configs.AttentionScope.NEW_TOKENS_ONLY
  )
  decode_partition_bkv: int | None = DEFAULT_DECODE_PARTITION_BKV

  def page_ownership(
      self, extra_refs: Sequence[jax.Ref] = ()
  ) -> paging.PageOwnership:
    return paging.PageOwnership(
        group_size=self.cp_group_size,
        rank=self._get_cp_rank(extra_refs),
    )

  def uses_decode_window(self, cfgs: configs.RpaConfigs) -> bool:
    """Returns whether `cfgs` uses the partition-preserving 512-token window."""
    p_bkv = self.decode_partition_bkv
    return (
        p_bkv is not None
        and p_bkv > cfgs.bkv_sz
        and p_bkv % cfgs.serve.page_size == 0
        and cfgs.mode == configs.RpaCase.DECODE
        and cfgs.serve.cp_group_size is not None
        and cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY
        and cfgs.model.causal
        and cfgs.model.sliding_window is None
        and not cfgs.serve.skip_kv_update
        and not cfgs.serve.has_page_bitmask
        and cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
        and cfgs.serve.page_size in _DECODE_WINDOW_PAGE_SIZES
        and cfgs.serve.decode_query_size <= _DECODE_WINDOW_MAX_QUERY_SIZE
        and cfgs.bq_sz <= _DECODE_WINDOW_MAX_QUERY_SIZE
        and cfgs.bkv_sz == DECODE_WINDOW_BKV_SZ
    )

  def adjust_auto_block_sizes(
      self,
      blocks: configs.BlockSizes,
      *,
      model_cfgs: configs.ModelConfigs,
      serve_cfgs: configs.ServingConfigs,
      vmem_limit_bytes: int,
      mode: configs.RpaCase,
  ) -> configs.BlockSizes:
    if blocks.bkv_sz <= DECODE_WINDOW_BKV_SZ:
      return blocks
    candidate_blocks = dataclasses.replace(blocks, bkv_sz=DECODE_WINDOW_BKV_SZ)
    candidate_cfgs = configs.RpaConfigs(
        block=candidate_blocks,
        model=model_cfgs,
        serve=serve_cfgs,
        vmem_limit_bytes=vmem_limit_bytes,
        mode=mode,
    )
    if self.uses_decode_window(candidate_cfgs):
      return candidate_blocks
    return blocks

  def get_logical_bkv_sz(self, cfgs: configs.RpaConfigs) -> int:
    if self.uses_decode_window(cfgs):
      assert self.decode_partition_bkv is not None
      return self.decode_partition_bkv
    return cfgs.bkv_sz

  def get_kv_window_start(
      self,
      k_idx: jax.Array,
      kv_cache_len: jax.Array,
      cfgs: configs.RpaConfigs,
      extra_refs: Sequence[jax.Ref] = (),
  ) -> jax.Array:
    del extra_refs
    if not self.uses_decode_window(cfgs):
      return k_idx * cfgs.bkv_sz
    p_bkv = self.decode_partition_bkv
    assert p_bkv is not None
    logical_start = k_idx * p_bkv
    first_new = jnp.maximum(kv_cache_len, logical_start)
    page_log2 = cfgs.serve.page_size_log2
    anchor = (first_new >> page_log2) << page_log2
    return jnp.clip(anchor, logical_start, logical_start + p_bkv - cfgs.bkv_sz)
