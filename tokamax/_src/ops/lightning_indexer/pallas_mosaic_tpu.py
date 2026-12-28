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
"""Pallas Mosaic TPU operator wrapper for Lightning Indexer."""

import dataclasses
import itertools
import math
from typing import Annotated, ClassVar, override

import jax
from jax.experimental.pallas import tpu as pltpu
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.lightning_indexer import base
from tokamax._src.ops.lightning_indexer.kernel import config as kernel_config
from tokamax._src.ops.lightning_indexer.kernel import streamindex_topk as kernel_lib
from tokamax._src.ops.lightning_indexer.kernel import tc_topk

KVLayout = kernel_config.KVLayout


def _tc_topk_shape_params(ba: op.BoundArguments) -> tuple[int, int, int, int]:
  """Returns `(num_tokens, max_num_seqs, pages_per_seq, page_size)`.

  `page_size` is the number of compressed KV positions per cache page.

  Args:
    ba: Bound arguments of the Lightning Indexer op.
  """
  q = ba.arguments["q"]
  cache_kv = ba.arguments["cache_kv"]
  seq_lens = ba.arguments["seq_lens"]
  page_indices = ba.arguments["page_indices"]
  kv_layout = KVLayout.parse(
      ba.arguments.get("kv_layout", KVLayout.HEAD_ALONG_SUBLANE)
  )
  max_num_seqs = seq_lens.shape[0]
  pages_per_seq = max(1, page_indices.shape[0] // max_num_seqs)
  if kv_layout == KVLayout.SEQ_ALONG_LANE:
    page_size = cache_kv.shape[-1]
  else:
    page_size = cache_kv.shape[1] * cache_kv.shape[2]
  return q.shape[0], max_num_seqs, pages_per_seq, page_size


def _tc_kv_pages(max_pages: int, pages_per_seq: int, page_size: int) -> int:
  """KV pages per block: `<= max_pages` when possible, 128-lane aligned."""
  pages_per_lane_tile = 128 // math.gcd(page_size, 128)
  pages = min(max_pages, pages_per_seq)
  return max(1, -(-pages // pages_per_lane_tile)) * pages_per_lane_tile


def _use_tc_topk(
    cache_kv: jax.Array | base.AbstractArray, complete_blocks_only: bool
) -> bool:
  """Returns whether to score and select top-k on the TensorCore.

  TPUs without a full SparseCore always use the TensorCore kernel, as do
  unscaled (`bfloat16`) caches and `complete_blocks_only`, which only the
  TensorCore kernel supports.

  Args:
    cache_kv: The KV cache (or its abstract value).
    complete_blocks_only: Whether tokens only see completed blocks.
  """
  return (
      not tc_topk.has_full_sparsecore_topk()
      or not kernel_lib.is_scaled_kv_cache(cache_kv.dtype)
      or complete_blocks_only
  )


def _ba_use_tc_topk(ba: op.BoundArguments) -> bool:
  return _use_tc_topk(
      ba.arguments["cache_kv"],
      ba.arguments.get("complete_blocks_only", False),
  )


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Autotuning and execution configuration for Lightning Indexer Pallas TPU kernel."""

  num_kv_pages_per_block: tuple[int, int, int] | int = (1, 1, 1)
  num_queries_per_block: tuple[int, int, int] | int = (1, 16, 16)
  buffer_count: tuple[int, int, int] | int = kernel_config.DEFAULT_BUFFER_COUNT
  vmem_limit_bytes: Annotated[int, pydantic.Field(gt=0)] | None = None
  decode_req_batch_size: Annotated[int, pydantic.Field(gt=0)] = 4
  enable_early_exit: bool = False
  chunk_tokens: Annotated[int, pydantic.Field(gt=0)] | None = None


# TensorCore top-k heuristic. Sizes are in compressed KV positions per sequence.
#
# A query block whose whole compressed KV fits in one KV block takes the
# single-block top-k path (bitonic sort of VMEM-resident scores), which is about
# 3x faster than the streaming top-k path: with `k / num_positions >= 1 / 256`
# the streaming path flushes its candidates about once per `k` positions.
_TC_DECODE_MAX_SINGLE_BLOCK_POSITIONS = 16384
_TC_DECODE_STREAM_BLOCK_POSITIONS = 16384
_TC_BATCHED_DECODE_STREAM_BLOCK_POSITIONS = 2048
_TC_QBLOCK_MAX_SINGLE_BLOCK_POSITIONS = 8192
_TC_QBLOCK_STREAM_BLOCK_POSITIONS = 8192
# Upper bound on the bytes of one KV block (all sequences of a decode batch).
# The pipeline keeps `buffer_count` such blocks in VMEM, which may use at most
# half of the VMEM limit.
_TC_MAX_KV_BLOCK_BYTES = 24 * 1024 * 1024
# Decode batches of fewer than 5 sequences split each sequence across sublanes,
# which always takes the streaming top-k path.
_TC_MIN_DECODE_BATCH = 8
_TC_MAX_DECODE_BATCH = 16
# Upper bound on decode batch size times KV positions per block.
_TC_MAX_DECODE_STEP_POSITIONS = 65536

# Fraction of the TensorCore VMEM capacity used as the scoped VMEM limit. XLA
# reserves part of the VMEM for itself, so the full capacity is not available.
_TC_VMEM_LIMIT_FRACTION = 0.95


def _tc_vmem_limit_bytes() -> int:
  """Returns the scoped VMEM limit for the TensorCore kernel."""
  vmem_capacity_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
  return int(vmem_capacity_bytes * _TC_VMEM_LIMIT_FRACTION)


def _tc_page_bytes(ba: op.BoundArguments) -> int:
  """Returns the bytes of one compressed KV cache page."""
  cache_kv = ba.arguments["cache_kv"]
  return math.prod(cache_kv.shape[1:]) * cache_kv.dtype.itemsize


_TC_LARGE_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
_TC_LARGE_VMEM_MAX_KV_BLOCK_BYTES = 48 * 1024 * 1024
_TC_LARGE_VMEM_QBLOCK_STREAM_BLOCK_POSITIONS = 16384


def _tc_is_large_vmem(vmem_limit_bytes: int) -> bool:
  """Returns True if the target TPU has large VMEM capacity."""
  return vmem_limit_bytes >= _TC_LARGE_VMEM_LIMIT_BYTES


def _tc_max_kv_block_bytes(vmem_limit_bytes: int) -> int:
  """Returns the maximum bytes of one KV block for the given VMEM limit."""
  if _tc_is_large_vmem(vmem_limit_bytes):
    return _TC_LARGE_VMEM_MAX_KV_BLOCK_BYTES
  return _TC_MAX_KV_BLOCK_BYTES


def _tc_qblock_stream_block_positions(vmem_limit_bytes: int) -> int:
  """Returns prefill/mixed stream block positions for the given VMEM limit."""
  if _tc_is_large_vmem(vmem_limit_bytes):
    return _TC_LARGE_VMEM_QBLOCK_STREAM_BLOCK_POSITIONS
  return _TC_QBLOCK_STREAM_BLOCK_POSITIONS


def _tc_block_pages(
    *,
    pages_per_seq: int,
    page_size: int,
    page_bytes: int,
    seqs_per_block: int,
    max_single_block_positions: int,
    stream_block_positions: int,
    vmem_limit_bytes: int,
) -> int:
  """Returns KV pages per block for `seqs_per_block` sequences per block."""
  max_block_bytes = min(
      _tc_max_kv_block_bytes(vmem_limit_bytes),
      vmem_limit_bytes // (2 * max(kernel_config.DEFAULT_BUFFER_COUNT)),
  )
  max_pages = max(1, max_block_bytes // (page_bytes * seqs_per_block))
  if (
      pages_per_seq * page_size <= max_single_block_positions
      and pages_per_seq <= max_pages
  ):
    return _tc_kv_pages(pages_per_seq, pages_per_seq, page_size)
  pages = min(max(1, stream_block_positions // page_size), max_pages)
  # Round down to a power of two so that blocks tile the page table evenly.
  return _tc_kv_pages(1 << (pages.bit_length() - 1), pages_per_seq, page_size)


def _tc_decode_batch_size(max_num_seqs: int, num_q_heads: int) -> int:
  """Returns the decode batch size the kernel uses for `max_num_seqs`."""
  if max_num_seqs < 4:
    return 1
  if max_num_seqs < _TC_MIN_DECODE_BATCH:
    return 4
  # The kernel caps the batch at 8 for <= 32 sequences with >= 64 heads.
  if num_q_heads >= 64 and max_num_seqs <= 32:
    return _TC_MIN_DECODE_BATCH
  return min(_TC_MAX_DECODE_BATCH, 1 << (max_num_seqs.bit_length() - 1))


def _tc_heuristics_config(ba: op.BoundArguments) -> Config:
  """Returns the heuristic config for the TensorCore top-k kernel."""
  num_tokens, max_num_seqs, pages_per_seq, page_size = _tc_topk_shape_params(
      ba
  )
  page_bytes = _tc_page_bytes(ba)
  vmem_limit_bytes = _tc_vmem_limit_bytes()
  decode_bs = _tc_decode_batch_size(max_num_seqs, ba.arguments["q"].shape[1])

  def decode_pages(seqs_per_block: int) -> int:
    stream_pos = (
        _TC_BATCHED_DECODE_STREAM_BLOCK_POSITIONS
        if seqs_per_block >= _TC_MIN_DECODE_BATCH
        else _TC_DECODE_STREAM_BLOCK_POSITIONS
    )
    return _tc_block_pages(
        pages_per_seq=pages_per_seq,
        page_size=page_size,
        page_bytes=page_bytes,
        seqs_per_block=seqs_per_block,
        max_single_block_positions=_TC_DECODE_MAX_SINGLE_BLOCK_POSITIONS,
        stream_block_positions=stream_pos,
        vmem_limit_bytes=vmem_limit_bytes,
    )

  bkv_p_dec = decode_pages(seqs_per_block=decode_bs)
  # A smaller decode batch whose KV fits one block beats a larger one that
  # streams.
  while decode_bs > _TC_MIN_DECODE_BATCH and bkv_p_dec < pages_per_seq:
    smaller_bkv_p = decode_pages(seqs_per_block=decode_bs // 2)
    if smaller_bkv_p < pages_per_seq:
      break
    decode_bs //= 2
    bkv_p_dec = smaller_bkv_p
  # Each decode step unrolls the scoring of all sequences of the batch; keep
  # the per-step score count bounded to avoid register spills.
  while (
      decode_bs > _TC_MIN_DECODE_BATCH
      and decode_bs * bkv_p_dec * page_size > _TC_MAX_DECODE_STEP_POSITIONS
  ):
    decode_bs //= 2
    bkv_p_dec = decode_pages(decode_bs)
  bkv_p_pre = _tc_block_pages(
      pages_per_seq=pages_per_seq,
      page_size=page_size,
      page_bytes=page_bytes,
      seqs_per_block=1,
      max_single_block_positions=_TC_QBLOCK_MAX_SINGLE_BLOCK_POSITIONS,
      stream_block_positions=_tc_qblock_stream_block_positions(
          vmem_limit_bytes
      ),
      vmem_limit_bytes=vmem_limit_bytes,
  )
  # With several sequences, a query block of >= 64 sends every sequence
  # (decode ones included) through one pass with that block size; a small block
  # keeps decode sequences on the batched decode pass unless nearly all tokens
  # are prefill tokens.
  # On very long context (>= 128k positions per seq), cap bq at 64 to keep
  # key bytes within select_budget, guaranteeing single-pass threshold selection
  # rather than falling back to iterative streaming merges.
  if num_tokens >= 64 and (
      max_num_seqs == 1 or num_tokens >= 256 * max_num_seqs
  ):
    bq = 64 if pages_per_seq * page_size >= 128 * 1024 else 128
  elif num_tokens >= 32:
    bq = 32
  else:
    bq = 16
  return Config(
      num_kv_pages_per_block=(bkv_p_dec, bkv_p_pre, bkv_p_pre),
      num_queries_per_block=(1, bq, bq),
      buffer_count=kernel_config.DEFAULT_BUFFER_COUNT,
      vmem_limit_bytes=vmem_limit_bytes,
      decode_req_batch_size=decode_bs,
      enable_early_exit=False,
      chunk_tokens=None,
  )


@dataclasses.dataclass(frozen=True)
class PallasTpuLightningIndexer(base.LightningIndexer[Config]):
  """Tokamax operator wrapper for Pallas Mosaic TPU Lightning Indexer kernel."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q: Float[Array, "T H D"],
      indexer_weights: Float[Array, "T H"] | None,
      cache_kv: base.CacheKV,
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
      config: Config,
  ) -> tuple[jax.Array | tuple[jax.Array, jax.Array], None]:
    del return_residuals
    vmem_limit_bytes = (
        config.vmem_limit_bytes
        if config.vmem_limit_bytes is not None
        else int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.90)
    )
    out = kernel_lib.streamindex_topk(
        q=q,
        indexer_weights=indexer_weights,
        cache_kv=cache_kv,
        seq_lens=seq_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        k=k,
        compression_ratio=compression_ratio,
        num_kv_pages_per_block=config.num_kv_pages_per_block,
        num_queries_per_block=config.num_queries_per_block,
        buffer_count=config.buffer_count,
        vmem_limit_bytes=vmem_limit_bytes,
        decode_req_batch_size=config.decode_req_batch_size,
        enable_early_exit=config.enable_early_exit,
        kv_layout=kv_layout,
        chunk_tokens=config.chunk_tokens,
        cp_size=cp_size,
        cp_rank=cp_rank,
        interleave_size=interleave_size,
        return_scores=return_scores,
        uniform_q_len=uniform_q_len,
        complete_blocks_only=complete_blocks_only,
        sorted=sorted,
        tc_topk=_use_tc_topk(cache_kv, complete_blocks_only),
    )
    return out, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    if _ba_use_tc_topk(ba):
      return _tc_heuristics_config(ba)
    tpu_info = pltpu.get_tpu_info()
    vmem_limit_bytes = int(tpu_info.vmem_capacity_bytes * 0.90)
    num_tokens, max_num_seqs, pages_per_seq, page_size = _tc_topk_shape_params(
        ba
    )
    page_bytes = _tc_page_bytes(ba)
    max_kv_buf_bytes = vmem_limit_bytes // (
        2 * max(kernel_config.DEFAULT_BUFFER_COUNT)
    )
    total_pos = pages_per_seq * page_size
    decode_bs = 8 if max_num_seqs >= 8 else (4 if max_num_seqs >= 4 else 1)
    target_dec_pos = 4096 if total_pos >= 16384 else 2048
    max_dec_pages = max(1, max_kv_buf_bytes // (page_bytes * decode_bs))
    bkv_p_dec = _tc_kv_pages(
        min(max(1, target_dec_pos // page_size), max_dec_pages),
        pages_per_seq,
        page_size,
    )
    target_pre_pos = 4096 if total_pos >= 8192 else 2048
    max_pre_pages = max(1, max_kv_buf_bytes // page_bytes)
    bkv_p_pre = _tc_kv_pages(
        min(max(1, target_pre_pos // page_size), max_pre_pages),
        pages_per_seq,
        page_size,
    )
    bq = 64 if num_tokens >= 64 else (32 if num_tokens >= 32 else 16)
    chunk_tokens = (
        256
        if (
            num_tokens >= 512
            and num_tokens % 256 == 0
            and num_tokens >= 64 * max_num_seqs
        )
        else None
    )
    return Config(
        num_kv_pages_per_block=(bkv_p_dec, bkv_p_pre, bkv_p_pre),
        num_queries_per_block=(1, bq, bq),
        buffer_count=kernel_config.DEFAULT_BUFFER_COUNT,
        vmem_limit_bytes=vmem_limit_bytes,
        decode_req_batch_size=decode_bs,
        enable_early_exit=False,
        chunk_tokens=chunk_tokens,
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    if _ba_use_tc_topk(ba):
      num_tokens, max_num_seqs, pages_per_seq, page_size = (
          _tc_topk_shape_params(ba)
      )
      vmem_limit = _tc_vmem_limit_bytes()
      pre_p_candidates = [1, 2, 4]
      if page_size <= 256 or _tc_is_large_vmem(vmem_limit):
        pre_p_candidates.append(8)
      if _tc_is_large_vmem(vmem_limit):
        pre_p_candidates.append(16)
      kv_pages = sorted(
          {_tc_kv_pages(p, pages_per_seq, page_size) for p in pre_p_candidates}
      )
      queries = [8, 16, 32, 64, 128] if num_tokens >= 64 else [8, 16, 32]
      decode_batch_sizes = sorted(
          {1} | {d for d in (4, 8) if d <= max_num_seqs}
      )
      configs = {self._get_heuristics_config(ba)}
      for bkv_p, bq, decode_bs in itertools.product(
          kv_pages, queries, decode_batch_sizes
      ):
        configs.add(
            Config(
                num_kv_pages_per_block=(bkv_p, bkv_p, bkv_p),
                num_queries_per_block=(1, bq, bq),
                vmem_limit_bytes=vmem_limit,
                decode_req_batch_size=decode_bs,
            )
        )
      return configs

    num_tokens, max_num_seqs, pages_per_seq, page_size = _tc_topk_shape_params(
        ba
    )
    h = self._get_heuristics_config(ba)
    if isinstance(h.num_kv_pages_per_block, int):
      h_bkv_dec = h_bkv_pre = h.num_kv_pages_per_block
    else:
      h_bkv_dec, h_bkv_pre, _ = h.num_kv_pages_per_block

    configs: set[Config] = set()
    if num_tokens <= max_num_seqs:
      # Pure decode: bq and chunk_tokens are unused; sweep bkv_p and decode_bs.
      kv_pages = sorted({
          _tc_kv_pages(p, pages_per_seq, page_size)
          for p in (min(2, h_bkv_dec), max(1, h_bkv_dec // 2), h_bkv_dec)
      })
      decode_batch_sizes = sorted(
          {d for d in (4, h.decode_req_batch_size) if d <= max_num_seqs} or {1}
      )
      for bkv_p, decode_bs in itertools.product(kv_pages, decode_batch_sizes):
        configs.add(
            Config(
                num_kv_pages_per_block=(bkv_p, bkv_p, bkv_p),
                num_queries_per_block=h.num_queries_per_block,
                vmem_limit_bytes=h.vmem_limit_bytes,
                decode_req_batch_size=decode_bs,
            )
        )
      return configs

    # Prefill / mixed: sweep bkv_p around heuristic, bq, and chunk_tokens,
    # keeping the decode KV block slot at the VMEM-safe `h_bkv_dec`.
    kv_pages = sorted({
        _tc_kv_pages(p, pages_per_seq, page_size)
        for p in (min(2, h_bkv_pre), max(1, h_bkv_pre // 2), h_bkv_pre)
    })
    queries = (32, 64) if num_tokens >= 64 else (16, 32)
    chunk_candidates: tuple[int | None, ...] = (
        (None, 256) if h.chunk_tokens is not None else (None,)
    )
    for bkv_p, bq, chunk_tokens in itertools.product(
        kv_pages, queries, chunk_candidates
    ):
      configs.add(
          Config(
              num_kv_pages_per_block=(h_bkv_dec, bkv_p, bkv_p),
              num_queries_per_block=(1, bq, bq),
              vmem_limit_bytes=h.vmem_limit_bytes,
              decode_req_batch_size=h.decode_req_batch_size,
              chunk_tokens=chunk_tokens,
          )
      )
    return configs

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "tpu" and pltpu.get_tpu_info().generation >= 7
