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
"""Static configuration and input validation for the QSA composite layer."""

import dataclasses
import math
from typing import ClassVar, Self

import jax
import jax.numpy as jnp
from tokamax._src.ops.batched_rpa.kernel import configs as rpa_configs
from tokamax._src.ops.experimental.qsa.group_union import pallas_tc_config as group_union_config
from tokamax._src.ops.experimental.qsa.group_union import spec as group_union_spec


def align_to(x: int, alignment: int) -> int:
  """Rounds `x` up to the next multiple of `alignment`."""
  return -(-x // alignment) * alignment


def cdiv(x: int, y: int) -> int:
  """Ceiling division for non-negative Python integers."""
  return -(-x // y)


def validate_page_size(page_size: int, compress_ratio: int) -> None:
  """Requires a positive `page_size` that is a multiple of `compress_ratio`.

  Args:
    page_size: Tokens per physical page of the main pool.
    compress_ratio: Tokens per compressed block.

  Raises:
    ValueError: If `page_size <= 0` or `page_size % compress_ratio != 0`.
  """
  if page_size <= 0:
    raise ValueError(f"Expected page_size > 0, got {page_size=}.")
  if page_size % compress_ratio != 0:
    raise ValueError(
        f"Expected {page_size=} to be a multiple of {compress_ratio=}."
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class QsaConfig:
  """Static, model-agnostic configuration of one QSA layer.

  Attributes:
    NUM_LANES: Lane width of the `HEAD_ALONG_SUBLANE` KV cache minor
      dimension.
    MAX_SCHEDULE_STEPS: Exclusive bound on schedule steps per Batched RPA call.
    num_q_heads: Number of attention query heads.
    num_kv_heads: Number of attention key/value heads.
    head_dim: Attention head dimension.
    index_num_heads: Number of indexer query heads.
    index_head_dim: Indexer head dimension.
    compress_ratio: Tokens per compressed index block. This is also the page
      size of the virtual-page view of the main KV pool.
    topk_blocks: Maximum number of completed blocks attended per query token.
    rope_dim: Number of leading indexer channels that receive rotary position
      embedding. `0` disables RoPE.
    rope_theta: RoPE base frequency.
    scale: Attention softmax scale. Defaults to `head_dim ** -0.5`.
    index_scale: Default per-head indexer weight used when no explicit
      `index_weights` are provided. Defaults to `index_head_dim ** -0.5`.
    norm_eps: RMSNorm epsilon applied to pooled indexer keys.
    kv_layout: Physical layout of the main KV pool.
    chunk_size: Maximum number of query rows per `batched_rpa` call. Bounded so
      that a chunk of maximal-length rows needs fewer than `MAX_SCHEDULE_STEPS`
      decode schedule steps.
    page_alignment: Column alignment of the virtual page table.
    decode_block_sizes: `batched_rpa` tiling of the decode branch.
    prefill_block_sizes: Optional `batched_rpa` tiling of the grouped prefill
      branch. `None` uses `bq_sz=prefill_group_size`, `bq_c_sz=min(8,
      prefill_group_size)`, `bkv_sz=min(512, 128 * compress_ratio)`,
      `batch_size=2` when grouping is enabled (`prefill_group_size > 1`), or a
      placeholder tiling when grouping is disabled.
    prefill_group_size: Maximum consecutive tokens from one request grouped into
      a shared union page table (`1` disables grouping and runs every token
      through the decode-only path; `2..32` runs grouped prefill with
      `page_bitmask`).
    max_union_blocks: Static virtual-page width per grouped prefill sequence.
      `None` uses the lossless width for `(prefill_group_size, topk_blocks,
      compress_ratio)`. A narrower width is lossy: a group whose block union
      exceeds it silently loses its highest-ID selected blocks.
    prefill_chunk_groups: Maximum grouped sequences per `batched_rpa` call.
      `None` uses the largest count that fits `MAX_SCHEDULE_STEPS`.
  """

  # Lane width of the `HEAD_ALONG_SUBLANE` KV cache minor dimension.
  NUM_LANES: ClassVar[int] = 128
  # Exclusive bound on schedule steps per Batched RPA call: the HBM schedule
  # holds a fixed multiple (16) of the SMEM chunk, which is at least 128 steps.
  MAX_SCHEDULE_STEPS: ClassVar[int] = 16 * 128

  num_q_heads: int
  num_kv_heads: int
  head_dim: int
  index_num_heads: int
  index_head_dim: int
  compress_ratio: int = 4
  topk_blocks: int = 512
  rope_dim: int = 0
  rope_theta: float = 10000.0
  scale: float | None = None
  index_scale: float | None = None
  norm_eps: float = 1e-6
  kv_layout: rpa_configs.KVLayout = rpa_configs.KVLayout.HEAD_ALONG_SUBLANE
  chunk_size: int = 512
  page_alignment: int = NUM_LANES
  # Decode-only tiling used for every per-token RPA row (`q_len == 1`).
  #
  # With `compress_ratio`-token virtual pages, each KV page of a tile adds a
  # fetch record to every schedule step, and each schedule chunk must fit
  # Batched RPA's per-chunk SMEM budget (chunks are rounded up to a 128-step
  # minimum). 512-token tiles fit mainly because QSA passes `decode_only=True`,
  # so the unused MIXED schedule chunk is never built, together with
  # `skip_kv_update=True`, which drops the few per-tile new-KV records.
  decode_block_sizes: rpa_configs.BlockSizes = dataclasses.field(
      default_factory=lambda: rpa_configs.BlockSizes(
          bq_sz=1, bq_c_sz=1, bkv_sz=512, batch_size=2
      )
  )
  prefill_block_sizes: rpa_configs.BlockSizes | None = None
  prefill_group_size: int = 16
  max_union_blocks: int | None = None
  prefill_chunk_groups: int | None = None

  def __post_init__(self):
    positive = {
        "num_q_heads": self.num_q_heads,
        "num_kv_heads": self.num_kv_heads,
        "head_dim": self.head_dim,
        "index_num_heads": self.index_num_heads,
        "index_head_dim": self.index_head_dim,
        "compress_ratio": self.compress_ratio,
        "topk_blocks": self.topk_blocks,
        "chunk_size": self.chunk_size,
        "page_alignment": self.page_alignment,
        "prefill_group_size": self.prefill_group_size,
    }
    for name, value in positive.items():
      if value <= 0:
        raise ValueError(f"Expected {name} > 0, got {value}.")
    for name, value in (
        ("max_union_blocks", self.max_union_blocks),
        ("prefill_chunk_groups", self.prefill_chunk_groups),
    ):
      if value is not None and value <= 0:
        raise ValueError(f"Expected {name} > 0, got {value}.")
    if self.compress_ratio & (self.compress_ratio - 1) != 0:
      # The virtual page size equals `compress_ratio`, and Batched RPA derives
      # page offsets with power-of-two shifts and masks.
      raise ValueError(
          f"Expected a power-of-two compress_ratio, got {self.compress_ratio=}."
      )
    if self.num_q_heads % self.num_kv_heads != 0:
      raise ValueError(
          f"Expected {self.num_q_heads=} to be divisible by"
          f" {self.num_kv_heads=}."
      )
    if self.rope_dim < 0 or self.rope_dim % 2 != 0:
      raise ValueError(
          f"Expected a non-negative even rope_dim, got {self.rope_dim=}."
      )
    if self.rope_dim > self.index_head_dim:
      raise ValueError(
          f"Expected {self.rope_dim=} <= {self.index_head_dim=}."
      )
    if self.kv_layout != rpa_configs.KVLayout.HEAD_ALONG_SUBLANE:
      raise NotImplementedError(
          f"Only HEAD_ALONG_SUBLANE is supported, got {self.kv_layout=}."
      )
    if self.prefill_group_size > 1:
      # Validates group size, union width, and the kernel's input VREG budget.
      union_spec = group_union_spec.GroupUnionSpec(
          num_groups=0,
          group_size=self.prefill_group_size,
          topk=self.topk_blocks,
          compress_ratio=self.compress_ratio,
          max_union_blocks=self.effective_max_union_blocks,
      )
      group_union_config.GroupUnionConfig.create(union_spec=union_spec)
    self._validate_tiling()

  def _validate_tiling(self) -> None:
    """Validates RPA tile sizes and the per-call schedule step bound."""
    prefill = self.effective_prefill_block_sizes
    for blocks in (self.decode_block_sizes, prefill):
      sizes = (blocks.bq_sz, blocks.bq_c_sz, blocks.bkv_sz, blocks.batch_size)
      if min(sizes) <= 0:
        raise ValueError(
            "Expected positive bq_sz, bq_c_sz, bkv_sz, and batch_size, got"
            f" {blocks=}."
        )
      if blocks.bkv_sz % self.compress_ratio != 0:
        raise ValueError(
            f"Expected {blocks.bkv_sz=} to be a multiple of"
            f" {self.compress_ratio=} (the virtual page size)."
        )
    decode = self.decode_block_sizes
    max_tiles = cdiv(self.dense_kv_limit, decode.bkv_sz)
    max_steps = cdiv(self.chunk_size * max_tiles, decode.batch_size)
    # Batched RPA always flushes one trailing schedule chunk after the planned
    # steps. Exactly `MAX_SCHEDULE_STEPS` steps would fill the 16-chunk HBM
    # schedule and push that flush past its end, so the bound is exclusive.
    if max_steps >= self.MAX_SCHEDULE_STEPS:
      raise ValueError(
          f"{self.chunk_size=} needs up to {max_steps} decode schedule steps"
          f" per call (>= {self.MAX_SCHEDULE_STEPS}); reduce chunk_size."
      )
    if self.prefill_group_size > 1:
      if prefill.bkv_sz > self.NUM_LANES * self.compress_ratio:
        raise ValueError(
            "Expected prefill_block_sizes.bkv_sz <="
            f" {self.NUM_LANES * self.compress_ratio} for page_bitmask, got"
            f" {prefill.bkv_sz=}."
        )
      tiles_per_group = self._prefill_tiles_per_group(prefill)
      single_group_steps = cdiv(tiles_per_group, prefill.batch_size)
      if single_group_steps >= self.MAX_SCHEDULE_STEPS:
        raise ValueError(
            f"A single grouped prefill row needs {single_group_steps} schedule"
            f" steps (>= {self.MAX_SCHEDULE_STEPS}); increase"
            " prefill_block_sizes.bkv_sz or reduce max_union_blocks."
        )
      groups = self.effective_prefill_chunk_groups
      max_prefill_steps = cdiv(groups * tiles_per_group, prefill.batch_size)
      if max_prefill_steps >= self.MAX_SCHEDULE_STEPS:
        raise ValueError(
            f"{self.prefill_chunk_groups=} needs up to {max_prefill_steps}"
            f" prefill schedule steps per call (>= {self.MAX_SCHEDULE_STEPS});"
            " reduce prefill_chunk_groups."
        )

  def _prefill_tiles_per_group(self, prefill: rpa_configs.BlockSizes) -> int:
    """Worst-case MIXED schedule tiles for one grouped sequence."""
    q_blocks = cdiv(self.prefill_group_size, prefill.bq_sz)
    kv_tiles = cdiv(
        self.effective_max_union_blocks * self.compress_ratio, prefill.bkv_sz
    )
    return q_blocks * kv_tiles

  @property
  def effective_prefill_block_sizes(self) -> rpa_configs.BlockSizes:
    """`batched_rpa` tiling used for the MIXED (grouped prefill) branch."""
    if self.prefill_block_sizes is not None:
      return self.prefill_block_sizes
    if self.prefill_group_size == 1:
      # Placeholder MIXED tiling when grouping is disabled (`decode_only=True`)
      # so Batched RPA never falls back to auto-tuning for an unused branch.
      return rpa_configs.BlockSizes(
          bq_sz=16,
          bq_c_sz=16,
          bkv_sz=max(128, self.compress_ratio),
          batch_size=1,
      )
    bkv_sz = max(
        self.compress_ratio, min(512, self.NUM_LANES * self.compress_ratio)
    )
    return rpa_configs.BlockSizes(
        bq_sz=self.prefill_group_size,
        bq_c_sz=min(8, self.prefill_group_size),
        bkv_sz=bkv_sz,
        batch_size=2,
    )

  @property
  def effective_max_union_blocks(self) -> int:
    """Static virtual-page column width per grouped prefill sequence."""
    if self.max_union_blocks is not None:
      return self.max_union_blocks
    return group_union_spec.GroupUnionSpec.default_max_union_blocks(
        self.prefill_group_size, self.topk_blocks, self.compress_ratio
    )

  @property
  def effective_prefill_chunk_groups(self) -> int:
    """Maximum grouped sequences per `batched_rpa` call."""
    if self.prefill_chunk_groups is not None:
      return self.prefill_chunk_groups
    prefill = self.effective_prefill_block_sizes
    tiles_per_group = self._prefill_tiles_per_group(prefill)
    return (
        (self.MAX_SCHEDULE_STEPS - 1) * prefill.batch_size
    ) // tiles_per_group

  @property
  def sm_scale(self) -> float:
    """Attention softmax scale."""
    return self.head_dim**-0.5 if self.scale is None else self.scale

  @property
  def default_index_scale(self) -> float:
    """Per-head indexer weight used when no `index_weights` are given."""
    if self.index_scale is None:
      return self.index_head_dim**-0.5
    return self.index_scale

  @property
  def dense_kv_limit(self) -> int:
    """Largest causal length attended densely (all blocks plus a tail)."""
    return self.topk_blocks * self.compress_ratio + self.compress_ratio - 1

  @property
  def num_virtual_cols(self) -> int:
    """Lane-aligned columns per row: `topk_blocks` blocks plus one tail."""
    return align_to(self.topk_blocks + 1, self.page_alignment)

  def validate_inputs(
      self,
      *,
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      index_q: jax.Array,
      index_k: jax.Array,
      main_pool: jax.Array,
      index_pool: jax.Array,
      raw_ring: jax.Array,
      seq_lens: jax.Array,
      query_start_loc: jax.Array,
      block_tables: jax.Array,
      index_block_tables: jax.Array | None = None,
      raw_ring_indices: jax.Array | None = None,
      index_weights: jax.Array | None = None,
      k_scale: float | None = None,
      v_scale: float | None = None,
      q_scale: float | None = None,
      distribution: jax.Array | None = None,
      index_norm_weight: jax.Array | None = None,
  ) -> None:
    """Statically validates the shapes and dtypes of `qsa_attention` inputs.

    Args:
      q: `[num_tokens, num_q_heads, head_dim]` attention queries, with
        `num_tokens > 0`.
      k: `[num_tokens, num_kv_heads, head_dim]` keys of this step.
      v: `[num_tokens, num_kv_heads, head_dim]` values of this step.
      index_q: `[num_tokens, index_num_heads, index_head_dim]` indexer queries.
      index_k: `[num_tokens, index_head_dim]` raw indexer keys.
      main_pool: 5D `HEAD_ALONG_SUBLANE` main KV pool `[num_pages, page_size,
        kv_hbm_stride, kv_packing, lanes]`, with `num_pages > 0` and `page_size`
        a positive multiple of `compress_ratio`. Its dtype must be an 8-, 16-,
        or 32-bit floating-point type (e.g. `float8_e4m3fn` or `bfloat16`);
        integer and sub-byte dtypes are rejected.
      index_pool: Compressed indexer key pool `bfloat16[num_index_pages,
        blocks_per_index_page // 2, 2, index_head_dim]` (`HEAD_ALONG_SUBLANE`
        packing of `blocks_per_index_page` keys per page), with `num_index_pages
        > 0` and `blocks_per_index_page > 0`. When `index_block_tables` is
        `None`, `blocks_per_index_page` must equal `page_size //
        compress_ratio`.
      raw_ring: Per-request ring of recent raw indexer keys
        `bfloat16[num_ring_slots, ring_size, index_head_dim]`, with
        `num_ring_slots > 0` and `ring_size` a positive multiple of
        `compress_ratio`.
      seq_lens: `int32[max_num_seqs]` total KV length per request, with
        `max_num_seqs > 0`.
      query_start_loc: `int32[max_num_seqs + 1]` cumulative query lengths.
      block_tables: `int32[max_num_seqs, pages_per_seq]` or flattened
        `int32[max_num_seqs * pages_per_seq]` page tables, `pages_per_seq > 0`.
      index_block_tables: Optional index pool page tables, shaped like
        `block_tables` (`int32[max_num_seqs, index_pages_per_seq]` or
        flattened). `None` reuses `block_tables`.
      raw_ring_indices: Optional `int32[max_num_seqs]` ring slot per request.
        `None` uses slot `r` for request `r`.
      index_weights: Optional `[num_tokens, index_num_heads]` per-head indexer
        weights. `None` uses `default_index_scale`.
      k_scale: Key scale. A positive finite Python float for 8-bit main pools;
        must be `None` otherwise.
      v_scale: Value scale, with the same rules as `k_scale`.
      q_scale: Optional query scale. `None`, or a positive finite Python float
        for 8-bit main pools; must be `None` otherwise.
      distribution: Optional `int32[3]` Batched RPA distribution. `None` skips
        the check.
      index_norm_weight: Optional `[index_head_dim]` RMSNorm weight. `None`
        skips the check.

    Raises:
      ValueError: If any input shape, dtype, layout, page capacity, or scale is
        invalid.
    """
    self._validate_token_tensors(q, k, v, index_q, index_k, index_weights)
    self._validate_main_pool(main_pool)
    self._validate_kv_scales(main_pool, k_scale, v_scale, q_scale)
    self.validate_index_pool(index_pool)
    if index_block_tables is None:
      self._validate_shared_index_tables(index_pool, main_pool)
    self.validate_raw_ring(raw_ring)
    self._validate_batch_metadata(seq_lens, query_start_loc, block_tables)
    self._validate_index_metadata(
        seq_lens.shape[0],
        index_block_tables,
        raw_ring_indices,
        num_ring_slots=raw_ring.shape[0],
    )
    self._validate_optional_inputs(distribution, index_norm_weight)

  def _validate_token_tensors(
      self,
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      index_q: jax.Array,
      index_k: jax.Array,
      index_weights: jax.Array | None,
  ) -> None:
    """Validates the token-major activations."""
    num_tokens = q.shape[0]
    if num_tokens <= 0:
      raise ValueError(f"Expected num_tokens > 0, got {q.shape=}.")
    _expect_shape("q", q, (num_tokens, self.num_q_heads, self.head_dim))
    _expect_shape("k", k, (num_tokens, self.num_kv_heads, self.head_dim))
    _expect_shape("v", v, (num_tokens, self.num_kv_heads, self.head_dim))
    _expect_shape(
        "index_q",
        index_q,
        (num_tokens, self.index_num_heads, self.index_head_dim),
    )
    _expect_shape("index_k", index_k, (num_tokens, self.index_head_dim))
    if index_weights is not None:
      _expect_shape(
          "index_weights", index_weights, (num_tokens, self.index_num_heads)
      )

  def _validate_main_pool(self, main_pool: jax.Array) -> None:
    """Validates the main KV pool geometry and row layout."""
    if main_pool.ndim != 5:
      raise ValueError(f"Expected a 5D main_pool, got {main_pool.shape=}.")
    if main_pool.shape[0] <= 0:
      raise ValueError(f"Expected num_pages > 0, got {main_pool.shape=}.")
    validate_page_size(main_pool.shape[1], self.compress_ratio)
    KvRowLayout.from_pool(
        main_pool.shape, main_pool.dtype, self.num_kv_heads, self.head_dim
    )

  def _validate_kv_scales(
      self,
      main_pool: jax.Array,
      k_scale: float | None,
      v_scale: float | None,
      q_scale: float | None = None,
  ) -> None:
    """Validates the per-tensor scales against the main pool dtype.

    8-bit main pools need positive finite Python float `k_scale` and `v_scale`
    and accept an optional one for `q_scale`; other pools take no scales.

    Args:
      main_pool: Main KV pool.
      k_scale: Key scale.
      v_scale: Value scale.
      q_scale: Optional query scale.
    """
    if jax.dtypes.itemsize_bits(jnp.dtype(main_pool.dtype)) == 8:
      _validate_positive_float_scale("k_scale", k_scale)
      _validate_positive_float_scale("v_scale", v_scale)
      if q_scale is not None:
        _validate_positive_float_scale("q_scale", q_scale)
    elif k_scale is not None or v_scale is not None or q_scale is not None:
      raise ValueError(
          f"Expected k_scale=v_scale=q_scale=None for a {main_pool.dtype}"
          f" main_pool, got {k_scale=}, {v_scale=}, {q_scale=}."
      )

  def validate_index_pool(self, index_pool: jax.Array) -> None:
    """Validates the compact bfloat16 compressed-key pool.

    Args:
      index_pool: `bfloat16[num_index_pages, blocks_per_index_page // 2, 2,
        index_head_dim]` pool, with `num_index_pages > 0` and
        `blocks_per_index_page > 0`.

    Raises:
      ValueError: If the shape or dtype is invalid.
    """
    expected = (2, self.index_head_dim)
    if index_pool.ndim != 4 or index_pool.shape[2:] != expected:
      raise ValueError(
          "Expected index_pool of shape [num_index_pages,"
          f" blocks_per_index_page // 2, 2, {self.index_head_dim}], got"
          f" {index_pool.shape}."
      )
    if index_pool.dtype != jnp.bfloat16:
      raise ValueError(
          f"Expected a bfloat16 index_pool, got {index_pool.dtype}."
      )
    if index_pool.shape[0] <= 0 or index_pool.shape[1] <= 0:
      raise ValueError(
          "Expected num_index_pages > 0 and blocks_per_index_page > 0, got"
          f" {index_pool.shape=}."
      )

  def _validate_shared_index_tables(
      self, index_pool: jax.Array, main_pool: jax.Array
  ) -> None:
    """Requires one index page per main page when block tables are shared."""
    if index_pool.shape[0] < main_pool.shape[0]:
      raise ValueError(
          "index_pool shares block_tables with main_pool, so it needs at least"
          f" num_pages={main_pool.shape[0]} pages, got {index_pool.shape[0]}."
      )
    blocks_per_page = main_pool.shape[1] // self.compress_ratio
    if 2 * index_pool.shape[1] != blocks_per_page:
      raise ValueError(
          "index_pool shares block_tables with main_pool, so"
          f" blocks_per_index_page must be {blocks_per_page}"
          f" (page_size // compress_ratio), got {2 * index_pool.shape[1]}."
      )

  def validate_raw_ring(self, raw_ring: jax.Array) -> None:
    """Validates the per-request raw indexer key ring.

    Args:
      raw_ring: `bfloat16[num_ring_slots, ring_size, index_head_dim]` ring, with
        `num_ring_slots > 0` and `ring_size` a positive multiple of
        `compress_ratio`.

    Raises:
      ValueError: If the shape or dtype is invalid.
    """
    if raw_ring.ndim != 3 or raw_ring.shape[2] != self.index_head_dim:
      raise ValueError(
          "Expected raw_ring of shape [num_ring_slots, ring_size,"
          f" {self.index_head_dim}], got {raw_ring.shape}."
      )
    if raw_ring.dtype != jnp.bfloat16:
      raise ValueError(f"Expected a bfloat16 raw_ring, got {raw_ring.dtype}.")
    num_ring_slots, ring_size = raw_ring.shape[:2]
    if (
        num_ring_slots <= 0
        or ring_size <= 0
        or ring_size % self.compress_ratio != 0
    ):
      raise ValueError(
          "Expected num_ring_slots > 0 and ring_size a positive multiple of"
          f" {self.compress_ratio=}, got {raw_ring.shape=}."
      )

  def _validate_batch_metadata(
      self,
      seq_lens: jax.Array,
      query_start_loc: jax.Array,
      block_tables: jax.Array,
  ) -> None:
    """Validates the ragged batch metadata."""
    if seq_lens.ndim != 1:
      raise ValueError(f"Expected a 1D seq_lens, got {seq_lens.shape=}.")
    max_num_seqs = seq_lens.shape[0]
    if max_num_seqs <= 0:
      raise ValueError(f"Expected max_num_seqs > 0, got {seq_lens.shape=}.")
    _expect_shape("query_start_loc", query_start_loc, (max_num_seqs + 1,))
    _validate_block_tables(block_tables, max_num_seqs)
    for name, x in (
        ("seq_lens", seq_lens),
        ("query_start_loc", query_start_loc),
        ("block_tables", block_tables),
    ):
      if x.dtype != jnp.int32:
        raise ValueError(f"Expected int32 {name}, got {x.dtype}.")

  def _validate_index_metadata(
      self,
      max_num_seqs: int,
      index_block_tables: jax.Array | None,
      raw_ring_indices: jax.Array | None,
      num_ring_slots: int,
  ) -> None:
    """Validates the optional index page tables and ring slot indices."""
    if index_block_tables is not None:
      _validate_block_tables(
          index_block_tables, max_num_seqs, name="index_block_tables"
      )
      if index_block_tables.dtype != jnp.int32:
        raise ValueError(
            "Expected int32 index_block_tables, got"
            f" {index_block_tables.dtype}."
        )
    if raw_ring_indices is None:
      # Request `r` uses slot `r`, so every request needs its own slot.
      if num_ring_slots < max_num_seqs:
        raise ValueError(
            f"Expected raw_ring to have at least {max_num_seqs=} slots when"
            f" raw_ring_indices is None, got {num_ring_slots}."
        )
    else:
      _expect_shape("raw_ring_indices", raw_ring_indices, (max_num_seqs,))
      if raw_ring_indices.dtype != jnp.int32:
        raise ValueError(
            f"Expected int32 raw_ring_indices, got {raw_ring_indices.dtype}."
        )

  def _validate_optional_inputs(
      self,
      distribution: jax.Array | None,
      index_norm_weight: jax.Array | None,
  ) -> None:
    """Validates the optional `distribution` and `index_norm_weight`."""
    if distribution is not None:
      _expect_shape("distribution", distribution, (3,))
      if distribution.dtype != jnp.int32:
        raise ValueError(
            f"Expected int32 distribution, got {distribution.dtype}."
        )
    if index_norm_weight is not None:
      _expect_shape(
          "index_norm_weight", index_norm_weight, (self.index_head_dim,)
      )


@dataclasses.dataclass(frozen=True, kw_only=True)
class KvRowLayout:
  """Per-token row layout of a `HEAD_ALONG_SUBLANE` main KV pool.

  A token slot holds `2 * num_kv_heads` interleaved K/V heads
  (`k0, v0, k1, v1, ...`). When `num_folds > 1`, each head is split into
  `num_folds` lane-wide slices that are stored fold-major: row
  `f * 2 * num_kv_heads + h` holds slice `f` of interleaved head `h`.

  Attributes:
    num_kv_heads: Number of key/value heads.
    head_dim: Logical head dimension.
    num_folds: Number of lane folds per head.
    storage_head_dim: Minor (lane) dimension of the pool.
    kv_hbm_stride: Third dimension of the pool.
    kv_packing: Fourth (packing) dimension of the pool.
  """

  num_kv_heads: int
  head_dim: int
  num_folds: int
  storage_head_dim: int
  kv_hbm_stride: int
  kv_packing: int

  @property
  def num_rows(self) -> int:
    """Number of non-padding rows per token slot."""
    return 2 * self.num_kv_heads * self.num_folds

  @property
  def folded_head_dim(self) -> int:
    """Channels per lane fold."""
    return self.head_dim // self.num_folds

  @classmethod
  def from_pool(
      cls,
      pool_shape: tuple[int, ...],
      dtype: jax.typing.DTypeLike,
      num_kv_heads: int,
      head_dim: int,
  ) -> Self:
    """Infers and validates the per-token row layout of a main KV pool."""
    if len(pool_shape) != 5:
      raise ValueError(f"Expected a 5D main pool shape, got {pool_shape}.")
    _, _, kv_hbm_stride, kv_packing, storage_head_dim = pool_shape
    dtype = jnp.dtype(dtype)
    itemsize_bits = jax.dtypes.itemsize_bits(dtype)
    if itemsize_bits < 8 or itemsize_bits > 32 or 32 % itemsize_bits != 0:
      raise ValueError(f"Unsupported main pool {dtype=}.")
    if not jnp.issubdtype(dtype, jnp.floating):
      # Pools hold K/V as floats: unscaled for 16-/32-bit pools and
      # `clip(x / scale)` for 8-bit pools.
      raise ValueError(f"Expected a floating-point main pool, got {dtype=}.")
    # Batched RPA packs `32 // bits` rows of the KV dtype into each 32-bit word.
    expected_packing = 32 // itemsize_bits
    num_folds = rpa_configs.num_lane_folds_in_head_dim(
        head_dim,
        dtype,
        rpa_configs.KVLayout.HEAD_ALONG_SUBLANE,
        QsaConfig.NUM_LANES,
    )
    num_rows = 2 * num_kv_heads * num_folds
    folded_head_dim = head_dim // num_folds
    expected_rows = align_to(num_rows, expected_packing)
    expected_dim = align_to(folded_head_dim, QsaConfig.NUM_LANES)
    if (
        kv_packing != expected_packing
        or kv_hbm_stride * expected_packing != expected_rows
        or storage_head_dim != expected_dim
    ):
      raise ValueError(
          f"main pool trailing shape {pool_shape[2:]} does not match"
          f" {num_kv_heads=}, {head_dim=}, {num_folds=} for {dtype=}; expected"
          f" ({expected_rows // expected_packing}, {expected_packing},"
          f" {expected_dim})."
      )
    return cls(
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_folds=num_folds,
        storage_head_dim=storage_head_dim,
        kv_hbm_stride=kv_hbm_stride,
        kv_packing=kv_packing,
    )


def _validate_positive_float_scale(name: str, scale: object) -> None:
  """Requires `scale` to be a positive finite Python float."""
  if not (isinstance(scale, float) and math.isfinite(scale) and scale > 0.0):
    raise ValueError(
        f"Expected a positive finite Python float {name}, got {scale!r}."
    )


def _expect_shape(name: str, x: jax.Array, shape: tuple[int, ...]) -> None:
  if x.shape != shape:
    raise ValueError(f"Expected {name}.shape == {shape}, got {x.shape}.")


def _validate_block_tables(
    block_tables: jax.Array, max_num_seqs: int, name: str = "block_tables"
) -> None:
  """Validates 1D (flattened) or 2D `[max_num_seqs, pages]` block tables."""
  if block_tables.ndim == 1 and block_tables.shape[0] % max_num_seqs == 0:
    pages_per_seq = block_tables.shape[0] // max_num_seqs
  elif block_tables.ndim == 2 and block_tables.shape[0] == max_num_seqs:
    pages_per_seq = block_tables.shape[1]
  else:
    raise ValueError(
        f"Expected {name} of shape [{max_num_seqs}, pages] or"
        f" [{max_num_seqs} * pages], got {block_tables.shape}."
    )
  if pages_per_seq <= 0:
    raise ValueError(
        f"Expected pages_per_seq > 0, got {name}.shape={block_tables.shape}"
        f" for {max_num_seqs=}."
    )
