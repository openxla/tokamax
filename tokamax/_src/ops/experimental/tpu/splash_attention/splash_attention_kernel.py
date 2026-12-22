# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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

"""Implementation of Sparse Flash Attention, a.k.a. "Splash" attention."""

from collections.abc import Callable
import dataclasses
import enum
import functools
import json
import math
from typing import Any, NamedTuple

import jax
from jax import ad_checkpoint
from jax import lax
from jax import tree_util
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.tpu.splash_attention import base
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask as mask_lib
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask_info as mask_info_lib


P = jax.P
MaskInfo = mask_info_lib.MaskInfo
partial = functools.partial
NUM_LANES = 128
NUM_SUBLANES = 8
SUPPORTS_GROUPED_SEGMENT_IDS = True
# We predefine some useful dimension numbers for dot_general
NN_DIM_NUMBERS = (((1,), (0,)), ((), ()))  # standard matmul
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))  # RHS transposed
TN_DIM_NUMBERS = (((0,), (0,)), ((), ()))  # LHS transposed

LOG2E = math.log2(math.e)
LOG2E_INV = 1 / LOG2E

# mypy: ignore-errors


def _not(x: jax.Array | bool) -> jax.Array | bool:
  if isinstance(x, jax.Array):
    return jnp.logical_not(x)
  return not x


class SegmentIds(NamedTuple):
  """SegmentIds for Q and KV sequences.

  SegmentIds are a mechanism to ensure that there is no cross-attention between
  segments (fraction of a sequence) that have been concatenated together into a
  sequence. Each array is a list of ids (integers). Only tokens with the same
  id are allowed to attend to each other.

  The static mask (e.g. causal) is "and-ed" with the segment id mask to form
  the actual attention mask. It is important that the latter does not have any
  all-zero rows (along dimension kv). Otherwise it would result in a invalid
  softmax (the denominator would be 0).
  This condition holds for causal self-attention because in this case segment
  ids form a block diagonal matrix so at least one element in each row is set.
  It is easy to break this condition with non-self-attention configurations.
  Attributes:
    q: segment ids along the Q sequence
    kv: segment ids along the KV sequence
  """

  q: jax.Array  # [q_seq_len]
  kv: jax.Array  # [kv_seq_len]


MaskFunctionType = Callable[..., jax.Array]


def get_kernel_name(
    is_mqa: bool, save_residuals: bool, is_segmented: bool, phase: str
) -> str:
  """Returns a unique name for all SplashAttention kernel variants."""
  assert phase in ["dq", "dkv", "fwd"]
  # Saving residuals is supported only for the fwd phase.
  assert not save_residuals or phase == "fwd"
  residuals = "_residuals" if save_residuals else "_no_residuals"
  attention_type = "mqa" if is_mqa else "mha"
  segments = "_segmented" if is_segmented else ""
  return f"splash_{attention_type}_{phase}{segments}{residuals}"


# Splash attention implementation


# We use an IntEnum to make it JSON serializable as regen metadata.
class QKVLayout(enum.IntEnum):
  HEAD_DIM_MINOR = enum.auto()  # [..., seq_len, head_dim]
  SEQ_MINOR = enum.auto()  # [..., head_dim, seq_len]


def from_head_minor(vals: tuple[Any, ...], layout: QKVLayout):
  if layout == QKVLayout.HEAD_DIM_MINOR:
    return vals
  return (*vals[:-2], vals[-1], vals[-2])


def _group_segment_spec(ids, num_heads, tile_size, seq_minor, width, sequence_axis, unravel):
  """Load one ID array for each contiguous group of attention heads."""
  groups, length = ids.shape
  block_shape = (width, tile_size) if seq_minor else (tile_size, width)
  array_shape = (groups, width, length) if seq_minor else (groups, length, width)
  expanded = ids[:, None, :] if seq_minor else ids[:, :, None]

  def index_map(h, i, j):
    tile = (i, j)[sequence_axis]
    group = _div(h, num_heads // groups)
    return (group, 0, tile) if seq_minor else (group, tile, 0)

  return (
      pl.BlockSpec((None, *block_shape), unravel(index_map)),
      jnp.broadcast_to(expanded, array_shape),
  )


def _block_mask_value(ref, grid_idx, head, num_heads):
  """Read a shared mask or a mask for a contiguous group of heads."""
  if ref.ndim == 2:
    group = head // (num_heads // ref.shape[0])
    return ref[group, grid_idx].astype(jnp.int32)
  return ref[grid_idx].astype(jnp.int32)


@dataclasses.dataclass(frozen=True, slots=True)
class SplashConfig:
  """Tile sizes parameterizing SplashAttention kernels.

  Tile sizes and physical layouts affect performance and floating-point
  reduction order, so different configurations need not be bitwise identical.

  Note that changing the layouts only influences the physical layout that the
  kernel will enforce. The logical interface to splash attention always takes
  the head dimension as the minormost one.
  """

  block_q: int
  block_kv: int
  block_kv_compute: int | None = None

  block_q_dkv: int | None = None
  block_kv_dkv: int | None = None
  block_kv_dkv_compute: int | None = None

  # TODO: Remove these 3 params, they're only kept for backwards compatibility.
  block_q_dq: int | None = None
  block_kv_dq: int | None = None
  use_fused_bwd_kernel: bool = True

  q_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR
  k_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR
  v_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR

  fwd_cost_estimate: pl.CostEstimate | None = None
  bwd_cost_estimate: pl.CostEstimate | None = None

  residual_checkpoint_name: str | None = None  # whether to checkpoint outputs
  attn_logits_soft_cap: float | None = None
  fuse_reciprocal: bool = True  # whether to compute o / lse inside the kernel
  use_base2_exp: bool = True
  max_logit_const: float | None = None
  interpret: bool = False
  # The fused bwd kernel accumulates dq at every grid step. To safely avoid
  # read/write conflicts we conservatively avoid *any* in-kernel reductions.
  # This parameter allows to override this behavior and specifies the number of
  # reduction steps. For now, only 3 or all the kv steps are supported.
  dq_reduction_steps: int | None = None
  # Arithmetic reordering may change floating-point rounding.
  combine_log2_scale: bool = False
  bwd_kv_unroll: bool = True
  bwd_dq_first: bool = False
  bwd_cast_before_transpose: bool = False
  bwd_scale_after_dot: bool = False
  omit_unused_max_logits: bool = False
  compact_stats_output: bool = False
  bwd_scheduler: bool | None = None
  # Caller contract: every full tile in MaskInfo must also be fully allowed
  # by the runtime segment IDs. Partial tiles retain exact segment checks.
  segment_mask_on_partial_only: bool = False
  bwd_skip_disjoint_subtiles: bool = False
  fwd_vmem_limit_bytes: int | None = None
  bwd_vmem_limit_bytes: int | None = None
  # An experimental scheduler that sometimes produces better softmax overlap.
  use_experimental_scheduler: bool = False
  # If provided, scale FP32 QK logits inside the kernel. Keeping this optional
  # preserves the legacy path, where callers pre-scale Q before invoking Splash.
  softmax_scale: float | None = None
  # Keeping the forward KV loop rolled can reduce VMEM for large tiles.
  fwd_kv_unroll: bool = True
  # Decouple softmax exp2 from online max(logits) using mean-centered K and a
  # per-head Cauchy-Schwarz upper bound, with runtime fallback to exact online
  # softmax when the bound exceeds cauchy_schwarz_max_bound.
  use_cauchy_schwarz_softmax: bool = False
  cauchy_schwarz_max_bound: float = 75.0

  def __post_init__(self):
    if self.block_kv_compute is None:
      object.__setattr__(self, "block_kv_compute", self.block_kv)
    if self.block_kv_dkv_compute is None:
      object.__setattr__(self, "block_kv_dkv_compute", self.block_kv_dkv)

    if self.dq_reduction_steps is not None and self.dq_reduction_steps != 3:
      raise ValueError(
          f"Invalid dq_reduction_steps: {self.dq_reduction_steps}, only 3 or"
          " None are supported."
      )
    if not self.use_fused_bwd_kernel:
      raise ValueError("Only the fused bwd kernel is supported.")
    if self.cauchy_schwarz_max_bound <= 0:
      raise ValueError(
          "cauchy_schwarz_max_bound must be > 0, got"
          f" {self.cauchy_schwarz_max_bound}."
      )
    if self.use_cauchy_schwarz_softmax and self.max_logit_const is not None:
      raise ValueError(
          "use_cauchy_schwarz_softmax cannot be combined with max_logit_const."
      )

  @property
  def has_backward_blocks(self) -> bool:
    backward_blocks = (
        self.block_q_dkv,
        self.block_kv_dkv,
        self.block_kv_dkv_compute,
    )
    return all(b is not None for b in backward_blocks)

  @classmethod
  def get_default(cls):
    # TODO: Select better parameters based on a heuristic.
    return SplashConfig(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        block_q_dq=128,
        block_kv_dq=128,
        fuse_reciprocal=True,
    )


to_i32 = lambda x: x.astype(jnp.int32)


def _use_native_layout(
    config, q, k, v, segment_ids, mask_info, mask_function, *, is_mqa
):
  """Select the sequence-minor layout without changing attention semantics.

  This is a compile-time implementation choice, not a caller tuning flag.
  In particular, never turn online softmax into fixed-shift softmax here.
  Retain the caller's tile sizes: MaskInfo was constructed for those tiles.
  """
  return (
      not is_mqa
      and q.ndim == k.ndim == v.ndim == 3
      and q.shape[0] == k.shape[0] == v.shape[0]
      and q.dtype == k.dtype == v.dtype == jnp.bfloat16
      and config.q_layout == config.k_layout == config.v_layout
      == QKVLayout.SEQ_MINOR
      and (config.max_logit_const is None or config.max_logit_const == 0.0)
      and config.use_base2_exp
      and config.attn_logits_soft_cap is None
      and segment_ids is not None
      and mask_info.partial_mask_blocks is None
      and mask_function is None
  )


def _apply_mask_and_soft_cap(
    qk: jax.Array,
    mask_value: float,
    mask_ref,
    q_sequence_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    *,
    attn_logits_soft_cap: float | None,
    k_slice: pl.Slice,
    k_offset: int | jax.Array,
    bq: int,
    k_in_lanes=True,
    mask_function=None,
    has_partial_mask: bool = False,
    kv_segment_ids_seq_minor: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  assert mask_ref is None or q_sequence_ref is None
  assert (q_sequence_ref is None) == (mask_function is None)

  masks = []
  if has_partial_mask:
    if mask_ref is not None:
      mask = mask_ref[:, k_slice] if k_in_lanes else mask_ref[k_slice, :]
      masks.append(mask)
    elif mask_function is not None:
      # Compute the mask using the given q_sequence indices.
      # KV indices are computed on the fly. This works because we only support Q
      # sequence sharding. If we wanted to compute Q indices too, then we would
      # need to keep into account the current shard along Q sequence.

      if k_in_lanes:
        assert q_sequence_ref.shape == (bq, NUM_LANES)

        k_sequence = k_offset + jax.lax.broadcasted_iota(
            jnp.int32, (bq, k_slice.size), 1
        )

        repeats, rem = divmod(k_slice.size, NUM_LANES)
        assert rem == 0
        q_sequence = jnp.tile(
            q_sequence_ref[...], (1, repeats)
        )  # [bq, k_slice.size]
      else:
        assert q_sequence_ref.shape == (NUM_SUBLANES, bq)

        k_sequence = k_offset + jax.lax.broadcasted_iota(
            jnp.int32, (k_slice.size, bq), 0
        )
        q_sequence = q_sequence_ref[:1, :]  # [1, bq]
        q_sequence = jnp.broadcast_to(q_sequence, (k_slice.size, bq))

      assert q_sequence.shape == k_sequence.shape
      computed_mask = mask_function(q_sequence, k_sequence)  # pytype: disable=wrong-arg-count
      if computed_mask.dtype != jnp.dtype(jnp.bool_):
        raise ValueError(
            "Mask function must return a boolean-valued array, but got:"
            f" {computed_mask.dtype}"
        )
      masks.append(computed_mask)

  if q_segment_ids_ref is not None:
    if k_in_lanes:
      kv_ids = kv_segment_ids_ref[:1, k_slice]  # [1, k_slice]
      repeats, rem = divmod(kv_ids.shape[1], NUM_LANES)
      if rem:
        raise NotImplementedError(f"block_kv must be a multiple of {NUM_LANES}")
      q_ids = jnp.tile(q_segment_ids_ref[:], (1, repeats))  # [bq, bkv]
    else:
      assert bq == q_segment_ids_ref.shape[-1]
      if kv_segment_ids_seq_minor:
        kv_ids = jnp.broadcast_to(
            kv_segment_ids_ref[:1, k_slice].T,
            (k_slice.size, bq),
        )
      else:
        repeats, rem = divmod(bq, NUM_LANES)
        if rem:
          raise NotImplementedError(
              f"block_q must be a multiple of {NUM_LANES}"
          )
        kv_ids = jnp.tile(
            kv_segment_ids_ref[k_slice, :], (1, repeats)
        )  # [k_slice, bq]
      q_ids = q_segment_ids_ref[:1, :]  # [1, bq]
    masks.append(q_ids == kv_ids)

  def cap_logits(logits):
    if attn_logits_soft_cap is not None:
      logits = jnp.tanh(qk / attn_logits_soft_cap)
      return logits * attn_logits_soft_cap
    else:
      return logits

  if masks:
    mask = functools.reduce(jnp.logical_and, masks)
    qk = cap_logits(qk)
    qk = jnp.where(mask, qk, mask_value)
  else:
    qk = cap_logits(qk)
  return qk


def flash_attention_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    sinks_ref,
    mask_ref,
    q_sequence_ref,
    max_logit_value_ref,
    cs_bound_ref,
    cs_k_mean_ref,
    # Outputs
    o_ref,
    logsumexp_ref,
    l_linear_ref,
    max_logits_ref,
    # Scratch
    m_scratch_ref,
    l_scratch_ref,
    o_scratch_ref,
    *extra_scratch_refs,
    mask_value: float,
    kv_steps: int,
    bq: int,
    bkv: int,
    bkv_compute: int,
    head_dim_v: int,
    mask_function: MaskFunctionType | None,
    fuse_reciprocal: bool,  # config.fuse_reciprocal or not save_residuals
    config: SplashConfig,
    native_layout: bool = False,
    in_kernel_cs: bool = False,
    packed_subtile_mask: bool = False,
):
  del mask_next_ref, active_rows_ref
  cs_bound_scratch_ref = extra_scratch_refs[0] if in_kernel_cs else None
  float32 = jnp.float32
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  # If the head_dim_v is not a multiple of the number of lanes, it will be
  # padded to that multiple with zeros.
  head_dim_v_repeats = pl.cdiv(head_dim_v, NUM_LANES)

  grid_idx = pl.program_id(1)
  h = pl.program_id(0)

  should_run = True
  if block_mask_ref is not None:
    kind = _block_mask_value(block_mask_ref, grid_idx, h, pl.num_programs(0))
    should_not_mask = kind != 1
    should_run = kind != 0
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
    j = active_cols_ref[grid_idx].astype(jnp.int32)
  else:
    should_not_mask = False
    j = grid_idx % kv_steps
    should_initialize = j == 0
    should_write = j == kv_steps - 1

  max_logit_estimate = config.max_logit_const  # potentially None
  if max_logit_value_ref is not None:  # already ensures max_logit_const is None
    max_logit_estimate = max_logit_value_ref[0, h]

  if config.use_base2_exp and max_logit_estimate is not None:
    max_logit_estimate *= LOG2E

  if in_kernel_cs:
    cs_scale = 1.0 if config.softmax_scale is None else float(config.softmax_scale)
    cs_log_scale = LOG2E if config.use_base2_exp else 1.0
    k_max_norm_h = cs_bound_ref[0, h]
    cs_bound = None
    use_cs = None
  elif cs_bound_ref is not None:
    cs_bound = cs_bound_ref[0, h]
    use_cs = cs_bound >= 0.0
  else:
    cs_bound = None
    use_cs = None

  @pl.when(should_initialize)
  def init():
    o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)

    sink = None
    if sinks_ref is not None:
      sink = sinks_ref[0, h].astype(m_scratch_ref.dtype)
      if config.use_base2_exp:
        sink *= LOG2E

    if in_kernel_cs:
      # Algebraic identity: (K - 1*mu^T)^T Q - M(q) = K^T Q - (M(q) + Q^T mu).
      # Compute per-Q-token M_eff(q) once per Q block in init() so compute
      # steps never touch K, add zero extra ops, and get exact per-Q bounds.
      if native_layout:
        q_f32 = q_ref[...].astype(float32)
        q_norm = jnp.sqrt(jnp.sum(q_f32 * q_f32, axis=0, keepdims=True))
        m_q = (
            jnp.float32(cs_scale * 1.005) * q_norm * k_max_norm_h
            + jnp.float32(1e-3)
        )
        m_q_max = jnp.max(
            jnp.broadcast_to(m_q, (NUM_SUBLANES, bq)), axis=-1, keepdims=True
        )
        use_cs_vec = (
            jnp.broadcast_to(m_q_max, cs_bound_scratch_ref.shape)
            <= jnp.float32(config.cauchy_schwarz_max_bound)
        )
        q_dot_mu = jnp.float32(cs_scale) * jnp.sum(
            q_f32 * cs_k_mean_ref[:, :1], axis=0, keepdims=True
        )
        m_eff = jnp.broadcast_to(
            (m_q + q_dot_mu) * jnp.float32(cs_log_scale), m_scratch_ref.shape
        )
      else:
        q_f32 = (
            q_ref[...].astype(float32)
            if config.q_layout == HEAD_DIM_MINOR
            else q_ref[...].T.astype(float32)
        )
        k_mean_row = (
            cs_k_mean_ref[:1, :]
            if config.k_layout == HEAD_DIM_MINOR
            else cs_k_mean_ref[:, :1].T
        )
        q_norm = jnp.sqrt(jnp.sum(q_f32 * q_f32, axis=-1, keepdims=True))
        m_q = (
            jnp.float32(cs_scale * 1.005) * q_norm * k_max_norm_h
            + jnp.float32(1e-3)
        )
        m_q_max = jnp.max(
            jnp.broadcast_to(m_q, (bq, NUM_LANES)), axis=0, keepdims=True
        )
        use_cs_vec = (
            jnp.broadcast_to(m_q_max, cs_bound_scratch_ref.shape)
            <= jnp.float32(config.cauchy_schwarz_max_bound)
        )
        q_dot_mu = jnp.float32(cs_scale) * jnp.sum(
            q_f32 * k_mean_row, axis=-1, keepdims=True
        )
        m_eff = jnp.broadcast_to(
            (m_q + q_dot_mu) * jnp.float32(cs_log_scale), m_scratch_ref.shape
        )
      cs_flag_vec = jnp.where(use_cs_vec, jnp.float32(1.0), jnp.float32(-1.0))
      cs_bound_scratch_ref[...] = cs_flag_vec
      m_scratch_ref[...] = jnp.where(
          cs_flag_vec[0, 0] >= 0.0,
          m_eff,
          jnp.full_like(m_scratch_ref, mask_value),
      )
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif cs_bound_ref is not None:
      m_init_val = jnp.where(use_cs, cs_bound, mask_value)
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, m_init_val)
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif sinks_ref is None and max_logit_estimate is None:
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, mask_value)
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif sinks_ref is None and max_logit_estimate is not None:
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, max_logit_estimate)
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif sinks_ref is not None and max_logit_estimate is None:
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, sink)
      l_scratch_ref[...] = jnp.ones_like(l_scratch_ref)
    else:  # sinks_ref is not None and max_logit_estimate is not None
      exp = jnp.exp2 if config.use_base2_exp else jnp.exp
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, max_logit_estimate)
      l_scratch_ref[...] = exp(
          sink - jnp.full_like(l_scratch_ref, max_logit_estimate)
      )

  if in_kernel_cs:
    cs_bound = cs_bound_scratch_ref[...][0, 0]
    use_cs = cs_bound >= 0.0

  def store_output_stat(ref, value):
    ref[...] = (
        jnp.broadcast_to(value[:, :1].T, (NUM_SUBLANES, bq))
        if config.compact_stats_output
        else value
    ).astype(ref.dtype)

  if native_layout and not packed_subtile_mask:
    resident_q = q_ref[...]
    if config.use_base2_exp and config.softmax_scale is None:
      resident_q = resident_q * LOG2E
  else:
    resident_q = None

  def _load_resident_q():
    if resident_q is not None:
      return resident_q
    q_val = q_ref[...]
    if config.use_base2_exp and config.softmax_scale is None:
      q_val = q_val * LOG2E
    return q_val

  def kvmajor_body(
      kv_compute_index,
      has_partial_mask,
      fixed_max_bound=None,
      q_native=None,
      use_m_scratch_bound: bool = False,
  ):
    # Keep P as [KV, Q] so V @ P accumulates directly into [D, Q].
    # This avoids padding D in the minor axis of the output scratch buffer.
    window = pl.ds(kv_compute_index * bkv_compute, bkv_compute)
    q_mat = q_native if q_native is not None else _load_resident_q()
    logits = lax.dot_general(
        k_ref[:, window], q_mat, TN_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    if config.softmax_scale is not None:
      if config.use_base2_exp and config.combine_log2_scale:
        logits *= jnp.float32(config.softmax_scale * LOG2E)
      else:
        logits *= jnp.float32(config.softmax_scale)
        if config.use_base2_exp:
          logits *= jnp.float32(LOG2E)
    if not config.segment_mask_on_partial_only or has_partial_mask:
      q_ids = (
          q_segment_ids_ref[:1, :]
          if q_segment_ids_ref.shape[0] <= NUM_SUBLANES
          else q_segment_ids_ref[:, :1].T
      )
      kv_ids = kv_segment_ids_ref[:1, window].T
      logits = jnp.where(kv_ids == q_ids, logits, mask_value)
    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    bound = (
        m_scratch_ref[:1, :]
        if use_m_scratch_bound
        else (
            fixed_max_bound
            if fixed_max_bound is not None
            else max_logit_estimate
        )
    )
    v_dim = v_ref.shape[0]
    # Pad only the non-reducing PV dimension; keep stored values and gradients
    # at their original width while improving narrow-head MXU mapping.
    pv_width = 120 if v_dim == 72 else max(v_dim, NUM_LANES)
    fuse_pv_rowsum = (
        bound is not None
        and v_dim % NUM_SUBLANES == 0
        and pv_width - v_dim >= NUM_SUBLANES
    )
    if bound is None:
      m_prev = m_scratch_ref[...]
      l_prev = l_scratch_ref[...]
      m_curr = jnp.max(logits, axis=0, keepdims=True)
      m_next = jnp.maximum(m_prev, jnp.broadcast_to(m_curr, m_prev.shape))
      probabilities = exp(logits - m_next[:1, :])
      alpha = exp(m_prev - m_next)
      if not fuse_pv_rowsum:
        current_l = jnp.sum(probabilities, axis=0, keepdims=True)
        l_next = jnp.broadcast_to(current_l, l_prev.shape) + alpha * l_prev
        m_scratch_ref[...], l_scratch_ref[...] = m_next, l_next
      else:
        m_scratch_ref[...] = m_next
    else:
      probabilities = exp(logits - bound)
      if not fuse_pv_rowsum:
        current_l = jnp.sum(probabilities, axis=0, keepdims=True)
        l_scratch_ref[...] += jnp.broadcast_to(current_l, l_scratch_ref.shape)
      alpha = None
    # The reference PV consumes FP32 P; do not introduce a BF16 cast here.
    values = v_ref[:, window]
    if fuse_pv_rowsum:
      # Pack 8 all-1.0 rows into the spare PV padding sublanes so the PV MXU
      # computes 1 @ P = sum(P, axis=0) for free, removing the VPU rowsum.
      ones_rows = jnp.ones((NUM_SUBLANES, bkv_compute), dtype=values.dtype)
      values = jnp.concatenate([values, ones_rows], axis=0)
      rem_pad = pv_width - v_dim - NUM_SUBLANES
      if rem_pad > 0:
        values = jnp.pad(values, ((0, rem_pad), (0, 0)))
    elif pv_width > v_dim:
      values = jnp.pad(values, ((0, pv_width - v_dim), (0, 0)))
    output_t = lax.dot_general(
        values, probabilities, NN_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    o_curr = output_t[:v_dim, :]
    if alpha is None:
      o_scratch_ref[...] += o_curr
      if fuse_pv_rowsum:
        l_scratch_ref[...] += output_t[v_dim : v_dim + NUM_SUBLANES, :]
    else:
      o_scratch_ref[...] = alpha[:1, :] * o_scratch_ref[...] + o_curr
      if fuse_pv_rowsum:
        l_scratch_ref[...] = (
            output_t[v_dim : v_dim + NUM_SUBLANES, :] + alpha * l_prev
        )

  def body(
      kv_compute_index,
      _,
      has_partial_mask=False,
      fixed_max_bound=None,
      q_native=None,
      use_m_scratch_bound: bool = False,
  ):
    if native_layout:
      kvmajor_body(
          kv_compute_index,
          has_partial_mask,
          fixed_max_bound=fixed_max_bound,
          q_native=q_native,
          use_m_scratch_bound=use_m_scratch_bound,
      )
      return
    slice_k = pl.ds(kv_compute_index * bkv_compute, bkv_compute)
    bound = (
        fixed_max_bound if fixed_max_bound is not None else max_logit_estimate
    )
    use_fixed = use_m_scratch_bound or (bound is not None)
    m_prev = m_scratch_ref[...] if (not use_fixed or use_m_scratch_bound) else None
    l_prev = l_scratch_ref[...]
    if m_prev is not None:
      assert m_prev.shape == (bq, NUM_LANES)
    assert l_prev.shape == (bq, NUM_LANES)

    q = q_ref[...] if config.q_layout == HEAD_DIM_MINOR else q_ref[...].T
    if config.use_base2_exp and config.softmax_scale is None:
      q *= LOG2E

    qk_dims = (
        NT_DIM_NUMBERS if config.k_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    if config.k_layout == HEAD_DIM_MINOR:
      k = k_ref[slice_k, :]
    else:
      k = k_ref[:, slice_k]
    qk = lax.dot_general(q, k, qk_dims, preferred_element_type=float32)
    if config.softmax_scale is not None:
      if config.use_base2_exp and config.combine_log2_scale:
        qk *= jnp.float32(config.softmax_scale * LOG2E)
      else:
        qk *= jnp.float32(config.softmax_scale)
        if config.use_base2_exp:
          qk *= jnp.float32(LOG2E)

    assert qk.shape == (bq, bkv_compute)
    apply_mask_and_soft_cap = functools.partial(
        _apply_mask_and_soft_cap,
        qk,
        mask_value,
        mask_ref,
        q_sequence_ref,
        q_segment_ids_ref
        if (not config.segment_mask_on_partial_only or has_partial_mask)
        else None,
        kv_segment_ids_ref
        if (not config.segment_mask_on_partial_only or has_partial_mask)
        else None,
        attn_logits_soft_cap=attn_logits_soft_cap,
        k_slice=slice_k,
        k_offset=j * bkv + kv_compute_index * bkv_compute,
        bq=bq,
        mask_function=mask_function,
        has_partial_mask=has_partial_mask,
    )

    qk = apply_mask_and_soft_cap()

    if not use_fixed:
      m_curr = qk.max(axis=-1)[:, None]  # pytype: disable=attribute-error
      assert m_curr.shape == (bq, 1)
      m_next = jnp.maximum(m_prev, m_curr)
      assert m_next.shape == (bq, NUM_LANES)
    else:
      m_next = None

    bkv_repeats, rem = divmod(bkv_compute, NUM_LANES)
    if rem != 0:
      raise NotImplementedError(
          f"{bkv_compute=} should be a multiple of {NUM_LANES}"
      )

    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    if use_m_scratch_bound:
      s_curr = exp(qk - jnp.tile(m_prev, (1, bkv_repeats)))
    elif not use_fixed:
      s_curr = exp(qk - jnp.tile(m_next, (1, bkv_repeats)))
    else:
      s_curr = exp(qk - bound)
    assert s_curr.shape == (bq, bkv_compute)

    l_curr = jax.lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0,))
    assert l_curr.shape == (bq, NUM_LANES)

    if not use_fixed:
      alpha = exp(m_prev - m_next)
      l_next = l_curr + alpha * l_prev
      m_scratch_ref[...], l_scratch_ref[...] = m_next, l_next
    else:
      alpha = None
      l_scratch_ref[...] = l_curr + l_prev

    sv_dims = (
        NN_DIM_NUMBERS if config.v_layout == HEAD_DIM_MINOR else NT_DIM_NUMBERS
    )
    if config.v_layout == HEAD_DIM_MINOR:
      v = v_ref[slice_k, :]
    else:
      v = v_ref[:, slice_k]
    o_curr = lax.dot_general(s_curr, v, sv_dims)

    if not use_fixed:
      alpha_o = jnp.tile(alpha, (1, head_dim_v_repeats))
      alpha_o = alpha_o[..., : o_scratch_ref.shape[-1]]
      o_scratch_ref[...] = alpha_o * o_scratch_ref[...] + o_curr
    else:
      o_scratch_ref[...] = o_scratch_ref[...] + o_curr

  assert bkv % bkv_compute == 0
  num_iters = (
      k_ref.shape[0 if config.k_layout == HEAD_DIM_MINOR else 1] // bkv_compute
  )

  if packed_subtile_mask:
    all_full_code = sum(2 << (2 * s) for s in range(num_iters))
    all_full_i32 = jnp.int32(np.uint32(all_full_code).astype(np.int32))
    is_all_full = kind == all_full_i32
    unroll_all_full = config.fwd_kv_unroll and num_iters <= 2

    def _subtile_kind(s):
      return lax.shift_right_logical(kind, s * jnp.int32(2)) & jnp.int32(3)

    def _online_subtile_step(s, _):
      sk = _subtile_kind(s)

      @pl.when(sk == 2)
      def _():
        body(s, None, has_partial_mask=False)

      @pl.when(sk == 1)
      def _():
        body(s, None, has_partial_mask=True)

    if cs_bound_ref is not None:
      def _cs_subtile_step(s, _):
        sk = _subtile_kind(s)

        @pl.when(sk == 2)
        def _():
          body(
              s,
              None,
              has_partial_mask=False,
              fixed_max_bound=None if in_kernel_cs else cs_bound,
              use_m_scratch_bound=in_kernel_cs,
          )

        @pl.when(sk == 1)
        def _():
          body(
              s,
              None,
              has_partial_mask=True,
              fixed_max_bound=None if in_kernel_cs else cs_bound,
              use_m_scratch_bound=in_kernel_cs,
          )

      @pl.when(
          jnp.logical_and(jnp.logical_and(is_all_full, should_run), use_cs)
      )
      def _():
        q_nat = (
            _load_resident_q()
            if (native_layout and unroll_all_full)
            else None
        )
        lax.fori_loop(
            0,
            num_iters,
            partial(
                body,
                fixed_max_bound=None if in_kernel_cs else cs_bound,
                q_native=q_nat,
                use_m_scratch_bound=in_kernel_cs,
            ),
            None,
            unroll=unroll_all_full,
        )

      @pl.when(
          jnp.logical_and(
              jnp.logical_and(jnp.logical_not(is_all_full), should_run),
              use_cs,
          )
      )
      def _():
        lax.fori_loop(0, num_iters, _cs_subtile_step, None, unroll=False)

      @pl.when(jnp.logical_and(should_run, jnp.logical_not(use_cs)))
      def _():
        lax.fori_loop(0, num_iters, _online_subtile_step, None, unroll=False)
    else:
      @pl.when(jnp.logical_and(is_all_full, should_run))
      def _():
        q_nat = (
            _load_resident_q()
            if (native_layout and unroll_all_full)
            else None
        )
        lax.fori_loop(
            0,
            num_iters,
            partial(body, q_native=q_nat),
            None,
            unroll=unroll_all_full,
        )

      @pl.when(jnp.logical_and(jnp.logical_not(is_all_full), should_run))
      def _():
        lax.fori_loop(0, num_iters, _online_subtile_step, None, unroll=False)
  elif cs_bound_ref is not None:
    @pl.when(
        jnp.logical_and(jnp.logical_and(should_not_mask, should_run), use_cs)
    )
    def _():
      q_nat = _load_resident_q() if native_layout else None
      lax.fori_loop(
          0,
          num_iters,
          partial(
              body,
              fixed_max_bound=None if in_kernel_cs else cs_bound,
              q_native=q_nat,
              use_m_scratch_bound=in_kernel_cs,
          ),
          None,
          unroll=config.fwd_kv_unroll,
      )

    @pl.when(
        jnp.logical_and(
            jnp.logical_and(jnp.logical_not(should_not_mask), should_run),
            use_cs,
        )
    )
    def _():
      q_nat = _load_resident_q() if native_layout else None
      lax.fori_loop(
          0,
          num_iters,
          partial(
              body,
              has_partial_mask=True,
              fixed_max_bound=None if in_kernel_cs else cs_bound,
              q_native=q_nat,
              use_m_scratch_bound=in_kernel_cs,
          ),
          None,
          unroll=config.fwd_kv_unroll,
      )

    @pl.when(
        jnp.logical_and(
            jnp.logical_and(should_not_mask, should_run),
            jnp.logical_not(use_cs),
        )
    )
    def _():
      q_nat = _load_resident_q() if native_layout else None
      lax.fori_loop(
          0, num_iters, partial(body, q_native=q_nat), None, unroll=False
      )

    @pl.when(
        jnp.logical_and(
            jnp.logical_and(jnp.logical_not(should_not_mask), should_run),
            jnp.logical_not(use_cs),
        )
    )
    def _():
      q_nat = _load_resident_q() if native_layout else None
      lax.fori_loop(
          0,
          num_iters,
          partial(body, has_partial_mask=True, q_native=q_nat),
          None,
          unroll=False,
      )
  else:
    @pl.when(jnp.logical_and(should_not_mask, should_run))
    def _():
      lax.fori_loop(0, num_iters, body, None, unroll=config.fwd_kv_unroll)

    @pl.when(jnp.logical_and(jnp.logical_not(should_not_mask), should_run))
    def _():
      lax.fori_loop(
          0,
          num_iters,
          partial(body, has_partial_mask=True),
          None,
          unroll=config.fwd_kv_unroll,
      )

  @pl.when(should_write)
  def end():
    if native_layout:
      # Keep the exact reciprocal -> multiply -> BF16 cast sequence. Avoid
      # transposing FP32 output or broadcasting statistics to [Q, 128].
      l_native = l_scratch_ref[...]
      m_native = m_scratch_ref[...]
      output_native = o_scratch_ref[...]
      if fuse_reciprocal:
        # Empty group rows retain their initialized zero output.
        denominator = jnp.where(l_native[:1, :] == 0, 1.0, l_native[:1, :])
        output_native *= 1.0 / denominator
      output_native = output_native.astype(o_ref.dtype)
      o_ref[...] = output_native
      if logsumexp_ref is not None:
        log = jnp.log2 if config.use_base2_exp else jnp.log
        logsumexp_ref[...] = (m_native + log(l_native)).astype(logsumexp_ref.dtype)
      if l_linear_ref is not None:
        l_linear_ref[...] = l_native.astype(l_linear_ref.dtype)
      if max_logits_ref is not None:
        max_logits_ref[...] = m_native.astype(max_logits_ref.dtype)
      return
    l = l_scratch_ref[...]
    m = m_scratch_ref[...]
    if fuse_reciprocal:  # allows fusing reciprocal out of the kernel
      denominator = jnp.where(l == 0, 1.0, l)
      l_inv = jnp.tile(1.0 / denominator, (1, head_dim_v_repeats))
      l_inv = l_inv[..., : o_scratch_ref.shape[-1]]
      o_ref[...] = (o_scratch_ref[...] * l_inv).astype(o_ref.dtype)
    else:
      o_ref[...] = o_scratch_ref[...].astype(o_ref.dtype)
    if logsumexp_ref is not None:
      assert logsumexp_ref.shape == (
          (NUM_SUBLANES, bq) if config.compact_stats_output else (bq, NUM_LANES)
      )
      log = jnp.log2 if config.use_base2_exp else jnp.log
      logsumexp = m + log(l)
      store_output_stat(logsumexp_ref, logsumexp)
    if l_linear_ref is not None:
      assert l_linear_ref.shape == (
          (NUM_SUBLANES, bq) if config.compact_stats_output else (bq, NUM_LANES)
      )
      store_output_stat(l_linear_ref, l)
    if max_logits_ref is not None:
      assert max_logits_ref.shape == (
          (NUM_SUBLANES, bq) if config.compact_stats_output else (bq, NUM_LANES)
      )
      store_output_stat(max_logits_ref, m)


def _div(dividend: int, divisor: int):
  if divisor == 1:
    return dividend

  return lax.div(dividend, divisor)


def _bytes(x: jax.Array | jax.ShapeDtypeStruct | None) -> int:
  if x is None:
    return 0

  if jnp.issubdtype(x.dtype, jnp.floating):
    info = jnp.finfo
  elif jnp.issubdtype(x.dtype, jnp.integer):
    info = jnp.iinfo
  else:
    raise ValueError(f"Unsupported dtype: {x.dtype}")
  return math.ceil(math.prod(x.shape) * info(x.dtype).bits / 8)


def _downcast_smem_array(arr: jax.Array, max_value: int) -> jax.Array:
  if max_value <= np.iinfo(np.int8).max:
    return arr.astype(jnp.int8)
  if max_value <= np.iinfo(np.int16).max:
    return arr.astype(jnp.int16)
  return arr.astype(jnp.int32)


def _prune_full_mask_by_segments(
    q_seg: jax.Array,
    kv_seg: jax.Array,
    bq: int,
    bkv: int,
    bkv_compute: int | None = None,
) -> tuple[MaskInfo, jax.Array, jax.Array, bool]:
  """Builds a dynamic sparse MaskInfo with optional 2-bit subtile states."""
  q_blocks = q_seg.shape[0] // bq
  kv_blocks = kv_seg.shape[0] // bkv
  sub_per_blk = (
      1
      if (
          bkv_compute is None
          or bkv == bkv_compute
          or bkv % bkv_compute != 0
          or bkv // bkv_compute > 16
      )
      else bkv // bkv_compute
  )
  packed_subtiles = sub_per_blk > 1
  fine_bkv = bkv // sub_per_blk
  fine_kv_blocks = kv_seg.shape[0] // fine_bkv

  q_tiled = q_seg.reshape(q_blocks, bq)
  kv_tiled = kv_seg.reshape(fine_kv_blocks, fine_bkv)

  q_min = jnp.min(q_tiled, axis=1)
  q_max = jnp.max(q_tiled, axis=1)
  kv_min = jnp.min(kv_tiled, axis=1)
  kv_max = jnp.max(kv_tiled, axis=1)

  # Treat segment_id == 0 separately from non-zero IDs so trailing zero-padded
  # KV blocks (e.g., [469, ..., 0]) do not inflate [min, max] to [0, 469],
  # while still matching 0 == 0 whenever both blocks contain 0.
  i32_max = jnp.int32(np.iinfo(np.int32).max)
  i32_min = jnp.int32(np.iinfo(np.int32).min)
  q_nz_min = jnp.min(jnp.where(q_tiled != 0, q_tiled, i32_max), axis=1)
  q_nz_max = jnp.max(jnp.where(q_tiled != 0, q_tiled, i32_min), axis=1)
  kv_nz_min = jnp.min(jnp.where(kv_tiled != 0, kv_tiled, i32_max), axis=1)
  kv_nz_max = jnp.max(jnp.where(kv_tiled != 0, kv_tiled, i32_min), axis=1)
  q_has_zero = jnp.any(q_tiled == 0, axis=1)
  kv_has_zero = jnp.any(kv_tiled == 0, axis=1)

  # Conservative interval overlap: zero false negatives for any int32 segment IDs.
  nz_overlap = (q_nz_min[:, None] <= kv_nz_max[None, :]) & (
      kv_nz_min[None, :] <= q_nz_max[:, None]
  )
  overlap = nz_overlap | (q_has_zero[:, None] & kv_has_zero[None, :])
  full_same = (
      (q_min[:, None] == q_max[:, None])
      & (kv_min[None, :] == kv_max[None, :])
      & (q_min[:, None] == kv_min[None, :])
  )
  # 0 = disjoint, 1 = partial overlap, 2 = entire subtile shares one segment ID.
  fine_mask_2d = jnp.where(full_same, 2, jnp.where(overlap, 1, 0)).astype(
      jnp.int32
  )

  if packed_subtiles:
    fine_3d = fine_mask_2d.reshape(q_blocks, kv_blocks, sub_per_blk)
    active_mask = jnp.any(fine_3d > 0, axis=-1)
    shifts = (2 * jnp.arange(sub_per_blk, dtype=jnp.uint32))[None, None, :]
    block_mask_2d = jnp.sum(
        fine_3d.astype(jnp.uint32) << shifts, axis=-1
    ).astype(jnp.int32)
    bm_dtype = jnp.int32
  else:
    block_mask_2d = fine_mask_2d
    active_mask = block_mask_2d > 0
    bm_dtype = jnp.int8

  # Keep a kind=0 sentinel on col 0 for completely unmatched Q rows so init/end
  # write clean zeros to HBM without running the compute body.
  empty_rows = ~jnp.any(active_mask, axis=1)
  first_col = jnp.arange(kv_blocks, dtype=jnp.int32) == 0
  visit_mask = active_mask | (empty_rows[:, None] & first_col[None, :])

  max_blocks = q_blocks * kv_blocks
  num_active_blocks = jnp.sum(visit_mask, dtype=jnp.int32)[None]
  active_indices = jnp.argwhere(visit_mask, size=max_blocks, fill_value=-1)
  raw_rows = active_indices[:, 0].astype(jnp.int32)
  raw_cols = active_indices[:, 1].astype(jnp.int32)
  valid = jnp.arange(max_blocks, dtype=jnp.int32) < num_active_blocks[0]

  # Compute row boundaries on -1-padded raw_rows so the final active entry
  # always gets bounds_end=1 even if it belongs to Q row 0.
  bounds_start, bounds_end = mask_info_lib.find_bounds(raw_rows)

  active_rows = jnp.where(valid, raw_rows, 0)
  active_cols = jnp.where(valid, raw_cols, 0)
  block_mask = jnp.where(valid, block_mask_2d[active_rows, active_cols], 0)

  pruned_mask_info = MaskInfo(
      mask_next=None,
      active_rows=_downcast_smem_array(active_rows, max(q_blocks - 1, 0)),
      active_cols=_downcast_smem_array(active_cols, max(kv_blocks - 1, 0)),
      block_mask=block_mask.astype(bm_dtype),
      num_active_blocks=num_active_blocks,
      partial_mask_blocks=None,
      q_sequence=None,
  )
  return (
      pruned_mask_info,
      bounds_start.astype(jnp.int8),
      bounds_end.astype(jnp.int8),
      packed_subtiles,
  )


def _compute_active_kv_cs_stats_pallas(
    k_arranged: jax.Array,
    mask_info: MaskInfo,
    kv_seq_len: int,
    head_dim_qk: int,
    num_kv_heads: int,
    bkv: int,
    k_layout: QKVLayout,
    is_mqa: bool,
    kernel_name: str,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
  """Computes per-head active-KV mean and centered max L2 norm using large DMA bursts."""
  assert mask_info.active_cols is not None
  assert mask_info.block_mask is not None
  assert mask_info.num_active_blocks is not None

  kv_blocks = kv_seq_len // bkv
  p2_max = mask_info.active_cols.shape[0]
  n_p2 = mask_info.num_active_blocks[0].astype(jnp.int32)
  valid_p2 = (jnp.arange(p2_max, dtype=jnp.int32) < n_p2) & (
      mask_info.block_mask.astype(jnp.int32) != 0
  )
  active_kv_fine = (
      jnp.zeros((kv_blocks,), dtype=jnp.bool_)
      .at[mask_info.active_cols.astype(jnp.int32)]
      .max(valid_p2)
  )

  # Pick a large DMA window (up to 8192 tokens = ~1.18 MB/block) so strided
  # HBM DMA latency is amortized over long contiguous bursts.
  max_cand = max(bkv, kv_seq_len // 4)
  bkv_p1 = bkv
  for cand in (8192, 4096, 2048, 1024, 512, 256, 128):
    if (
        cand >= bkv
        and cand <= max_cand
        and kv_seq_len % cand == 0
        and cand % bkv == 0
    ):
      bkv_p1 = cand
      break

  ratio = bkv_p1 // bkv
  num_blocks_p1 = kv_seq_len // bkv_p1
  active_p1_mask = jnp.any(
      active_kv_fine.reshape(num_blocks_p1, ratio), axis=1
  )
  u = jnp.sum(active_p1_mask, dtype=jnp.int32)
  p1_cols = jnp.argwhere(active_p1_mask, size=num_blocks_p1, fill_value=0)[
      :, 0
  ].astype(jnp.int32)

  sched_len = 2 * num_blocks_p1
  cols_sched = jnp.zeros((sched_len,), dtype=jnp.int32)
  cols_sched = lax.dynamic_update_slice(cols_sched, p1_cols, (0,))
  cols_sched = lax.dynamic_update_slice(cols_sched, p1_cols, (u,))
  cols_sched = _downcast_smem_array(cols_sched, max(num_blocks_p1 - 1, 0))

  idx = jnp.arange(num_blocks_p1, dtype=jnp.int32)
  p1a_kind = jnp.where(idx == u - 1, jnp.int8(2), jnp.int8(1))
  p1b_kind = jnp.where(idx == u - 1, jnp.int8(4), jnp.int8(3))
  kind_sched = jnp.zeros((sched_len,), dtype=jnp.int8)
  kind_sched = lax.dynamic_update_slice(kind_sched, p1a_kind, (0,))
  kind_sched = lax.dynamic_update_slice(kind_sched, p1b_kind, (u,))
  kind_sched = jnp.where(u == 0, jnp.int8(0), kind_sched)

  num_steps = jnp.maximum(2 * u, 1)
  inv_tokens = jnp.where(
      u > 0, 1.0 / (u.astype(jnp.float32) * float(bkv_p1)), 0.0
  ).astype(jnp.float32)
  inv_tokens_smem = jnp.broadcast_to(inv_tokens[None, None], (NUM_SUBLANES, 1))

  is_hdm = k_layout == QKVLayout.HEAD_DIM_MINOR
  mean_tile_shape = (
      (NUM_SUBLANES, head_dim_qk) if is_hdm else (head_dim_qk, NUM_LANES)
  )
  mean_full_shape = (num_kv_heads, *mean_tile_shape)
  norm_full_shape = (num_kv_heads, NUM_SUBLANES, NUM_LANES)

  def stats_kernel(
      cols_ref,
      kind_ref,
      inv_ref,
      k_ref,
      k_mean_out_ref,
      k_max_norm_out_ref,
      k_mean_scratch_ref,
      k_max_norm_scratch_ref,
  ):
    del cols_ref
    step = pl.program_id(1)
    kind = kind_ref[step].astype(jnp.int32)
    is_empty = kind == 0
    is_p1a = jnp.logical_or(kind == 1, kind == 2)
    is_p1a_last = kind == 2
    is_p1b = jnp.logical_or(kind == 3, kind == 4)
    is_p1b_last = kind == 4
    inv_n = inv_ref[0, 0]

    @pl.when(is_empty)
    def _empty():
      k_mean_out_ref[...] = jnp.zeros_like(k_mean_out_ref)
      k_max_norm_out_ref[...] = jnp.zeros_like(k_max_norm_out_ref)

    @pl.when(is_p1a)
    def _p1a():
      k_f32 = k_ref[...].astype(jnp.float32)
      if is_hdm:
        blk_sum = jnp.broadcast_to(
            jnp.sum(k_f32, axis=0, keepdims=True), k_mean_scratch_ref.shape
        )
      else:
        blk_sum = jnp.broadcast_to(
            jnp.sum(k_f32, axis=1, keepdims=True), k_mean_scratch_ref.shape
        )
      prev = jnp.where(
          step == 0,
          jnp.zeros_like(k_mean_scratch_ref),
          k_mean_scratch_ref[...],
      )
      k_sum = prev + blk_sum
      k_mean_scratch_ref[...] = jnp.where(is_p1a_last, k_sum * inv_n, k_sum)

      @pl.when(step == 0)
      def _zero_norm():
        k_max_norm_scratch_ref[...] = jnp.zeros_like(k_max_norm_scratch_ref)

    @pl.when(is_p1b)
    def _p1b():
      k_f32 = k_ref[...].astype(jnp.float32)
      if is_hdm:
        k_c = k_f32 - k_mean_scratch_ref[:1, :]
        norm_sq = jnp.broadcast_to(
            jnp.sum(k_c * k_c, axis=-1, keepdims=True), (bkv_p1, NUM_LANES)
        )
        blk_max_sq = jnp.broadcast_to(
            jnp.max(norm_sq, axis=0, keepdims=True),
            k_max_norm_scratch_ref.shape,
        )
      else:
        k_c = k_f32 - k_mean_scratch_ref[:, :1]
        norm_sq = jnp.broadcast_to(
            jnp.sum(k_c * k_c, axis=0, keepdims=True), (NUM_SUBLANES, bkv_p1)
        )
        blk_max_sq = jnp.broadcast_to(
            jnp.max(norm_sq, axis=-1, keepdims=True),
            k_max_norm_scratch_ref.shape,
        )
      next_norm = jnp.maximum(
          k_max_norm_scratch_ref[...], jnp.sqrt(blk_max_sq)
      )
      k_max_norm_scratch_ref[...] = next_norm

      @pl.when(is_p1b_last)
      def _write():
        k_mean_out_ref[...] = k_mean_scratch_ref[...]
        k_max_norm_out_ref[...] = next_norm

  def k_p1_index_map(h, step, cols_ref, _kind_ref):
    col = cols_ref[step].astype(jnp.int32)
    prefix = () if is_mqa else (h,)
    return from_head_minor((*prefix, col, 0), k_layout)

  k_block = from_head_minor(
      (bkv_p1, head_dim_qk) if is_mqa else (None, bkv_p1, head_dim_qk),
      k_layout,
  )
  k_mean_out, k_max_norm_out = pl.pallas_call(
      stats_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          in_specs=[
              pl.BlockSpec(
                  (NUM_SUBLANES, 1),
                  lambda *_: (0, 0),
                  memory_space=pltpu.SMEM,
              ),
              pl.BlockSpec(k_block, k_p1_index_map),
          ],
          out_specs=[
              pl.BlockSpec((None, *mean_tile_shape), lambda h, *_: (h, 0, 0)),
              pl.BlockSpec(
                  (None, NUM_SUBLANES, NUM_LANES), lambda h, *_: (h, 0, 0)
              ),
          ],
          grid=(num_kv_heads, num_steps),
          scratch_shapes=[
              pltpu.VMEM(mean_tile_shape, jnp.float32),
              pltpu.VMEM((NUM_SUBLANES, NUM_LANES), jnp.float32),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
      ),
      out_shape=[
          jax.ShapeDtypeStruct(mean_full_shape, jnp.float32),
          jax.ShapeDtypeStruct(norm_full_shape, jnp.float32),
      ],
      name=f"{kernel_name}_cs_stats",
      interpret=interpret,
  )(cols_sched, kind_sched, inv_tokens_smem, k_arranged)
  return k_mean_out, k_max_norm_out[:, 0, 0]


def _splash_attention_forward(
    mask_info: MaskInfo,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    save_residuals: bool,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    max_logit_value: jax.Array | None = None,
    save_max_logits: bool = True,
) -> base.SplashCustomReturnType:
  native_layout = (
      _use_native_layout(
          config, q, k, v, segment_ids, mask_info, mask_function, is_mqa=is_mqa
      )
      and sinks is None
      and max_logit_value is None
  )
  if native_layout:
    config = dataclasses.replace(config, compact_stats_output=True)
  num_q_heads, q_seq_len, head_dim_qk = q.shape
  head_dim_v = v.shape[-1]
  bq, bkv = config.block_q, config.block_kv
  bkv_compute = config.block_kv_compute
  fuse_reciprocal = config.fuse_reciprocal or not save_residuals
  save_max_logits = save_max_logits or not fuse_reciprocal

  # Dynamically prune disjoint (q_blk, kv_blk) pairs when using FullMask + 1D segment_ids.
  packed_subtile_mask = False
  if (
      segment_ids is not None
      and segment_ids.q.ndim == 1
      and mask_info.active_rows is None
      and mask_info.block_mask is None
      and mask_info.partial_mask_blocks is None
      and mask_function is None
  ):
    mask_info, bounds_start, bounds_end, packed_subtile_mask = (
        _prune_full_mask_by_segments(
            segment_ids.q, segment_ids.kv, bq, bkv, bkv_compute=bkv_compute
        )
    )
    # Full tiles (kind == 2) are guaranteed to share a single segment ID across
    # all Q and KV tokens, so segment masking is only needed on partial tiles.
    config = dataclasses.replace(config, segment_mask_on_partial_only=True)
  else:
    bounds_start, bounds_end = mask_info_lib.find_bounds(mask_info.active_rows)

  if is_mqa:
    expected_kv_rank = 2
    num_kv_heads = 1
  else:
    expected_kv_rank = 3
    num_kv_heads = k.shape[0]

  if len(k.shape) != expected_kv_rank:
    raise ValueError(
        f"Expected {expected_kv_rank}-dim 'key' tensor for MQA. Instead got a"
        f" {len(k.shape)}-dim one."
    )

  if k.shape[-1] != head_dim_qk:
    raise ValueError(
        f"Expected 'key' head dimension to be: {head_dim_qk}. Instead got:"
        f" {k.shape[-1]}."
    )

  if not is_mqa and num_q_heads % num_kv_heads != 0:
    raise ValueError(
        f"In MHA, expected number of 'key' heads ({num_kv_heads}) to be a"
        f" multiple of the number of 'query' heads ({num_q_heads})"
    )

  if k.shape[:-1] != v.shape[:-1]:
    raise ValueError(
        f"Expected 'key' {k.shape} and 'value' {v.shape} to have the same "
        "leading dimensions."
    )

  if bkv % bkv_compute:
    raise ValueError(f"{bkv=} must be a multiple of {bkv_compute=}.")
  if bkv_compute % NUM_LANES:
    raise ValueError(f"{bkv_compute=} must be a multiple of {NUM_LANES}.")

  kv_seq_len = k.shape[-2]
  kv_steps = kv_seq_len // bkv
  q_heads_per_kv_head = num_q_heads // num_kv_heads
  dynamic_grid = mask_info.active_rows is not None
  in_kernel_cs = (
      config.use_cauchy_schwarz_softmax
      and sinks is None
      and max_logit_value is None
      and dynamic_grid
      and mask_info.block_mask is not None
      and mask_info.block_mask.ndim == 1
      and mask_info.partial_mask_blocks is None
      and config.attn_logits_soft_cap is None
  )

  if segment_ids is not None:
    assert isinstance(segment_ids.q, jax.Array)  # for pytype
    assert isinstance(segment_ids.kv, jax.Array)  # for pytype
    for name, ids, length, heads in (
        ("q", segment_ids.q, q_seq_len, num_q_heads),
        ("kv", segment_ids.kv, kv_seq_len, num_kv_heads),
    ):
      if not (
          ids.shape == (length,)
          or (ids.ndim == 2 and ids.shape[1] == length
              and ids.shape[0] > 0 and heads % ids.shape[0] == 0)
      ):
        raise ValueError(
            f"Invalid shape for {name} segment_ids: {ids.shape}. Expected "
            f"({length},) or (groups, {length}) with groups dividing {heads}."
        )
    if segment_ids.q.ndim != segment_ids.kv.ndim or (
        segment_ids.q.ndim == 2
        and segment_ids.q.shape[0] != segment_ids.kv.shape[0]
    ):
      raise ValueError("Q and KV segment IDs must use the same head groups.")
  if mask_info.block_mask is not None and mask_info.block_mask.ndim == 2:
    groups = mask_info.block_mask.shape[0]
    if not groups or num_q_heads % groups:
      raise ValueError("Block-mask groups must divide the query head count.")
  if config.max_logit_const is not None and max_logit_value is not None:
    raise ValueError(
        f"Only one of {config.max_logit_const=} and"
        f" {max_logit_value=} can be set."
    )
  if max_logit_value is not None:
    if max_logit_value.shape not in ((), (1,), (num_q_heads,)):
      raise ValueError(
          "max_logit_value should be a 0,1-dim jax.Array of shape (), (1,) or"
          f" ({num_q_heads=},) but got {jax.typeof(max_logit_value)}"
      )
    max_logit_value = jnp.broadcast_to(
        jnp.atleast_1d(max_logit_value), (num_q_heads,)
    )

  q_layout = config.q_layout
  k_layout = config.k_layout
  v_layout = config.v_layout
  out_layout = (
      QKVLayout.SEQ_MINOR if native_layout else QKVLayout.HEAD_DIM_MINOR
  )

  def unravel(f):
    def index_map(h, grid_idx, rows_ref, cols_ref, *_):
      if dynamic_grid:
        i = to_i32(rows_ref[grid_idx])
        j = to_i32(cols_ref[grid_idx])
      else:
        i = grid_idx // kv_steps
        j = grid_idx % kv_steps
      return f(h, i, j)

    return index_map

  def create_kv_index_map(layout):
    def index_map(h, i, j):
      del i  # Unused.
      prefix = () if is_mqa else (_div(h, q_heads_per_kv_head),)
      return from_head_minor((*prefix, j, 0), layout)

    return index_map

  q_index_map = unravel(lambda h, i, j: from_head_minor((h, i, 0), q_layout))
  out_index_map = unravel(lambda h, i, j: from_head_minor((h, i, 0), out_layout))
  k_index_map = unravel(create_kv_index_map(k_layout))
  v_index_map = unravel(create_kv_index_map(v_layout))

  def mask_index_map(h, grid_idx, rows_ref, cols_ref, mask_next_ref=None, *_):
    del h, rows_ref, cols_ref  # Unused.
    next_m = to_i32(mask_next_ref[grid_idx])
    return next_m, 0, 0

  q_segment_ids_index_map = unravel(lambda h, i, j: (i, 0))
  kv_segment_ids_index_map = unravel(lambda h, i, j: (0, j))

  # Convert the logical shape from head-minor to sequence-minor.
  in_specs = [
      pl.BlockSpec(
          from_head_minor((None, bq, head_dim_qk), q_layout), q_index_map
      ),
      pl.BlockSpec(
          from_head_minor(
              (bkv, head_dim_qk) if is_mqa else (None, bkv, head_dim_qk),
              k_layout,
          ),
          k_index_map,
      ),
      pl.BlockSpec(
          from_head_minor(
              (bkv, head_dim_v) if is_mqa else (None, bkv, head_dim_v), v_layout
          ),
          v_index_map,
      ),
  ]
  if segment_ids is not None and segment_ids.q.ndim == 2:
    q_spec, q_segment_ids = _group_segment_spec(
        segment_ids.q, num_q_heads, bq, native_layout,
        1 if native_layout else NUM_LANES, 0, unravel,
    )
    kv_spec, kv_segment_ids = _group_segment_spec(
        segment_ids.kv, num_q_heads, bkv, True,
        1 if native_layout else NUM_SUBLANES, 1, unravel,
    )
    in_specs += [q_spec, kv_spec]
  elif segment_ids is not None:
    if native_layout:
      in_specs += [
          pl.BlockSpec((NUM_SUBLANES, bq), unravel(lambda h, i, j: (0, i))),
          pl.BlockSpec((NUM_SUBLANES, bkv), kv_segment_ids_index_map),
      ]
      q_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.q, (NUM_SUBLANES, q_seq_len), (1,)
      )
      kv_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.kv, (NUM_SUBLANES, kv_seq_len), (1,)
      )
    else:
      in_specs += [
          pl.BlockSpec((bq, NUM_LANES), q_segment_ids_index_map),
          pl.BlockSpec((NUM_SUBLANES, bkv), kv_segment_ids_index_map),
      ]
      q_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.q, (q_seq_len, NUM_LANES), (0,)
      )
      kv_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.kv, (NUM_SUBLANES, kv_seq_len), (1,)
      )
  else:
    in_specs += [None, None]
    q_segment_ids = kv_segment_ids = None

  if sinks is not None:
    assert sinks.shape == (num_q_heads,), f"{sinks.shape=} != {num_q_heads=}"
    # align sinks to sublanes to allow vmap and shard_map over the kernel
    in_specs += [
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda h, i, j, *_: (0, 0),
            memory_space=pltpu.SMEM,
        )
    ]
    sinks = jnp.broadcast_to(
        sinks.astype(jnp.float32)[None, :], (NUM_SUBLANES, num_q_heads)
    )
  else:
    in_specs += [None]

  if mask_info.partial_mask_blocks is not None:
    in_specs.append(pl.BlockSpec((None, bq, bkv), mask_index_map))
  else:
    in_specs.append(None)

  assert mask_info.partial_mask_blocks is None or mask_info.q_sequence is None

  if mask_info.q_sequence is not None:
    q_sequence = jax.lax.broadcast_in_dim(
        mask_info.q_sequence, (q_seq_len, NUM_LANES), (0,)
    )
    in_specs.append(pl.BlockSpec((bq, NUM_LANES), q_segment_ids_index_map))
  else:
    q_sequence = None
    in_specs.append(None)

  if max_logit_value is not None:
    # reshape to allow sublane selection for vmap-ping and shard_map-ping
    max_logit_value = jnp.broadcast_to(
        max_logit_value.astype(jnp.float32)[None, :],
        (NUM_SUBLANES, num_q_heads),
    )
    in_specs.append(
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda *_: (0, 0),
            memory_space=pltpu.SMEM,
        )
    )
  else:
    in_specs.append(None)

  kernel_name = get_kernel_name(
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      is_segmented=segment_ids is not None,
      phase="fwd",
  )

  k_arranged = k if k_layout == QKVLayout.HEAD_DIM_MINOR else k.mT
  cs_bound = None
  cs_k_mean = None
  cs_lse_shift = None
  if in_kernel_cs:
    cs_k_mean, k_max_norm_kv = _compute_active_kv_cs_stats_pallas(
        k_arranged=k_arranged,
        mask_info=mask_info,
        kv_seq_len=kv_seq_len,
        head_dim_qk=head_dim_qk,
        num_kv_heads=num_kv_heads,
        bkv=bkv,
        k_layout=k_layout,
        is_mqa=is_mqa,
        kernel_name=kernel_name,
        interpret=config.interpret,
    )
    if is_mqa:
      k_max_norm_q = jnp.broadcast_to(k_max_norm_kv, (num_q_heads,))
    elif num_kv_heads != num_q_heads:
      k_max_norm_q = jnp.repeat(k_max_norm_kv, q_heads_per_kv_head, axis=0)
    else:
      k_max_norm_q = k_max_norm_kv
    cs_bound = jnp.broadcast_to(
        k_max_norm_q.astype(jnp.float32)[None, :], (NUM_SUBLANES, num_q_heads)
    )
    mean_tile = (
        (NUM_SUBLANES, head_dim_qk)
        if k_layout == QKVLayout.HEAD_DIM_MINOR
        else (head_dim_qk, NUM_LANES)
    )
    in_specs += [
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda *_: (0, 0),
            memory_space=pltpu.SMEM,
        ),
        pl.BlockSpec(
            (None, *mean_tile),
            lambda h, *_: (_div(h, q_heads_per_kv_head), 0, 0),
        ),
    ]
  elif (
      config.use_cauchy_schwarz_softmax
      and sinks is None
      and max_logit_value is None
  ):
    scale = 1.0 if config.softmax_scale is None else float(config.softmax_scale)
    q_f32 = q.astype(jnp.float32)
    k_f32 = k.astype(jnp.float32)
    do_mean_center = config.attn_logits_soft_cap is None
    if do_mean_center:
      k_mean = jnp.mean(k_f32, axis=-2, keepdims=True)
      k_centered = (k_f32 - k_mean).astype(k.dtype)
      k_norm_src = k_centered.astype(jnp.float32)
    else:
      k_mean = None
      k_centered = k
      k_norm_src = k_f32

    q_max_norm = jnp.max(jnp.linalg.norm(q_f32, axis=-1), axis=-1)
    k_max_norm = jnp.max(jnp.linalg.norm(k_norm_src, axis=-1), axis=-1)
    if is_mqa:
      k_max_norm = jnp.broadcast_to(k_max_norm, (num_q_heads,))
    elif num_kv_heads != num_q_heads:
      k_max_norm = jnp.repeat(k_max_norm, q_heads_per_kv_head, axis=0)

    safety_margin = 1.005
    head_max_bound = (scale * safety_margin) * q_max_norm * k_max_norm
    eligible = head_max_bound <= config.cauchy_schwarz_max_bound

    if do_mean_center:
      if is_mqa:
        kv_use_centered = jnp.all(eligible)
        k = jnp.where(kv_use_centered, k_centered, k)
        q_use_centered = jnp.broadcast_to(kv_use_centered, (num_q_heads,))
      elif num_kv_heads != num_q_heads:
        kv_use_centered = jnp.all(
            eligible.reshape(num_kv_heads, q_heads_per_kv_head), axis=-1
        )
        k = jnp.where(kv_use_centered[:, None, None], k_centered, k)
        q_use_centered = jnp.repeat(kv_use_centered, q_heads_per_kv_head)
      else:
        k = jnp.where(eligible[:, None, None], k_centered, k)
        q_use_centered = eligible
      eligible = eligible & q_use_centered

      if save_residuals:
        if is_mqa:
          k_mean_q = jnp.broadcast_to(k_mean, (num_q_heads, head_dim_qk))
        elif num_kv_heads != num_q_heads:
          k_mean_q = jnp.repeat(k_mean[:, 0, :], q_heads_per_kv_head, axis=0)
        else:
          k_mean_q = k_mean[:, 0, :]
        shift_scale = scale * (LOG2E if config.use_base2_exp else 1.0)
        raw_shift = (
            jnp.einsum("hqd,hd->hq", q_f32, k_mean_q) * shift_scale
        ).astype(jnp.float32)
        cs_lse_shift = jnp.where(q_use_centered[:, None], raw_shift, 0.0)

    log_scale = LOG2E if config.use_base2_exp else 1.0
    cs_bound_1d = jnp.where(
        eligible, head_max_bound * log_scale, -1.0
    ).astype(jnp.float32)
    cs_bound = jnp.broadcast_to(
        cs_bound_1d[None, :], (NUM_SUBLANES, num_q_heads)
    )
    in_specs += [
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda *_: (0, 0),
            memory_space=pltpu.SMEM,
        ),
        None,
    ]
    k_arranged = k if k_layout == QKVLayout.HEAD_DIM_MINOR else k.mT
  else:
    in_specs += [None, None]

  out_shapes = [
      jax.ShapeDtypeStruct(
          from_head_minor((num_q_heads, q_seq_len, head_dim_v), out_layout), q.dtype
      ),
  ]
  out_specs = [
      pl.BlockSpec(from_head_minor((None, bq, head_dim_v), out_layout), out_index_map),
  ]
  if save_residuals:
    logsumexp_index_map = unravel(
        lambda h, i, j, *_: (h, 0, i)
        if config.compact_stats_output
        else (h, i, 0)
    )
    stat_shape = (
        (num_q_heads, NUM_SUBLANES, q_seq_len)
        if config.compact_stats_output
        else (num_q_heads, q_seq_len, NUM_LANES)
    )
    stat_block = (
        (None, NUM_SUBLANES, bq)
        if config.compact_stats_output
        else (None, bq, NUM_LANES)
    )

    out_shapes += [
        # logsumexp
        jax.ShapeDtypeStruct(stat_shape, jnp.float32)
        if fuse_reciprocal
        else None,
        # l_linear
        jax.ShapeDtypeStruct(stat_shape, jnp.float32)
        if not fuse_reciprocal
        else None,
        # max_logits
        jax.ShapeDtypeStruct(stat_shape, jnp.float32)
        if save_max_logits
        else None,
    ]
    out_specs += [
        pl.BlockSpec(stat_block, logsumexp_index_map)
        if fuse_reciprocal
        else None,
        pl.BlockSpec(stat_block, logsumexp_index_map)
        if not fuse_reciprocal
        else None,
        pl.BlockSpec(stat_block, logsumexp_index_map)
        if save_max_logits
        else None,
    ]
  else:
    out_shapes += [None, None, None]
    out_specs += [None, None, None]

  metadata = {"xprof_metadata": json.dumps(dataclasses.asdict(config))}

  def _fwd_cost_estimate(
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      q_segment_ids: jax.Array | None,
      kv_segment_ids: jax.Array | None,
      partial_mask_blocks: jax.Array | None,
      out_shapes: list[jax.ShapeDtypeStruct],
      mask_sparsity: float,
  ) -> pl.CostEstimate:
    num_q_heads, q_seq_len, head_dim_qk = q.shape
    kv_seq_len, head_dim_v = v.shape[-2:]

    matmul_flops = (
        2 * q_seq_len * kv_seq_len * head_dim_qk
        + 2 * q_seq_len * kv_seq_len * head_dim_v
    )

    # This is an upper bound because `mask_sparsity` is actually the mean
    # sparsity of the non-fully masked **blocks**.
    total_flops = num_q_heads * matmul_flops * mask_sparsity

    # Count expensive exp() calls
    transcendentals = num_q_heads * q_seq_len * kv_seq_len * mask_sparsity

    inputs_ = [q, k, v, q_segment_ids, kv_segment_ids, partial_mask_blocks]
    input_bytes = sum(map(_bytes, inputs_))
    output_bytes = sum(map(_bytes, out_shapes))
    return pl.CostEstimate(
        flops=int(total_flops),
        transcendentals=int(transcendentals),
        bytes_accessed=int(input_bytes + output_bytes),
    )

  vmem_inputs = [
      q,
      k,
      v,
      q_segment_ids,
      kv_segment_ids,
      mask_info.partial_mask_blocks,
  ]
  cost_estimate = config.fwd_cost_estimate or _fwd_cost_estimate(
      *vmem_inputs, out_shapes, fwd_mask_sparsity
  )

  if dynamic_grid:
    num_active_blocks = mask_info.num_active_blocks[0]
    grid = (num_q_heads, num_active_blocks)
    is_empty_attention_block = num_active_blocks == 0
  else:
    grid = (num_q_heads, kv_steps * (q_seq_len // bq))
    is_empty_attention_block = False

  scratch_shapes = [
      pltpu.VMEM(
          (NUM_SUBLANES, bq) if native_layout else (bq, NUM_LANES),
          jnp.float32,
      ),  # m_scratch
      pltpu.VMEM(
          (NUM_SUBLANES, bq) if native_layout else (bq, NUM_LANES),
          jnp.float32,
      ),  # l_scratch
      pltpu.VMEM(
          (head_dim_v, bq) if native_layout else (bq, head_dim_v),
          jnp.float32,
      ),  # o_scratch
  ]
  if in_kernel_cs:
    scratch_shapes += [
        pltpu.VMEM((NUM_SUBLANES, NUM_LANES), jnp.float32),  # cs_bound_scratch
    ]

  with jax.named_scope(kernel_name):
    all_out = pl.pallas_call(
        partial(
            flash_attention_kernel,
            mask_value=mask_value,
            kv_steps=kv_steps,
            bq=bq,
            bkv=bkv,
            bkv_compute=bkv_compute,
            head_dim_v=head_dim_v,
            # note: fuse_reciprocal can only be False if save_residuals is True
            # fuse_reciprocal = (config.fuse_reciprocal or not save_residuals)
            fuse_reciprocal=fuse_reciprocal,
            config=config,
            mask_function=mask_function,
            native_layout=native_layout,
            in_kernel_cs=in_kernel_cs,
            packed_subtile_mask=packed_subtile_mask,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=config.fwd_vmem_limit_bytes,
            flags={
                "XLA_TPU_FORCE_LP_LLO_SCHEDULER": (
                    config.use_experimental_scheduler
                )
            },
        ),
        out_shape=out_shapes,
        name=kernel_name,
        cost_estimate=cost_estimate,
        interpret=config.interpret,
        metadata=metadata,
    )(
        mask_info.active_rows,
        mask_info.active_cols,
        mask_info.mask_next,
        bounds_start,
        bounds_end,
        mask_info.block_mask,
        q if q_layout == QKVLayout.HEAD_DIM_MINOR else q.mT,
        k_arranged,
        v if v_layout == QKVLayout.HEAD_DIM_MINOR else v.mT,
        q_segment_ids,
        kv_segment_ids,
        sinks,
        mask_info.partial_mask_blocks,
        q_sequence,
        max_logit_value,
        cs_bound,
        cs_k_mean,
    )
  out, logsumexp, l_linear, max_logits = all_out
  if native_layout:
    out = out.mT

  # If there is no compute to do within an attention block, then we want to
  # initialize the output and residuals to default values. Otherwise, we will
  # read uninitialized memory. This is a common case in ring attention.
  def init_if_empty(x: jax.Array, value: float) -> jax.Array:
    if not dynamic_grid:
      return x

    return jnp.where(is_empty_attention_block, value, x)

  out = init_if_empty(out, 0.0)

  if save_residuals:
    if max_logits is not None:
      max_logits = init_if_empty(
          max_logits[:, 0, :]
          if config.compact_stats_output
          else max_logits[..., 0],
          mask_value,
      )

    if fuse_reciprocal:
      assert logsumexp is not None
      logsumexp = init_if_empty(
          logsumexp[:, 0, :]
          if config.compact_stats_output
          else logsumexp[..., 0],
          mask_value,
      )
    else:
      assert l_linear is not None
      log = jnp.log2 if config.use_base2_exp else jnp.log

      l = l_linear[:, 0, :] if config.compact_stats_output else l_linear[..., 0]
      logsumexp = max_logits + log(l)
      denominator = jnp.where(l == 0, 1.0, l)
      out = (out / denominator[..., None]).astype(out.dtype)

    if cs_lse_shift is not None:
      if logsumexp is not None:
        logsumexp = logsumexp + cs_lse_shift
      if max_logits is not None:
        max_logits = max_logits + cs_lse_shift
  else:
    # If we're not saving residuals, then we can't fuse the reciprocal
    # out of the kernel.
    assert fuse_reciprocal

  if config.residual_checkpoint_name is not None:
    out = ad_checkpoint.checkpoint_name(
        out, name=config.residual_checkpoint_name
    )
    if logsumexp is not None:
      logsumexp = ad_checkpoint.checkpoint_name(
          logsumexp, name=config.residual_checkpoint_name
      )
  if save_residuals:
    stats = {"logsumexp": logsumexp, "max_logits": max_logits}
    stats = jax.tree.map(jax.lax.stop_gradient, stats)
    return out, stats
  return out


@partial(
    jax.custom_vjp,
    nondiff_argnames=(
        "save_residuals",
        "mask_value",
        "is_mqa",
        "config",
        "mask_function",
        "fwd_mask_sparsity",
        "dkv_mask_sparsity",
    ),
)
def _splash_attention_custom(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    max_logit_value: jax.Array | None = None,
) -> base.SplashCustomReturnType:
  # The forward function does not use the dq and dkv MaskInfos, it just forwards
  # them to the backward function as residuals. This is a way to communicate
  # arbitrary Arrays to the backward function. Since the three MaskInfos are
  # constants there is no overhead in passing them to the backward function as
  # residuals. When sharding computation MaskInfos are partitioned so both the
  # forward and the backward kernels need to work on the relevant slice. If we
  # recomputed the backward MaskInfos in the backward function from the numpy
  # mask then we would not work with the MaskInfo slice relevant to the current
  # device.
  del dkv_mask_info

  ret = _splash_attention_forward(  # pytype: disable=wrong-arg-types
      fwd_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      config=config,
      save_residuals=save_residuals,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      max_logit_value=max_logit_value,
  )
  if save_residuals:
    out, stats = ret
    if config.use_base2_exp:  # for user, output values in natural base
      stats["logsumexp"] = stats["logsumexp"] / LOG2E
      stats["max_logits"] = stats["max_logits"] / LOG2E
    return out, stats
  else:
    return ret


def _splash_attention_fwd(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    max_logit_value: jax.Array | None = None,
) -> tuple[tuple[jax.Array], base.SplashResidualsType]:

  # TODO: add some higher order AD check that isn't save_residuals based.
  # if save_residuals:
  #   raise NotImplementedError("Higher-order AD not supported.")

  out, stats = _splash_attention_forward(  # pytype: disable=wrong-arg-types
      fwd_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      config=config,
      save_residuals=True,
      save_max_logits=save_residuals or not config.omit_unused_max_logits,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      max_logit_value=max_logit_value,
  )
  logsumexp = stats["logsumexp"]  # save in the config base for the bwd pass
  if config.use_base2_exp:  # for user, output values in natural base
    stats["logsumexp"] = stats["logsumexp"] / LOG2E
    if stats["max_logits"] is not None:
      stats["max_logits"] = stats["max_logits"] / LOG2E
  residuals = q, k, v, segment_ids, sinks, out, logsumexp, dkv_mask_info
  if save_residuals:
    return (out, stats), residuals
  else:
    return out, residuals


def _flash_attention_dq_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    logsumexp_ref,
    do_ref,
    di_ref,
    mask_ref,
    q_sequence_ref,
    # Outputs
    dq_scratch_ref,
    dq_ref,
    *,
    mask_value: float,
    kv_steps: int,
    bq: int,
    bkv: int,
    mask_function: MaskFunctionType | None,
    config: SplashConfig,
):
  del mask_next_ref, active_rows_ref
  float32 = jnp.float32
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  grid_idx = pl.program_id(1)
  if block_mask_ref is not None:
    kv_index = active_cols_ref[grid_idx].astype(jnp.int32)
    should_not_mask = block_mask_ref[grid_idx].astype(jnp.int32) != 1
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
  else:
    kv_index = grid_idx % kv_steps
    should_not_mask = False
    should_initialize = kv_index == 0
    should_write = kv_index == kv_steps - 1

  @pl.when(should_initialize)
  def init():
    dq_scratch_ref[...] = jnp.zeros_like(dq_scratch_ref)

  def body(has_partial_mask: bool = False):
    q = q_ref[...] if config.q_layout == HEAD_DIM_MINOR else q_ref[...].T
    if config.use_base2_exp and config.softmax_scale is None:
      q *= LOG2E
    # We keep k and v possibly transposed, since they are RHS of dots.
    k = k_ref[...]
    v = v_ref[...]
    logsumexp = jnp.expand_dims(logsumexp_ref[0], -1)
    do = do_ref[...]
    di = jnp.expand_dims(di_ref[0], -1)

    qk_dims = (
        NT_DIM_NUMBERS if config.k_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    qk_uncapped = lax.dot_general(q, k, qk_dims, preferred_element_type=float32)
    if config.softmax_scale is not None:
      qk_uncapped *= jnp.float32(config.softmax_scale)
      if config.use_base2_exp:
        qk_uncapped *= jnp.float32(LOG2E)

    qk = _apply_mask_and_soft_cap(
        qk_uncapped,
        mask_value,
        mask_ref,
        q_sequence_ref,
        q_segment_ids_ref,
        kv_segment_ids_ref,
        attn_logits_soft_cap=attn_logits_soft_cap,
        k_slice=pl.ds(0, bkv),
        k_offset=kv_index * bkv,
        bq=bq,
        mask_function=mask_function,
        has_partial_mask=has_partial_mask,
    )
    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    p = exp(qk - logsumexp)
    dp_dims = (
        NT_DIM_NUMBERS if config.v_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    dp = lax.dot_general(
        do.astype(v.dtype),
        v,
        dp_dims,
        preferred_element_type=jnp.float32,
    )
    ds = (dp - di) * p
    if attn_logits_soft_cap is not None:
      normalized = qk_uncapped / attn_logits_soft_cap
      d = jnp.tanh(normalized)
      ds = ds * (1 - d * d)
    if config.softmax_scale is not None:
      ds *= jnp.float32(config.softmax_scale)

    dq_dims = (
        NN_DIM_NUMBERS if config.k_layout == HEAD_DIM_MINOR else NT_DIM_NUMBERS
    )
    dq_scratch_ref[...] += lax.dot_general(
        ds.astype(k.dtype),
        k,
        dq_dims,
        preferred_element_type=jnp.float32,
    )

  @pl.when(should_not_mask)
  def _():
    body()

  @pl.when(jnp.logical_not(should_not_mask))
  def _():
    body(has_partial_mask=True)

  @pl.when(should_write)
  def end():
    dq_ref[...] = dq_scratch_ref[...].astype(dq_ref.dtype)


def _flash_attention_dkv_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    logsumexp_ref,
    do_ref,
    di_ref,
    mask_ref,
    q_sequence_ref,
    # aliases
    dq_alias,
    dk_alias,
    dv_alias,
    # Outputs
    dq_ref,
    dk_ref,
    dv_ref,
    # Scratch
    dq_scratch_ref,
    dk_scratch_ref,
    dv_scratch_ref,
    *,
    mask_value: float,
    q_steps: int,
    bq: int,
    bkv_compute: int,
    bkv: int,
    mask_function: MaskFunctionType | None,
    q_heads_per_kv_head: int,
    config: SplashConfig,
    native_layout: bool = False,
):
  del mask_next_ref, active_cols_ref
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  if active_rows_ref is not None:
    assert bounds_start_ref is not None
    assert bounds_end_ref is not None
    grid_idx = pl.program_id(1)
    q_head = pl.program_id(0)
    kv_index = active_rows_ref[grid_idx].astype(jnp.int32)
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
  else:
    kv_index, q_head, q_index = (
        pl.program_id(0),
        pl.program_id(1),
        pl.program_id(2),
    )
    grid_idx = (kv_index * q_steps) + q_index
    should_initialize = q_index == 0
    should_write = True if q_steps <= 2 else q_index == q_steps - 1
    if q_heads_per_kv_head > 1:
      q_head_index_per_kv_head = lax.rem(q_head, q_heads_per_kv_head)
      should_initialize = jnp.logical_and(
          should_initialize, q_head_index_per_kv_head == 0
      )
      should_write = jnp.logical_and(
          should_write, q_head_index_per_kv_head == q_heads_per_kv_head - 1
      )

  skip_subtiles = jnp.int32(0)
  if block_mask_ref is not None:
    head_axis = 0 if active_rows_ref is not None else 1
    kind = _block_mask_value(
        block_mask_ref, grid_idx, q_head, pl.num_programs(head_axis)
    )
    if config.bwd_skip_disjoint_subtiles:
      skip_subtiles = (kind & 0xFF) >> 2
      kind &= 3
    should_not_mask = kind != 1
    should_run = kind != 0
  else:
    should_not_mask = False
    should_run = True

  # TODO: Update docstring explaining the accumulation logic

  # Consider this situation:
  # Q_heads:   0, 1, 2, 3, 4, 5, 6, 7
  # KV_heads:  0,    1,    2,    3
  # The gradient scratch buffers should be initialized for Q_heads 0, 2, 4, 6
  # (first Q_heads to 'see' a new KV_head).
  # The gradient output buffers should be written for Q_heads 1, 3, 5, 7 (last
  # Q_heads to 'see' the current KV_head).

  @pl.when(should_initialize)
  def init():
    dk_scratch_ref[...] = jnp.zeros_like(dk_scratch_ref)
    dv_scratch_ref[...] = jnp.zeros_like(dv_scratch_ref)

  resident_logsumexp = logsumexp_ref[:1, :] if native_layout else None
  resident_di = di_ref[:1, :] if native_layout else None

  def body(i, _, has_partial_mask=False):
    slice_k = pl.ds(i * bkv_compute, bkv_compute)
    q = q_ref[...]
    if config.use_base2_exp and config.softmax_scale is None:
      scaled_q = q * LOG2E
    else:
      scaled_q = q

    def _load_kv(ref, layout):
      if layout == HEAD_DIM_MINOR:
        return ref[slice_k, :]
      return ref[:, slice_k].T

    k = _load_kv(k_ref, config.k_layout)
    v = _load_kv(v_ref, config.v_layout)
    logsumexp = resident_logsumexp if native_layout else logsumexp_ref[:1, :]
    do = do_ref[...]
    di = resident_di if native_layout else di_ref[:1, :]
    if native_layout:
      dp_dims = NN_DIM_NUMBERS
    else:
      dp_dims = NT_DIM_NUMBERS

    def compute_dp():
      return lax.dot_general(
          v,
          do,
          dp_dims,
          preferred_element_type=jnp.float32,
      )

    qk_dims = (
        NT_DIM_NUMBERS if config.q_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    qk_uncapped = lax.dot_general(
        k, scaled_q, qk_dims, preferred_element_type=jnp.float32
    )
    if config.softmax_scale is not None:
      if config.use_base2_exp and config.combine_log2_scale:
        qk_uncapped *= jnp.float32(config.softmax_scale * LOG2E)
      else:
        qk_uncapped *= jnp.float32(config.softmax_scale)
        if config.use_base2_exp:
          qk_uncapped *= jnp.float32(LOG2E)
    qk = _apply_mask_and_soft_cap(
        qk_uncapped,
        mask_value,
        mask_ref,
        q_sequence_ref,
        q_segment_ids_ref
        if (not config.segment_mask_on_partial_only or has_partial_mask)
        else None,
        kv_segment_ids_ref
        if (not config.segment_mask_on_partial_only or has_partial_mask)
        else None,
        attn_logits_soft_cap=attn_logits_soft_cap,
        k_slice=slice_k,
        k_offset=kv_index * bkv + i * bkv_compute,
        bq=bq,
        k_in_lanes=False,
        mask_function=mask_function,
        has_partial_mask=has_partial_mask,
        kv_segment_ids_seq_minor=native_layout,
    )
    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    # A backward tile can mix empty and nonempty forward rows. Empty rows
    # have logsumexp=-inf and must contribute zero probability and gradients.
    p = exp(jnp.where(logsumexp == -jnp.inf, -jnp.inf, qk - logsumexp))
    p_bf16 = p.astype(do.dtype)

    dv = lax.dot_general(
        p_bf16, do,
        NT_DIM_NUMBERS if native_layout else NN_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    scratch_ref = dv_scratch_ref
    if native_layout:
      dv = dv.astype(dv_scratch_ref.dtype) + scratch_ref[:, slice_k].T
      scratch_ref[:, slice_k] = dv.T
    else:
      dv = dv.astype(dv_scratch_ref.dtype) + scratch_ref[slice_k, :]
      scratch_ref[slice_k, :] = dv

    dp = compute_dp()
    ds = (dp - di) * p
    if attn_logits_soft_cap is not None:
      normalized = qk_uncapped / attn_logits_soft_cap
      d = jnp.tanh(normalized)
      ds = ds * (1 - d * d)
    if config.softmax_scale is not None and not config.bwd_scale_after_dot:
      ds *= jnp.float32(config.softmax_scale)

    def compute_dk():
      dk_dims = (
          NN_DIM_NUMBERS
          if config.q_layout == HEAD_DIM_MINOR
          else NT_DIM_NUMBERS
      )
      dk = lax.dot_general(
          ds.astype(do.dtype),
          q,
          dk_dims,
          preferred_element_type=jnp.float32,
      )
      if config.softmax_scale is not None and config.bwd_scale_after_dot:
        dk *= jnp.float32(config.softmax_scale)
      scratch_ref = dk_scratch_ref
      if native_layout:
        dk = dk.astype(dk_scratch_ref.dtype) + scratch_ref[:, slice_k].T
        scratch_ref[:, slice_k] = dk.T
      else:
        dk = dk.astype(dk_scratch_ref.dtype) + scratch_ref[slice_k, :]
        scratch_ref[slice_k, :] = dk

    if not config.bwd_dq_first:
      compute_dk()
    if dq_scratch_ref is not None or dq_ref is not None:
      if native_layout:
        dq_dims = TN_DIM_NUMBERS
        dq_transposed = lax.dot_general(
            k, ds.astype(k.dtype), dq_dims,
            preferred_element_type=jnp.float32,
        )
        # Sequence-minor scratch cancels this logical-output transpose.
        dq = dq_transposed.T
      else:
        dq = lax.dot_general(
            ds.astype(k.dtype).T
            if config.bwd_cast_before_transpose
            else ds.T.astype(k.dtype),
            k,
            NN_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )
      if config.softmax_scale is not None and config.bwd_scale_after_dot:
        dq *= jnp.float32(config.softmax_scale)
      if dq_scratch_ref is not None:
        # Compute block size != memory block size
        scratch_update = dq.T if native_layout else dq
        dq_scratch_ref[...] += scratch_update
      else:
        if dq_alias is not None:
          dq_ref[...] = dq_alias[...] + dq.astype(dq_ref.dtype)
        else:
          dq_ref[...] = dq.astype(dq_ref.dtype)

    if config.bwd_dq_first:
      compute_dk()

  if dq_scratch_ref is not None:
    dq_scratch_ref[...] = jnp.zeros_like(dq_scratch_ref)
  elif dq_alias is not None:
    dq_ref[...] = dq_alias[...]
  else:
    dq_ref[...] = jnp.zeros_like(dq_ref)

  k_seq_axis = 0 if config.k_layout is HEAD_DIM_MINOR else 1
  num_iters = k_ref.shape[k_seq_axis] // bkv_compute

  def run_inner_loop(has_partial_mask):
    compute = partial(body, has_partial_mask=has_partial_mask)
    if (
        config.bwd_skip_disjoint_subtiles
        and has_partial_mask
        and 1 < num_iters <= 6
        and mask_ref is None
        and mask_function is None
        and mask_value == base.DEFAULT_MASK_VALUE
    ):
      lse = logsumexp_ref[:1, :]
      zero_probability = jnp.all((lse == -jnp.inf) | (lse >= mask_value / 2))

      def masked_subtile(i, unused):
        disjoint = ((skip_subtiles >> i) & 1) != 0

        @pl.when(_not(disjoint & zero_probability))
        def run():
          compute(i, unused)

      loop = masked_subtile
    else:
      loop = compute
    lax.fori_loop(0, num_iters, loop, None, unroll=config.bwd_kv_unroll)

  @pl.when(jnp.logical_and(should_not_mask, should_run))
  def _():
    run_inner_loop(False)

  @pl.when(jnp.logical_and(_not(should_not_mask), should_run))
  def _():
    run_inner_loop(True)

  if dq_scratch_ref is not None:
    if dq_alias is not None:
      dq_ref[...] = dq_alias[...] + dq_scratch_ref[...].astype(dq_ref.dtype)
    else:
      dq_ref[...] = dq_scratch_ref[...].astype(dq_ref.dtype)

  if dk_alias is None:
    assert dv_alias is None

    @pl.when(should_write)
    def _():
      dk_ref[...] = dk_scratch_ref[...].astype(dk_ref.dtype)
      dv_ref[...] = dv_scratch_ref[...].astype(dv_ref.dtype)

  else:
    q_head = pl.program_id(0)
    first_q_head_in_kv_group = lax.rem(q_head, q_heads_per_kv_head) == 0

    @pl.when(jnp.logical_and(should_write, first_q_head_in_kv_group))
    def _():
      dk_ref[...] = dk_scratch_ref[...].astype(dk_ref.dtype)
      dv_ref[...] = dv_scratch_ref[...].astype(dv_ref.dtype)

    @pl.when(jnp.logical_and(should_write, _not(first_q_head_in_kv_group)))
    def _():
      dk_ref[...] = dk_alias[...] + dk_scratch_ref[...].astype(dk_ref.dtype)
      dv_ref[...] = dv_alias[...] + dv_scratch_ref[...].astype(dv_ref.dtype)


def _splash_attention_bwd_dkv(
    q,
    k,
    v,
    segment_ids,
    logsumexp,
    do,
    di,
    *,
    bq: int,
    bkv: int,
    bkv_compute: int,
    is_mqa: bool,
    mask_info: MaskInfo,
    mask_value: float,
    mask_function: MaskFunctionType | None,
    config: SplashConfig,
    dkv_mask_sparsity: float,
    fp32_partials: bool = False,
):
  native_layout = (
      _use_native_layout(
          config, q, k, v, segment_ids, mask_info, mask_function, is_mqa=is_mqa
      )
      and bkv > bkv_compute
      and do.dtype == q.dtype
  )
  num_q_heads, q_seq_len, head_dim_qk = q.shape
  kv_seq_len, head_dim_v = v.shape[-2:]
  num_kv_heads = 1 if is_mqa else k.shape[0]
  dynamic_grid = mask_info.active_rows is not None

  bounds_start, bounds_end = mask_info_lib.find_bounds(mask_info.active_rows)
  if bq > q_seq_len:
    raise ValueError(f"{bq=} should not be greater than {q_seq_len=}")
  if bkv > kv_seq_len:
    raise ValueError(f"{bkv=} should not be greater than {kv_seq_len=}")
  if bkv_compute > bkv:
    raise ValueError(f"{bkv_compute=} should not be greater than {bkv=}")
  if bkv % bkv_compute:
    raise ValueError(f"{bkv=} should be a multiple of {bkv_compute=}")

  if not is_mqa and num_q_heads % num_kv_heads != 0:
    raise ValueError(
        f"In MHA, expected number of 'key' heads ({num_kv_heads}) to be a"
        f" multiple of the number of 'query' heads ({num_q_heads})"
    )

  if k.shape[:-1] != v.shape[:-1]:
    raise ValueError(
        f"Expected 'key' {k.shape} and 'value' {v.shape} to have the same "
        "leading dimensions."
    )

  kv_steps = kv_seq_len // bkv
  q_steps = q_seq_len // bq
  q_heads_per_kv_head = num_q_heads // num_kv_heads
  if dynamic_grid:

    def unravel(f):
      def index_map(h, grid_idx, rows_ref, cols_ref, *_):
        j = to_i32(rows_ref[grid_idx])
        i = to_i32(cols_ref[grid_idx])
        return f(h, i, j)

      return index_map

    grid_size = mask_info.num_active_blocks[0]
    grid = (num_q_heads, grid_size)

    def mask_index_map(h, grid_idx, rows_ref, cols_ref, mask_next_ref=None, *_):
      del h, rows_ref, cols_ref  # Unused.
      next_m = to_i32(mask_next_ref[grid_idx])
      return next_m, 0, 0

  else:
    unravel = lambda f: lambda j, h, i, *_: f(h, i, j)
    grid = (kv_steps, num_q_heads, q_steps)

    def mask_index_map(j, h, i, rows_ref, cols_ref, mask_next_ref=None, *_):
      del h, rows_ref, cols_ref  # Unused.
      grid_idx = j * q_steps + i
      next_m = to_i32(mask_next_ref[grid_idx])
      return next_m, 0, 0

  q_index_map = unravel(
      lambda h, i, j: from_head_minor((h, i, 0), config.q_layout)
  )
  o_index_map = unravel(lambda h, i, j: (h, i, 0))

  def create_kv_index_map(layout):
    def index_map(h, i, j, *_):
      del i  # Unused.
      prefix = () if is_mqa else (_div(h, q_heads_per_kv_head),)
      return from_head_minor((*prefix, j, 0), layout)

    return index_map

  k_index_map = unravel(create_kv_index_map(config.k_layout))
  v_index_map = unravel(create_kv_index_map(config.v_layout))

  q_spec = pl.BlockSpec(
      from_head_minor((None, bq, head_dim_qk), config.q_layout), q_index_map
  )

  o_spec = pl.BlockSpec((None, bq, head_dim_v), o_index_map)
  k_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_qk) if is_mqa else (None, bkv, head_dim_qk),
          config.k_layout,
      ),
      k_index_map,
  )

  v_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_v) if is_mqa else (None, bkv, head_dim_v),
          config.v_layout,
      ),
      v_index_map,
  )

  def create_dkv_index_map(h, i, j, *_):
    del i  # Unused.
    prefix = () if is_mqa else (_div(h, q_heads_per_kv_head),)
    layout = (
        QKVLayout.SEQ_MINOR
        if native_layout
        else QKVLayout.HEAD_DIM_MINOR
    )
    return from_head_minor((*prefix, j, 0), layout)

  dkv_index_map = unravel(create_dkv_index_map)

  dk_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_qk)
          if is_mqa
          else (None, bkv, head_dim_qk),
          QKVLayout.SEQ_MINOR
          if native_layout
          else QKVLayout.HEAD_DIM_MINOR,
      ),
      dkv_index_map,
  )

  dv_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_v)
          if is_mqa
          else (None, bkv, head_dim_v),
          QKVLayout.SEQ_MINOR
          if native_layout
          else QKVLayout.HEAD_DIM_MINOR,
      ),
      dkv_index_map,
  )
  mask_spec = pl.BlockSpec((None, bkv, bq), mask_index_map)

  q_segment_ids_index_map = unravel(lambda h, i, j: (0, i))
  if segment_ids is not None and segment_ids.q.ndim == 2:
    q_segment_spec, q_segment_ids = _group_segment_spec(
        segment_ids.q, num_q_heads, bq, True,
        1 if native_layout else NUM_SUBLANES, 0, unravel,
    )
    kv_segment_spec, kv_segment_ids = _group_segment_spec(
        segment_ids.kv, num_q_heads, bkv, native_layout,
        1 if native_layout else NUM_LANES, 1, unravel,
    )
  elif segment_ids is not None:
    kv_segment_ids_index_map = unravel(lambda h, i, j: (j, 0))
    if native_layout:
      # MaskInfo already fixes the DMA tiles; only physical buffer layouts
      # change here, not the visited blocks or segment equality semantics.
      q_segment_spec = pl.BlockSpec((1, bq), q_segment_ids_index_map)
      kv_segment_spec = pl.BlockSpec(
          (1, bkv), unravel(lambda h, i, j: (0, j))
      )
      q_segment_ids = segment_ids.q[None, :]
      kv_segment_ids = segment_ids.kv[None, :]
    else:
      q_segment_spec = pl.BlockSpec(
          (NUM_SUBLANES, bq), q_segment_ids_index_map
      )
      kv_segment_spec = pl.BlockSpec(
          (bkv, NUM_LANES), kv_segment_ids_index_map
      )
      q_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.q, (NUM_SUBLANES, q_seq_len), (1,)
      )
      kv_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.kv, (kv_seq_len, NUM_LANES), (0,)
      )
  else:
    q_segment_spec = kv_segment_spec = None
    q_segment_ids = kv_segment_ids = None

  if native_layout:
    do_spec = pl.BlockSpec(
        (None, head_dim_v, bq), unravel(lambda h, i, j: (h, 0, i))
    )
  else:
    do_spec = o_spec

  logsumexp_index_map = unravel(lambda h, i, j: (h, 0, i))

  assert logsumexp.shape == di.shape == (num_q_heads, q_seq_len)
  # TODO: Remove the sublane expansion once Mosaic has all retilings
  logsumexp_shape = (num_q_heads, NUM_SUBLANES, q_seq_len)
  logsumexp = jnp.broadcast_to(jnp.expand_dims(logsumexp, -2), logsumexp_shape)
  logsumexp_spec = pl.BlockSpec((None, NUM_SUBLANES, bq), logsumexp_index_map)
  assert logsumexp.ndim == len(logsumexp_spec.block_shape)

  # TODO: Remove the sublane expansion once Mosaic has all retilings
  di = jnp.broadcast_to(jnp.expand_dims(di, -2), logsumexp_shape)
  di_spec = pl.BlockSpec((None, NUM_SUBLANES, bq), logsumexp_index_map)
  assert di.ndim == len(di_spec.block_shape)

  in_specs = [
      q_spec,
      k_spec,
      v_spec,
      q_segment_spec,
      kv_segment_spec,
      logsumexp_spec,
      do_spec,
      di_spec,
  ]
  if mask_info.partial_mask_blocks is not None:
    in_specs.append(mask_spec)
  else:
    in_specs.append(None)

  if mask_info.q_sequence is not None:
    in_specs.append(pl.BlockSpec((NUM_SUBLANES, bq), q_segment_ids_index_map))
    q_sequence = jax.lax.broadcast_in_dim(
        mask_info.q_sequence, (NUM_SUBLANES, q_seq_len), (1,)
    )
  else:
    q_sequence = None
    in_specs.append(None)

  dq_reduction_steps = config.dq_reduction_steps
  if not dynamic_grid and kv_steps <= 3 and dq_reduction_steps == 3:
    dq_reduction_steps = None

  dq = dq_alias_spec = None
  dq_layout = (
      QKVLayout.SEQ_MINOR if native_layout
      else QKVLayout.HEAD_DIM_MINOR
  )
  dq_block_shape = (None, None, *from_head_minor((bq, head_dim_qk), dq_layout))
  dq_output_shape = from_head_minor(q.shape, dq_layout)
  if dq_reduction_steps == 3:
    dq_index_map = unravel(
        lambda h, i, j: from_head_minor((j % 3, h, i, 0), dq_layout)
    )
    dq_spec = pl.BlockSpec(dq_block_shape, dq_index_map)
    dq_alias_spec = dq_spec
    dq_dtype = jnp.float32 if fp32_partials else q.dtype
    dq_shape = jax.ShapeDtypeStruct((3, *dq_output_shape), dq_dtype)
    dq = jnp.zeros_like(dq_shape)
  else:
    dq_index_map = unravel(
        lambda h, i, j: from_head_minor((j, h, i, 0), dq_layout)
    )
    dq_spec = pl.BlockSpec(dq_block_shape, dq_index_map)
    # Only accumulate in fp32 if there's a small number of reduction steps.
    q_dtype = q.dtype if kv_steps <= 4 else jnp.float32
    dq_shape = jax.ShapeDtypeStruct((kv_steps, *dq_output_shape), q_dtype)

  in_specs += [dq_alias_spec]

  if bkv == bkv_compute:
    dq_scratch = None
  else:
    dq_scratch = pltpu.VMEM(
        (
            (head_dim_qk, bq)
            if native_layout
            else (bq, head_dim_qk)
        ),
        jnp.float32,
    )

  if dynamic_grid and q_heads_per_kv_head != 1:
    # in/out aliasing to accumulate within kv groups.
    in_specs += [dk_spec, dv_spec]
    dk = lax.empty(k.shape, dtype=jnp.float32)
    dv = lax.empty(v.shape, dtype=jnp.float32)
    # Keep gradients in fp32 when accumulating over head groups.
    dk_type = dv_type = jnp.float32
  else:
    in_specs += [None, None]
    dk, dv = None, None
    dk_type = jnp.float32 if fp32_partials else k.dtype
    dv_type = jnp.float32 if fp32_partials else v.dtype

  dk_shape = k.mT.shape if native_layout else k.shape
  dv_shape = v.mT.shape if native_layout else v.shape
  out_shapes = [
      dq_shape,
      jax.ShapeDtypeStruct(dk_shape, dk_type),
      jax.ShapeDtypeStruct(dv_shape, dv_type),
  ]
  out_specs = [dq_spec, dk_spec, dv_spec]

  kernel = functools.partial(
      _flash_attention_dkv_kernel,
      mask_value=mask_value,
      q_steps=q_steps,
      bq=bq,
      bkv_compute=bkv_compute,
      config=config,
      bkv=bkv,
      mask_function=mask_function,
      q_heads_per_kv_head=q_heads_per_kv_head,
      native_layout=native_layout,
  )

  kernel_name = get_kernel_name(
      is_mqa=is_mqa,
      save_residuals=False,
      is_segmented=segment_ids is not None,
      phase="dkv",
  )
  metadata = {
      "xprof_metadata": json.dumps(
          dict(
              block_q_dkv=bq,
              block_kv_dkv=bkv,
              block_kv_dkv_compute=bkv_compute,
              q_layout=config.q_layout,
              k_layout=config.k_layout,
              v_layout=config.v_layout,
              use_experimental_scheduler=config.use_experimental_scheduler,
          ),
      )
  }
  args = [
      # scalar prefetch
      mask_info.active_rows,
      mask_info.active_cols,
      mask_info.mask_next,
      bounds_start,
      bounds_end,
      mask_info.block_mask,
      # inputs
      q if config.q_layout == QKVLayout.HEAD_DIM_MINOR else q.mT,
      k if config.k_layout == QKVLayout.HEAD_DIM_MINOR else k.mT,
      v if config.v_layout == QKVLayout.HEAD_DIM_MINOR else v.mT,
      q_segment_ids,
      kv_segment_ids,
      logsumexp,
      do.mT if native_layout else do,
      di,
      mask_info.partial_mask_blocks,
      q_sequence,
  ]
  input_fusion_candidates = [
      False,  # active_rows
      False,  # active_cols
      False,  # mask_next
      False,  # bounds_start
      False,  # bounds_end
      False,  # block_mask
      False,  # q
      False,  # k
      False,  # v
      # Group-indexed ID loads cannot always be dematerialized by input fusion.
      segment_ids is None or segment_ids.q.ndim == 1,  # q_segment_ids
      segment_ids is None or segment_ids.kv.ndim == 1,  # kv_segment_ids
      False,  # logsumexp
      False,  # do
      False,  # di
      False,  # partial_mask_blocks
      False,  # q_sequence
  ]
  num_args = sum(1 for x in args if x is not None)
  input_output_aliases = {}
  if dq_reduction_steps == 3:
    if dynamic_grid and q_heads_per_kv_head != 1:
      input_output_aliases = {num_args: 0, num_args + 1: 1, num_args + 2: 2}
    else:
      input_output_aliases = {num_args: 0}
  elif dynamic_grid and q_heads_per_kv_head != 1:
    input_output_aliases = {num_args: 1, num_args + 1: 2}

  scratch_shapes = [
      dq_scratch,
      pltpu.VMEM(
          (
              (head_dim_qk, bkv)
              if native_layout
              else (bkv, head_dim_qk)
          ),
          jnp.float32,
      ),
      pltpu.VMEM(
          (
              (head_dim_v, bkv)
              if native_layout
              else (bkv, head_dim_v)
          ),
          jnp.float32,
      ),
  ]

  def _bwd_cost_estimate(
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      q_segment_ids: jax.Array | None,
      kv_segment_ids: jax.Array | None,
      logsumexp: jax.Array,
      do: jax.Array,
      di: jax.Array,
      partial_mask_blocks: jax.Array | None,
      q_sequence: jax.Array | None,
      out_shapes: list[jax.ShapeDtypeStruct],
      mask_sparsity_factor: float,
  ) -> pl.CostEstimate:
    num_q_heads, q_seq_len, head_dim_qk = q.shape
    kv_seq_len, head_dim_v = v.shape[-2:]

    total_matmul_flops_per_head = (
        2 * q_seq_len * kv_seq_len * head_dim_qk  # qk
        + 2 * q_seq_len * kv_seq_len * head_dim_v  # dv
        + 2 * q_seq_len * kv_seq_len * head_dim_v  # dp
        + 2 * q_seq_len * kv_seq_len * head_dim_qk  # dq
        + 2 * q_seq_len * kv_seq_len * head_dim_qk  # dk
    )

    estimated_flops = int(
        total_matmul_flops_per_head * num_q_heads * mask_sparsity_factor
    )

    exp_flops = num_q_heads * q_seq_len * kv_seq_len * mask_sparsity_factor
    if config.attn_logits_soft_cap is None:
      tanh_flops = 0
    else:
      tanh_flops = (
          2 * num_q_heads * q_seq_len * kv_seq_len * mask_sparsity_factor
      )
    estimated_transcendentals = int(exp_flops + tanh_flops)

    inputs_ = [
        q,
        k,
        v,
        q_segment_ids,
        kv_segment_ids,
        logsumexp,
        do,
        di,
        partial_mask_blocks,
        q_sequence,
    ]
    input_bytes = sum(map(_bytes, inputs_))
    output_bytes = sum(map(_bytes, out_shapes))

    estimated_bytes = input_bytes + output_bytes

    return pl.CostEstimate(
        flops=estimated_flops,
        transcendentals=estimated_transcendentals,
        bytes_accessed=estimated_bytes,
    )

  cost_estimate = config.bwd_cost_estimate or _bwd_cost_estimate(
      q,
      k,
      v,
      q_segment_ids,
      kv_segment_ids,
      logsumexp,
      do,
      di,
      mask_info.partial_mask_blocks,
      q_sequence,
      out_shapes,
      dkv_mask_sparsity,
  )

  allow_input_fusion = None
  if native_layout:
    # The dynamic grid bound is the first custom-call operand. Pallas then
    # removes None arguments while preserving the order of the remaining
    # scalar-prefetch and regular inputs, followed by aliased outputs.
    allow_input_fusion = (
        *((False,) if dynamic_grid else ()),
        *(
            can_fuse
            for arg, can_fuse in zip(args, input_fusion_candidates)
            if arg is not None
        ),
        *(False for value in (dq, dk, dv) if value is not None),
    )

  with jax.named_scope(kernel_name):
    dq_unreduced, dk, dv = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shapes,
        input_output_aliases=input_output_aliases,
        # We set all dimensions to arbitrary because:
        # 1) for heads, we are reducing over heads
        # 2) for kv_seq_len, the splash attention prefetch schedule assumes no
        #     megacore
        # 3) for q_seq_len, we are reducing over it to compute dkv
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",) * len(grid),
            flags={}
            if config.bwd_scheduler is None
            else {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": config.bwd_scheduler},
            vmem_limit_bytes=config.bwd_vmem_limit_bytes,
            allow_input_fusion=allow_input_fusion,
        ),
        name=kernel_name,
        cost_estimate=cost_estimate,
        interpret=config.interpret,
        metadata=metadata,
    )(*args, dq, dk, dv)
  with jax.named_scope("splash_bwd_epilogue"):
    dq = dq_unreduced.sum(axis=0)
    dq = dq.astype(q.dtype)
    if native_layout:
      dq = dq.mT
      dk = dk.mT
      dv = dv.mT
    if not fp32_partials:
      dk = dk.astype(k.dtype)
      dv = dv.astype(v.dtype)
  return dq, dk, dv


def _splash_attention_bwd(
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    res: base.SplashResidualsType,
    grads: jax.Array | tuple[jax.Array, dict[str, jax.Array]],
    *,
    fp32_partials: bool = False,
) -> tuple[
    MaskInfo | None,  # fwd_mask_info
    MaskInfo | None,  # dvk_mask_info
    jax.Array,  # q
    jax.Array,  # k
    jax.Array,  # v
    base.SegmentIds | None,  # segment_ids
    jax.Array | None,  # segment_ids
    jax.Array | None,  # max_logit_estimate
]:
  # A caller that owns a cross-shard VJP can keep dK/dV in FP32 until
  # its reduction. The ordinary custom VJP returns the operand dtypes.
  # If `save_residuals` is True, `_splash_attention_fwd` returns `(out, stats)`,
  # so we unpack the gradients, otherwise it returns `out` and `grads` is just
  # `do`.
  if save_residuals:
    do, _ = grads
  else:
    do = grads
  del save_residuals, fwd_mask_sparsity
  if not config.has_backward_blocks:
    raise ValueError("Need to specify backward blocks.")
  bq_dkv, bkv_dkv_memory, bkv_dkv_compute = (
      config.block_q_dkv,
      config.block_kv_dkv,
      config.block_kv_dkv_compute,
  )
  q, k, v, segment_ids, sinks, o, logsumexp, dkv_mask_info = res

  # di: [num_heads, q_seq_len]
  with jax.named_scope("splash_bwd_di"):
    di = jnp.einsum(
        "hsd,hsd->hs", o.astype(jnp.float32), do.astype(jnp.float32)
    )  # pytype: disable=attribute-error
  with jax.named_scope("splash_bwd_fused_dq_dkv"):
    dq, dk, dv = _splash_attention_bwd_dkv(
        q,
        k,
        v,
        segment_ids,
        logsumexp,
        do,
        di,
        bq=bq_dkv,
        bkv=bkv_dkv_memory,
        bkv_compute=bkv_dkv_compute,
        is_mqa=is_mqa,
        mask_info=dkv_mask_info,
        mask_value=mask_value,
        mask_function=mask_function,
        config=config,
        dkv_mask_sparsity=dkv_mask_sparsity,
        fp32_partials=fp32_partials,
    )
  dsinks = None
  if sinks is not None:
    with jax.named_scope("splash_bwd_sinks"):
      logsumexp_ = (logsumexp / LOG2E) if config.use_base2_exp else logsumexp
      sinks_exp = -jnp.exp(
          sinks[..., None, None].astype(jnp.float32)
          - logsumexp_[..., None].astype(jnp.float32)
      )
      dsinks = jnp.sum(sinks_exp.astype(o.dtype) * o * do, axis=(-1, -2))
  # Match the signature of the fwd function.
  assert dq is not None
  return (
      None,  # fwd_mask_info
      None,  # dvk_mak_info
      dq,  # q
      dk,  # k
      dv,  # v
      None,  # segment_ids
      dsinks,  # sinks
      None,  # max_logit_estimate
  )


_splash_attention_custom.defvjp(_splash_attention_fwd, _splash_attention_bwd)


@partial(
    jax.jit,
    static_argnames=[
        "is_mqa",
        "config",
        "save_residuals",
        "mask_value",
        "mask_function",
        "fwd_mask_sparsity",
        "dkv_mask_sparsity",
    ],
)
def _splash_attention(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None = None,
    sinks: jax.Array | None = None,
    *,
    is_mqa: bool,
    config: SplashConfig | None,
    save_residuals: bool,
    mask_value: float,
    max_logit_value: jax.Array | None = None,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
) -> base.SplashCustomReturnType:
  return _splash_attention_custom(
      fwd_mask_info,
      dkv_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      config=config,
      max_logit_value=max_logit_value,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      dkv_mask_sparsity=dkv_mask_sparsity,
  )


@jax.tree_util.register_pytree_node_class
class SplashAttentionKernel:
  """Splash with shared or grouped runtime segment IDs.

  IDs shaped [groups, sequence] share one ID array across each contiguous
  group of heads. The group count must divide both Q and KV head counts.
  A [groups, grid] block mask can describe their union grid: zero skips work
  for that group while preserving grid-boundary initialization and stores.
  Grouped IDs and masks require the fused backward kernel.
  """

  def __init__(
      self,
      fwd_mask_info: MaskInfo,
      dkv_mask_info: MaskInfo | None,
      **kwargs,
  ):
    self.kwargs = kwargs
    self.fwd_mask_info = fwd_mask_info
    self.dkv_mask_info = dkv_mask_info

  def __call__(self, *args, **kwargs) -> base.SplashCustomReturnType:
    return _splash_attention(
        self.fwd_mask_info,
        self.dkv_mask_info,
        *args,
        **dict(self.kwargs, **kwargs),
    )

  def manual_sharding_spec(self, sharding: jax.sharding.NamedSharding):
    """Returns a value that can be used as a shard_map partition spec for the kernel."""
    if len(sharding.spec) != 1:
      raise ValueError("Only q sequence sharding is supported.")

    _resolve_spec = lambda x: sharding.spec if x is not None else None

    def mask_info_spec(mask_info):
      block_mask_spec = None
      if mask_info.block_mask is not None:
        block_mask_spec = sharding.spec
        if mask_info.block_mask.ndim == 2:
          # Grouped masks are [groups, grid]: replicate groups and partition
          # the grid just like the shared one-dimensional metadata arrays.
          block_mask_spec = jax.sharding.PartitionSpec(None, *sharding.spec)
        block_mask_sharding = jax.sharding.NamedSharding(
            sharding.mesh, block_mask_spec
        )
        try:
          block_mask_sharding.shard_shape(mask_info.block_mask.shape)
        except ValueError as exc:
          raise ValueError(
              "The sharding must divide the mask blocks evenly between devices"
          ) from exc

      return MaskInfo(  # pytype: disable=wrong-arg-types
          mask_next=_resolve_spec(mask_info.mask_next),
          active_rows=_resolve_spec(mask_info.active_rows),
          active_cols=_resolve_spec(mask_info.active_cols),
          num_active_blocks=_resolve_spec(mask_info.num_active_blocks),
          block_mask=block_mask_spec,
          partial_mask_blocks=jax.sharding.PartitionSpec()  # replicated
          if mask_info.partial_mask_blocks is not None
          else None,
          q_sequence=_resolve_spec(mask_info.q_sequence),
      )

    return SplashAttentionKernel(
        mask_info_spec(self.fwd_mask_info),
        mask_info_spec(self.dkv_mask_info)
        if self.dkv_mask_info is not None
        else None,
        **self.kwargs,
    )

  def tree_flatten(self):
    return ((self.fwd_mask_info, self.dkv_mask_info), self.kwargs)

  @classmethod
  def tree_unflatten(cls, kwargs, values):
    fwd_mask_info, dkv_mask_info = values
    # NamedTuples are not preserved during pytree serialization.
    dkv_mask_info = (
        MaskInfo(*dkv_mask_info) if dkv_mask_info is not None else None
    )
    return SplashAttentionKernel(
        MaskInfo(*fwd_mask_info), dkv_mask_info, **kwargs
    )


def _make_splash_attention(
    mask: np.ndarray | mask_lib.Mask,
    *,
    config: SplashConfig | None = None,
    is_mqa: bool,
    save_residuals: bool = False,
    mask_value: float = base.DEFAULT_MASK_VALUE,
    downcast_smem_data: bool = True,
    partial_mask_blocks_dtype: jax.typing.DTypeLike = np.int8,
    q_seq_shards: int,
):
  if len(mask.shape) != 2:
    raise ValueError(f"Unexpected mask shape: {mask.shape}")

  if isinstance(mask, np.ndarray):
    mask = mask_lib.NumpyMask(mask)

  if config is None:
    config = SplashConfig.get_default()

  process_fn = partial(
      mask_info_lib.process_mask,
      downcast_smem_data=downcast_smem_data,
      partial_mask_blocks_dtype=partial_mask_blocks_dtype,
      q_seq_shards=q_seq_shards,
  )

  fwd_mask_info, mask_function_fwd = process_fn(
      mask,
      (config.block_q, config.block_kv),
  )
  fwd_mask_sparsity = float(np.mean(fwd_mask_info.block_mask != 0))
  fwd_mask_info = tree_util.tree_map(jnp.array, fwd_mask_info)

  dkv_mask_info = None
  if config.has_backward_blocks:
    bq_dkv, bkv_dkv = config.block_q_dkv, config.block_kv_dkv
    dkv_mask_info, mask_function_dkv = process_fn(
        mask,
        (bq_dkv, bkv_dkv),
        is_dkv=True,
        return_dynamic_grid=config.dq_reduction_steps == 3,
    )

    assert (mask_function_fwd is None) == (mask_function_dkv is None)

    dkv_mask_sparsity = float(np.mean(dkv_mask_info.block_mask != 0))
    dkv_mask_info = tree_util.tree_map(jnp.array, dkv_mask_info)
  else:
    dkv_mask_sparsity = 1.0

  return SplashAttentionKernel(
      fwd_mask_info,
      dkv_mask_info,
      config=config,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      mask_value=mask_value,
      mask_function=mask_function_fwd,
      fwd_mask_sparsity=fwd_mask_sparsity,
      dkv_mask_sparsity=dkv_mask_sparsity,
  )


def _make_dynamic_splash_attention(
    mask: jax.Array,
    *,
    mesh: jax.sharding.Mesh | None = None,
    mask_spec: jax.sharding.PartitionSpec | None = None,
    config: SplashConfig | None = None,
    is_mqa: bool,
    save_residuals: bool = False,
    mask_value: float = base.DEFAULT_MASK_VALUE,
    downcast_smem_data: bool = True,
    partial_mask_blocks_dtype: jax.typing.DTypeLike = np.int8,
):
  if (mesh is not None) != (mask_spec is not None):
    raise ValueError(
        "Either both or neither of mesh and mask_spec must be specified."
    )

  if mask_spec is not None and len(mask_spec) != 1:
    raise ValueError("Only shard over the query sequence dimension.")

  if len(mask.shape) != 2:
    raise ValueError(f"Unexpected mask shape: {mask.shape}")

  if config is None:
    config = SplashConfig.get_default()

  # This is the only mode that supports the dynamic grid.
  config = dataclasses.replace(config, dq_reduction_steps=3)

  def process_mask_shard(mask):
    process_mask_fn = functools.partial(
        mask_info_lib._process_dynamic_mask,
        downcast_smem_data=downcast_smem_data,
        partial_mask_blocks_dtype=partial_mask_blocks_dtype,
    )

    fwd_mask_info = process_mask_fn(
        mask, (config.block_q, config.block_kv), is_dkv=False
    )

    dkv_mask_info = None
    if config.has_backward_blocks:
      dkv_mask_info = process_mask_fn(
          mask, (config.block_q_dkv, config.block_kv_dkv), is_dkv=True
      )

    return fwd_mask_info, dkv_mask_info

  kwargs = dict(
      config=config,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      mask_value=mask_value,
      mask_function=None,
      fwd_mask_sparsity=1.0,
      dkv_mask_sparsity=1.0,
  )

  # If the input mask is replicated we don't need to call shard_map.
  if mask_spec is None:
    fwd_mask_info, dkv_mask_info = process_mask_shard(mask)
    kernel = SplashAttentionKernel(fwd_mask_info, dkv_mask_info, **kwargs)
    return kernel

  mask_info_specs = MaskInfo(  # pytype: disable=wrong-arg-types
      mask_next=mask_spec,
      active_rows=None,
      active_cols=None,
      num_active_blocks=None,
      block_mask=mask_spec,
      partial_mask_blocks=mask_spec,
      q_sequence=None,
  )
  out_specs = (
      mask_info_specs,
      mask_info_specs if config.has_backward_blocks else None,
  )

  @partial(
      jax.shard_map,
      mesh=mesh,
      in_specs=mask_spec,
      out_specs=out_specs,
      check_vma=False,
  )
  def process_all_shards(mask):
    return process_mask_shard(mask)

  fwd_mask_info, dkv_mask_info = process_all_shards(mask)
  kernel = SplashAttentionKernel(fwd_mask_info, dkv_mask_info, **kwargs)
  kernel_spec = SplashAttentionKernel(*out_specs, **kwargs)

  return (kernel, kernel_spec)


make_splash_mha = partial(_make_splash_attention, is_mqa=False)
make_splash_mqa = partial(_make_splash_attention, is_mqa=True)

make_splash_mha_single_device = partial(make_splash_mha, q_seq_shards=1)

make_splash_mqa_single_device = partial(make_splash_mqa, q_seq_shards=1)

make_dynamic_splash_mqa = partial(_make_dynamic_splash_attention, is_mqa=True)
make_dynamic_splash_mha = partial(_make_dynamic_splash_attention, is_mqa=False)
