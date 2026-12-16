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

"""Dynamic tiling heuristics and VMEM memory estimation for Fused Conv1D-GDN."""

from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src.ops.causal_conv1d_gated_delta_rule import config

GDNConfig = config.GDNConfig


# Value heads processed per group in 2D GDN prefill to bound on-chip memory.
HEAD_TILE_SIZE = 32


def uses_2d_prefill_conv(
    *,
    is_decode: bool,
    window_size: int,
    chunk_sz: int,
    d_k: int,
    d_v: int,
    is_2d_bf16: bool,
    num_sublanes: int,
    num_lanes: int,
) -> bool:
  """Returns whether prefill uses the 2D conv path (and GDN head tiling)."""
  # 2D bfloat16 packs two 16-bit rows per 32-bit sublane, so its minimum chunk
  # is 2 * num_sublanes (16); float32 uses one row per sublane (8).
  min_chunk = num_sublanes * 2 if is_2d_bf16 else num_sublanes
  return (
      not is_decode
      and window_size == 1
      and chunk_sz >= min_chunk
      and d_k % num_lanes == 0
      and d_v % num_lanes == 0
  )


def get_head_tile_size(
    *,
    n_kq: int,
    n_v: int,
    act_out_bytes: int,
    num_sublanes: int,
) -> int:
  """Returns how many value heads 2D GDN prefill holds live at once.

  Splits value heads into groups of `HEAD_TILE_SIZE` (32) when the head count,
  output sublane alignment, and value-per-key/query head ratio all divide
  cleanly; otherwise keeps all `n_v` heads in one group.
  """
  out_head_align = num_sublanes * (4 // act_out_bytes)
  v_per_kq = n_v // n_kq
  can_head_tile = (
      n_v > HEAD_TILE_SIZE
      and n_v % HEAD_TILE_SIZE == 0
      and HEAD_TILE_SIZE % out_head_align == 0
      and HEAD_TILE_SIZE % v_per_kq == 0
  )
  return HEAD_TILE_SIZE if can_head_tile else n_v


def decode_tile_target(
    num_seqs: int,
    n_v: int,
    tile_sizes: tuple[int, ...] = GDNConfig.DECODE_TILE_SIZES,
    step_cost_in_head_transfers: int = 16,
) -> int:
  """Returns the largest candidate T with T^2 * n_v <= K * num_seqs, else 1.

  Each grid step pays a fixed pipeline overhead across (num_seqs / T) steps,
  while the unoverlapped first state fetch and last write-back scale with
  T * n_v. Balancing those terms gives T^2 * n_v <= K * num_seqs, where K
  (step_cost_in_head_transfers) is the step overhead in per-head state
  transfers.

  Args:
    num_seqs: Upper bound on active sequences in the decode batch.
    n_v: Number of value heads per device.
    tile_sizes: Candidate sequence tile sizes in descending order.
    step_cost_in_head_transfers: Per-step pipeline overhead in per-head state
      transfers (K).

  Returns:
    Target decode sequence tile size T.
  """
  budget = step_cost_in_head_transfers * num_seqs
  return next((t for t in tile_sizes if t * t * n_v <= budget), 1)


def _has_prefill_tokens(
    batch_size: int, active_num_seqs: int, window_size: int
) -> bool:
  """Whether a batch holds more tokens than `active_num_seqs` decode windows."""
  return batch_size > active_num_seqs * window_size


def _min_prefill_tokens_in_batch(
    batch_size: int, active_num_seqs: int, window_size: int
) -> int:
  """Lower bound on the prefill tokens of a mixed batch."""
  return batch_size - (active_num_seqs - 1) * window_size


def mixed_tile_target(
    batch_size: int,
    active_num_seqs: int,
    window_size: int = 1,
    tile_sizes: tuple[int, ...] = GDNConfig.MIXED_TILE_SIZES,
) -> int:
  """Returns the speed-optimal upper bound (64 or 128) on the mixed chunk size.

  `calculate_mixed_tile_size` only checks whether a chunk fits in VMEM. On
  fragmented mixed steps, up to `active_num_seqs - 1` slots hold
  `window_size`-token decodes, leaving
  `batch_size - (active_num_seqs - 1) * window_size` prefill tokens; below
  256 of them, 128-token ragged-tail padding costs more than the per-chunk
  overhead it saves, so this caps the chunk at 64.

  Single-sequence prefills and pure decode/verify buckets (no prefill tokens,
  see `_has_prefill_tokens`) are left uncapped at 128.

  Args:
    batch_size: Token count of the compiled batch bucket (`qkv.shape[0]`), which
      the caller has already padded; not the number of live tokens.
    active_num_seqs: Upper bound on active sequences in the batch.
    window_size: Tokens per decode or speculative-verify sequence.
    tile_sizes: Candidate chunk tile sizes in descending order.

  Returns:
    Upper bound on the prefill/mixed chunk size (64 or 128).
  """
  max_chunk = tile_sizes[0]

  if active_num_seqs > 1 and _has_prefill_tokens(
      batch_size, active_num_seqs, window_size
  ):
    effective_prefill_tokens = _min_prefill_tokens_in_batch(
        batch_size, active_num_seqs, window_size
    )
    if effective_prefill_tokens < GDNConfig.MIN_MIXED_PREFILL_TOKENS:
      return GDNConfig.CAPPED_MIXED_TILE_SIZE

  return max_chunk


def align_to(x: int, alignment: int) -> int:
  """Aligns an integer upward to the nearest multiple of alignment."""
  return pl.cdiv(x, alignment) * alignment


def can_use_2d_bf16(
    act_in_dtype: jnp.dtype,
    batch_size: int,
    dim: int,
    d_k: int,
    d_v: int,
    *,
    num_sublanes: int,
    num_lanes: int,
) -> bool:
  """Returns whether activations can stream through 2D bf16 VMEM windows."""
  dtype = jnp.dtype(act_in_dtype)
  if dtype != jnp.bfloat16:
    return False
  packing = 4 // dtype.itemsize
  return (
      batch_size >= num_sublanes * packing
      and dim % num_lanes == 0
      and d_k % num_lanes == 0
      and d_v % num_lanes == 0
  )


def get_vmem_declared_bytes(
    tile_b: int,
    chunk_sz: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    act_out_bytes: int,
    rec_state_bytes: int,
    num_lanes: int,
    conv_state_dim_size: int,
    is_decode: bool = False,
    carry_scratch_bytes: int = 4,
    window_size: int = 1,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    is_2d_bf16: bool = False,
    is_2d_bf16_out: bool = False,
    num_sublanes: int = 8,
) -> int:
  """Declared VMEM footprint in bytes (create_allocs + scratch + weights)."""
  aligned_num_v_heads = align_to(n_v, num_lanes)
  dim_size = align_to(2 * n_kq * d_k + n_v * d_v, num_lanes)
  aligned_out_dim = align_to(n_v * d_v, num_lanes)
  is_kda = attention_mode == config.AttentionMode.KDA
  aligned_gate_dim = align_to(n_v * d_k if is_kda else n_v, num_lanes)
  sub_align = num_sublanes * 2

  # 1. Double-buffered input activation buffers (QKV, A, B).
  if is_2d_bf16:
    vmem_rows = align_to(chunk_sz + sub_align - 1, sub_align)
    act_in_row_bytes = vmem_rows * 2
  else:
    act_in_row_bytes = chunk_sz * carry_scratch_bytes
  qkv_bytes = 2 * (tile_b * dim_size * act_in_row_bytes)
  b_bytes = 2 * (tile_b * aligned_num_v_heads * act_in_row_bytes)
  a_bytes = 2 * (tile_b * aligned_gate_dim * act_in_row_bytes)

  # 2. Double-buffered state cache buffers (convolution and recurrent states).
  # Input state windows hold 1 state per sequence; output state windows hold
  # `window_size` checkpoints per sequence, giving `1 + window_size` state
  # slots per sequence per buffer.
  state_slots_per_seq = 1 + window_size
  conv_state_buffer_bytes = 2 * (
      tile_b
      * state_slots_per_seq
      * max(0, kernel_size - 1)
      * conv_state_dim_size
      * carry_scratch_bytes
  )
  recurrent_state_buffer_bytes = 2 * (
      tile_b * state_slots_per_seq * n_v * d_v * d_k * rec_state_bytes
  )

  # 3. Double-buffered output activation buffer.
  if is_2d_bf16_out:
    vmem_rows_out = align_to(chunk_sz, sub_align)
    out_bytes = 2 * (tile_b * vmem_rows_out * n_v * d_v * 2)
  else:
    out_bytes = 2 * (tile_b * chunk_sz * aligned_out_dim * act_out_bytes)

  # 4. Working state. Prefill keeps f32 copies of convolution and recurrent
  # carries for inter-tile chunking; decode mode is batched with no carries.
  if is_decode:
    scratch_conv_bytes = 0
    scratch_recurrent_bytes = 0
  else:
    scratch_conv_bytes = (
        tile_b * max(0, kernel_size - 1) * dim_size * carry_scratch_bytes
    )
    scratch_recurrent_bytes = tile_b * n_v * d_v * d_k * carry_scratch_bytes

  # 5. Static weight cache references in on-chip memory.
  # Conv weight [K, dim] plus conv bias [dim] in f32; a_log and dt_bias.
  weights_bytes = (kernel_size + 1) * dim_size * carry_scratch_bytes + (
      aligned_num_v_heads + aligned_gate_dim
  ) * carry_scratch_bytes

  return (
      qkv_bytes
      + b_bytes
      + a_bytes
      + conv_state_buffer_bytes
      + recurrent_state_buffer_bytes
      + out_bytes
      + scratch_conv_bytes
      + scratch_recurrent_bytes
      + weights_bytes
  )


def get_vmem_estimate_bytes(
    tile_b: int,
    chunk_sz: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    act_out_bytes: int,
    rec_state_bytes: int,
    num_lanes: int,
    conv_state_dim_size: int,
    is_decode: bool = False,
    carry_scratch_bytes: int = 4,
    window_size: int = 1,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    is_2d_bf16: bool = False,
    is_2d_bf16_out: bool = False,
    num_sublanes: int = 8,
) -> int:
  """Estimates total on-chip VMEM footprint in bytes for a GDN tile."""
  aligned_d_k = align_to(d_k, num_lanes)
  aligned_d_v = align_to(d_v, num_lanes)
  # [chunk_sz, chunk_sz] intermediates align their trailing axis to num_lanes.
  aligned_chunk_sz = align_to(chunk_sz, num_lanes)
  declared_bytes = get_vmem_declared_bytes(
      tile_b=tile_b,
      chunk_sz=chunk_sz,
      n_kq=n_kq,
      n_v=n_v,
      d_k=d_k,
      d_v=d_v,
      kernel_size=kernel_size,
      act_out_bytes=act_out_bytes,
      rec_state_bytes=rec_state_bytes,
      num_lanes=num_lanes,
      conv_state_dim_size=conv_state_dim_size,
      is_decode=is_decode,
      carry_scratch_bytes=carry_scratch_bytes,
      window_size=window_size,
      attention_mode=attention_mode,
      is_2d_bf16=is_2d_bf16,
      is_2d_bf16_out=is_2d_bf16_out,
      num_sublanes=num_sublanes,
  )

  # Working state during decode: one f32 copy of the recurrent state
  # alongside the double-buffered state windows.
  decode_working_recurrent_bytes = (
      tile_b * n_v * d_v * d_k * carry_scratch_bytes if is_decode else 0
  )

  # 2D bf16 input windows are upcast to fp32 working buffers during compute.
  if is_2d_bf16:
    aligned_num_v_heads = align_to(n_v, num_lanes)
    dim_size = align_to(2 * n_kq * d_k + n_v * d_v, num_lanes)
    is_kda = attention_mode == config.AttentionMode.KDA
    aligned_gate_dim = align_to(n_v * d_k if is_kda else n_v, num_lanes)
    bf16_upcast_bytes = (
        tile_b
        * chunk_sz
        * (dim_size + aligned_num_v_heads + aligned_gate_dim)
        * carry_scratch_bytes
    )
  else:
    bf16_upcast_bytes = 0

  # 6. Working memory for intra-chunk recurrence and per-head projections
  # (chunk_sz is the verify window in decode) plus per-slot vector
  # temporaries. 2D GDN prefill processes value heads in `HEAD_TILE_SIZE` (32)
  # groups for both 2D bfloat16 and float32 inputs, so only one group's
  # intermediates stay live in on-chip scratch memory (VMEM) at once.
  kda_decay_elems = (
      3 * chunk_sz * aligned_d_k
      if attention_mode == config.AttentionMode.KDA
      else 0
  )
  uses_tiled_2d_gdn = (
      attention_mode == config.AttentionMode.GDN
      and uses_2d_prefill_conv(
          is_decode=is_decode,
          window_size=window_size,
          chunk_sz=chunk_sz,
          d_k=d_k,
          d_v=d_v,
          is_2d_bf16=is_2d_bf16,
          num_sublanes=num_sublanes,
          num_lanes=num_lanes,
      )
  )
  live_v_heads = (
      get_head_tile_size(
          n_kq=n_kq,
          n_v=n_v,
          act_out_bytes=act_out_bytes,
          num_sublanes=num_sublanes,
      )
      if uses_tiled_2d_gdn
      else n_v
  )
  intermediate_bytes = (
      tile_b
      * (
          live_v_heads
          * (
              5 * chunk_sz * aligned_chunk_sz
              + 3 * chunk_sz * (aligned_d_v + aligned_d_k)
              + kda_decay_elems
          )
          + 8 * 8 * num_lanes
      )
      * carry_scratch_bytes
  )

  return (
      declared_bytes
      + decode_working_recurrent_bytes
      + bf16_upcast_bytes
      + intermediate_bytes
  )


def calculate_decode_tile_size(
    batch_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    vmem_capacity_limit_bytes: int,
    kernel_size: int = 4,
    window_size: int = 1,
    tile_sizes: tuple[int, ...] = GDNConfig.DECODE_TILE_SIZES,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    is_2d_bf16: bool = False,
    is_2d_bf16_out: bool = False,
    num_sublanes: int = 8,
) -> int:
  """Largest decode tile whose VMEM estimate fits the limit.

  The speed optimum is decode_tile_target; this is the feasibility ceiling.

  Args:
    batch_size: Total batch size of the active decode sequence.
    n_kq: Number of key/query heads.
    n_v: Number of value heads.
    d_k: Key head dimension.
    d_v: Value head dimension.
    conv_state_dim_size: Feature dimension size for conv state.
    act_out_dtype: Data type for output activations.
    recurrent_state_dtype: Data type for recurrent state matrix.
    num_lanes: Number of lanes for TPU vector layout alignment.
    vmem_capacity_limit_bytes: Maximum allowed VMEM capacity in bytes.
    kernel_size: 1D convolution kernel window size.
    window_size: Number of state checkpoints per sequence in decode.
    tile_sizes: Candidate sequence tile sizes in descending order.
    attention_mode: Attention mode (GDN or KDA).
    is_2d_bf16: Whether input activation windows use 2D bf16 VMEM buffers.
    is_2d_bf16_out: Whether output activation windows use 2D bf16 VMEM buffers.
    num_sublanes: Number of sublanes for TPU vector layout alignment.

  Returns:
    Derived batch tile size fitting within VMEM capacity limits.
  """
  # Return a minimum valid tile size of 1 for empty or zero-length batches.
  if batch_size <= 0:
    return 1

  act_out_bytes = jnp.dtype(act_out_dtype).itemsize
  rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize

  # Search descending power-of-2 tile candidates (up to 16) bounded by
  # batch size and maximum concurrent heads per recurrent contraction.
  max_recurrent_batch = max(1, GDNConfig.MAX_BATCHED_RECURRENT_HEADS // n_v)
  decode_candidates = [
      c for c in tile_sizes if c <= batch_size and c <= max_recurrent_batch
  ]
  decode_tile_size = decode_candidates[-1]

  for cand in decode_candidates:
    vmem_est = get_vmem_estimate_bytes(
        tile_b=cand,
        chunk_sz=window_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        act_out_bytes=act_out_bytes,
        rec_state_bytes=rec_state_bytes,
        num_lanes=num_lanes,
        conv_state_dim_size=conv_state_dim_size,
        is_decode=True,
        window_size=window_size,
        attention_mode=attention_mode,
        is_2d_bf16=is_2d_bf16,
        is_2d_bf16_out=is_2d_bf16_out,
        num_sublanes=num_sublanes,
    )
    if vmem_est <= vmem_capacity_limit_bytes:
      return cand

  return decode_tile_size


def calculate_mixed_tile_size(
    seq_len: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    vmem_capacity_limit_bytes: int,
    kernel_size: int = 4,
    tile_sizes: tuple[int, ...] = GDNConfig.MIXED_TILE_SIZES,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    max_tile_size: int | None = None,
    is_2d_bf16: bool = False,
    is_2d_bf16_out: bool = False,
    num_sublanes: int = 8,
) -> int:
  """Largest prefill chunk whose VMEM estimate fits the limit.

  The speed optimum is mixed_tile_target; this is the feasibility ceiling.

  Args:
    seq_len: Upper bound on the longest prefill sequence, in tokens.
    n_kq: Number of key/query heads.
    n_v: Number of value heads.
    d_k: Key head dimension.
    d_v: Value head dimension.
    conv_state_dim_size: Feature dimension size for conv state.
    act_out_dtype: Data type for output activations.
    recurrent_state_dtype: Data type for recurrent state matrix.
    num_lanes: Number of lanes for TPU vector layout alignment.
    vmem_capacity_limit_bytes: Maximum allowed VMEM capacity in bytes.
    kernel_size: 1D convolution kernel window size.
    tile_sizes: Candidate chunk tile sizes in descending order.
    attention_mode: Attention mode (GDN or KDA).
    max_tile_size: Optional upper bound on candidate chunk size (e.g. to align
      prefill chunks with prefix-cache block boundaries).
    is_2d_bf16: Whether input activation windows use 2D bf16 VMEM buffers.
    is_2d_bf16_out: Whether output activation windows use 2D bf16 VMEM buffers.
    num_sublanes: Number of sublanes for TPU vector layout alignment.

  Returns:
    Derived chunk tile size fitting within VMEM capacity limits.
  """
  # Return a minimum valid chunk size of 1 for empty or zero-length sequences.
  if seq_len <= 0:
    return 1

  act_out_bytes = jnp.dtype(act_out_dtype).itemsize
  rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize

  # Select the largest candidate chunk (up to 128 tokens) that fits in VMEM.
  prefill_candidates = [
      c
      for c in tile_sizes
      if c <= seq_len and (max_tile_size is None or c <= max_tile_size)
  ]
  mixed_tile_size = prefill_candidates[-1]
  for candidate in prefill_candidates:
    vmem_est = get_vmem_estimate_bytes(
        tile_b=1,
        chunk_sz=candidate,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        act_out_bytes=act_out_bytes,
        rec_state_bytes=rec_state_bytes,
        num_lanes=num_lanes,
        conv_state_dim_size=conv_state_dim_size,
        is_decode=False,
        attention_mode=attention_mode,
        is_2d_bf16=is_2d_bf16,
        is_2d_bf16_out=is_2d_bf16_out,
        num_sublanes=num_sublanes,
    )
    if vmem_est <= vmem_capacity_limit_bytes:
      return candidate

  return mixed_tile_size


def get_tile_sizes(
    batch_size: int,
    num_seqs: int,
    padded_batch_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    decode_vmem_limit_bytes: int,
    mixed_vmem_limit_bytes: int,
    window_size: int = 1,
    decode_tile_size: int | None = None,
    mixed_tile_size: int | None = None,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    max_mixed_tile_size: int | None = None,
    is_2d_bf16: bool = False,
    is_2d_bf16_out: bool = False,
    num_sublanes: int = 8,
) -> tuple[int, int]:
  """Derives decode and mixed tile sizes within each kernel's VMEM limit.

  The decode kernel holds window_size (num_spec_tokens + 1) state checkpoints
  per slot and compiles with decode_vmem_limit_bytes; the prefill/mixed kernel
  compiles with window_size = 1 under mixed_vmem_limit_bytes.

  Args:
    batch_size: Total unpadded token count in the batch.
    num_seqs: Total number of sequence slots.
    padded_batch_size: Padded token count in the batch.
    n_kq: Number of key/query heads.
    n_v: Number of value heads.
    d_k: Key head dimension.
    d_v: Value head dimension.
    kernel_size: 1D convolution kernel window size.
    conv_state_dim_size: Feature dimension size for conv state.
    act_out_dtype: Data type for output activations.
    recurrent_state_dtype: Data type for recurrent state matrix.
    num_lanes: Number of lanes for TPU vector layout alignment.
    decode_vmem_limit_bytes: Maximum VMEM capacity in bytes for decode.
    mixed_vmem_limit_bytes: Maximum VMEM capacity in bytes for prefill/mixed.
    window_size: Number of state checkpoints per sequence in decode.
    decode_tile_size: Explicit decode sequence tile size override, if provided.
    mixed_tile_size: Explicit prefill/mixed chunk size override, if provided.
    attention_mode: Attention mode (GDN or KDA).
    max_mixed_tile_size: Optional upper bound on derived prefill/mixed chunk
      size when mixed_tile_size is not explicitly set.
    is_2d_bf16: Whether input activation windows use 2D bf16 VMEM buffers.
    is_2d_bf16_out: Whether output activation windows use 2D bf16 VMEM buffers.
    num_sublanes: Number of sublanes for TPU vector layout alignment.

  Returns:
    Tuple of (decode_tile_size, mixed_tile_size).
  """
  # A batch of padded_batch_size tokens spans at most padded_batch_size
  # active sequences even when num_seqs reflects a larger static slot table.
  active_num_seqs = max(1, min(padded_batch_size, num_seqs))
  if decode_tile_size is None or decode_tile_size <= 0:
    vmem_fit = calculate_decode_tile_size(
        batch_size=active_num_seqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        conv_state_dim_size=conv_state_dim_size,
        act_out_dtype=act_out_dtype,
        recurrent_state_dtype=recurrent_state_dtype,
        num_lanes=num_lanes,
        vmem_capacity_limit_bytes=decode_vmem_limit_bytes,
        kernel_size=kernel_size,
        window_size=window_size,
        attention_mode=attention_mode,
        is_2d_bf16=is_2d_bf16,
        is_2d_bf16_out=is_2d_bf16_out,
        num_sublanes=num_sublanes,
    )
    decode_tile_size = min(decode_tile_target(active_num_seqs, n_v), vmem_fit)

  if mixed_tile_size is None or mixed_tile_size <= 0:
    vmem_fit = calculate_mixed_tile_size(
        seq_len=batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        conv_state_dim_size=conv_state_dim_size,
        act_out_dtype=act_out_dtype,
        recurrent_state_dtype=recurrent_state_dtype,
        num_lanes=num_lanes,
        vmem_capacity_limit_bytes=mixed_vmem_limit_bytes,
        kernel_size=kernel_size,
        attention_mode=attention_mode,
        max_tile_size=max_mixed_tile_size,
        is_2d_bf16=is_2d_bf16,
        is_2d_bf16_out=is_2d_bf16_out,
        num_sublanes=num_sublanes,
    )
    if attention_mode == config.AttentionMode.GDN:
      mixed_tile_size = min(
          mixed_tile_target(
              batch_size=batch_size,
              active_num_seqs=active_num_seqs,
              window_size=window_size,
          ),
          vmem_fit,
      )
    else:
      mixed_tile_size = vmem_fit
  elif mixed_tile_size & (mixed_tile_size - 1):
    raise ValueError(
        f"mixed_tile_size must be a power of 2; got {mixed_tile_size}."
    )

  # Guarantee strictly positive tile sizes (>= 1) for Pallas grid compilation.
  decode_tile_size = max(1, min(decode_tile_size, padded_batch_size))
  mixed_tile_size = max(1, min(mixed_tile_size, batch_size))
  # Round mixed_tile_size down to the largest power of two <= batch_size so
  # triangular_block_size divides it.
  mixed_tile_size = 1 << (mixed_tile_size.bit_length() - 1)
  return decode_tile_size, mixed_tile_size
