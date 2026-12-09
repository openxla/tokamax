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

"""VMEM load and store helpers for GDN and KDA kernels."""

# Dimensions.
# B: sequence tile size.
# C: chunk size (tokens per tile).
# D: combined QKV feature dimension.
# D_k: key/query head dimension.
# D_v: value head dimension.
# H_kq: number of key/query heads.
# H_v: number of value heads.
# K_prev: convolution state history rows.

from collections.abc import Callable

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.causal_conv1d_gated_delta_rule import config
from tokamax._src.ops.causal_conv1d_gated_delta_rule import memory_ref


def load_strided_heads(
    vmem_ref, num_heads: int, head_dim: int, lane_offset: int = 0
) -> jax.Array:
  """Use strided LDST to split heads along the last dim and transpose.

  Args:
    vmem_ref: One slot's VMEM reference of shape [chunk_size, 1, cols].
    num_heads: Number of heads to split out.
    head_dim: Width of one head, in elements.
    lane_offset: Lane the first head starts at, for a region that is part of a
      larger tensor (k and v within the fused qkv).

  Returns:
    [num_heads, chunk_size, head_dim]
  """
  num_lanes = pltpu.get_tpu_info().num_lanes
  _, _, cols = vmem_ref.shape
  lanes_per_col = cols // num_lanes
  lanes_per_head = head_dim // num_lanes

  flat_ref = vmem_ref.reshape(  # pyrefly: ignore[missing-attribute]
      -1, num_lanes
  )
  head_list = []
  for head in range(num_heads):
    head_lanes = [
        flat_ref[lane_offset + head * lanes_per_head + lane :: lanes_per_col]
        for lane in range(lanes_per_head)
    ]
    head_list.append(jnp.concat(head_lanes, axis=-1))
  return jnp.stack(head_list, axis=0)


def load_compact_heads(
    vmem_ref, num_heads: int, head_dim: int, dim_offset: int = 0
) -> jax.Array:
  """Use contiguous slices to split heads along the last dim and stack.

  Args:
    vmem_ref: VMEM reference of shape [seq_tile_size, chunk_size, 1, cols].
    num_heads: Number of heads to split out.
    head_dim: Width of one head, in elements.
    dim_offset: Element the first head starts at, for a region that is part of a
      larger tensor (k and v within the fused qkv).

  Returns:
    [seq_tile_size, num_heads, chunk_size, 1, head_dim]
  """
  head_list = []
  for head in range(num_heads):
    start = dim_offset + head * head_dim
    head_list.append(vmem_ref[..., start : start + head_dim])
  return jnp.stack(head_list, axis=1)


def shift_rows_up(x: jax.Array, head_pad: jax.Array) -> jax.Array:
  """Rolls 2D array rows up by `head_pad` along axis 0."""
  num_rows = x.shape[0]
  shift = jnp.asarray((num_rows - head_pad) % num_rows, dtype=jnp.int32)
  return pltpu.roll(x, shift, 0)


def load_2d_bf16_strip(
    slot_2d_ref,
    head_pad: jax.Array,
    chunk_size: int,
    col_start: int,
    col_end: int,
    aligned: bool | None = None,
) -> jax.Array:
  """Loads `[chunk_size, col_end - col_start]` fp32 from 2D bf16 VMEM ref."""
  if aligned is not None:
    if aligned:
      return slot_2d_ref[:chunk_size, col_start:col_end].astype(jnp.float32)
    return shift_rows_up(
        slot_2d_ref[:, col_start:col_end].astype(jnp.float32), head_pad
    )[:chunk_size]
  return jax.lax.cond(
      head_pad == 0,
      lambda: slot_2d_ref[:chunk_size, col_start:col_end].astype(jnp.float32),
      lambda: shift_rows_up(
          slot_2d_ref[:, col_start:col_end].astype(jnp.float32), head_pad
      )[:chunk_size],
  )


def load_2d_bf16_as_compact(
    slot_ref,
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    cfg: config.GDNConfig,
) -> jax.Array:
  """Extracts `[seq_tile_size, chunk_size, 1, cols]` fp32 from 2D bf16 VMEM."""
  sub_align = pltpu.get_tpu_info().num_sublanes * 2
  seq_list = []
  for idx in range(cfg.seq_tile_size):
    head_pad = metadata_ref.get_record(p_id, idx).r_base % sub_align
    tile = slot_ref[idx].astype(jnp.float32)
    rows = [
        shift_rows_up(tile, head_pad + c_idx)[:1]
        for c_idx in range(cfg.chunk_size)
    ]
    seq_list.append(jnp.stack(rows, axis=0))
  return jnp.stack(seq_list, axis=0)


def load_as_qkv_large(
    qkv_vmem_ref,
    cfgs: config.GDNConfig,
    strip_fn: Callable[[int, int, jax.Array], jax.Array] | None = None,
    head_pad: jax.Array | None = None,
    aligned: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Split qkv and transpose by performing 1 load per chunk for large layout.

  Args:
    qkv_vmem_ref: qkv reference in VMEM containing concatenated values of q, k,
      and v of shape [chunk_size, 1, D] (f32) or [vmem_rows, D] (bf16).
    cfgs: GDN configuration object.
    strip_fn: Optional transform applied to each [chunk_size, num_lanes] strip
      along `(col_start, col_end, strip_vreg)` before head stacking.
    head_pad: Row offset in [0, sub_align - 1] for 2D bf16 VMEM refs.
    aligned: Static override for whether `head_pad == 0` when known.

  Returns:
    q, k: [num_kq_heads, chunk_size, kq_head_dim]
    v: [num_v_heads, chunk_size, v_head_dim]
  """

  num_lanes = pltpu.get_tpu_info().num_lanes
  is_2d_bf16 = qkv_vmem_ref.ndim == 2 and qkv_vmem_ref.dtype == jnp.bfloat16
  cols = qkv_vmem_ref.shape[-1]
  lanes_per_col = cols // num_lanes
  kq_lanes_per_head = cfgs.kq_head_dim // num_lanes
  k_offset = cfgs.num_kq_heads * kq_lanes_per_head

  q_large_list = []
  k_large_list = []
  v_large_list = []

  qkv_slot_flat_ref = (
      None
      if is_2d_bf16
      else qkv_vmem_ref.reshape(-1, num_lanes)  # pyrefly: ignore[missing-attribute]
  )

  def _load_strip(lane_idx: int) -> jax.Array:
    col_start = lane_idx * num_lanes
    col_end = col_start + num_lanes
    if is_2d_bf16:
      assert head_pad is not None
      strip = load_2d_bf16_strip(
          qkv_vmem_ref,
          head_pad,
          cfgs.chunk_size,
          col_start,
          col_end,
          aligned=aligned,
      )
    else:
      assert qkv_slot_flat_ref is not None
      strip = qkv_slot_flat_ref[lane_idx::lanes_per_col]
    if strip_fn is None:
      return strip
    return strip_fn(col_start, col_end, strip.astype(jnp.float32))

  for kq_head in range(cfgs.num_kq_heads):
    q_head_list = []
    k_head_list = []
    for lane in range(kq_lanes_per_head):
      q_lane = kq_head * kq_lanes_per_head + lane
      k_lane = k_offset + q_lane

      q_head_list.append(_load_strip(q_lane))
      k_head_list.append(_load_strip(k_lane))
    q_large_list.append(jnp.concat(q_head_list, axis=-1))
    k_large_list.append(jnp.concat(k_head_list, axis=-1))
  v_offset = kq_lanes_per_head * cfgs.num_kq_heads * 2
  v_lanes_per_head = cfgs.v_head_dim // num_lanes
  for v_head in range(cfgs.num_v_heads):
    v_head_list = []
    for lane in range(v_lanes_per_head):
      v_lane = v_offset + v_head * v_lanes_per_head + lane
      v_head_list.append(_load_strip(v_lane))
    v_large_list.append(jnp.concat(v_head_list, axis=-1))

  q_large = jnp.stack(q_large_list, axis=0)
  k_large = jnp.stack(k_large_list, axis=0)
  v_large = jnp.stack(v_large_list, axis=0)

  return q_large, k_large, v_large


def load_as_qkv_compact(
    qkv_vmem_ref, cfg: config.GDNConfig
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Split qkv and transpose by performing 1 load per head for compact layout.

  Args:
    qkv_vmem_ref: qkv reference in VMEM containing concatenated values of q, k,
      and v of shape [seq_tile_size, chunk_size, 1, num_kq_heads * kq_head_dim *
      2 + num_v_heads * v_head_dim].
    cfg: GDN configuration object.

  Returns:
    q, k: [seq_tile_size, num_kq_heads, chunk_size, 1, kq_head_dim]
    v: [seq_tile_size, num_v_heads, chunk_size, 1, v_head_dim]
  """

  k_offset = cfg.num_kq_heads * cfg.kq_head_dim
  v_offset = cfg.num_kq_heads * 2 * cfg.kq_head_dim

  q_compact_list = []
  k_compact_list = []
  v_compact_list = []

  for kq_head in range(cfg.num_kq_heads):
    q_start = kq_head * cfg.kq_head_dim
    q_end = q_start + cfg.kq_head_dim
    k_start = k_offset + q_start
    k_end = k_start + cfg.kq_head_dim
    q_compact_list.append(qkv_vmem_ref[..., q_start:q_end])
    k_compact_list.append(qkv_vmem_ref[..., k_start:k_end])
  for v_head in range(cfg.num_v_heads):
    v_start = v_offset + v_head * cfg.v_head_dim
    v_end = v_start + cfg.v_head_dim
    v_compact_list.append(qkv_vmem_ref[..., v_start:v_end])

  q_compact = jnp.stack(q_compact_list, axis=1)
  k_compact = jnp.stack(k_compact_list, axis=1)
  v_compact = jnp.stack(v_compact_list, axis=1)

  return q_compact, k_compact, v_compact


def load_compact_to_large(vmem_ref) -> jax.Array:
  """Use strided load to convert compact to large layout without transpose."""

  # NOTE: Only support 32-bits for now.
  assert vmem_ref.dtype.itemsize == 4
  assert vmem_ref.shape[-2] == 1
  col_size = vmem_ref.shape[-1]
  new_shape = vmem_ref.shape[:-2] + (col_size,)
  tpu_info = pltpu.get_tpu_info()
  num_lanes = tpu_info.num_lanes

  vreg_list = []
  vmem_ref = vmem_ref.reshape(  # pyrefly: ignore[missing-attribute]
      -1, col_size
  )
  for col_start in range(0, col_size, num_lanes):
    col_end = min(col_start + num_lanes, col_size)
    vreg = vmem_ref[..., col_start:col_end]
    vreg_list.append(vreg)
  return jnp.concat(vreg_list, axis=-1).reshape(new_shape)


def load_ba_as_large(
    b_vmem_ref,
    a_vmem_ref,
    cfgs: config.GDNConfig,
    head_pad: jax.Array | None = None,
    aligned: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Loads b and a from VMEM into large layout without spilling/reloading qkv."""
  if b_vmem_ref.ndim == 3 and b_vmem_ref.dtype == jnp.bfloat16:
    assert head_pad is not None
    assert cfgs.seq_tile_size == 1
    if aligned is None and not cfgs.is_kda:
      return jax.lax.cond(
          head_pad == 0,
          lambda: load_ba_as_large(
              b_vmem_ref, a_vmem_ref, cfgs, head_pad=head_pad, aligned=True
          ),
          lambda: load_ba_as_large(
              b_vmem_ref, a_vmem_ref, cfgs, head_pad=head_pad, aligned=False
          ),
      )
    b_2d = load_2d_bf16_strip(
        b_vmem_ref.at[0],
        head_pad,
        cfgs.chunk_size,
        0,
        cfgs.aligned_num_v_heads,
        aligned=aligned,
    )
    b_large = b_2d[None, None, :, :]
    if cfgs.is_kda:
      a_heads = [
          load_2d_bf16_strip(
              a_vmem_ref.at[0],
              head_pad,
              cfgs.chunk_size,
              h * cfgs.kq_head_dim,
              (h + 1) * cfgs.kq_head_dim,
              aligned=aligned,
          )
          for h in range(cfgs.num_v_heads)
      ]
      a_large = jnp.stack(a_heads, axis=0)[None, ...]
    else:
      a_2d = load_2d_bf16_strip(
          a_vmem_ref.at[0],
          head_pad,
          cfgs.chunk_size,
          0,
          cfgs.aligned_gate_dim,
          aligned=aligned,
      )
      a_large = a_2d[None, None, :, :]
    return b_large, a_large

  b_large = jnp.expand_dims(load_compact_to_large(b_vmem_ref), axis=1)
  if cfgs.is_kda:
    a_large_list = [
        load_strided_heads(
            a_vmem_ref.at[seq_idx], cfgs.num_v_heads, cfgs.kq_head_dim
        )
        for seq_idx in range(cfgs.seq_tile_size)
    ]
    a_large = jnp.stack(a_large_list, axis=0)
  else:
    a_large = jnp.expand_dims(load_compact_to_large(a_vmem_ref), axis=1)
  return b_large, a_large


def load_recurrent_states(
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    recurrent_in_slot_ref,
    carry_recurrent_scratch_ref,
    cfg: config.GDNConfig,
    head_slice: slice = slice(None),
) -> jax.Array:
  """Loads `[seq_tile_size, head_slice, D_k, D_v]` fp32 recurrent state.

  Args:
    metadata_ref: SMEM tile metadata reference.
    p_id: Current pipeline tile index.
    recurrent_in_slot_ref: VMEM reference to incoming HBM recurrent states.
    carry_recurrent_scratch_ref: Optional VMEM carry scratch across tiles of one
      sequence; when `None`, always reads from `recurrent_in_slot_ref`.
    cfg: GDN kernel configuration.
    head_slice: Slice along the value-head axis (`slice(None)` loads all
      heads).

  Returns:
    Float32 recurrent state of shape `[seq_tile_size, head_slice, D_k, D_v]`.
  """
  full_heads = head_slice == slice(None)
  if cfg.seq_tile_size == 1:
    record = metadata_ref.get_record(p_id, 0)
    is_first_tile = record.is_first_tile
    has_initial_state = metadata_ref.s_idx_has_initial_state[record.s_idx]
    hbm_index = (0, 0) if full_heads else (0, 0, head_slice)
    carry_index = 0 if full_heads else (0, head_slice)

    def _load_first_tile() -> jax.Array:
      hbm_rec = pltpu.bitcast(
          recurrent_in_slot_ref[hbm_index],
          cfg.dtypes.recurrent_state,
      ).astype(jnp.float32)
      return jnp.where(has_initial_state, hbm_rec, 0)

    if carry_recurrent_scratch_ref is None:
      prev_recurrent_tile = _load_first_tile()
    else:
      prev_recurrent_tile = jax.lax.cond(
          is_first_tile,
          _load_first_tile,
          lambda: carry_recurrent_scratch_ref[carry_index],
      )
    return prev_recurrent_tile[None, ...]

  prev_recurrent_state_list = []
  for idx in range(cfg.seq_tile_size):
    record = metadata_ref.get_record(p_id, idx)
    hbm_index = (idx, 0) if full_heads else (idx, 0, head_slice)
    carry_index = idx if full_heads else (idx, head_slice)
    hbm_recurrent_state = pltpu.bitcast(
        recurrent_in_slot_ref[hbm_index], cfg.dtypes.recurrent_state
    ).astype(jnp.float32)
    prev_recurrent_state = jnp.where(
        metadata_ref.s_idx_has_initial_state[record.s_idx],
        hbm_recurrent_state,
        0,
    )
    if carry_recurrent_scratch_ref is not None:
      prev_tile_recurrent_scratch = carry_recurrent_scratch_ref[carry_index]
      prev_recurrent_state = jnp.where(
          record.is_first_tile,
          prev_recurrent_state,
          prev_tile_recurrent_scratch,
      )
    prev_recurrent_state_list.append(prev_recurrent_state)
  return jnp.stack(prev_recurrent_state_list, axis=0)


def load_and_select_states(
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    conv_state_in_slot_ref,
    recurrent_in_slot_ref,
    carry_conv_scratch_ref,
    carry_recurrent_scratch_ref,
    cfg: config.GDNConfig,
    load_recurrent: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """Load correct states from HBM or prior tile, and masks invalid states."""
  if cfg.seq_tile_size == 1:
    record = metadata_ref.get_record(p_id, 0)
    s_idx = record.s_idx
    real_size = record.r_size
    is_first_tile = record.is_first_tile
    has_initial_state = metadata_ref.s_idx_has_initial_state[s_idx]

    def _load_first_conv() -> jax.Array:
      hbm_conv = conv_state_in_slot_ref[0, 0].astype(jnp.float32)
      return jnp.where(has_initial_state, hbm_conv, 0)

    if carry_conv_scratch_ref is not None:
      prev_conv_tile = jax.lax.cond(
          is_first_tile,
          _load_first_conv,
          lambda: carry_conv_scratch_ref[0],
      )
    else:
      prev_conv_tile = _load_first_conv()
    prev_conv_state = prev_conv_tile[None, ...]

    prev_recurrent_state = None
    if load_recurrent:
      prev_recurrent_state = load_recurrent_states(
          metadata_ref=metadata_ref,
          p_id=p_id,
          recurrent_in_slot_ref=recurrent_in_slot_ref,
          carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
          cfg=cfg,
      )

    return real_size[None], prev_conv_state, prev_recurrent_state

  real_sizes_list = []
  prev_conv_state_list = []

  for idx in range(cfg.seq_tile_size):
    record = metadata_ref.get_record(p_id, idx)
    s_idx = record.s_idx
    real_sizes = record.r_size
    is_first_tile = record.is_first_tile
    has_initial_state = metadata_ref.s_idx_has_initial_state[s_idx]

    # NOTE: The input VMEM window holds one initial state per sequence at
    # position 0.
    # NOTE: Conv1D mandates fp32 due to its usage of compact layout.
    hbm_conv_state = conv_state_in_slot_ref[idx, 0].astype(jnp.float32)
    prev_conv_state = jnp.where(has_initial_state, hbm_conv_state, 0)

    if carry_conv_scratch_ref is not None:
      prev_tile_conv = carry_conv_scratch_ref[idx]
      prev_conv_state = jnp.where(
          is_first_tile, prev_conv_state, prev_tile_conv
      )

    real_sizes_list.append(real_sizes)
    prev_conv_state_list.append(prev_conv_state)

  real_sizes = jnp.stack(real_sizes_list, axis=0)
  prev_conv_state = jnp.stack(prev_conv_state_list, axis=0)
  if load_recurrent:
    prev_recurrent_state = load_recurrent_states(
        metadata_ref=metadata_ref,
        p_id=p_id,
        recurrent_in_slot_ref=recurrent_in_slot_ref,
        carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
        cfg=cfg,
    )
  else:
    prev_recurrent_state = None

  return real_sizes, prev_conv_state, prev_recurrent_state


def load_activation_as_compact(
    qkv_vreg: jax.Array,
    qkv_vmem_ref,
    b_vmem_ref,
    a_vmem_ref,
    cfgs: config.GDNConfig,
    metadata_ref: memory_ref.MetadataRef | None = None,
    p_id: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Load activations from VMEM as a compact layout."""
  if qkv_vmem_ref.ndim == 3 and qkv_vmem_ref.dtype == jnp.bfloat16:
    assert metadata_ref is not None
    assert p_id is not None
    q_compact, k_compact, v_compact = load_as_qkv_compact(qkv_vreg, cfgs)
    b_compact_raw = load_2d_bf16_as_compact(
        b_vmem_ref, metadata_ref, p_id, cfgs
    )
    a_compact_raw = load_2d_bf16_as_compact(
        a_vmem_ref, metadata_ref, p_id, cfgs
    )
    b_compact = jnp.expand_dims(b_compact_raw, axis=1)
    if cfgs.is_kda:
      a_compact = load_compact_heads(
          a_compact_raw, cfgs.num_v_heads, cfgs.kq_head_dim
      )
    else:
      a_compact = jnp.expand_dims(a_compact_raw, axis=1)
    return q_compact, k_compact, v_compact, b_compact, a_compact

  qkv_vmem_ref[...] = qkv_vreg.astype(qkv_vmem_ref.dtype)
  q_compact, k_compact, v_compact = load_as_qkv_compact(qkv_vmem_ref, cfgs)
  b_compact = jnp.expand_dims(b_vmem_ref[...], axis=1)
  if cfgs.is_kda:
    # KDA's gate is per-channel, so it splits into heads like q/k/v do
    # instead of occupying a single lane per head.
    a_compact = load_compact_heads(
        a_vmem_ref, cfgs.num_v_heads, cfgs.kq_head_dim
    )
  else:
    a_compact = jnp.expand_dims(a_vmem_ref[...], axis=1)
  return q_compact, k_compact, v_compact, b_compact, a_compact


def load_activation_as_large(
    qkv_vreg: jax.Array,
    qkv_vmem_ref,
    b_vmem_ref,
    a_vmem_ref,
    cfgs: config.GDNConfig,
    metadata_ref: memory_ref.MetadataRef | None = None,
    p_id: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Load activations from VMEM as a large layout."""
  if qkv_vmem_ref.ndim == 3 and qkv_vmem_ref.dtype == jnp.bfloat16:
    assert metadata_ref is not None
    assert p_id is not None
    q_compact, k_compact, v_compact = load_as_qkv_compact(qkv_vreg, cfgs)
    q_large = q_compact[:, :, :, 0, :]
    k_large = k_compact[:, :, :, 0, :]
    v_large = v_compact[:, :, :, 0, :]
    b_compact_raw = load_2d_bf16_as_compact(
        b_vmem_ref, metadata_ref, p_id, cfgs
    )
    a_compact_raw = load_2d_bf16_as_compact(
        a_vmem_ref, metadata_ref, p_id, cfgs
    )
    b_large = jnp.expand_dims(b_compact_raw[:, :, 0, :], axis=1)
    if cfgs.is_kda:
      a_large = load_compact_heads(
          a_compact_raw, cfgs.num_v_heads, cfgs.kq_head_dim
      )[:, :, :, 0, :]
    else:
      a_large = jnp.expand_dims(a_compact_raw[:, :, 0, :], axis=1)
    return q_large, k_large, v_large, b_large, a_large

  qkv_vmem_ref[...] = qkv_vreg.astype(qkv_vmem_ref.dtype)

  q_large_list = []
  k_large_list = []
  v_large_list = []
  for idx in range(cfgs.seq_tile_size):
    q_large, k_large, v_large = load_as_qkv_large(qkv_vmem_ref.at[idx], cfgs)
    q_large_list.append(q_large)
    k_large_list.append(k_large)
    v_large_list.append(v_large)

  q_large = jnp.stack(q_large_list, axis=0)
  k_large = jnp.stack(k_large_list, axis=0)
  v_large = jnp.stack(v_large_list, axis=0)
  b_large, a_large = load_ba_as_large(b_vmem_ref, a_vmem_ref, cfgs)

  return q_large, k_large, v_large, b_large, a_large
