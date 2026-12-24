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

"""Pallas Mosaic TPU wrapper and kernels for fused Conv1D + GDN/KDA."""

# Dimensions.
# B: sequence tile size.
# C: chunk size (tokens per tile).
# D: combined QKV feature dimension.
# D_k: key/query head dimension.
# D_v: value head dimension.
# H_kq: number of key/query heads.
# H_v: number of value heads.
# K_prev: convolution state history rows.
# W: speculative checkpoint window size.

from collections.abc import Callable
import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.causal_conv1d_gated_delta_rule import compute_conv1d
from tokamax._src.ops.causal_conv1d_gated_delta_rule import compute_gdn
from tokamax._src.ops.causal_conv1d_gated_delta_rule import compute_kda
from tokamax._src.ops.causal_conv1d_gated_delta_rule import config
from tokamax._src.ops.causal_conv1d_gated_delta_rule import memory_ref
from tokamax._src.ops.causal_conv1d_gated_delta_rule import metadata
from tokamax._src.ops.causal_conv1d_gated_delta_rule import tiling
from tokamax._src.ops.causal_conv1d_gated_delta_rule import vmem_ldst


def _store_conv_state(
    conv_state: jax.Array,
    conv_state_out_slot_ref,
    carry_conv_scratch_ref,
    is_per_seq: bool,
    is_last_tile: jax.Array | None,
) -> None:
  """Stores updated convolution state to HBM window or inter-tile carry."""
  if is_per_seq:
    assert is_last_tile is not None

    @pl.when(is_last_tile)
    def _():
      conv_state_out_slot_ref[...] = conv_state.astype(
          conv_state_out_slot_ref.dtype
      )

    if carry_conv_scratch_ref is not None:

      @pl.when(~is_last_tile)
      def _():
        carry_conv_scratch_ref[...] = conv_state[:, -1]

    return

  conv_state_out_slot_ref[...] = conv_state.astype(
      conv_state_out_slot_ref.dtype
  )
  if carry_conv_scratch_ref is not None:
    carry_conv_scratch_ref[...] = conv_state[:, -1]


def _read_2d_bf16_row(qkv_slot_ref, row_idx: jax.Array) -> jax.Array:
  """Reads one `[1, D]` fp32 row from `[1, vmem_rows, D]` bf16 VMEM ref."""
  sub_align = pltpu.get_tpu_info().num_sublanes * 2
  block_start = (row_idx // sub_align) * sub_align
  in_block = row_idx - block_start
  tile = qkv_slot_ref[0, pl.ds(block_start, sub_align), :].astype(jnp.float32)
  return vmem_ldst.shift_rows_up(tile, in_block)[:1]


def _update_per_seq_conv_state(
    real_size: jax.Array,
    is_first_tile: jax.Array,
    is_last_tile: jax.Array,
    has_initial_state: jax.Array,
    qkv_slot_ref,
    conv_state_in_slot_ref,
    conv_state_out_slot_ref,
    carry_conv_scratch_ref,
    cfg: config.GDNConfig,
    head_pad: jax.Array | None = None,
) -> None:
  """Updates PER_SEQ conv state without materializing [C+K, D]."""
  prev_k = cfg.prev_kernel_size
  if prev_k == 0:
    return
  is_2d_bf16 = qkv_slot_ref.ndim == 3 and qkv_slot_ref.dtype == jnp.bfloat16

  def _read_qkv_row(qkv_idx: jax.Array) -> jax.Array:
    if is_2d_bf16:
      assert head_pad is not None
      return _read_2d_bf16_row(qkv_slot_ref, head_pad + qkv_idx)
    return qkv_slot_ref[0, qkv_idx].astype(jnp.float32)

  def _read_prev_row(prev_idx: jax.Array) -> jax.Array:
    def _from_hbm() -> jax.Array:
      row = conv_state_in_slot_ref[0, 0, prev_idx].astype(jnp.float32)
      return jnp.where(has_initial_state, row, 0)

    if carry_conv_scratch_ref is None:
      return _from_hbm()
    return jax.lax.cond(
        is_first_tile,
        _from_hbm,
        lambda: carry_conv_scratch_ref[0, prev_idx],
    )

  def _partial_chunk() -> jax.Array:
    rows = []
    for k_idx in range(prev_k):
      src = real_size + k_idx
      from_prev = src < prev_k
      prev_idx = jnp.minimum(src, prev_k - 1)
      qkv_idx = jnp.maximum(src - prev_k, 0)
      rows.append(
          jax.lax.cond(
              from_prev,
              functools.partial(_read_prev_row, prev_idx),
              functools.partial(_read_qkv_row, qkv_idx),
          )
      )
    return jnp.stack(rows, axis=0)[None, None, ...]

  def _full_chunk() -> jax.Array:
    if is_2d_bf16:
      assert head_pad is not None
      rows = [
          _read_2d_bf16_row(
              qkv_slot_ref, head_pad + (cfg.chunk_size - prev_k + k_idx)
          )
          for k_idx in range(prev_k)
      ]
      return jnp.stack(rows, axis=0)[None, None, ...]
    return qkv_slot_ref[:, cfg.chunk_size - prev_k : cfg.chunk_size].astype(
        jnp.float32
    )[:, None, ...]

  if cfg.chunk_size >= prev_k:
    new_conv_state = jax.lax.cond(
        real_size == cfg.chunk_size,
        _full_chunk,
        _partial_chunk,
    )
  else:
    new_conv_state = _partial_chunk()

  _store_conv_state(
      new_conv_state,
      conv_state_out_slot_ref,
      carry_conv_scratch_ref,
      is_per_seq=True,
      is_last_tile=is_last_tile,
  )


def _write_out_slot(
    out: jax.Array, out_slot_ref, cfg: config.GDNConfig
) -> None:
  """Writes tile output to either 2D bf16 or 4D VMEM output slot."""
  if out_slot_ref.ndim == 3:
    out_2d = out.reshape(cfg.seq_tile_size, cfg.chunk_size, -1).astype(
        out_slot_ref.dtype
    )
    pad_rows = out_slot_ref.shape[1] - cfg.chunk_size
    if pad_rows > 0:
      out_2d = jnp.pad(out_2d, ((0, 0), (0, pad_rows), (0, 0)))
    out_slot_ref[...] = out_2d
  else:
    out_slot_ref[...] = out.astype(out_slot_ref.dtype)


def _store_recurrent_state(
    new_recurrent_state: jax.Array,
    recurrent_out_slot_ref,
    carry_recurrent_scratch_ref,
    is_per_seq: bool,
    is_last_tile: jax.Array | None,
    cfg: config.GDNConfig,
    head_slice: slice | None = None,
) -> None:
  """Stores updated recurrent state to HBM window or inter-tile carry.

  Args:
    new_recurrent_state: Updated recurrent state array.
    recurrent_out_slot_ref: HBM output slot reference.
    carry_recurrent_scratch_ref: Optional inter-tile VMEM carry scratch; when
      `None`, intermediate tiles skip carry writes.
    is_per_seq: Whether the kernel is running in `PER_SEQ` mode.
    is_last_tile: Boolean scalar array for `PER_SEQ` tiles; `None` in `BATCHED`
      mode.
    cfg: GDN kernel configuration.
    head_slice: Optional value-head slice for head-grouped `PER_SEQ` stores.
      When `None`, writes the full `[seq, window, num_v_heads, ...]` slot.
  """
  out_index = ... if head_slice is None else (0, 0, head_slice)
  carry_index = ... if head_slice is None else (0, head_slice)

  if is_per_seq:
    assert is_last_tile is not None

    @pl.when(is_last_tile)
    def _():
      out_val = (
          new_recurrent_state
          if head_slice is None
          else new_recurrent_state[0, 0]
      )
      recurrent_out_slot_ref[out_index] = pltpu.bitcast(
          out_val.astype(cfg.dtypes.recurrent_state), jnp.uint32
      )

    if carry_recurrent_scratch_ref is not None:

      @pl.when(~is_last_tile)
      def _():
        carry_val = (
            new_recurrent_state[:, -1]
            if head_slice is None
            else new_recurrent_state[0, -1]
        )
        carry_recurrent_scratch_ref[carry_index] = carry_val

    return

  out_val = (
      new_recurrent_state if head_slice is None else new_recurrent_state[0, 0]
  )
  recurrent_out_slot_ref[out_index] = pltpu.bitcast(
      out_val.astype(cfg.dtypes.recurrent_state), jnp.uint32
  )
  if carry_recurrent_scratch_ref is not None:
    carry_val = (
        new_recurrent_state[:, -1]
        if head_slice is None
        else new_recurrent_state[0, -1]
    )
    carry_recurrent_scratch_ref[carry_index] = carry_val


def inner_kernel(
    step: pltpu.PipelineStep,
    # Inputs.
    qkv_slot_ref,  # [B, C, 1, D] f32
    b_slot_ref,  # [B, C, 1, aligned_H_v] f32
    a_slot_ref,  # [B, C, 1, aligned_gate_dim] f32
    conv_state_in_slot_ref,  # [B, 1, K_prev, 1, D] f32
    recurrent_in_slot_ref,  # [B, 1, H_v, D_k // packing, D_v] u32
    # Outputs.
    out_slot_ref,  # [B, C, H_v, D_v] act_out
    conv_state_out_slot_ref,  # [B, W, K_prev, 1, D] f32
    recurrent_out_slot_ref,  # [B, W, H_v, D_k // packing, D_v] u32
    # Scratch.
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref,  # [B, K_prev, 1, D] f32 | None
    carry_recurrent_scratch_ref,  # [B, H_v, D_k, D_v] f32 | None
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array | None = None,
) -> None:
  """Orchestrates computation of Conv1D and GDN for a single tile."""

  if p_id is None:
    p_id = step.index[0]

  tpu_info = pltpu.get_tpu_info()
  num_lanes = tpu_info.num_lanes
  num_sublanes = tpu_info.num_sublanes
  sub_align = num_sublanes * 2
  is_per_seq = cfg.mode == config.GDNMode.PER_SEQ
  is_2d_bf16_ref = qkv_slot_ref.ndim == 3 and qkv_slot_ref.dtype == jnp.bfloat16
  use_2d_prefill_conv = (
      not cfg.use_recurrent
      and (qkv_slot_ref.dtype.itemsize == 4 or is_2d_bf16_ref)
      and tiling.uses_2d_prefill_conv(
          is_decode=not is_per_seq,
          window_size=cfg.window_size,
          chunk_sz=cfg.chunk_size,
          d_k=cfg.kq_head_dim,
          d_v=cfg.v_head_dim,
          is_2d_bf16=is_2d_bf16_ref,
          num_sublanes=num_sublanes,
          num_lanes=num_lanes,
      )
  )
  use_2d_gdn = use_2d_prefill_conv and not cfg.is_kda

  is_first_tile = None
  is_last_tile = None
  has_initial_state = None
  head_pad = None
  if is_per_seq:
    record = metadata_ref.get_record(p_id, 0)
    is_first_tile = record.is_first_tile
    is_last_tile = record.is_last_tile
    has_initial_state = metadata_ref.s_idx_has_initial_state[record.s_idx]
    if is_2d_bf16_ref:
      head_pad = record.r_base % sub_align

  conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
  conv_bias = (
      weights_ref.conv.bias[...].astype(jnp.float32)
      if weights_ref.conv.bias is not None
      else None
  )
  if cfg.is_kda:
    a_log = weights_ref.gdn.a_log[...]
    dt_bias = weights_ref.gdn.dt_bias[...]
  else:
    padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))

  real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
      metadata_ref=metadata_ref,
      p_id=p_id,
      conv_state_in_slot_ref=conv_state_in_slot_ref,
      recurrent_in_slot_ref=recurrent_in_slot_ref,
      carry_conv_scratch_ref=carry_conv_scratch_ref,
      carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
      cfg=cfg,
      load_recurrent=not use_2d_gdn,
  )
  assert prev_conv is not None

  def _conv_silu_strip(
      col_start: int, col_end: int, qkv_strip_2d: jax.Array
  ) -> jax.Array:
    bias_strip = conv_bias[col_start:col_end] if conv_bias is not None else None
    return compute_conv1d.causal_conv1d_2d_silu_strip(
        qkv_strip_2d=qkv_strip_2d,
        prev_conv_strip=prev_conv[0, :, :, col_start:col_end],
        weight_strip=conv_weight[:, :, col_start:col_end],
        bias_strip=bias_strip,
        cfg=cfg,
        roll_fn=pltpu.roll,
    ).astype(jnp.float32 if cfg.is_kda else cfg.dtypes.compute)

  if use_2d_gdn:
    assert is_first_tile is not None
    assert is_last_tile is not None
    assert has_initial_state is not None
    head_tile = tiling.get_head_tile_size(
        n_kq=cfg.num_kq_heads,
        n_v=cfg.num_v_heads,
        act_out_bytes=jnp.dtype(out_slot_ref.dtype).itemsize,
        num_sublanes=num_sublanes,
    )
    num_head_groups = cfg.num_v_heads // head_tile
    is_2d_bf16_out_ref = (
        out_slot_ref.ndim == 3 and out_slot_ref.dtype == jnp.bfloat16
    )
    # 2D bfloat16 output only runs when each sequence chunk starts on a
    # `sub_align`-row memory boundary (16 rows on an 8-sublane chip), so
    # there are no leading padding rows before token 0 (`head_pad == 0`).
    tile_start_is_aligned = is_2d_bf16_ref and is_2d_bf16_out_ref
    b_large, a_large = vmem_ldst.load_ba_as_large(
        b_slot_ref,
        a_slot_ref,
        cfg,
        head_pad=head_pad,
        aligned=True if tile_start_is_aligned else None,
    )
    mask_3d, g_cum_sum_log2, beta_seq = compute_gdn.prepare_chunked_gdn_gates(
        real_sizes=real_sizes,
        b_large=b_large,
        a_large=a_large,
        a_log=a_log,
        dt_bias=dt_bias,
        cfg=cfg,
        roll_fn=pltpu.roll,
        num_sublanes=num_sublanes,
    )
    chunk_masks = compute_gdn.make_chunk_masks(
        cfg.chunk_size, cfg.dtypes.compute
    )

    if is_2d_bf16_ref:
      qkv_flat_ref = None
    else:
      qkv_flat_ref = qkv_slot_ref.at[0].reshape(  # pyrefly: ignore[missing-attribute]
          -1, num_lanes
      )
    lanes_per_col = cfg.dim_size // num_lanes
    kq_lanes_per_head = cfg.kq_head_dim // num_lanes
    v_lanes_per_head = cfg.v_head_dim // num_lanes
    k_lane_offset = cfg.num_kq_heads * kq_lanes_per_head
    v_lane_offset = k_lane_offset * 2
    q_scale = cfg.kq_head_dim**-0.5

    def _load_conv_silu_strip(lane_idx: int, *, aligned: bool) -> jax.Array:
      col_start = lane_idx * num_lanes
      col_end = col_start + num_lanes
      if is_2d_bf16_ref:
        assert head_pad is not None
        strip = vmem_ldst.load_2d_bf16_strip(
            qkv_slot_ref.at[0],
            head_pad,
            cfg.chunk_size,
            col_start,
            col_end,
            aligned=aligned,
        )
      else:
        assert qkv_flat_ref is not None
        strip = qkv_flat_ref[lane_idx::lanes_per_col].astype(jnp.float32)
      return _conv_silu_strip(col_start, col_end, strip)

    def _load_head(
        base_lane: int, lanes_per_head: int, *, aligned: bool
    ) -> jax.Array:
      if lanes_per_head == 1:
        return _load_conv_silu_strip(base_lane, aligned=aligned)
      return jnp.concat(
          [
              _load_conv_silu_strip(base_lane + idx, aligned=aligned)
              for idx in range(lanes_per_head)
          ],
          axis=-1,
      )

    def _load_group_qkv(
        group_idx: int, *, aligned: bool
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      """Loads Q, K, and V for one head group and applies Conv1D + SiLU."""
      v_start = group_idx * head_tile
      v_end = v_start + head_tile
      kq_start = v_start // cfg.v_per_kq_head
      kq_end = v_end // cfg.v_per_kq_head
      q_raw = jnp.stack(
          [
              _load_head(
                  i * kq_lanes_per_head, kq_lanes_per_head, aligned=aligned
              )
              for i in range(kq_start, kq_end)
          ],
          axis=0,
      )
      k_raw = jnp.stack(
          [
              _load_head(
                  k_lane_offset + i * kq_lanes_per_head,
                  kq_lanes_per_head,
                  aligned=aligned,
              )
              for i in range(kq_start, kq_end)
          ],
          axis=0,
      )
      v_raw = jnp.stack(
          [
              _load_head(
                  v_lane_offset + i * v_lanes_per_head,
                  v_lanes_per_head,
                  aligned=aligned,
              )
              for i in range(v_start, v_end)
          ],
          axis=0,
      )
      return q_raw, k_raw, v_raw

    def _load_group_qkv_with_pad_check(
        group_idx: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      """Loads one group's Q/K/V, branching on `head_pad == 0` per load."""
      assert head_pad is not None
      return jax.lax.cond(
          head_pad == 0,
          lambda: _load_group_qkv(group_idx, aligned=True),
          lambda: _load_group_qkv(group_idx, aligned=False),
      )

    # Single-group shapes omit the trailing head slice so Pallas indexes the
    # full state tensor directly instead of slicing along the head axis.
    def _head_slice(group_idx: int) -> slice:
      if num_head_groups == 1:
        return slice(None)
      return slice(group_idx * head_tile, (group_idx + 1) * head_tile)

    def _hbm_state_index(
        group_idx: int,
    ) -> tuple[int, int] | tuple[int, int, slice]:
      return (0, 0) if num_head_groups == 1 else (0, 0, _head_slice(group_idx))

    def _scratch_state_index(group_idx: int) -> int | tuple[int, slice]:
      return 0 if num_head_groups == 1 else (0, _head_slice(group_idx))

    def _load_initial_carry_state() -> None:
      """On tile 0, seeds on-chip carry scratch from HBM one group at a time."""
      assert carry_recurrent_scratch_ref is not None

      @pl.when(is_first_tile)
      def _() -> None:
        # Copying one head group at a time avoids holding every head's float32
        # state in vector registers at once.
        for group_idx in range(num_head_groups):
          carry_recurrent_scratch_ref[_scratch_state_index(group_idx)] = (
              vmem_ldst.load_recurrent_states(
                  metadata_ref=metadata_ref,
                  p_id=p_id,
                  recurrent_in_slot_ref=recurrent_in_slot_ref,
                  carry_recurrent_scratch_ref=None,
                  cfg=cfg,
                  head_slice=_head_slice(group_idx),
              )[0]
          )

    def _flush_final_carry_state() -> None:
      """On the last tile, writes final carried state back to HBM per group."""
      assert carry_recurrent_scratch_ref is not None

      @pl.when(is_last_tile)
      def _() -> None:
        for group_idx in range(num_head_groups):
          carry_state = carry_recurrent_scratch_ref[
              _scratch_state_index(group_idx)
          ]
          recurrent_out_slot_ref[_hbm_state_index(group_idx)] = pltpu.bitcast(
              carry_state.astype(cfg.dtypes.recurrent_state),
              jnp.uint32,
          )

    def _run_head_groups(
        load_group_qkv_fn: Callable[
            [int], tuple[jax.Array, jax.Array, jax.Array]
        ],
    ) -> None:
      """Runs Conv1D+SiLU and chunked GDN math across all value-head groups."""
      for group_idx in range(num_head_groups):
        v_start = group_idx * head_tile
        v_end = v_start + head_tile
        head_slice = _head_slice(group_idx)

        q_raw, k_raw, v_raw = load_group_qkv_fn(group_idx)
        q_group = compute_gdn.l2_norm(jnp.where(mask_3d, q_raw, 0)) * q_scale
        k_group = compute_gdn.l2_norm(jnp.where(mask_3d, k_raw, 0))
        v_group = jnp.where(mask_3d, v_raw, 0)

        if carry_recurrent_scratch_ref is not None:
          state_prev_group = carry_recurrent_scratch_ref[
              _scratch_state_index(group_idx)
          ]
        else:
          state_prev_group = vmem_ldst.load_recurrent_states(
              metadata_ref=metadata_ref,
              p_id=p_id,
              recurrent_in_slot_ref=recurrent_in_slot_ref,
              carry_recurrent_scratch_ref=None,
              cfg=cfg,
              head_slice=head_slice,
          )[0]

        out_group, state_new_group = compute_gdn.chunked_gdn_head_group_compute(
            q_group=q_group,
            k_group=k_group,
            v_group=v_group,
            g_cum_sum_log2_all=g_cum_sum_log2,
            beta_all=beta_seq,
            state_prev_group=state_prev_group,
            head_start=v_start,
            head_end=v_end,
            cfg=cfg,
            chunk_masks=chunk_masks,
            num_sublanes=num_sublanes,
        )
        if is_2d_bf16_out_ref:
          for h_local in range(head_tile):
            col = (v_start + h_local) * cfg.v_head_dim
            out_slot_ref[0, :, col : col + cfg.v_head_dim] = out_group[
                h_local
            ].astype(out_slot_ref.dtype)
        elif num_head_groups == 1:
          out_slot_ref[0] = out_group.swapaxes(0, 1).astype(out_slot_ref.dtype)
        else:
          out_slot_ref[0, :, v_start:v_end, :] = out_group.swapaxes(
              0, 1
          ).astype(out_slot_ref.dtype)

        if carry_recurrent_scratch_ref is not None:
          carry_recurrent_scratch_ref[_scratch_state_index(group_idx)] = (
              state_new_group
          )
        else:
          _store_recurrent_state(
              state_new_group[None, None, ...],
              recurrent_out_slot_ref,
              None,
              is_per_seq=True,
              is_last_tile=is_last_tile,
              cfg=cfg,
              head_slice=None if num_head_groups == 1 else head_slice,
          )

    # 1. Seed the on-chip inter-tile state buffer on tile 0 so boundary tiles
    #    and middle tiles share one compiled copy of GDN math.
    if carry_recurrent_scratch_ref is not None:
      _load_initial_carry_state()

    # 2. Run the head-group compute loop. Unaligned 2D bfloat16 chunks start
    #    with `head_pad` (0..sub_align-1) leading padding rows that must be
    #    shifted off during Q/K/V loads.
    #    - Statically aligned chunks (or non-2D inputs): one fast aligned copy.
    #    - Small 2D bfloat16 shapes (at most one head tile by one hardware lane
    #      width, e.g. 32 heads x 128 tokens): branch outside `_run_head_groups`
    #      so loads overlap with matrix math while both copies fit in
    #      instruction memory.
    #    - Larger 2D bfloat16 shapes (e.g. 64 heads x 128 tokens): branch only
    #      around Q/K/V loads so GDN math compiles once.
    fits_two_copies_in_instruction_mem = (
        cfg.num_v_heads * cfg.chunk_size <= tiling.HEAD_TILE_SIZE * num_lanes
    )
    if not is_2d_bf16_ref or tile_start_is_aligned:
      _run_head_groups(lambda g: _load_group_qkv(g, aligned=True))
    elif fits_two_copies_in_instruction_mem:
      assert head_pad is not None
      jax.lax.cond(
          head_pad == 0,
          lambda: _run_head_groups(lambda g: _load_group_qkv(g, aligned=True)),
          lambda: _run_head_groups(lambda g: _load_group_qkv(g, aligned=False)),
      )
    else:
      _run_head_groups(_load_group_qkv_with_pad_check)

    # 3. Flush final state back to off-chip memory (HBM) on the last tile.
    if carry_recurrent_scratch_ref is not None:
      _flush_final_carry_state()

    _update_per_seq_conv_state(
        real_size=real_sizes[0],
        is_first_tile=is_first_tile,
        is_last_tile=is_last_tile,
        has_initial_state=has_initial_state,
        qkv_slot_ref=qkv_slot_ref,
        conv_state_in_slot_ref=conv_state_in_slot_ref,
        conv_state_out_slot_ref=conv_state_out_slot_ref,
        carry_conv_scratch_ref=carry_conv_scratch_ref,
        cfg=cfg,
        head_pad=head_pad,
    )
    return

  # Step 1: Conv1D + SiLU.
  q_large = None
  k_large = None
  v_large = None
  qkv_out_compact = None
  if use_2d_prefill_conv:
    assert is_first_tile is not None
    assert is_last_tile is not None
    assert has_initial_state is not None

    q_seq, k_seq, v_seq = vmem_ldst.load_as_qkv_large(
        qkv_slot_ref.at[0], cfg, strip_fn=_conv_silu_strip, head_pad=head_pad
    )
    q_large = q_seq[None, ...]
    k_large = k_seq[None, ...]
    v_large = v_seq[None, ...]
    _update_per_seq_conv_state(
        real_size=real_sizes[0],
        is_first_tile=is_first_tile,
        is_last_tile=is_last_tile,
        has_initial_state=has_initial_state,
        qkv_slot_ref=qkv_slot_ref,
        conv_state_in_slot_ref=conv_state_in_slot_ref,
        conv_state_out_slot_ref=conv_state_out_slot_ref,
        carry_conv_scratch_ref=carry_conv_scratch_ref,
        cfg=cfg,
        head_pad=head_pad,
    )

  else:
    if is_2d_bf16_ref:
      qkv_in_compact = vmem_ldst.load_2d_bf16_as_compact(
          qkv_slot_ref, metadata_ref, p_id, cfg
      )
    else:
      qkv_in_compact = qkv_slot_ref[...].astype(jnp.float32)
    qkv_in_compact = jnp.concat([prev_conv, qkv_in_compact], axis=1)
    qkv_out_compact, new_conv_state = compute_conv1d.causal_conv1d(
        real_sizes=real_sizes,
        lhs=qkv_in_compact,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        cfg=cfg,
    )
    _store_conv_state(
        new_conv_state,
        conv_state_out_slot_ref,
        carry_conv_scratch_ref,
        is_per_seq=is_per_seq,
        is_last_tile=is_last_tile,
    )
    qkv_out_compact = jax.nn.silu(qkv_out_compact)
    if cfg.is_kda and cfg.window_size > 1:
      # Preserve the decode kernel's post-SiLU rounding contract for KDA verify.
      qkv_out_compact = qkv_out_compact.astype(cfg.dtypes.act_out).astype(
          jnp.float32
      )

  # Step 2: GDN / KDA.
  if cfg.use_recurrent:
    assert prev_recurrent is not None
    assert qkv_out_compact is not None
    recurrent_fn = (
        compute_kda.recurrent_kda if cfg.is_kda else compute_gdn.recurrent_gdn
    )
    q_compact, k_compact, v_compact, b_compact, a_compact = (
        vmem_ldst.load_activation_as_compact(
            qkv_vreg=qkv_out_compact,
            qkv_vmem_ref=qkv_slot_ref,
            b_vmem_ref=b_slot_ref,
            a_vmem_ref=a_slot_ref,
            cfgs=cfg,
            metadata_ref=metadata_ref,
            p_id=p_id,
        )
    )
    out, new_recurrent_state = recurrent_fn(
        q_compact=q_compact,
        k_compact=k_compact,
        v_compact=v_compact,
        b_compact=b_compact,
        a_compact=a_compact,
        state_prev=prev_recurrent,
        a_log=a_log,
        dt_bias=dt_bias,
        cfg=cfg,
        real_sizes=real_sizes,
    )
    _write_out_slot(out, out_slot_ref, cfg)
    _store_recurrent_state(
        new_recurrent_state,
        recurrent_out_slot_ref,
        carry_recurrent_scratch_ref,
        is_per_seq=is_per_seq,
        is_last_tile=is_last_tile,
        cfg=cfg,
    )
    return

  assert prev_recurrent is not None
  if cfg.is_kda:
    chunked_fn = compute_kda.chunked_kda
  else:
    chunked_fn = functools.partial(
        compute_gdn.chunked_gdn,
        roll_fn=pltpu.roll,
        num_sublanes=num_sublanes,
    )
  if use_2d_prefill_conv:
    assert q_large is not None
    assert k_large is not None
    assert v_large is not None
    b_large, a_large = vmem_ldst.load_ba_as_large(
        b_slot_ref, a_slot_ref, cfg, head_pad=head_pad
    )
  else:
    assert qkv_out_compact is not None
    q_large, k_large, v_large, b_large, a_large = (
        vmem_ldst.load_activation_as_large(
            qkv_vreg=qkv_out_compact,
            qkv_vmem_ref=qkv_slot_ref,
            b_vmem_ref=b_slot_ref,
            a_vmem_ref=a_slot_ref,
            cfgs=cfg,
            metadata_ref=metadata_ref,
            p_id=p_id,
        )
    )

  out, new_recurrent_state = chunked_fn(
      q_large=q_large,
      k_large=k_large,
      v_large=v_large,
      b_large=b_large,
      a_large=a_large,
      state_prev=prev_recurrent,
      a_log=a_log,
      dt_bias=dt_bias,
      cfg=cfg,
      real_sizes=real_sizes,
  )
  _write_out_slot(out, out_slot_ref, cfg)
  _store_recurrent_state(
      new_recurrent_state,
      recurrent_out_slot_ref,
      carry_recurrent_scratch_ref,
      is_per_seq=is_per_seq,
      is_last_tile=is_last_tile,
      cfg=cfg,
  )


def outer_kernel(
    # Inputs.
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref,  # [batch, 1, D] f32   full array, HBM
    b_ref,  # [batch, 1, aligned_H_v] f32   full array, HBM
    a_ref,  # [batch, 1, aligned_gate_dim] f32   full array, HBM
    states_ref,  # pool or (conv, rec)   full array, HBM
    _,  # unused aliased out placeholder
    weights_ref: memory_ref.WeightRefs,
    # Outputs.
    out_ref,  # [batch, H_v, D_v] act_out   full array, HBM
    states_out_ref,  # pool or (conv, rec)   full array, HBM
    # Scratch.
    carry_conv_scratch_ref,  # [B, K_prev, 1, D] f32 | None
    carry_recurrent_scratch_ref,  # [B, H_v, D_k, D_v] f32 | None
    *,
    cfg: config.GDNConfig,
) -> None:
  """Setup memory allocations and emit pipeline for running inner_kernel."""

  (
      qkv_alloc,
      b_alloc,
      a_alloc,
      conv_in_alloc,
      recurrent_in_alloc,
      out_alloc,
      conv_out_alloc,
      recurrent_out_alloc,
  ) = memory_ref.create_allocs(
      metadata_ref=metadata_ref,
      qkv_ref=qkv_ref,
      b_ref=b_ref,
      a_ref=a_ref,
      out_ref=out_ref,
      cfg=cfg,
  )

  num_tiles = metadata_ref.num_tiles[...]

  pipeline_func = pltpu.emit_pipeline(
      body=functools.partial(
          inner_kernel,
          cfg=cfg,
      ),
      grid=(num_tiles,),
      in_specs=(
          qkv_alloc.spec,
          b_alloc.spec,
          a_alloc.spec,
          conv_in_alloc.spec,
          recurrent_in_alloc.spec,
      ),
      out_specs=(
          out_alloc.spec,
          conv_out_alloc.spec,
          recurrent_out_alloc.spec,
      ),
      _explicit_indices=True,
  )

  if isinstance(states_ref, tuple) and isinstance(states_out_ref, tuple):
    conv_state_ref, recurrent_state_ref = states_ref
    conv_state_out_ref, recurrent_state_out_ref = states_out_ref
  else:
    conv_state_ref = recurrent_state_ref = states_ref
    conv_state_out_ref = recurrent_state_out_ref = states_out_ref

  @pl.with_scoped(
      allocations=(
          qkv_alloc,
          b_alloc,
          a_alloc,
          conv_in_alloc,
          recurrent_in_alloc,
          out_alloc,
          conv_out_alloc,
          recurrent_out_alloc,
      ),
  )
  def _run(allocations):
    pipeline_func(
        qkv_ref,
        b_ref,
        a_ref,
        conv_state_ref,
        recurrent_state_ref,
        out_ref,
        conv_state_out_ref,
        recurrent_state_out_ref,
        scratches=(
            metadata_ref,
            weights_ref,
            carry_conv_scratch_ref,
            carry_recurrent_scratch_ref,
        ),
        allocations=allocations,
    )

  _run()


@jax.jit(
    donate_argnames=("states",),
    static_argnames=(
        "n_kq",
        "n_v",
        "d_k",
        "d_v",
        "kernel_size",
        "num_spec_tokens",
        "decode_tile_size",
        "mixed_tile_size",
        "max_mixed_tile_size",
        "zero_initialize_out",
        "compute_precision",
        "recurrent_dtype",
        "conv_dtype",
        "attention_mode",
        "gate_lower_bound",
        "kernel_act_dtype",
        "kernel_conv_weight_dtype",
    ),
)
def fused_conv1d_gdn(
    qkv: jax.Array,  # [batch_size, n_kq * d_k * 2 + n_v * d_v = dim_size]
    b: jax.Array,  # [batch_size, n_v]
    a: jax.Array,  # [batch_size, n_v]; [batch_size, n_v * d_k] for KDA
    states: (
        jax.Array | tuple[jax.Array, jax.Array]
    ),  # [num_blocks, total_granules, 1, num_lanes * packing] or
    # ([num_seqs + 1, kernel_size - 1, dim_size], [num_seqs + 1, nv, dk, dv])
    conv_weight: jax.Array,  # [kernel_size - 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    a_log: jax.Array,  # [n_v]
    dt_bias: jax.Array,  # [n_v] for GDN, [n_v, d_k] for KDA
    query_start_loc: jax.Array,  # [num_seqs + 1]
    state_indices: jax.Array,  # [num_seqs]
    distribution: jax.Array,  # [3]
    seq_lens: jax.Array,  # [num_seqs]
    read_state_indices: jax.Array | None = None,  # [num_seqs]
    read_offsets: jax.Array | None = None,  # [num_seqs]
    ckpt_indices: jax.Array | None = None,  # [num_seqs, num_spec_tokens + 1]
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    gate_lower_bound: float | None = None,
    num_spec_tokens: int = 0,
    zero_initialize_out: bool = True,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    recurrent_dtype: jnp.dtype | None = None,
    conv_dtype: jnp.dtype | None = None,
    kernel_act_dtype: jnp.dtype = jnp.float32.dtype,
    kernel_conv_weight_dtype: jnp.dtype = jnp.float32.dtype,
    decode_tile_size: int | None = None,
    mixed_tile_size: int | None = None,
    max_mixed_tile_size: int | None = None,
) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]:
  """Perform conv1d and gdn in a single fused kernel.

  Args:
    qkv: Mixed query, key, value input tensor of shape [batch_size, dim_size],
      where `dim_size = n_kq * d_k * 2 + n_v * d_v`.
    b: b tensor (for beta) of shape [batch_size, n_v].
    a: a tensor (for g) of shape [batch_size, n_v].
    states: Either a unified state pool tensor of shape [num_blocks,
      total_granules, 1, num_lanes * packing] containing both recurrent and
      convolution states, or a tuple `(conv_state, recurrent_state)` of shape
      `([num_seqs + 1, kernel_size - 1, dim_size], [num_seqs + 1, n_v, d_k,
      d_v])`.
    conv_weight: Convolution weight tensor of shape [kernel_size - 1, dim_size].
    conv_bias: Optional convolution bias tensor of shape [dim_size].
    a_log: a_log tensor of shape [n_v].
    dt_bias: dt_bias tensor of shape [n_v]; [n_v, d_k] under KDA, whose gate is
      per-channel. Kept 2D rather than flattened because the KDA path reshapes
      it to broadcast over (head, channel), and Mosaic rejects that shape cast
      from a flat vector ("infer-vector-layout: unsupported shape cast").
    query_start_loc: Start locations of sequences of shape [num_seqs + 1].
    state_indices: Indices mapping sequences to state cache slots of shape
      [num_seqs]. With speculative decoding these are the *base* slots of
      per-request groups of `num_spec_tokens + 1` consecutive slots.
    distribution: Tensor of shape [3] int32 — [decode_end, prefill_end,
      mixed_end]. With `num_spec_tokens > 0`, the first segment holds
      speculative verify windows of up to `num_spec_tokens + 1` tokens rather
      than 1-token decodes.
    seq_lens: Sequence lengths for each sequence of shape [num_seqs].
    read_state_indices: Optional tensor of shape [num_seqs] mapping sequences to
      the state slot to read initial state from. Equal to `state_indices` when
      prefix caching is off. Mamba prefix caching ("align" mode) resumes from
      the cached state block of the previous block boundary. Defaults to
      `state_indices`.
    read_offsets: Optional [num_seqs] int32 — per-sequence state read offset
      (num_accepted - 1 from the last verify step). Windowed sequences read
      their initial state from `read_state_indices[s] + read_offsets[s]` (or
      `ckpt_indices[s, read_offsets[s]]`) and write one checkpoint per window
      position to `state_indices[s] + t` (or `ckpt_indices[s, t]`). Required
      when `num_spec_tokens > 0`.
    ckpt_indices: Optional [num_seqs, num_spec_tokens + 1] int32 — per-sequence,
      per-checkpoint state slot indices. When None, checkpoints are addressed as
      contiguous offsets from `read_state_indices` / `state_indices`.
    n_kq: Number of key/query heads.
    n_v: Number of value heads.
    d_k: Key/query dimension.
    d_v: Value dimension.
    kernel_size: Convolution kernel size.
    attention_mode: `GDN` for the per-head scalar gate, `KDA` for the
      per-channel one. Selects which compute path runs.
    gate_lower_bound: KDA only, and must be negative. `None` gives the unbounded
      gate `-exp(A_log) * softplus(g + dt_bias)` (Kimi-Linear-48B); a negative
      float gives the bounded `gate_lower_bound * sigmoid(exp(A_log) * (g +
      dt_bias))`. The two are different functions of the same weights, so a
      mismatch with the model's KDA config silently changes the decay.
    num_spec_tokens: Number of speculative draft tokens (0 gives the plain
      1-token-per-sequence decode path).
    zero_initialize_out: Whether to zero-initialize the output buffer before
      executing non-batched sequences.
    compute_precision: Computation precision dtype.
    recurrent_dtype: Recurrent state dtype when `states` is a unified pool.
    conv_dtype: Convolution state dtype when `states` is a unified pool.
    kernel_act_dtype: Dtype qkv, b and a are cast to before the kernel.
    kernel_conv_weight_dtype: Dtype conv_weight and conv_bias are cast to before
      the kernel.
    decode_tile_size: Tile size along sequence dimension for decode sequences.
    mixed_tile_size: Tile size along token/chunk dimension for prefill/mixed
      sequences.

  Returns:
    new_states: Updated unified state pool or `(new_conv_state,
      new_recurrent_state)` tuple.
    out: Fused output tensor.
  """
  is_shared = isinstance(states, jax.Array)
  if is_shared:
    assert conv_dtype is not None
    assert recurrent_dtype is not None
    state_packing = 4 // states.dtype.itemsize
    assert states.shape[-2] == state_packing
  else:
    conv_dtype = states[0].dtype
    recurrent_dtype = states[1].dtype

  if conv_dtype != jnp.float32:
    raise NotImplementedError(f"Unsupported conv_dtype: {conv_dtype}")
  if recurrent_dtype not in (jnp.float32, jnp.bfloat16):
    raise NotImplementedError(f"Unsupported recurrent_dtype: {recurrent_dtype}")

  # TODO: Support bf16
  act_in_dtype = qkv.dtype
  act_out_dtype = qkv.dtype
  assert a.dtype == b.dtype == qkv.dtype == act_in_dtype

  if jnp.dtype(kernel_act_dtype) != jnp.float32:
    raise ValueError(
        "kernel_act_dtype must be float32; got "
        f"{jnp.dtype(kernel_act_dtype).name}."
    )

  # Step 1: Validate inputs.
  is_kda = attention_mode == config.AttentionMode.KDA
  if gate_lower_bound is not None:
    if not is_kda:
      raise ValueError(
          "gate_lower_bound only applies to KDA; got "
          f"attention_mode={attention_mode}."
      )
    # The chunked solve needs every causal exponent g_r - g_t to stay
    # non-positive, which `gate_lower_bound * sigmoid(.)` only satisfies
    # for a negative bound.
    if gate_lower_bound >= 0:
      raise ValueError(
          "gate_lower_bound must be negative (it bounds a log-decay); "
          f"got {gate_lower_bound}. A non-negative bound makes the gate "
          "increase along the chunk, which this kernel does not support."
      )

  num_seqs = state_indices.size
  batch_size, dim = qkv.shape
  assert conv_weight.shape == (dim, 1, kernel_size)
  if conv_bias is not None:
    assert conv_bias.shape == (dim,)
  assert query_start_loc.shape == (num_seqs + 1,)
  assert state_indices.shape == (num_seqs,)
  assert distribution.shape == (3,)
  if num_spec_tokens > 0:
    assert (
        read_offsets is not None
    ), "read_offsets is required when num_spec_tokens > 0"
  if read_offsets is None:
    read_offsets = jnp.zeros((num_seqs,), dtype=jnp.int32)
  assert read_offsets.shape == (num_seqs,)
  read_offsets = read_offsets.astype(jnp.int32)
  if read_state_indices is None:
    read_state_indices = state_indices
  assert read_state_indices.shape == (num_seqs,)
  read_state_indices = read_state_indices.astype(state_indices.dtype)
  if ckpt_indices is not None:
    assert ckpt_indices.shape == (num_seqs, num_spec_tokens + 1)
    ckpt_indices = ckpt_indices.astype(jnp.int32)

  # Step 2: Compute tile sizes and pad/reshape activations.
  tpu_info = pltpu.get_tpu_info()
  num_lanes = tpu_info.num_lanes
  num_sublanes = tpu_info.num_sublanes
  packing = 4 // act_in_dtype.itemsize
  use_2d_bf16 = tiling.can_use_2d_bf16(
      act_in_dtype,
      batch_size,
      dim,
      d_k,
      d_v,
      num_sublanes=num_sublanes,
      num_lanes=num_lanes,
  )
  batch_align = num_sublanes * packing if use_2d_bf16 else packing
  padded_batch_size = pl.cdiv(batch_size, batch_align) * batch_align
  conv_state_dim_size = dim
  window_size = num_spec_tokens + 1
  decode_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)
  mixed_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes()
  decode_tile_size, mixed_tile_size = tiling.get_tile_sizes(
      batch_size=batch_size,
      num_seqs=num_seqs,
      padded_batch_size=padded_batch_size,
      n_kq=n_kq,
      n_v=n_v,
      d_k=d_k,
      d_v=d_v,
      kernel_size=kernel_size,
      conv_state_dim_size=conv_state_dim_size,
      act_out_dtype=act_out_dtype,
      recurrent_state_dtype=recurrent_dtype,
      num_lanes=num_lanes,
      decode_vmem_limit_bytes=decode_vmem_limit_bytes,
      mixed_vmem_limit_bytes=mixed_vmem_limit_bytes,
      window_size=window_size,
      decode_tile_size=decode_tile_size,
      mixed_tile_size=mixed_tile_size,
      attention_mode=attention_mode,
      max_mixed_tile_size=max_mixed_tile_size,
      is_2d_bf16=use_2d_bf16,
      num_sublanes=num_sublanes,
  )
  use_2d_bf16_out = (
      use_2d_bf16
      and act_out_dtype == jnp.bfloat16
      and num_seqs == 1
      and num_spec_tokens == 0
      and mixed_tile_size % (num_sublanes * packing) == 0
  )

  aligned_num_v_heads = tiling.align_to(n_v, num_lanes)

  batch_padding_size = padded_batch_size - batch_size
  num_v_padding_size = aligned_num_v_heads - n_v
  # KDA's gate carries d_k channels per value head, so it pads out to a
  # lane multiple of n_v * d_k rather than of n_v.
  gate_dim = n_v * d_k if is_kda else n_v
  gate_padding_size = tiling.align_to(gate_dim, num_lanes) - gate_dim
  if use_2d_bf16:
    if batch_padding_size > 0:
      qkv = jnp.pad(qkv, ((0, batch_padding_size), (0, 0)))
    if batch_padding_size > 0 or num_v_padding_size > 0:
      b = jnp.pad(b, ((0, batch_padding_size), (0, num_v_padding_size)))
    if batch_padding_size > 0 or gate_padding_size > 0:
      a = jnp.pad(a, ((0, batch_padding_size), (0, gate_padding_size)))
  else:
    qkv = qkv.astype(kernel_act_dtype)
    b = b.astype(kernel_act_dtype)
    a = a.astype(kernel_act_dtype)
    qkv = jnp.pad(qkv, ((0, batch_padding_size), (0, 0)))
    b = jnp.pad(b, ((0, batch_padding_size), (0, num_v_padding_size)))
    a = jnp.pad(a, ((0, batch_padding_size), (0, gate_padding_size)))
    qkv = qkv.reshape(padded_batch_size, 1, -1)
    b = b.reshape(padded_batch_size, 1, -1)
    a = a.reshape(padded_batch_size, 1, -1)

  # Step 3: States and weights pre-processing.
  # To eliminate runtime cost, this logic can be moved into model loading
  conv_state_shape = None
  recurrent_state_shape = None
  if not is_shared:
    conv_state, recurrent_state = states
    conv_state_shape = conv_state.shape
    conv_state = conv_state.reshape(-1, kernel_size - 1, 1, dim)
    if jnp.dtype(recurrent_dtype) == jnp.bfloat16:
      # Pack d_k pairs into a size-2 2nd-minor axis so HBM uses (2, 128) tiling
      # and granule_view's uint32 bitcast lands on a (1, 128) tile.
      recurrent_state_shape = recurrent_state.shape
      recurrent_state = recurrent_state.reshape(-1, n_v * (d_k // 2), 2, d_v)
    states = (conv_state, recurrent_state)
  conv_weight = conv_weight.swapaxes(0, 2).astype(kernel_conv_weight_dtype)
  if conv_bias is not None:
    conv_bias = conv_bias.astype(kernel_conv_weight_dtype)

  # Step 4: Wrap inputs for the kernel.
  conv_weights = memory_ref.ConvWeightsRef(weight=conv_weight, bias=conv_bias)
  gdn_weights = memory_ref.GDNWeightsRef(a_log=a_log, dt_bias=dt_bias)
  weights = memory_ref.WeightRefs(conv=conv_weights, gdn=gdn_weights)

  # Step 5: Create specs.
  smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
  vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
  hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  weights_spec = jax.tree.map(lambda _: vmem_spec, weights)

  def _make_cfg(mode: config.GDNMode) -> tuple[config.GDNConfig, int]:
    if mode == config.GDNMode.PER_SEQ:
      tile_size = mixed_tile_size
      # Prefill / mixed sequences keep a single state checkpoint.
      mode_window_size = 1
      vmem_limit_bytes = mixed_vmem_limit_bytes
    else:
      tile_size = decode_tile_size
      mode_window_size = window_size
      vmem_limit_bytes = decode_vmem_limit_bytes

    return (
        config.GDNConfig(
            mode=mode,
            batch_size=padded_batch_size,
            kernel_size=kernel_size,
            tile_size=tile_size,
            window_size=mode_window_size,
            is_shared=is_shared,
            dim_size=dim,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            attention_mode=attention_mode,
            gate_lower_bound=gate_lower_bound,
            dtypes=config.Dtypes(
                act_in=qkv.dtype,
                act_out=act_out_dtype,
                compute=compute_precision,
                recurrent_state=recurrent_dtype,
                conv_state=conv_dtype,
            ),
        ),
        vmem_limit_bytes,
    )

  # Step 6: Metadata preprocessing. Hoisted outside `call_kernel` /
  # `jax.lax.cond` so XLA can CSE it across layers instead of recomputing it
  # inside conditional branches.
  batched_cfg, batched_vmem_limit = _make_cfg(config.GDNMode.BATCHED)
  per_seq_cfg, per_seq_vmem_limit = _make_cfg(config.GDNMode.PER_SEQ)
  batched_metadata_obj = metadata.compute_batched_seq_metadata(
      cfg=batched_cfg,
      seq_lens=seq_lens,
      query_start_loc=query_start_loc,
      state_indices=state_indices,
      read_offsets=read_offsets,
      end_seq=distribution[0],
      read_indices=read_state_indices,
      ckpt_indices=ckpt_indices,
  )
  per_seq_metadata_obj = metadata.compute_per_seq_metadata(
      cfg=per_seq_cfg,
      seq_lens=seq_lens,
      query_start_loc=query_start_loc,
      state_indices=state_indices,
      start_seq=distribution[0],
      end_seq=distribution[-1],
      read_indices=read_state_indices,
      read_offsets=read_offsets,
      ckpt_indices=ckpt_indices,
  )

  def call_kernel(
      in_states: jax.Array | tuple[jax.Array, jax.Array],
      in_act: jax.Array | None,
      mode: config.GDNMode,
      *,
      use_2d_out: bool = False,
  ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
    if mode == config.GDNMode.PER_SEQ:
      cfg = per_seq_cfg
      metadata_obj = per_seq_metadata_obj
      vmem_limit_bytes = per_seq_vmem_limit
    else:
      cfg = batched_cfg
      metadata_obj = batched_metadata_obj
      vmem_limit_bytes = batched_vmem_limit

    metadata_spec = jax.tree.map(lambda _: smem_spec, metadata_obj)
    states_spec = jax.tree.map(lambda _: hbm_spec, in_states)

    # Step 7: Handle case where write needs to be done in existing out.
    in_out_spec = None
    out_shape = (
        jax.ShapeDtypeStruct((padded_batch_size, n_v * d_v), act_out_dtype)
        if use_2d_out
        else cfg.get_out_shape()
    )
    if is_shared:
      input_output_aliases = {len(metadata_obj) + 3: 1}
      in_act_idx = len(metadata_obj) + 4
    else:
      input_output_aliases = {
          len(metadata_obj) + 3: 1,
          len(metadata_obj) + 4: 2,
      }
      in_act_idx = len(metadata_obj) + 5

    if in_act is None and zero_initialize_out:
      in_act = jnp.zeros_like(out_shape)
    if in_act is not None:
      out_shape = in_act
      in_out_spec = hbm_spec
      input_output_aliases[in_act_idx] = 0

    return pl.pallas_call(
        functools.partial(outer_kernel, cfg=cfg),
        out_shape=(out_shape, in_states),
        in_specs=(
            metadata_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            states_spec,
            in_out_spec,
            weights_spec,
        ),
        out_specs=(hbm_spec, states_spec),
        scratch_shapes=cfg.get_scratch_shape_dict(),
        input_output_aliases=input_output_aliases,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=cfg.get_kernel_name(),
        metadata=(cfg.get_metadata()),  # pyrefly: ignore[bad-argument-type]
    )(
        metadata_obj,
        qkv,
        b,
        a,
        in_states,
        in_act,
        weights,
    )

  if use_2d_bf16_out:
    sub_align = num_sublanes * packing
    use_2d_per_seq = (distribution[2] > distribution[0]) & (
        (query_start_loc[0] % sub_align) == 0
    )

    def _run_per_seq_2d(
        in_states: jax.Array | tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
      return call_kernel(
          in_states, None, config.GDNMode.PER_SEQ, use_2d_out=True
      )

    def _run_3d_as_2d(
        in_states: jax.Array | tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
      act, mid_states = call_kernel(
          in_states, None, config.GDNMode.BATCHED, use_2d_out=False
      )
      act, final_states = call_kernel(
          mid_states, act, config.GDNMode.PER_SEQ, use_2d_out=False
      )
      return act.reshape(padded_batch_size, n_v * d_v), final_states

    out_act, out_states = jax.lax.cond(
        use_2d_per_seq, _run_per_seq_2d, _run_3d_as_2d, states
    )
    out_act = out_act[:batch_size]
  else:
    # Phase 1: The first segment holds verify windows of up to
    # `num_spec_tokens + 1` tokens, or plain 1-token decodes without
    # speculative decoding.
    out_act, out_states = call_kernel(states, None, config.GDNMode.BATCHED)
    # Phase 2: Prefill/mixed pass over sequences
    # [distribution[0], distribution[-1])
    out_act, out_states = call_kernel(
        out_states,
        out_act,
        config.GDNMode.PER_SEQ,
    )
    out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
  if not is_shared:
    assert isinstance(out_states, tuple)
    out_conv_state, out_recurrent_state = out_states
    out_conv_state = out_conv_state.reshape(conv_state_shape)
    if recurrent_state_shape is not None:
      out_recurrent_state = out_recurrent_state.reshape(recurrent_state_shape)
    out_states = (out_conv_state, out_recurrent_state)

  return out_states, out_act
