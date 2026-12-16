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
"""Fused TC Pallas kernel for PLE post-projection: norms, gate, dilated conv.

Per 64-token tile (`_kernel`):
  1. Start batch 0's pool read, then run `_norm_gate` (norms + gate -> `gated`
     in `out_ref` and f32 `conv_in[carry : carry + tt]`).
  2. Double-buffered loop over request batches (`_PoolDMA`): fixes each
     request's first W conv outputs from its saved window (`_decode_batch` for
     all-decode tiles, `_request` otherwise), writes its new window + 2-token
     n-gram context to `write_block_ids`, and emits mid-chunk checkpoints via
     `_checkpoints`'s ring buffer.
  3. `_sweep`: for decode tiles, runs the SiLU + residual epilogue directly on
     `conv_out`; otherwise runs the dense dilated conv on `conv_in`, patches
     `fixed == 1` rows from `conv_out`, writes `out`, and shifts carry,
     overlapping trailing pool and checkpoint writes before draining them.
"""

import dataclasses
import functools
import math
from typing import Any, Self, cast

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, Shaped  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping

# Uppercase glossary dimension names (T, R, S, D, SD) per tokamax code style.
# pylint: disable=invalid-name


@jaxtyping.jaxtyped
def ple_gate_conv_pallas(
    key_raw: Float[Array, "T SD"],
    value: Float[Array, "T D"],
    hidden_states: Float[Array, "T SD"],
    input_ids: Int[Array, "T"],
    pool: Shaped[Array, "N *block"],
    block_ids: Int[Array, "R"],
    has_history: Bool[Array, "R"],
    query_start_loc: Int[Array, "R_plus_1"],
    weights: "GateConvWeights",
    *,
    eos_token_id: int,
    num_streams: int = 4,
    conv_dilation: int = 3,
    rms_norm_eps: float = 1e-6,
    tile_tokens: int | None = None,
    pages_per_block: int = 1,
    write_block_ids: Int[Array, "R"] | None = None,
    checkpoint_block_ids: Int[Array, "R"] | Int[Array, "R C"] | None = None,
    checkpoint_offsets: Int[Array, "R"] | Int[Array, "R C"] | None = None,
) -> tuple[Float[Array, "T SD"], Shaped[Array, "N *block"]]:
  """Fuses PLE grouped GemmaRMSNorms, signed-sqrt gate, dilated conv, and SiLU.

  Request r reads its previous state from state block `block_ids[r]`
  (`pages_per_block` pool pages: its conv window, then its n-gram context of
  last 2 token ids), using zeros if `has_history[r]` is False, and writes its
  new state to `write_block_ids[r]` (defaults to `block_ids[r]`; skipped where
  negative). If given, `checkpoint_block_ids` and `checkpoint_offsets` (shape
  `[R]` or `[R, C]`) additionally write request r's state after its first
  `checkpoint_offsets[r, c]` tokens to `checkpoint_block_ids[r, c]` (skipped
  where negative), supporting prefix-cache and speculative verify checkpoints.
  `weights` come from `GateConvWeights.prepare`, once at load time.
  """
  pool_shape, pool = pool.shape, _blocks(pool, pages_per_block)
  meta, num_checkpoints = _MetaRef.from_inputs(
      query_start_loc,
      input_ids,
      block_ids,
      has_history,
      write_block_ids=write_block_ids,
      checkpoint_block_ids=checkpoint_block_ids,
      checkpoint_offsets=checkpoint_offsets,
  )
  cfg = _Config.from_inputs(
      key_raw,
      value,
      hidden_states,
      input_ids,
      pool,
      block_ids,
      has_history,
      query_start_loc,
      weights,
      eos_token_id=eos_token_id,
      num_streams=num_streams,
      conv_dilation=conv_dilation,
      rms_norm_eps=rms_norm_eps,
      tile_tokens=tile_tokens,
      num_checkpoints=num_checkpoints,
  )
  # Pin the small weights in VMEM; a BlockSpec alone leaves them in HBM.
  weights = jax.tree.map(
      lambda w: pltpu.with_memory_space_constraint(w, pltpu.VMEM), weights
  )
  # Pin the pool to HBM so XLA does not promote a small pool into VMEM.
  pool = pltpu.with_memory_space_constraint(pool, memory_space=pltpu.HBM)

  def specs(tree, memory_space):
    return jax.tree.map(lambda _: pl.BlockSpec(memory_space=memory_space), tree)

  hbm = pl.BlockSpec(memory_space=pltpu.HBM)
  tile_sd = pl.BlockSpec((cfg.tt, cfg.tile_sd), lambda sg, t: (t, sg))
  tile_d = pl.BlockSpec((cfg.tt, cfg.D), lambda sg, t: (t, 0))
  hidden_out, pool = pl.pallas_call(
      functools.partial(_kernel, cfg=cfg),
      out_shape=(
          jax.ShapeDtypeStruct((cfg.T, cfg.SD), jnp.bfloat16),
          jax.ShapeDtypeStruct(pool.shape, pool.dtype),
      ),
      grid=(cfg.num_sg, cfg.T // cfg.tt),
      in_specs=(
          tile_sd,
          tile_d,
          tile_sd,
          hbm,
          specs(meta, pltpu.SMEM),
          specs(weights, pltpu.VMEM),
      ),
      out_specs=(tile_sd, hbm),
      scratch_shapes=(cast(Any, cfg.scratch_shapes(pool.dtype)),),
      input_output_aliases={3: 1},
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary"),
          vmem_limit_bytes=cfg.vmem_limit,
      ),
      name=f"ple_gate_conv_t{cfg.T}_r{block_ids.shape[0]}_bt{cfg.tt}",
  )(key_raw, value, hidden_states, pool, meta, weights)
  return hidden_out, pool.reshape(pool_shape)


@jaxtyping.jaxtyped
def pool_to_context(
    pool: Shaped[Array, "N *block"],
    block_ids: Int[Array, "R"],
    hc_hidden: int,
    pages_per_block: int = 1,
) -> Int[Array, "R 2"]:
  """Reads each request's saved 2-token n-gram context from the KV pool.

  Row `window_rows` of each state block (`pages_per_block` consecutive pool
  pages) stores `(second_to_last, last)` token ids as i32 in lanes 0 and 1.
  Every `block_ids` entry must be valid (no `-1` sentinels).

  Token ids live as raw int32 bytes inside an fp8 pool. A plain XLA gather
  (even after bitcast) unpacks fp8 through f32, collapsing `-NaN` (0xFF) to
  `+NaN` (0x7F) and corrupting e.g. token 255 -> 127; Pallas DMA preserves the
  raw bytes.
  """
  pool = _blocks(pool, pages_per_block)
  num_reqs, context_row = len(block_ids), _window_rows(pool, hc_hidden)

  def body(ids_ref, pool_ref, out_ref, buf, sem):
    # Stage each request's single context row: [1, 1, 4, lanes] raw bytes.
    @pl.loop(0, num_reqs)
    def _(r):
      src = pool_ref.at[ids_ref[r], pl.ds(context_row, 1)]
      pltpu.make_async_copy(src, buf.at[pl.ds(r, 1)], sem).start()

    pltpu.make_async_copy(buf, buf, sem).wait()  # Waits on all rows' bytes.

    # View each staged row as i32 [1, lanes] (4 fp8 bytes -> 1 i32 per lane).
    @pl.loop(0, num_reqs)
    def _(r):
      words = buf.at[pl.ds(r, 1)].bitcast(jnp.int32)  # [1, 1, 1, lanes]
      out_ref[r] = words[0, 0]

  out = pl.pallas_call(
      body,
      out_shape=jax.ShapeDtypeStruct((num_reqs, 1, pool.shape[-1]), jnp.int32),
      in_specs=[
          pl.BlockSpec(memory_space=pltpu.SMEM),
          pl.BlockSpec(memory_space=pltpu.HBM),
      ],
      scratch_shapes=[
          pltpu.VMEM((num_reqs, *pool.shape[2:]), pool.dtype),
          pltpu.SemaphoreType.DMA,
      ],
  )(block_ids, pool)
  return out[:, 0, :2]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GateConvWeights:
  """Norm and depthwise conv weights, tiled for the kernel (pinned in VMEM)."""

  w_norm_key: Any  # [S, nd, 1, lanes] f32
  w_norm_query: Any  # [S, nd, 1, lanes] f32
  w_norm_conv: Any  # [S, nd, 1, lanes] f32
  w_conv: Any  # [K, nsd, 1, lanes] f32

  @classmethod
  def prepare(
      cls,
      w_norm_key: Float[Array, "S D"],
      w_norm_query: Float[Array, "S D"],
      w_norm_conv: Float[Array, "S D"],
      w_conv: Float[Array, "SD K"],
      *,
      rms_norm_offset: float = 1.0,
  ) -> Self:
    """Tiles checkpoint weights once, at load time."""
    num_streams, d = w_norm_key.shape
    _check(
        w_conv.ndim == 2 and w_conv.shape[0] == num_streams * d,
        f"w_conv must have shape ({num_streams * d}, K), got {w_conv.shape}",
    )
    lanes = pltpu.get_tpu_info().num_lanes
    _check(
        d % lanes == 0,
        f"hidden size {d} must be a multiple of {lanes} lanes",
        NotImplementedError,
    )

    def tiled_norm(w):  # GemmaRMSNorm scales by rms_norm_offset + w.
      return (w.astype(jnp.float32) + rms_norm_offset).reshape(
          num_streams, -1, 1, lanes
      )

    w_conv = w_conv.astype(jnp.float32).T.reshape(w_conv.shape[1], -1, 1, lanes)
    return cls(
        w_norm_key=tiled_norm(w_norm_key),
        w_norm_query=tiled_norm(w_norm_query),
        w_norm_conv=tiled_norm(w_norm_conv),
        w_conv=w_conv,
    )


def _kernel(
    key_ref,
    value_ref,
    hidden_ref,
    pool_ref,
    meta,
    weights,
    out_ref,
    _,  # Aliased pool.
    scratch: "_Scratch",
    *,
    cfg: "_Config",
):
  refs = _Refs(
      **vars(scratch),
      key=key_ref,
      value=value_ref,
      hidden=hidden_ref,
      out=out_ref,
      weights=weights,
  )
  sg = 0 if cfg.num_sg == 1 else pl.program_id(0)
  t = pl.program_id(1)
  has_ctx = None if cfg.num_sg == 1 else (sg == cfg.num_sg - 1)
  s_off = sg * cfg.s_tile
  j_off = sg * cfg.tile_nsd
  row_off = sg * cfg.tile_window_rows
  tile_start = t * cfg.tt
  first, end, is_decode = _tile_requests(meta.qsl, tile_start, cfg.tt)
  # Decode overrides every conv row; non-decode only each request's first W.
  refs.fixed[...] = jnp.full(refs.fixed.shape, jnp.where(is_decode, 1.0, 0.0))

  @pl.when(t == 0)
  def _():
    refs.conv_in[: cfg.carry, :] = jnp.zeros(
        (cfg.carry, cfg.tile_sd), jnp.float32
    )

  # Overlap batch 0's pool read with _norm_gate.
  dma = _PoolDMA(
      pool_ref, refs, meta, cfg, first, end, tile_start, row_off, has_ctx
  )
  dma.start(first, slot=0, write=False)
  for first_row in range(0, cfg.tt, cfg.norm_rows):
    _norm_gate(cfg, refs, first_row, s_off)

  # Double-buffered per-request boundary conv + pool state updates.
  num_batches = pl.cdiv(end - first, cfg.batch)

  def batch_step(b, ckpt_sent):
    slot, base = b & 1, first + b * cfg.batch
    count = jnp.minimum(cfg.batch, end - base)
    dma.start(base + cfg.batch, slot ^ 1, write=False)
    dma.wait(base, slot, write=False)
    dma.wait(base - 2 * cfg.batch, slot, write=True)

    @pl.when(is_decode)
    def _():
      _decode_batch(cfg, refs, meta, slot, base, b, j_off, has_ctx)

    @pl.when(~is_decode)
    def _():
      @pl.loop(0, count)
      def _(i):
        _request(cfg, refs, meta, slot, i, base + i, tile_start, j_off, has_ctx)

    dma.start(base, slot, write=True)
    if cfg.num_checkpoints > 0:
      ckpt_sent = jax.lax.fori_loop(
          0,
          count,
          lambda i, sent: _checkpoints(
              cfg, refs, meta, dma, slot, i, base + i, tile_start, sent, has_ctx
          ),
          ckpt_sent,
      )
    return ckpt_sent

  ckpt_sent = jax.lax.fori_loop(0, num_batches, batch_step, jnp.int32(0))

  # Overlap trailing pool and checkpoint writes with _sweep, then drain.
  _sweep(cfg, refs, is_decode, j_off)
  dma.drain_writes(num_batches)
  if cfg.num_checkpoints > 0:
    dma.drain_checkpoints(ckpt_sent)


def _norm_gate(cfg: "_Config", refs: "_Refs", first_row: int, s_off):
  """Computes gated `out` and normalized `conv_in` for `cfg.norm_rows` rows."""
  num_rows = cfg.norm_rows
  f32, bf16 = jnp.float32, jnp.bfloat16
  rows = slice(first_row, first_row + num_rows)
  dst = slice(cfg.carry + first_row, cfg.carry + first_row + num_rows)
  w = refs.weights

  def inv_rms(sum_sq):
    r = jax.lax.rsqrt(
        jnp.sum(sum_sq, axis=1, keepdims=True) / cfg.D + cfg.rms_norm_eps
    )
    return jnp.broadcast_to(r, (num_rows, cfg.lanes))

  def run_nd(step, init=None):
    # Unroll small D (Flash nd=20) so streams stay in vregs; loop for large D.
    if cfg.nd <= 24:
      acc = init
      for j in range(cfg.nd):
        acc = step(j, acc)
      return acc
    if init is None:

      @pl.loop(0, cfg.nd, unroll=8)
      def _(j):
        step(j, None)

      return None
    return jax.lax.fori_loop(0, cfg.nd, step, init)

  def process_stream(s: int) -> None:
    ws = s_off + s
    col = lambda j: cfg.cols(s * cfg.nd + j)
    z = jnp.zeros((num_rows, cfg.lanes), f32)

    # inv_rms_k = 1 / rms(k), inv_rms_q = 1 / rms(h)
    k_sq, q_sq = run_nd(
        lambda j, acc: (
            acc[0] + refs.key[rows, col(j)].astype(f32) ** 2,
            acc[1] + refs.hidden[rows, col(j)].astype(f32) ** 2,
        ),
        (z, z),
    )
    inv_rms_k, inv_rms_q = inv_rms(k_sq), inv_rms(q_sq)

    # dot = <norm(k), norm(h)>
    def dot_step(j, acc):
      cols = col(j)
      wk = _broadcast_row(w.w_norm_key.at[ws], j, num_rows)
      wq = _broadcast_row(w.w_norm_query.at[ws], j, num_rows)
      k = (refs.key[rows, cols].astype(f32) * inv_rms_k * wk).astype(bf16)
      q = (refs.hidden[rows, cols].astype(f32) * inv_rms_q * wq).astype(bf16)
      return acc + (k * q).astype(f32)

    dot = run_nd(dot_step, z)

    # gate = sigmoid(sign(u) * sqrt(max(|u|, 1e-6))), u = dot / sqrt(D)
    dot_sum = jnp.sum(dot, axis=1, keepdims=True)
    g = _round_bf16(_round_bf16(dot_sum) / jnp.float32(math.sqrt(cfg.D)))
    g = jnp.sqrt(jnp.maximum(jnp.abs(g), 1e-6)) * jnp.sign(g)
    gate = jnp.broadcast_to(
        jax.nn.sigmoid(_round_bf16(g)).astype(bf16), (num_rows, cfg.lanes)
    )

    # y = gate * v (-> out), inv_rms_y = 1 / rms(y)
    def y_step(j, acc):
      cols = col(j)
      gated = (gate * refs.value[rows, cfg.cols(j)]).astype(bf16)
      refs.out[rows, cols] = gated
      return acc + gated.astype(f32) ** 2

    inv_rms_y = inv_rms(run_nd(y_step, z))

    # conv_in = norm(y) = y * inv_rms_y * (rms_norm_offset + w_norm_conv)
    def conv_in_step(j, _):
      cols = col(j)
      wc = _broadcast_row(w.w_norm_conv.at[ws], j, num_rows)
      y = refs.out[rows, cols].astype(f32) * inv_rms_y * wc
      refs.conv_in[dst, cols] = _round_bf16(y)

    run_nd(conv_in_step)

  for s in range(cfg.s_tile):
    process_stream(s)


def _request(
    cfg: "_Config",
    refs: "_Refs",
    meta: "_MetaRef",
    slot,
    i,
    r,
    tile_start,
    j_off,
    has_ctx,
) -> None:
  """Fixes request r's first W conv outputs and builds its new saved window."""
  # Dynamic VMEM loads must start on an 8-sublane-aligned row (`base`), and a
  # bf16 vreg is `frame = 16` rows tall. Since `offset = first_row - base <= 7`
  # and `W = 9`, all W boundary tokens fit in one 16-row frame [base, base+16):
  #
  #   frame rows:  [ ..offset (prev req).. | pos 0 .. pos W-1 (keep) | .. ]
  #                ^base                   ^first_row
  #
  # `keep` masks writes to just `pos 0..W-1` of request r inside this tile.
  frame, window = cfg.frame, cfg.window
  start, end = meta.qsl[r], meta.qsl[r + 1]
  has_boundary = _has_boundary(start, end, tile_start, cfg)
  ends = _ends_here(start, end, tile_start, cfg)
  qlen = end - start
  win_in = _BlockView(refs.win_in.at[slot, i])
  win_out = _BlockView(refs.win_out.at[slot, i])

  # Snap request start down to a legal 8-sublane row; offset is in [0, 7].
  first_row = jnp.where(has_boundary, cfg.carry + start - tile_start, cfg.carry)
  base = cfg.align_down(first_row)
  offset = first_row - base
  pos = cfg.iota(frame) - offset  # Token position within request r.
  tok = start + pos
  keep = has_boundary & (pos >= 0) & (pos < window) & (tok < end)
  keep &= (tok >= tile_start) & (tok < tile_start + cfg.tt)
  # When ~ends, win_out is unused; `start` keeps the scratch load in bounds.
  win_end = jnp.where(ends, end, start)

  sub = cfg.sublanes
  # When the request ends within the lower `sub` rows, `keep[sub:]` is all
  # False, so only the lower `sub` rows need conv outputs.
  lo_only = has_boundary & (offset + qlen <= sub)

  def fix_boundary(*, only_lo: bool) -> None:
    num_rows = sub if only_lo else frame
    row_keep = keep[:sub] if only_lo else keep
    fixed_ref = refs.fixed.at[pl.ds(base, num_rows)]
    fixed_ref[...] = jnp.where(row_keep, 1.0, fixed_ref[...])
    valid_old = _old_mask(meta.has_history[r], cfg)
    plan = _window_plan(win_end, qlen, tile_start, cfg)
    row_pos = pos[:sub] if only_lo else pos
    pos_ge_lags = [row_pos >= lag for lag in cfg.lags]
    from_old_plans = [
        _roll_frame_plan(
            (offset - window + lag) % frame,
            cfg,
            no_swap=(lag == window),
        )
        for lag in cfg.lags
    ]
    lag_masks = [cfg.iota(sub) < (lag % sub) for lag in cfg.lags]

    @pl.loop(0, cfg.tile_nsd, unroll=8)
    def _(j):
      cols = cfg.cols(j)
      old = _read_window(win_in, valid_old, j)
      # Load [base - frame, base + num_rows) so shifting down by `lag` lines up
      # conv_in[row - lag] with `cur`.
      src = refs.conv_in[pl.ds(base - frame, frame + num_rows), cols]
      chunks = tuple(
          src[k * sub : (k + 1) * sub] for k in range(2 + num_rows // sub)
      )
      cur = chunks[2] if only_lo else src[frame:]

      # Per lag: take conv_in[row - lag] once inside this request (pos >= lag),
      # else old[window + pos - lag] rolled to line up with `pos`.
      history = []
      for lag, ge, rplan, lmask in zip(
          cfg.lags, pos_ge_lags, from_old_plans, lag_masks
      ):
        in_chunk = _shift_chunks(chunks, lag, lmask, sub, lo_only=only_lo)
        from_old = _roll_frame(old, rplan, sub, lo_only=only_lo)
        history.append(jnp.where(ge, in_chunk, from_old))

      taps = _conv_taps(refs.weights.w_conv, j_off + j, num_rows, cfg)
      conv = _conv(cur, history, taps)
      dst = refs.conv_out.at[pl.ds(base, num_rows), cols]
      dst[...] = jnp.where(row_keep, conv, dst[...])
      new = _build_window(refs.conv_in, cols, old, plan, cfg)
      win_out.write_tile(j, new.astype(jnp.bfloat16))

  @pl.when(lo_only)
  def _():
    fix_boundary(only_lo=True)

  @pl.when(has_boundary & ~lo_only)
  def _():
    fix_boundary(only_lo=False)

  @pl.when(~has_boundary & ends)
  def _():
    valid_old = _old_mask(meta.has_history[r], cfg)
    plan = _window_plan(win_end, qlen, tile_start, cfg)
    _write_windows(cfg, refs, win_in, valid_old, (win_out,), (plan,))

  _update_context(
      meta,
      win_in,
      win_out,
      r,
      end,
      cfg,
      when=ends if has_ctx is None else (ends & has_ctx),
  )


def _checkpoints(
    cfg: "_Config",
    refs: "_Refs",
    meta: "_MetaRef",
    dma: "_PoolDMA",
    slot,
    i,
    r,
    tile_start,
    sent,
    has_ctx,
):
  """Writes request r's mid-chunk checkpoints via `_PoolDMA`'s ring buffer."""
  win_in = _BlockView(refs.win_in.at[slot, i])
  valid_old = _old_mask(meta.has_history[r], cfg)
  start = meta.qsl[r]

  def emit(takens, plans, blocks, s):
    bufs = [dma.acquire_checkpoint(s + c) for c in range(len(plans))]
    dsts = tuple(_BlockView(refs.win_checkpoint.at[b]) for b in bufs)
    _write_windows(cfg, refs, win_in, valid_old, dsts, plans)
    for buf, dst, taken, block in zip(bufs, dsts, takens, blocks):
      _update_context(meta, win_in, dst, r, start + taken, cfg, when=has_ctx)
      dma.start_checkpoint(buf, block)

  def run_slot(c, s):
    mid, _ = _checkpoint_flags(meta, r, c, tile_start, cfg)

    @pl.when(mid)
    def _():
      taken = meta.checkpoint_offsets[r, c]
      plan = _window_plan(start + taken, taken, tile_start, cfg)
      emit((taken,), (plan,), (meta.checkpoint_block_ids[r, c],), s)

    return s + mid.astype(jnp.int32)

  def run_all_slots(s):
    return jax.lax.fori_loop(0, cfg.num_checkpoints, run_slot, s)

  # Speculative verify (MTP K > 0) fires slots 0..C-2 on one shared conv_in
  # base; fuse them into one nsd pass so win_in and conv_in are read once.
  # With C <= batch, m = C - 1 < 2 * batch so all m ring slots are distinct.
  if 2 <= cfg.num_checkpoints <= cfg.batch:
    m = cfg.num_checkpoints - 1
    mids = [
        _checkpoint_flags(meta, r, c, tile_start, cfg)[0]
        for c in range(cfg.num_checkpoints)
    ]
    takens = [meta.checkpoint_offsets[r, c] for c in range(m)]
    plans = tuple(_window_plan(start + t, t, tile_start, cfg) for t in takens)
    fused = ~mids[m]
    for c in range(m):
      fused = fused & mids[c] & (plans[c].base == plans[0].base)

    def run_fused(s):
      blocks = [meta.checkpoint_block_ids[r, c] for c in range(m)]
      emit(takens, plans, blocks, s)
      return s + jnp.int32(m)

    return jax.lax.cond(fused, run_fused, run_all_slots, sent)

  return run_all_slots(sent)


def _decode_batch(
    cfg: "_Config",
    refs: "_Refs",
    meta: "_MetaRef",
    slot,
    base,
    b,
    j_off,
    has_ctx,
) -> None:
  """One single-token request per sublane: strided loads gather window taps."""
  frame, window, batch = cfg.frame, cfg.window, cfg.batch
  rows = pl.ds(pl.multiple_of(cfg.carry + b * batch, batch), batch)
  frame_row = cfg.iota(frame)
  is_last = frame_row == window - 1
  keep_shifted = frame_row < window - 1
  valid_olds = [
      (frame_row < window) & (meta.has_history[base + i] != 0)
      for i in range(batch)
  ]
  win_ins = [_BlockView(refs.win_in.at[slot, i]) for i in range(batch)]
  win_outs = [_BlockView(refs.win_out.at[slot, i]) for i in range(batch)]

  @pl.loop(0, cfg.tile_nsd, unroll=8)
  def _(j):
    cols = cfg.cols(j)
    for i in range(batch):
      old = _read_window(win_ins[i], valid_olds[i], j)
      refs.stage[frame * i : frame * (i + 1), :] = old
    x = refs.conv_in[rows, cols]
    history = [
        refs.stage[pl.ds(window - lag, batch, stride=frame), :]
        for lag in cfg.lags
    ]
    taps = _conv_taps(refs.weights.w_conv, j_off + j, batch, cfg)
    refs.conv_out[rows, cols] = _conv(x, history, taps)
    for i in range(batch):
      shifted = refs.stage[
          frame * i + 1 : frame * (i + 1) + 1, :
      ]  # Drop the oldest.
      token = jnp.broadcast_to(x[i : i + 1], (frame, cfg.lanes))
      new = jnp.where(is_last, token, 0.0)
      new = jnp.where(keep_shifted, shifted, new)
      win_outs[i].write_tile(j, new.astype(jnp.bfloat16))

  def update_all_ctx():
    for i in range(batch):
      _update_context(
          meta,
          win_ins[i],
          win_outs[i],
          base + i,
          meta.qsl[base + i + 1],
          cfg,
          taken_one=True,
      )

  _when(has_ctx, update_all_ctx)


def _sweep(cfg: "_Config", refs: "_Refs", is_decode: jax.Array, j_off) -> None:
  """Per column block: conv, SiLU residual epilogue, and next-tile carry."""
  frame, carry = cfg.frame, cfg.carry

  def write_epilogue(first_row: int, cols, conv) -> None:
    end = first_row + frame
    silu = _round_bf16(jax.nn.silu(conv))
    gated = _round_bf16(
        refs.out[first_row:end, cols].astype(jnp.float32) + silu
    )
    hidden = refs.hidden[first_row:end, cols].astype(jnp.float32)
    refs.out[first_row:end, cols] = (hidden + gated).astype(jnp.bfloat16)

  @pl.when(is_decode)
  def _():
    # Every decode row already has its final conv output in `conv_out`, and no
    # 1-token request crosses into the next tile so carry is unused.
    @pl.loop(0, cfg.tile_nsd, unroll=8)
    def _(j):
      cols = cfg.cols(j)
      for first_row in range(0, cfg.tt, frame):
        c0 = carry + first_row
        write_epilogue(first_row, cols, refs.conv_out[c0 : c0 + frame, cols])

  @pl.when(~is_decode)
  def _():
    @pl.loop(0, cfg.tile_nsd, unroll=8)
    def _(j):
      cols = cfg.cols(j)
      taps = _conv_taps(refs.weights.w_conv, j_off + j, frame, cfg)
      prev = refs.conv_in[carry - frame : carry, cols]
      pair = None
      for first_row in range(0, cfg.tt, frame):
        c0, c1 = carry + first_row, carry + first_row + frame
        cur = refs.conv_in[c0:c1, cols]
        pair = jnp.concatenate([prev, cur], axis=0)
        history = [pltpu.roll(pair, lag, axis=0)[frame:] for lag in cfg.lags]
        conv = _conv(cur, history, taps)
        conv = jnp.where(
            refs.fixed[c0:c1, :] != 0, refs.conv_out[c0:c1, cols], conv
        )
        write_epilogue(first_row, cols, conv)
        prev = cur
      assert pair is not None
      refs.conv_in[:carry, cols] = pair[2 * frame - carry :]


def _round_bf16(x):
  return x.astype(jnp.bfloat16).astype(jnp.float32)


def _conv(x, history, taps):
  """bf16(sum_k tap_k * w_k), oldest tap first, x last: vLLM's order."""
  acc = history[0] * taps[0]
  for h, w in zip([*history[1:], x], taps[1:]):
    acc = acc + h * w
  return _round_bf16(acc)


def _conv_taps(w_conv, block, num_rows: int, cfg: "_Config"):
  return [
      _broadcast_row(w_conv.at[k], block, num_rows) for k in range(cfg.taps)
  ]


def _broadcast_row(ref, block, num_rows: int) -> jax.Array:
  """f32 row `block` of a `[blocks, 1, lanes]` ref on `num_rows` rows."""
  sublanes = pltpu.get_tpu_info().num_sublanes
  row = ref[block, pl.ds(0, sublanes, stride=0), :]
  return jnp.concatenate([row] * (num_rows // sublanes), axis=0)


def _tile_requests(qsl, tile_start, tile_tokens: int):
  """Returns `(first, end, is_decode)` for requests overlapping this tile.

  `[first, end)` slices non-empty requests overlapping `[tile_start,
  tile_start + tile_tokens)`. `is_decode` is True iff the tile is exactly
  `tile_tokens` 1-token requests with no empty requests between them.

  Example (`qsl = [0, 0, 5, 70, 128]`, `tile_tokens = 64`):
    tile `[0, 64)` -> `(1, 3, False)` (r1, r2; empty r0 skipped)
    tile `[64, 128)` -> `(2, 4, False)` (r2, r3)
  """
  tile_end = tile_start + tile_tokens

  def step(r, counts):
    before, not_after, single = counts
    start, end = qsl[r], qsl[r + 1]
    is_single = (end - start == 1) & (start >= tile_start) & (start < tile_end)
    return (
        before + (end <= tile_start).astype(jnp.int32),
        not_after + (start < tile_end).astype(jnp.int32),
        single + is_single.astype(jnp.int32),
    )

  zero = jnp.int32(0)
  num_reqs = qsl.shape[0] - 1
  first, end, single = jax.lax.fori_loop(0, num_reqs, step, (zero, zero, zero))
  # Empty requests in the tile would break decode's one-request-per-row map.
  return first, end, (single == tile_tokens) & (end - first == tile_tokens)


def _has_boundary(s, e, tile_start, cfg: "_Config"):
  return (e > s) & (s + cfg.window > tile_start) & (s < tile_start + cfg.tt)


def _ends_here(s, e, tile_start, cfg: "_Config"):
  return (e > s) & (e > tile_start) & (e <= tile_start + cfg.tt)


def _checkpoint_here(s, e, off, tile_start, cfg: "_Config"):
  """Whether request r's checkpoint at `off` is owned by this tile."""
  # A checkpoint at `at = s + off` normally runs on the tile containing `at`. If
  # the request starts within `W - 1` tokens of `tile_end` and continues into
  # the next tile, the next tile still reads `block_ids[r]` from HBM; deferring
  # checkpoints with `at <= tile_end` to the next tile prevents overwriting a
  # block (e.g. `checkpoint_block_ids[r, 0] == block_ids[r]` under MTP) before
  # the next tile reads it. `conv_in`'s carry holds all tokens back to `s`.
  at = s + off
  tile_end = tile_start + cfg.tt
  defer_out = (e > tile_end) & (s + cfg.window > tile_end)
  inherited = (s < tile_start) & (s + cfg.window > tile_start)
  in_tile = jnp.where(
      off > 0,
      (at > tile_start) & (at <= tile_end),
      (s >= tile_start) & (s < tile_end),
  )
  from_prev = (at <= tile_start) & inherited
  return (in_tile | from_prev) & ~defer_out


def _checkpoint_flags(meta, r, c, tile_start, cfg: "_Config"):
  """(mid, at_end): whether r checkpoints slot c mid-chunk or at chunk end."""
  s, e = meta.qsl[r], meta.qsl[r + 1]
  off = meta.checkpoint_offsets[r, c]
  here = _checkpoint_here(s, e, off, tile_start, cfg)
  active = (meta.checkpoint_block_ids[r, c] >= 0) & (e > s) & here
  mid = active & (off < e - s)
  return mid, active & ~mid


def _needs_read(meta, r, tile_start, cfg: "_Config"):
  """Whether tile `tile_start` needs request r's saved state from HBM."""
  s, e = meta.qsl[r], meta.qsl[r + 1]
  need = _has_boundary(s, e, tile_start, cfg) | (
      _ends_here(s, e, tile_start, cfg) & (e - s < cfg.window)
  )
  if cfg.num_checkpoints > 0:

    def check_slot(c, acc):
      mid, _ = _checkpoint_flags(meta, r, c, tile_start, cfg)
      return acc | (mid & (meta.checkpoint_offsets[r, c] < cfg.window))

    need = jax.lax.fori_loop(0, cfg.num_checkpoints, check_slot, need)
  return (meta.has_history[r] != 0) & need


@dataclasses.dataclass(frozen=True)
class _PoolDMA:
  """Double-buffered pool <-> VMEM async DMAs for one tile's request range."""

  pool_ref: Any
  refs: "_Refs"
  meta: "_MetaRef"
  cfg: "_Config"
  first: Any
  end: Any
  tile_start: Any
  row_off: Any = 0
  has_ctx: Any = None

  def _num_rows(self):
    full = self.cfg.tile_window_rows + 1
    if self.has_ctx is None:
      return full
    return jnp.where(self.has_ctx, full, self.cfg.tile_window_rows)

  def _count(self, base):
    ok = (base >= self.first) & (base < self.end)
    return jnp.where(ok, jnp.minimum(self.cfg.batch, self.end - base), 0)

  def _sem(self, slot, write: bool):
    return (self.refs.out_sems if write else self.refs.in_sems).at[slot]

  def _primary_pred(self, r, *, write: bool):
    meta, tile_start, cfg = self.meta, self.tile_start, self.cfg
    if not write:
      return _needs_read(meta, r, tile_start, cfg)
    return _ends_here(meta.qsl[r], meta.qsl[r + 1], tile_start, cfg) & (
        meta.write_block_ids[r] >= 0
    )

  def start(self, base, slot, *, write: bool):
    count, sem = self._count(base), self._sem(slot, write)
    vmem = self.refs.win_out if write else self.refs.win_in
    primary_ids = self.meta.write_block_ids if write else self.meta.block_ids
    num_rows = self._num_rows()

    def copy_one(i, active, block):
      n = jnp.where(active, 1, 0)  # Zero-size copies are no-ops.
      block = jnp.where(n > 0, block, 0)
      pool = self.pool_ref.at[pl.ds(block, n), pl.ds(self.row_off, num_rows)]
      local = vmem.at[slot, pl.ds(i, n), pl.ds(0, num_rows)]
      src, dst = (local, pool) if write else (pool, local)
      pltpu.make_async_copy(src, dst, sem).start()

    @pl.loop(0, count)
    def _(i):
      r = base + i
      copy_one(i, self._primary_pred(r, write=write), primary_ids[r])
      if write and self.cfg.num_checkpoints > 0:

        @pl.loop(0, self.cfg.num_checkpoints)
        def _(c):
          _, at_end = _checkpoint_flags(
              self.meta, r, c, self.tile_start, self.cfg
          )
          copy_one(i, at_end, self.meta.checkpoint_block_ids[r, c])

  def wait(self, base, slot, *, write: bool):
    def add_row(i, acc):
      r = base + i
      acc += self._primary_pred(r, write=write).astype(jnp.int32)
      if write and self.cfg.num_checkpoints > 0:

        def add_ckpt(c, sub):
          _, at_end = _checkpoint_flags(
              self.meta, r, c, self.tile_start, self.cfg
          )
          return sub + at_end.astype(jnp.int32)

        acc = jax.lax.fori_loop(0, self.cfg.num_checkpoints, add_ckpt, acc)
      return acc

    # DMA semaphores count bytes. Wait in one call when `n <= batch` (always
    # true without checkpoints), and chunk by `batch` when C > 1 can exceed it.
    n = jax.lax.fori_loop(0, self._count(base), add_row, jnp.int32(0))
    vmem = self.refs.win_out if write else self.refs.win_in
    sem, num_rows = self._sem(slot, write), self._num_rows()

    def wait_n(k):
      chunk = vmem.at[slot, pl.ds(0, k), pl.ds(0, num_rows)]
      pltpu.make_async_copy(chunk, chunk, sem).wait()

    if not write or self.cfg.num_checkpoints == 0:
      wait_n(n)
      return

    batch = self.cfg.batch

    def wait_chunk(rem):
      k = jnp.minimum(rem, batch)
      wait_n(k)
      return rem - k

    jax.lax.while_loop(lambda rem: rem > 0, wait_chunk, n)

  def drain_writes(self, num_batches):
    """Waits for the last 1-2 batches' writes (0-byte no-ops when absent)."""
    for k in (1, 2):
      b = num_batches - k
      self.wait(self.first + b * self.cfg.batch, b & 1, write=True)

  def _wait_checkpoint(self, buf):
    one = self.refs.win_checkpoint.at[pl.ds(buf, 1), pl.ds(0, self._num_rows())]
    pltpu.make_async_copy(one, one, self.refs.ckpt_sems.at[buf]).wait()

  def acquire_checkpoint(self, sent):
    """Returns ring buffer index after waiting if that slot is in flight."""
    ring = 2 * self.cfg.batch
    buf = sent & (ring - 1)

    @pl.when(sent >= ring)
    def _():
      self._wait_checkpoint(buf)

    return buf

  def start_checkpoint(self, buf, block):
    """Starts an async write of `win_checkpoint[buf]` to `pool[block]`."""
    num_rows = self._num_rows()
    src = self.refs.win_checkpoint.at[pl.ds(buf, 1), pl.ds(0, num_rows)]
    dst = self.pool_ref.at[pl.ds(block, 1), pl.ds(self.row_off, num_rows)]
    pltpu.make_async_copy(src, dst, self.refs.ckpt_sems.at[buf]).start()

  def drain_checkpoints(self, sent):
    """Waits for all in-flight mid-chunk checkpoint writes in the ring."""
    ring = 2 * self.cfg.batch
    in_flight = jnp.minimum(sent, ring)

    @pl.loop(0, in_flight)
    def _(k):
      self._wait_checkpoint((sent - 1 - k) & (ring - 1))


@dataclasses.dataclass(frozen=True)
class _BlockView:
  """Byte-level view of one request's VMEM pool block `[window_rows + 1, *row]`.

  Rows `0..window_rows - 1` hold the conv window: viewed as u32 rows of lanes,
  column block c is the `(sublanes, lanes)` u32 tile at `[c * sublanes, ...)`,
  i.e. one bf16 `[frame, lanes]` vreg whose first W rows are the window. The
  last row (`window_rows`) holds the 2-token n-gram context in lanes 0 and 1
  (i32). Only DMAs and bitcasts touch the block, so every bit survives
  regardless of pool dtype.
  """

  ref: Any

  def _tile(self, block_or_cols):
    info = pltpu.get_tpu_info()
    sublanes, lanes = info.num_sublanes, info.num_lanes
    if isinstance(block_or_cols, pl.Slice):
      block = block_or_cols.start // block_or_cols.size
      lanes = block_or_cols.size
    else:
      block = block_or_cols
    flat = self.ref.bitcast(jnp.uint32).reshape(-1, lanes)
    first = pl.multiple_of(block * sublanes, sublanes)
    return flat.at[pl.ds(first, sublanes)]

  def read_tile(self, block_or_cols) -> jax.Array:
    """bf16 `[frame, lanes]` for column block `block_or_cols`."""
    return pltpu.bitcast(self._tile(block_or_cols)[...], jnp.bfloat16)

  def write_tile(self, block_or_cols, value: jax.Array) -> None:
    """Stores bf16 `[<= frame, lanes]` into column block (zero-padded)."""
    tile = self._tile(block_or_cols)
    rows = 2 * tile.shape[0]
    if value.shape[0] < rows:
      pad = jnp.zeros((rows - value.shape[0], value.shape[1]), value.dtype)
      value = jnp.concatenate([value, pad])
    tile[...] = pltpu.bitcast(value, jnp.uint32)

  def read_context(self) -> jax.Array:
    """i32 `[1, lanes]` context row (lanes 0, 1 = last 2 token ids)."""
    return self.ref.bitcast(jnp.int32).at[self.ref.shape[0] - 1, 0][...]

  def write_context(self, first, last) -> None:
    ctx = self.ref.bitcast(jnp.int32).at[self.ref.shape[0] - 1, 0]
    lane = jax.lax.broadcasted_iota(jnp.int32, (1, ctx.shape[1]), 1)
    ctx[...] = jnp.where(lane == 0, first, jnp.where(lane == 1, last, 0))


def _old_mask(has_history, cfg: "_Config"):
  """Boolean `[frame, lanes]` mask of valid rows in a saved conv window."""
  return (cfg.iota(cfg.frame) < cfg.window) & (has_history != 0)


def _read_window(win_in: _BlockView, valid_old, block):
  """f32 `[frame, lanes]`: rows < W hold the saved window (0 if fresh)."""
  old = win_in.read_tile(block).astype(jnp.float32)
  return jnp.where(valid_old, old, 0.0)


@dataclasses.dataclass(frozen=True)
class _RollPlan:
  """Loop-invariant sublane shift and masks for rolling a 2-sublane frame."""

  shift: jax.Array  # Scalar in [0, sublanes).
  wrap: jax.Array  # Bool [sublanes, lanes]: rows taking the wrapped half.
  swap: jax.Array | None  # Scalar bool (None if statically < sublanes).


def _roll_frame_plan(
    shift, cfg: "_Config", *, no_swap: bool = False
) -> _RollPlan:
  sub = cfg.sublanes
  s = shift & (sub - 1)
  return _RollPlan(
      shift=s,
      wrap=cfg.iota(sub) < s,
      swap=None if no_swap else (shift >= sub),
  )


def _roll_frame(
    x: jax.Array, plan: _RollPlan, sub: int, *, lo_only: bool = False
) -> jax.Array:
  """Rolls a `[2 * sub, lanes]` frame down by `plan` (or its lower `sub` rows)."""
  lo, hi = x[:sub], x[sub:]
  if plan.swap is None:
    a, b = lo, hi
  else:
    a = jnp.where(plan.swap, hi, lo)
    b = jnp.where(plan.swap, lo, hi)
  ra = pltpu.roll(a, plan.shift, axis=0)
  rb = pltpu.roll(b, plan.shift, axis=0)
  out_lo = jnp.where(plan.wrap, rb, ra)
  if lo_only:
    return out_lo
  return jnp.concatenate([out_lo, jnp.where(plan.wrap, ra, rb)], axis=0)


def _shift_chunks(
    chunks: tuple[jax.Array, ...],
    lag: int,
    mask: jax.Array,
    sub: int,
    *,
    lo_only: bool = False,
) -> jax.Array:
  """Rows `[2*sub - lag : ...]` of `sub`-row chunks using minimum vregs."""
  q, r = divmod(lag, sub)
  if r == 0:
    return (
        chunks[2 - q]
        if lo_only
        else jnp.concatenate([chunks[2 - q], chunks[3 - q]], axis=0)
    )
  p0 = pltpu.roll(chunks[1 - q], r, axis=0)
  p1 = pltpu.roll(chunks[2 - q], r, axis=0)
  out_lo = jnp.where(mask, p0, p1)
  if lo_only:
    return out_lo
  p2 = pltpu.roll(chunks[3 - q], r, axis=0)
  return jnp.concatenate([out_lo, jnp.where(mask, p1, p2)], axis=0)


@dataclasses.dataclass(frozen=True)
class _WindowPlan:
  """Loop-invariant indices and masks for `_build_window` across `nsd` blocks."""

  base: jax.Array
  new_shift: jax.Array
  new_wrap: jax.Array
  kept_shift: jax.Array
  kept_wrap: jax.Array
  keep_old_lo: jax.Array
  keep_old_hi: jax.Array
  keep_win_lo: jax.Array
  keep_win_hi: jax.Array


def _window_plan(end, taken, tile_start, cfg: "_Config") -> _WindowPlan:
  sub = cfg.sublanes
  win_row = cfg.carry + end - tile_start - cfg.window
  base = cfg.align_down(win_row)
  d = win_row - base  # Always in [0, sub).
  row = cfg.iota(sub)
  return _WindowPlan(
      base=base,
      new_shift=(-d) & (sub - 1),
      new_wrap=row < sub - d,
      kept_shift=(-taken) & (sub - 1),
      kept_wrap=row < sub - taken,
      keep_old_lo=row < cfg.window - taken,
      keep_old_hi=taken == 0,
      keep_win_lo=row < cfg.window,
      keep_win_hi=row < cfg.window - sub,
  )


def _roll_lo(
    x: jax.Array, shift: jax.Array, wrap: jax.Array, sub: int
) -> tuple[jax.Array, jax.Array]:
  r_lo = pltpu.roll(x[:sub], shift, axis=0)
  r_hi = pltpu.roll(x[sub:], shift, axis=0)
  return jnp.where(wrap, r_lo, r_hi), r_hi


def _build_window(
    conv_in,
    cols,
    old: jax.Array,
    plan: _WindowPlan,
    cfg: "_Config",
    *,
    raw: jax.Array | None = None,
) -> jax.Array:
  """f32 `[frame, lanes]` window after token `end - 1` (splicing `old` if `taken < W`)."""
  # `_Config` enforces `sub - 1 + window <= frame` (= 2 * sub), so
  # `window <= sub + 1` and `d = win_row - base < sub`; upper rows never wrap
  # into `rn_lo`, and `o_hi` only survives when `taken == 0`.
  sub = cfg.sublanes
  if raw is None:
    raw = conv_in[pl.ds(plan.base, cfg.frame), cols]
  new_lo, rn_hi = _roll_lo(raw, plan.new_shift, plan.new_wrap, sub)
  kept_lo, _ = _roll_lo(old, plan.kept_shift, plan.kept_wrap, sub)

  out_lo = jnp.where(plan.keep_old_lo, kept_lo, new_lo)
  if cfg.window < sub:
    out_lo = jnp.where(plan.keep_win_lo, out_lo, 0.0)
  if cfg.window > sub:
    out_hi = jnp.where(plan.keep_old_hi, old[sub:], rn_hi)
    out_hi = jnp.where(plan.keep_win_hi, out_hi, 0.0)
  else:
    out_hi = jnp.zeros_like(out_lo)
  return jnp.concatenate([out_lo, out_hi], axis=0)


def _write_windows(
    cfg: "_Config",
    refs: "_Refs",
    win_in: _BlockView,
    valid_old: jax.Array,
    win_dsts: tuple[_BlockView, ...],
    plans: tuple[_WindowPlan, ...],
) -> None:
  """Writes 1+ window blocks sharing `plans[0].base` in a single `nsd` pass."""
  base0 = plans[0].base

  @pl.loop(0, cfg.tile_nsd, unroll=8)
  def _(j):
    cols = cfg.cols(j)
    old = _read_window(win_in, valid_old, j)
    raw = refs.conv_in[pl.ds(base0, cfg.frame), cols]
    for dst, plan in zip(win_dsts, plans):
      new = _build_window(refs.conv_in, cols, old, plan, cfg, raw=raw)
      dst.write_tile(j, new.astype(jnp.bfloat16))


def _when(cond, fn) -> None:
  """Runs `fn()` directly if `cond is None`, else guards with `pl.when`."""
  if cond is None:
    fn()
  else:
    pl.when(cond)(fn)


def _update_context(
    meta: "_MetaRef",
    win_in: _BlockView,
    win_out: _BlockView,
    r,
    end,
    cfg: "_Config",
    *,
    taken_one: bool = False,
    when: Any = None,
) -> None:
  """Stores the last 2 token ids before `end` in `win_out`'s context row."""

  def body():
    ids = meta.input_ids

    def prev_context():
      old = jnp.where(
          meta.has_history[r] != 0, win_in.read_context(), cfg.eos_token_id
      )
      return old, pltpu.roll(old, old.shape[1] - 1, axis=1)  # Lane 1 to lane 0.

    if taken_one:
      _, old_last = prev_context()
      win_out.write_context(old_last, ids[jnp.maximum(end - 1, 0)])
      return

    taken = end - meta.qsl[r]

    # Skip the cross-lane XLU roll when both tokens come from input_ids.
    @pl.when(taken >= 2)
    def _():
      win_out.write_context(
          ids[jnp.maximum(end - 2, 0)], ids[jnp.maximum(end - 1, 0)]
      )

    @pl.when(taken < 2)
    def _():
      old, old_last = prev_context()
      first = jnp.where(taken == 1, old_last, old)
      last = jnp.where(taken == 1, ids[jnp.maximum(end - 1, 0)], old)
      win_out.write_context(first, last)

  _when(when, body)


def _blocks(pool: jax.Array, pages_per_block: int) -> jax.Array:
  """One state block per pages_per_block consecutive pool pages."""
  _check(
      pages_per_block > 0 and pool.shape[0] % pages_per_block == 0,
      f"{pages_per_block=} must divide the pool's {pool.shape[0]} pages",
  )
  return pool.reshape(pool.shape[0] // pages_per_block, -1, *pool.shape[2:])


def _window_rows(pool: jax.Array, hc_hidden: int) -> int:
  """Leading block rows holding a window: SD / lanes u32 tiles."""
  sublanes = pltpu.get_tpu_info().num_sublanes
  row_bytes = math.prod(pool.shape[2:]) * pool.dtype.itemsize
  return hc_hidden * sublanes * 4 // row_bytes


@dataclasses.dataclass(frozen=True)
class _Config:
  """Static shapes and tile geometry, from the inputs and the TPU.

  `conv_in` / `conv_out` have `rows = carry + tt + frame` rows:
    `[0:carry]` previous tile, `[carry:carry+tt]` this tile, `[carry+tt:]`
    slack.
  """

  T: int
  D: int
  SD: int
  tt: int  # Tokens per tile.
  lanes: int
  sublanes: int
  s_tile: int  # Streams processed per grid slice.
  tile_window_rows: int  # Pool rows per stream slice.
  vmem_limit: int  # Compiler VMEM budget in bytes.
  taps: int  # Conv kernel width.
  window: int  # Conv history rows: (taps - 1) * dilation.
  lags: tuple[int, ...]  # History tap lags, oldest first.
  carry: int  # conv_in rows kept from the previous tile.
  block: tuple[int, ...]
  eos_token_id: int
  rms_norm_eps: float
  num_checkpoints: int

  @property
  def frame(self) -> int:
    return 2 * self.sublanes

  @property
  def batch(self) -> int:
    return self.sublanes

  @property
  def nd(self) -> int:
    return self.D // self.lanes

  @property
  def tile_sd(self) -> int:
    return self.s_tile * self.D

  @property
  def num_sg(self) -> int:
    return self.SD // self.tile_sd

  @property
  def tile_nsd(self) -> int:
    return self.tile_sd // self.lanes

  @property
  def rows(self) -> int:
    return self.carry + self.tt + self.frame

  @property
  def norm_rows(self) -> int:
    return 2 * self.frame if self.tt % (2 * self.frame) == 0 else self.frame

  @classmethod
  def from_inputs(
      cls,
      key_raw,
      value,
      hidden_states,
      input_ids,
      pool,
      block_ids,
      has_history,
      query_start_loc,
      weights,
      *,
      eos_token_id: int,
      num_streams: int,
      conv_dilation: int,
      rms_norm_eps: float,
      tile_tokens: int | None,
      num_checkpoints: int,
  ) -> Self:
    """Raises ValueError on invalid inputs, NotImplementedError on unsupported."""
    info = pltpu.get_tpu_info()
    lanes, sublanes = info.num_lanes, info.num_sublanes
    frame = 2 * sublanes
    T, SD = key_raw.shape
    D, R = SD // num_streams, block_ids.shape[0]
    taps = weights.w_conv.shape[0]
    window = (taps - 1) * conv_dilation
    tt = math.gcd(T, sublanes**2) if tile_tokens is None else tile_tokens
    _check(
        num_streams > 0 and SD % num_streams == 0,
        f"{SD=} not divisible by {num_streams=}",
    )
    _check(
        taps >= 2 and conv_dilation >= 1,
        f"{taps=} must be >= 2 and {conv_dilation=} >= 1",
    )
    for name, x, want in (
        ("value", value, (T, D)),
        ("input_ids", input_ids, (T,)),
        ("has_history", has_history, (R,)),
        ("query_start_loc", query_start_loc, (R + 1,)),
        ("weights.w_conv", weights.w_conv, (taps, SD // lanes, 1, lanes)),
    ):
      _check(x.shape == want, f"{name} must have shape {want}, got {x.shape}")
    _check(
        tt > 0 and tt % frame == 0 and T % tt == 0,
        f"tile_tokens={tt} must be a multiple of {frame} dividing T={T}",
    )
    dtypes = {x.dtype for x in (key_raw, value, hidden_states)}
    _check(
        dtypes == {jnp.dtype(jnp.bfloat16)},
        f"Only bf16 activations, got {dtypes}",
        NotImplementedError,
    )
    _check(
        D % lanes == 0 and sublanes - 1 + window <= frame,
        f"{D=} must be a multiple of {lanes}, {window=} fit a {frame}-row"
        " frame",
        NotImplementedError,
    )
    block, window_bytes = tuple(pool.shape[1:]), SD * sublanes * 4
    row_bytes = math.prod(block[1:]) * pool.dtype.itemsize
    _check(
        len(block) == 4
        and block[-1] % lanes == 0
        and block[-2] * pool.dtype.itemsize == 4
        and window_bytes % row_bytes == 0
        and window_bytes // row_bytes < block[0],
        f"pool blocks {block} {pool.dtype} must hold a {window_bytes}-byte"
        " window in whole leading rows of 32-bit-packed lanes",
        NotImplementedError,
    )

    carry = pl.cdiv(window - 1, sublanes) * sublanes + frame
    vmem_limit = min(56 * 1024 * 1024, int(info.vmem_capacity_bytes * 0.9))
    valid_s = [
        s
        for s in range(num_streams, 0, -1)
        if num_streams % s == 0 and (s * D * sublanes * 4) % row_bytes == 0
    ]
    tt_cands = [tt]
    if tile_tokens is None:
      cand = tt // 2
      while cand >= frame:
        if cand % frame == 0 and T % cand == 0:
          tt_cands.append(cand)
        cand //= 2
    win_blocks = (6 if num_checkpoints > 0 else 4) * sublanes
    weight_bytes = (3 * SD + taps * SD) * 4
    vmem_budget = int(vmem_limit * 0.75)

    def pick_tiling() -> tuple[int, int]:
      for cand_tt in tt_cands:
        for cand_s in valid_s:
          cand_sd = cand_s * D
          cand_rows = carry + cand_tt + frame
          est = (
              2 * cand_rows * cand_sd * 4
              + win_blocks
              * (cand_sd * sublanes * 4 // row_bytes + 1)
              * row_bytes
              + 2 * cand_tt * (3 * cand_sd + D) * 2
              + (cand_rows + sublanes * frame + sublanes) * lanes * 4
              + weight_bytes
          )
          if est <= vmem_budget:
            return cand_s, cand_tt
      return valid_s[-1], tt_cands[-1]

    s_tile, tt = pick_tiling()
    return cls(
        T=T,
        D=D,
        SD=SD,
        tt=tt,
        lanes=lanes,
        sublanes=sublanes,
        s_tile=s_tile,
        tile_window_rows=s_tile * D * sublanes * 4 // row_bytes,
        vmem_limit=vmem_limit,
        taps=taps,
        window=window,
        lags=tuple(conv_dilation * (taps - 1 - k) for k in range(taps - 1)),
        carry=carry,
        block=block,
        eos_token_id=eos_token_id,
        rms_norm_eps=rms_norm_eps,
        num_checkpoints=num_checkpoints,
    )

  def scratch_shapes(self, pool_dtype) -> "_Scratch":
    """VMEM and DMA semaphore scratch specs for one kernel tile."""
    f32 = jnp.float32
    rows = pltpu.VMEM((self.rows, self.tile_sd), f32)
    windows = pltpu.VMEM(
        (2, self.batch, self.tile_window_rows + 1, *self.block[1:]), pool_dtype
    )
    ckpt_ring = 2 * self.batch
    ckpt_windows = pltpu.VMEM(
        (ckpt_ring, self.tile_window_rows + 1, *self.block[1:]), pool_dtype
    )
    stage = (self.batch * self.frame + self.sublanes, self.lanes)
    has_ckpts = self.num_checkpoints > 0
    return _Scratch(
        conv_in=rows,
        conv_out=rows,
        fixed=pltpu.VMEM((self.rows, self.lanes), f32),
        stage=pltpu.VMEM(stage, f32),
        win_in=windows,
        win_out=windows,
        win_checkpoint=ckpt_windows if has_ckpts else None,
        in_sems=pltpu.SemaphoreType.DMA((2,)),
        out_sems=pltpu.SemaphoreType.DMA((2,)),
        ckpt_sems=pltpu.SemaphoreType.DMA((ckpt_ring,)) if has_ckpts else None,
    )

  def cols(self, block):
    return pl.ds(pl.multiple_of(block * self.lanes, self.lanes), self.lanes)

  def align_down(self, row):
    return pl.multiple_of(row // self.sublanes * self.sublanes, self.sublanes)

  def iota(self, rows):
    return jax.lax.broadcasted_iota(jnp.int32, (rows, self.lanes), 0)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _MetaRef:
  """SMEM-staged request boundaries and pool blocks."""

  qsl: Any  # [R + 1] i32
  input_ids: Any  # [T] i32
  block_ids: Any  # [R] i32 (read blocks)
  write_block_ids: Any  # [R] i32 (primary write blocks, -1 if unused)
  has_history: Any  # [R] i32
  checkpoint_block_ids: Any  # [R, C] i32 (-1 if unused)
  checkpoint_offsets: Any  # [R, C] i32

  @classmethod
  def from_inputs(
      cls,
      query_start_loc,
      input_ids,
      block_ids,
      has_history,
      *,
      write_block_ids,
      checkpoint_block_ids,
      checkpoint_offsets,
  ) -> tuple[Self, int]:
    """Validates and normalizes request metadata to i32 SMEM arrays."""
    num_reqs = block_ids.shape[0]
    if write_block_ids is None:
      write_block_ids = block_ids
    else:
      _check(
          write_block_ids.shape == (num_reqs,),
          f"write_block_ids must have shape ({num_reqs},), got"
          f" {write_block_ids.shape}",
      )
    _check(
        (checkpoint_block_ids is None) == (checkpoint_offsets is None),
        "Pass both checkpoint_block_ids and checkpoint_offsets.",
    )
    if checkpoint_block_ids is None:
      ckpt_ids = jnp.full((num_reqs, 1), -1, jnp.int32)
      ckpt_offsets = jnp.zeros((num_reqs, 1), jnp.int32)
      num_checkpoints = 0
    else:
      assert checkpoint_offsets is not None
      shape = checkpoint_block_ids.shape
      _check(
          shape == checkpoint_offsets.shape,
          "checkpoint_block_ids and checkpoint_offsets must have the same"
          f" shape, got {shape} and {checkpoint_offsets.shape}",
      )
      _check(
          len(shape) in (1, 2)
          and shape[0] == num_reqs
          and (len(shape) == 1 or shape[1] > 0),
          "checkpoint_block_ids must have shape (R,) or (R, C) with C > 0,"
          f" got {shape}",
      )
      ckpt_ids, ckpt_offsets = checkpoint_block_ids, checkpoint_offsets
      if ckpt_ids.ndim == 1:
        ckpt_ids, ckpt_offsets = ckpt_ids[:, None], ckpt_offsets[:, None]
      num_checkpoints = ckpt_ids.shape[1]
    meta = jax.tree.map(
        lambda x: x.astype(jnp.int32),
        cls(
            qsl=query_start_loc,
            input_ids=input_ids,
            block_ids=block_ids,
            write_block_ids=write_block_ids,
            has_history=has_history,
            checkpoint_block_ids=ckpt_ids,
            checkpoint_offsets=ckpt_offsets,
        ),
    )
    return meta, num_checkpoints


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _Scratch:
  conv_in: Any  # [rows, SD] f32: [0:carry]=prev tile, [carry:carry+tt]=tile
  conv_out: Any  # [rows, SD] f32: overrides where fixed == 1
  fixed: Any  # [rows, lanes] f32
  stage: Any  # [batch * frame + sublanes, lanes] f32: decode window staging
  win_in: Any  # [2, batch, window_rows + 1, *block[1:]] pool dtype
  win_out: Any
  win_checkpoint: Any  # [2 * batch, window_rows + 1, *block[1:]] or None
  in_sems: Any
  out_sems: Any
  ckpt_sems: Any


@dataclasses.dataclass(frozen=True)
class _Refs(_Scratch):
  key: Any = None  # [tt, SD] bf16
  value: Any = None  # [tt, D] bf16
  hidden: Any = None  # [tt, SD] bf16
  out: Any = None  # [tt, SD] bf16; holds `gated` until _sweep
  weights: Any = None  # GateConvWeights VMEM


def _check(cond: bool, msg: str, error: type[Exception] = ValueError) -> None:
  if not cond:
    raise error(msg)
