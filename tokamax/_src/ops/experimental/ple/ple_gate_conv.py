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
     all-decode tiles, `_request` otherwise) and builds its new window + 2-token
     n-gram context.
  3. `_sweep`: dense dilated conv on `conv_in`, patched with `conv_out` where
     `fixed == 1`, then `out = hidden + bf16(gated + SiLU(conv))` and carry
     shift, overlapping the last 1-2 batches' pool writes before draining them.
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
    checkpoint_block_ids: Int[Array, "R"] | None = None,
    checkpoint_offsets: Int[Array, "R"] | None = None,
) -> tuple[Float[Array, "T SD"], Shaped[Array, "N *block"]]:
  """Fuses PLE grouped GemmaRMSNorms, signed-sqrt gate, dilated conv, and SiLU.

  Request r's state lives in state block `block_ids[r]` (`pages_per_block`
  pool pages): its conv window, then its n-gram context (last 2 token ids).
  The kernel reads the window (zeros if `has_history[r]` is False) and writes
  the new window and context back in place. If given, request r also writes
  its state after its first `checkpoint_offsets[r]` tokens to block
  `checkpoint_block_ids[r]` (skipped where negative), for prefix caching.
  `weights` come from `GateConvWeights.prepare`, once at load time.
  """
  pool_shape, pool = pool.shape, _blocks(pool, pages_per_block)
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
      checkpoints=checkpoint_block_ids is not None,
  )
  meta = jax.tree.map(
      lambda x: x.astype(jnp.int32),
      _MetaRef(
          qsl=query_start_loc,
          input_ids=input_ids,
          block_ids=block_ids,
          has_history=has_history,
          checkpoint_block_ids=(
              jnp.full_like(block_ids, -1)
              if checkpoint_block_ids is None
              else checkpoint_block_ids
          ),
          checkpoint_offsets=(
              jnp.zeros_like(block_ids)
              if checkpoint_offsets is None
              else checkpoint_offsets
          ),
      ),
  )
  # Pin the small weights in VMEM; a BlockSpec alone leaves them in HBM.
  weights = jax.tree.map(
      lambda w: pltpu.with_memory_space_constraint(w, pltpu.VMEM), weights
  )
  # Pin the pool to HBM so XLA does not promote a small pool into VMEM.
  pool = pltpu.with_memory_space_constraint(pool, memory_space=pltpu.HBM)

  def tile(width):
    return pl.BlockSpec((cfg.tt, width), lambda t: (t, 0))

  def specs(tree, memory_space):
    return jax.tree.map(lambda _: pl.BlockSpec(memory_space=memory_space), tree)

  hbm = pl.BlockSpec(memory_space=pltpu.HBM)
  hidden_out, pool = pl.pallas_call(
      functools.partial(_kernel, cfg=cfg),
      out_shape=(
          jax.ShapeDtypeStruct((cfg.T, cfg.SD), jnp.bfloat16),
          jax.ShapeDtypeStruct(pool.shape, pool.dtype),
      ),
      grid=(cfg.T // cfg.tt,),
      in_specs=(
          tile(cfg.SD),
          tile(cfg.D),
          tile(cfg.SD),
          hbm,
          specs(meta, pltpu.SMEM),
          specs(weights, pltpu.VMEM),
      ),
      out_specs=(tile(cfg.SD), hbm),
      scratch_shapes=(cast(Any, cfg.scratch_shapes(pool.dtype)),),
      input_output_aliases={3: 1},
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=min(
              56 * 1024 * 1024,
              int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9),
          ),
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

    def tiled_norm(w):  # GemmaRMSNorm scales by 1 + w.
      return (w.astype(jnp.float32) + 1.0).reshape(num_streams, -1, 1, lanes)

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
  t = pl.program_id(0)
  tile_start = t * cfg.tt
  first, end, is_decode = _tile_requests(meta.qsl, tile_start, cfg.tt)
  # Decode overrides every conv row; non-decode only each request's first W.
  refs.fixed[...] = jnp.full(refs.fixed.shape, jnp.where(is_decode, 1.0, 0.0))

  @pl.when(t == 0)
  def _():
    refs.conv_in[pl.ds(0, cfg.carry), :] = jnp.zeros(
        (cfg.carry, cfg.SD), jnp.float32
    )

  # Overlap batch 0's pool read with _norm_gate.
  dma = _PoolDMA(pool_ref, refs, meta, cfg, first, end, tile_start)
  dma.start(first, slot=0, write=False)
  for first_row in range(0, cfg.tt, cfg.norm_rows):
    _norm_gate(cfg, refs, first_row)

  # Double-buffered per-request boundary conv + pool state updates.
  num_batches = pl.cdiv(end - first, cfg.batch)

  @pl.loop(0, num_batches)
  def _(b):
    slot, base = b & 1, first + b * cfg.batch
    dma.start(base + cfg.batch, slot ^ 1, write=False)
    dma.wait(base, slot, write=False)
    dma.wait(base - 2 * cfg.batch, slot, write=True)

    @pl.when(is_decode)
    def _():
      _decode_batch(cfg, refs, meta, slot, base, b, tile_start)

    @pl.when(~is_decode)
    def _():
      @pl.loop(0, jnp.minimum(cfg.batch, end - base))
      def _(i):
        _request(cfg, refs, meta, slot, i, base + i, tile_start)

    dma.start(base, slot, write=True)

  # Overlap the last 1-2 batches' pool writes with _sweep, then drain.
  _sweep(cfg, refs)
  dma.drain_writes(num_batches)


def _norm_gate(cfg: "_Config", refs: "_Refs", first_row: int):
  """Computes gated values (`out`) and normalized `conv_in` for one row chunk.

  Processes `cfg.norm_rows` tokens starting at `first_row`, one stream at a time
  in `cfg.nd` chunks of `cfg.lanes` columns so each stream stays in registers.
  """
  num_rows = cfg.norm_rows
  f32, bf16 = jnp.float32, jnp.bfloat16
  rows = pl.ds(first_row, num_rows)
  dst = pl.ds(cfg.carry + first_row, num_rows)
  w = refs.weights

  def inv_rms(sum_sq):
    r = jax.lax.rsqrt(
        jnp.sum(sum_sq, axis=1, keepdims=True) / cfg.D + cfg.rms_norm_eps
    )
    return jnp.broadcast_to(r, (num_rows, cfg.lanes))

  for s in range(cfg.S):
    # inv_rms_k = 1 / rms(k), inv_rms_q = 1 / rms(h)
    k_sq = jnp.zeros((num_rows, cfg.lanes), f32)
    q_sq = jnp.zeros((num_rows, cfg.lanes), f32)
    for j in range(cfg.nd):
      cols = cfg.cols(s * cfg.nd + j)
      k_sq += refs.key[rows, cols].astype(f32) ** 2
      q_sq += refs.hidden[rows, cols].astype(f32) ** 2
    inv_rms_k, inv_rms_q = inv_rms(k_sq), inv_rms(q_sq)

    # dot = <norm(k), norm(h)>
    dot = jnp.zeros((num_rows, cfg.lanes), f32)
    for j in range(cfg.nd):
      cols = cfg.cols(s * cfg.nd + j)
      wk = _broadcast_row(w.w_norm_key.at[s], j, num_rows)
      wq = _broadcast_row(w.w_norm_query.at[s], j, num_rows)
      k = (refs.key[rows, cols].astype(f32) * inv_rms_k * wk).astype(bf16)
      q = (refs.hidden[rows, cols].astype(f32) * inv_rms_q * wq).astype(bf16)
      dot += (k * q).astype(f32)

    # gate = sigmoid(sign(u) * sqrt(max(|u|, 1e-6))), u = dot / sqrt(D)
    dot_sum = jnp.sum(dot, axis=1, keepdims=True)
    g = _round_bf16(_round_bf16(dot_sum) / jnp.float32(math.sqrt(cfg.D)))
    g = jnp.sqrt(jnp.maximum(jnp.abs(g), 1e-6)) * jnp.sign(g)
    gate = jnp.broadcast_to(
        jax.nn.sigmoid(_round_bf16(g)).astype(bf16), (num_rows, cfg.lanes)
    )

    # y = gate * v (-> out), inv_rms_y = 1 / rms(y)
    y_sq = jnp.zeros((num_rows, cfg.lanes), f32)
    for j in range(cfg.nd):
      cols = cfg.cols(s * cfg.nd + j)
      gated = (gate * refs.value[rows, cfg.cols(j)]).astype(bf16)
      refs.out[rows, cols] = gated
      y_sq += gated.astype(f32) ** 2
    inv_rms_y = inv_rms(y_sq)

    # conv_in = norm(y) = y * inv_rms_y * (1 + w_norm_conv)
    for j in range(cfg.nd):
      cols = cfg.cols(s * cfg.nd + j)
      wc = _broadcast_row(w.w_norm_conv.at[s], j, num_rows)
      y = refs.out[rows, cols].astype(f32) * inv_rms_y * wc
      refs.conv_in[dst, cols] = _round_bf16(y)


def _request(cfg: "_Config", refs: "_Refs", meta, slot, i, r, tile_start):
  """Fixes request r's first W conv outputs and builds its new saved window.

  Dynamic VMEM loads must start on an 8-sublane-aligned row (`base`), and a
  bf16 vreg is `frame = 16` rows tall. Since `offset = first_row - base <= 7`
  and `W = 9`, all W boundary tokens fit in one 16-row frame `[base, base+16)`:

    frame rows:  [ ..offset (prev req).. | pos 0 .. pos W-1 (keep) | .. ]
                 ^base                   ^first_row

  `keep` masks writes to just `pos 0..W-1` of request r inside this tile.
  """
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

  @pl.when(has_boundary | ends)
  def _():
    fixed_ref = refs.fixed.at[pl.ds(base, frame)]
    fixed_ref[...] = jnp.where(keep, 1.0, fixed_ref[...])

    @pl.loop(0, cfg.nsd, unroll=8)
    def _(j):
      cols = cfg.cols(j)
      old = _read_window(win_in, meta.has_history[r], cols, cfg)
      # Load [base - frame, base + frame) so rolling down by `lag` shifts
      # conv_in[row - lag] into the second half (`cur_frame`).
      two_frames = refs.conv_in[pl.ds(base - frame, 2 * frame), cols]
      cur_frame = two_frames[frame:]

      # Per lag: take conv_in[row - lag] once inside this request (pos >= lag),
      # else old[window + pos - lag] rolled to line up with `pos`.
      history = []
      for lag in cfg.lags:
        in_chunk = pltpu.roll(two_frames, lag, axis=0)[frame:]
        from_old = pltpu.roll(old, (offset - window + lag) % frame, axis=0)
        history.append(jnp.where(pos >= lag, in_chunk, from_old))

      taps = _conv_taps(refs.weights.w_conv, j, frame, cfg)
      conv = _conv(cur_frame, history, taps)
      dst = refs.conv_out.at[pl.ds(base, frame), cols]
      dst[...] = jnp.where(keep, conv, dst[...])
      new = _build_window(
          refs.conv_in, tile_start, cols, old, win_end, qlen, cfg
      )
      win_out.write_tile(cols, new.astype(jnp.bfloat16))

  @pl.when(ends)
  def _():
    _update_context(meta, win_in, win_out, r, end, cfg)

  if cfg.checkpoints:
    _checkpoint(cfg, refs, meta, slot, i, r, tile_start)


def _checkpoint(cfg: "_Config", refs: "_Refs", meta, slot, i, r, tile_start):
  """Writes request r's mid-chunk prefix-cache state after `offset` tokens."""
  mid, _ = _checkpoint_flags(meta, r, tile_start, cfg)

  @pl.when(mid)
  def _():
    start, taken = meta.qsl[r], meta.checkpoint_offsets[r]
    win_in = _BlockView(refs.win_in.at[slot, i])
    win_ckpt = _BlockView(refs.win_checkpoint.at[slot, i])

    @pl.loop(0, cfg.nsd)
    def _(j):
      cols = cfg.cols(j)
      old = _read_window(win_in, meta.has_history[r], cols, cfg)
      new = _build_window(
          refs.conv_in, tile_start, cols, old, start + taken, taken, cfg
      )
      win_ckpt.write_tile(cols, new.astype(jnp.bfloat16))

    _update_context(meta, win_in, win_ckpt, r, start + taken, cfg)


def _decode_batch(
    cfg: "_Config", refs: "_Refs", meta, slot, base, b, tile_start
):
  """One single-token request per sublane: strided loads gather window taps."""
  frame, window, batch = cfg.frame, cfg.window, cfg.batch
  rows = pl.ds(pl.multiple_of(cfg.carry + b * batch, batch), batch)
  frame_row = cfg.iota(frame)
  win_ins = [_BlockView(refs.win_in.at[slot, i]) for i in range(batch)]
  win_outs = [_BlockView(refs.win_out.at[slot, i]) for i in range(batch)]

  @pl.loop(0, cfg.nsd, unroll=8)
  def _(j):
    cols = cfg.cols(j)
    for i in range(batch):
      old = _read_window(win_ins[i], meta.has_history[base + i], cols, cfg)
      refs.stage[pl.ds(frame * i, frame), :] = old
    x = refs.conv_in[rows, cols]
    history = [
        refs.stage[pl.ds(window - lag, batch, stride=frame), :]
        for lag in cfg.lags
    ]
    taps = _conv_taps(refs.weights.w_conv, j, batch, cfg)
    refs.conv_out[rows, cols] = _conv(x, history, taps)
    for i in range(batch):
      shifted = refs.stage[pl.ds(frame * i + 1, frame), :]  # Drop the oldest.
      token = jnp.broadcast_to(x[i : i + 1], (frame, cfg.lanes))
      new = jnp.where(frame_row == window - 1, token, 0.0)
      new = jnp.where(frame_row < window - 1, shifted, new)
      win_outs[i].write_tile(cols, new.astype(jnp.bfloat16))

  for i in range(batch):
    _update_context(
        meta, win_ins[i], win_outs[i], base + i, meta.qsl[base + i + 1], cfg
    )

  if cfg.checkpoints:

    @pl.loop(0, batch)
    def _(i):
      _checkpoint(cfg, refs, meta, slot, i, base + i, tile_start)


def _sweep(cfg: "_Config", refs: "_Refs"):
  """Per column block: conv, SiLU residual epilogue, and next-tile carry."""
  frame, carry = cfg.frame, cfg.carry

  @pl.loop(0, cfg.nsd, unroll=8)
  def _(j):
    cols = cfg.cols(j)
    taps = _conv_taps(refs.weights.w_conv, j, frame, cfg)
    for first_row in range(0, cfg.tt, frame):
      rows, conv_rows = pl.ds(first_row, frame), pl.ds(carry + first_row, frame)
      history = [
          refs.conv_in[pl.ds(carry + first_row - lag, frame), cols]
          for lag in cfg.lags
      ]
      conv = _conv(refs.conv_in[conv_rows, cols], history, taps)
      conv = jnp.where(
          refs.fixed[conv_rows, :] != 0, refs.conv_out[conv_rows, cols], conv
      )
      silu = _round_bf16(jax.nn.silu(conv))
      gated = _round_bf16(refs.out[rows, cols].astype(jnp.float32) + silu)
      hidden = refs.hidden[rows, cols].astype(jnp.float32)
      refs.out[rows, cols] = (hidden + gated).astype(jnp.bfloat16)
    refs.conv_in[pl.ds(0, carry), cols] = refs.conv_in[
        pl.ds(cfg.tt, carry), cols
    ]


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


def _checkpoint_flags(meta, r, tile_start, cfg: "_Config"):
  """(mid, at_end): whether r checkpoints mid-chunk or at chunk end here."""
  s, e = meta.qsl[r], meta.qsl[r + 1]
  off = meta.checkpoint_offsets[r]
  at = s + off
  tile_end = tile_start + cfg.tt
  here = jnp.where(
      off > 0,
      (at > tile_start) & (at <= tile_end),
      (s >= tile_start) & (s < tile_end),
  )
  active = (meta.checkpoint_block_ids[r] >= 0) & (e > s) & here
  mid = active & (off < e - s)
  return mid, active & ~mid


def _needs_read(meta, r, tile_start, cfg: "_Config"):
  s, e = meta.qsl[r], meta.qsl[r + 1]
  need = _has_boundary(s, e, tile_start, cfg) | (
      _ends_here(s, e, tile_start, cfg) & (e - s < cfg.window)
  )
  if cfg.checkpoints:
    mid, _ = _checkpoint_flags(meta, r, tile_start, cfg)
    need |= mid & (meta.checkpoint_offsets[r] < cfg.window)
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

  def _count(self, base):
    ok = (base >= self.first) & (base < self.end)
    return jnp.where(ok, jnp.minimum(self.cfg.batch, self.end - base), 0)

  def _transfers(self, write: bool):
    meta, tile_start, cfg = self.meta, self.tile_start, self.cfg
    if not write:
      return (
          (
              lambda r: _needs_read(meta, r, tile_start, cfg),
              meta.block_ids,
              self.refs.win_in,
          ),
      )
    ends = lambda r: _ends_here(meta.qsl[r], meta.qsl[r + 1], tile_start, cfg)
    out = ((ends, meta.block_ids, self.refs.win_out),)
    if not cfg.checkpoints:
      return out
    mid = lambda r: _checkpoint_flags(meta, r, tile_start, cfg)[0]
    at_end = lambda r: _checkpoint_flags(meta, r, tile_start, cfg)[1]
    ids = meta.checkpoint_block_ids
    return out + (
        (mid, ids, self.refs.win_checkpoint),
        (at_end, ids, self.refs.win_out),
    )

  def _sem(self, slot, write: bool):
    return (self.refs.out_sems if write else self.refs.in_sems).at[slot]

  def start(self, base, slot, *, write: bool):
    count, sem = self._count(base), self._sem(slot, write)

    def launch(pred, block_ids, vmem):
      @pl.loop(0, count)
      def _(i):
        n = jnp.where(pred(base + i), 1, 0)  # Zero-size copies are no-ops.
        block = jnp.where(n > 0, block_ids[base + i], 0)
        pool = self.pool_ref.at[pl.ds(block, n), pl.ds(0, vmem.shape[2])]
        local = vmem.at[slot, pl.ds(i, n)]
        src, dst = (local, pool) if write else (pool, local)
        pltpu.make_async_copy(src, dst, sem).start()

    for pred, block_ids, vmem in self._transfers(write):
      launch(pred, block_ids, vmem)

  def wait(self, base, slot, *, write: bool):
    transfers = self._transfers(write)

    def add_row(i, acc):
      for pred, *_ in transfers:
        acc += pred(base + i).astype(jnp.int32)
      return acc

    # DMA semaphores count bytes; one wait sized to n blocks covers them all.
    # Flatten both slots so n > batch (out + end checkpoint) stays in bounds.
    n = jax.lax.fori_loop(0, self._count(base), add_row, jnp.int32(0))
    vmem = transfers[0][2]
    blocks = vmem.reshape(-1, *vmem.shape[2:]).at[pl.ds(0, n)]
    pltpu.make_async_copy(blocks, blocks, self._sem(slot, write)).wait()

  def drain_writes(self, num_batches):
    """Waits for the last 1-2 batches' writes (0-byte no-ops when absent)."""
    for k in (1, 2):
      b = num_batches - k
      self.wait(self.first + b * self.cfg.batch, b & 1, write=True)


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

  def _tile(self, cols):
    sublanes = pltpu.get_tpu_info().num_sublanes
    flat = self.ref.bitcast(jnp.uint32).reshape(-1, cols.size)
    first = pl.multiple_of(cols.start // cols.size * sublanes, sublanes)
    return flat.at[pl.ds(first, sublanes)]

  def read_tile(self, cols) -> jax.Array:
    """bf16 `[frame, lanes]` for column block `cols`."""
    return pltpu.bitcast(self._tile(cols)[...], jnp.bfloat16)

  def write_tile(self, cols, value: jax.Array) -> None:
    """Stores bf16 `[<= frame, lanes]` into column block `cols` (zero-padded)."""
    tile = self._tile(cols)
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


def _read_window(win_in: _BlockView, has_history, cols, cfg: "_Config"):
  """f32 `[frame, lanes]`: rows < W hold the saved window (0 if fresh)."""
  old = win_in.read_tile(cols).astype(jnp.float32)
  valid = (cfg.iota(old.shape[0]) < cfg.window) & (has_history != 0)
  return jnp.where(valid, old, 0.0)


def _build_window(conv_in, tile_start, cols, old, end, taken, cfg: "_Config"):
  """f32 `[frame, lanes]` window after token `end - 1` (splicing `old` if `taken < W`)."""
  win_row = cfg.carry + end - tile_start - cfg.window
  base = cfg.align_down(win_row)
  new = conv_in[pl.ds(base, cfg.frame), cols]
  new = pltpu.roll(new, (base - win_row) % cfg.frame, axis=0)
  kept = pltpu.roll(old, (-taken) % cfg.frame, axis=0)
  row = cfg.iota(cfg.frame)
  new = jnp.where(row < cfg.window - taken, kept, new)
  return jnp.where(row < cfg.window, new, 0.0)


def _update_context(
    meta, win_in: _BlockView, win_out: _BlockView, r, end, cfg: "_Config"
) -> None:
  """Stores the last 2 token ids before `end` in `win_out`'s context row."""
  ids, taken = meta.input_ids, end - meta.qsl[r]
  old = win_in.read_context()
  old = jnp.where(meta.has_history[r] != 0, old, cfg.eos_token_id)
  old_last = pltpu.roll(old, old.shape[1] - 1, axis=1)  # Lane 1 to lane 0.
  first = jnp.where(
      taken >= 2,
      ids[jnp.maximum(end - 2, 0)],
      jnp.where(taken == 1, old_last, old),
  )
  last = jnp.where(taken >= 1, ids[jnp.maximum(end - 1, 0)], old)
  win_out.write_context(first, last)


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
  S: int
  D: int
  SD: int
  tt: int  # Tokens per tile.
  lanes: int
  sublanes: int
  frame: int  # Rows of a bf16 vreg.
  nd: int  # Column blocks per stream.
  nsd: int  # Column blocks over all streams.
  taps: int  # Conv kernel width.
  window: int  # Conv history rows: (taps - 1) * dilation.
  lags: tuple[int, ...]  # History tap lags, oldest first.
  carry: int  # conv_in rows kept from the previous tile.
  rows: int  # carry + tt + frame.
  norm_rows: int
  batch: int  # Requests per DMA batch (= sublanes).
  block: tuple[int, ...]
  window_rows: int
  eos_token_id: int
  rms_norm_eps: float
  checkpoints: bool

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
      checkpoints: bool,
  ) -> Self:
    """Raises ValueError on invalid inputs, NotImplementedError on unsupported."""
    info = pltpu.get_tpu_info()
    lanes, sublanes = info.num_lanes, info.num_sublanes
    frame = info.get_sublane_tiling(jnp.bfloat16)
    T, SD = key_raw.shape
    D, R = SD // num_streams, block_ids.shape[0]
    taps = weights.w_conv.shape[0]
    window = (taps - 1) * conv_dilation
    tt = math.gcd(T, sublanes**2) if tile_tokens is None else tile_tokens
    _check(SD % num_streams == 0, f"{SD=} not divisible by {num_streams=}")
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
    return cls(
        T=T,
        S=num_streams,
        D=D,
        SD=SD,
        tt=tt,
        lanes=lanes,
        sublanes=sublanes,
        frame=frame,
        nd=D // lanes,
        nsd=SD // lanes,
        taps=taps,
        window=window,
        lags=tuple(conv_dilation * (taps - 1 - k) for k in range(taps - 1)),
        carry=carry,
        rows=carry + tt + frame,
        norm_rows=2 * frame if tt % (2 * frame) == 0 else frame,
        batch=sublanes,
        block=block,
        window_rows=window_bytes // row_bytes,
        eos_token_id=eos_token_id,
        rms_norm_eps=rms_norm_eps,
        checkpoints=checkpoints,
    )

  def scratch_shapes(self, pool_dtype) -> "_Scratch":
    f32 = jnp.float32
    rows = pltpu.VMEM((self.rows, self.SD), f32)
    windows = pltpu.VMEM(
        (2, self.batch, self.window_rows + 1, *self.block[1:]), pool_dtype
    )
    stage = (self.batch * self.frame + self.sublanes, self.lanes)
    return _Scratch(
        conv_in=rows,
        conv_out=rows,
        fixed=pltpu.VMEM((self.rows, self.lanes), f32),
        stage=pltpu.VMEM(stage, f32),
        win_in=windows,
        win_out=windows,
        win_checkpoint=windows if self.checkpoints else None,
        in_sems=pltpu.SemaphoreType.DMA((2,)),
        out_sems=pltpu.SemaphoreType.DMA((2,)),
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
  block_ids: Any  # [R] i32
  has_history: Any  # [R] i32
  checkpoint_block_ids: Any  # [R] i32 (-1 if unused)
  checkpoint_offsets: Any  # [R] i32


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _Scratch:
  conv_in: Any  # [rows, SD] f32: [0:carry]=prev tile, [carry:carry+tt]=tile
  conv_out: Any  # [rows, SD] f32: overrides where fixed == 1
  fixed: Any  # [rows, lanes] f32
  stage: Any  # [batch * frame + sublanes, lanes] f32: decode window staging
  win_in: Any  # [2, batch, window_rows + 1, *block[1:]] pool dtype
  win_out: Any
  win_checkpoint: Any
  in_sems: Any
  out_sems: Any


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
