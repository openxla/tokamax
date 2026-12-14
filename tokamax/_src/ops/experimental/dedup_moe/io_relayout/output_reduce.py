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

"""Arrival combine: weighted top-k reduction of the arrived expert rows.

`arrivals[pos]` in XLA is an offloaded gather whose output is written to HBM
at every size, so the gathered rows would make a full round trip through HBM
before the weighted sum reads them, followed by a relayout copy because
[t, lane blocks, 128] and [t, hidden] do not share a tiling.
Here each arrival row lands in VMEM as one DMA and is reduced where it lands,
so the combine moves the rows in and the tokens out and nothing else.

The row DMAs are emitted BESIDE the reduction rather than in a loop of their
own: they are scalar-unit work against a body that runs the vector unit, so
in one basic block the scheduler packs them into slots the reduction leaves
empty.

What the schedule costs is the DMA descriptor issue, not the arithmetic, so
the two things worth doing to it are shortening the scalar sequence a row
needs and keeping both DMA queues fed.

This is a variant of `fused_moe.kernel`'s combine kernel that also covers
small (decode) token counts with a single-parity schedule.
"""

from collections.abc import Mapping
import dataclasses
import threading
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.fused_moe import host as fused_host
from tokamax._src.ops.experimental.fused_moe import kernel as fused_kernel

HIDDEN_LANE_BLOCK = fused_host.HIDDEN_LANE_BLOCK
U32_SUBLANE_TILE = fused_host.U32_SUBLANE_TILE
align_up = fused_host.align_up
pow2_shift = fused_host.pow2_shift

# Supported modes for folding the arrival_scales gather into the combine kernel.
FUSE_SCALE_GATHER_MODES = ("off", "vmem", "smem")
# Leave headroom below XLA's ~614 KiB callee SMEM budget when staging
# `arrival_scales` in SMEM.
COMBINE_SMEM_BUDGET_BYTES = 580 * 1024


def _normalize_fuse_scale_gather(mode: Any) -> str:
  """Normalizes `fuse_scale_gather` knob values to 'off' | 'vmem' | 'smem'."""
  if mode in (False, None, "off"):
    return "off"
  if (isinstance(mode, bool) and mode) or mode == "vmem":
    return "vmem"
  if mode == "smem":
    return "smem"
  raise ValueError(
      f"fuse_scale_gather must be a bool or one of {FUSE_SCALE_GATHER_MODES};"
      f" got {mode!r}"
  )


def _smem_padded_bytes(shape: tuple[int, ...]) -> int:
  if len(shape) <= 1:
    n = shape[0] if shape else 1
    return 4 * align_up(n, HIDDEN_LANE_BLOCK)
  lead = 1
  for d in shape[:-2]:
    lead *= d
  return (
      4
      * lead
      * align_up(shape[-2], U32_SUBLANE_TILE)
      * align_up(shape[-1], HIDDEN_LANE_BLOCK)
  )


def _maybe_annotate_no_hazard(ref: Any, *, enabled: bool = True) -> Any:
  """Annotates a VMEM ref with `no_hazard=True` when lowering to TPU."""
  ctx = getattr(jax.config, "pallas_tpu_interpret_mode_context_manager", None)
  is_interp = (ctx is not None and ctx.value is not None) or hasattr(
      pl.pallas_call, "__wrapped__"
  )
  if not enabled or is_interp:
    return ref
  return pltpu.annotate(ref, no_hazard=True)

# The pipelined schedule's constants, shared with `fused_moe.kernel`: tokens
# per staged step, tokens per output relayout group, tokens per reduction
# chunk, the smallest token count the pipelined schedule applies to, the
# buffer rotation depth, and the steps of row lead.
COMBINE_TOKENS = fused_kernel.COMBINE_TOKENS
COMBINE_GROUP = fused_kernel.COMBINE_GROUP
COMBINE_CHUNK = fused_kernel.COMBINE_CHUNK
COMBINE_MIN_TOKENS = fused_kernel.COMBINE_MIN_TOKENS
COMBINE_PARITIES = fused_kernel.COMBINE_PARITIES
COMBINE_LEAD = fused_kernel.COMBINE_LEAD


def _combine_is_pipelined(t_local, tb):
  """Whether `t_local` and `tb` satisfy the 4-parity pipelined combine schedule."""
  if t_local < COMBINE_MIN_TOKENS or tb < COMBINE_GROUP:
    return False
  steps = t_local // tb
  return (
      not t_local % tb
      and not tb % COMBINE_GROUP
      and steps > COMBINE_LEAD
      and steps >= COMBINE_PARITIES
      and not steps % COMBINE_PARITIES
  )


def combine_step_tokens(t_local):
  """Returns the tokens a combine step stages.

  Tokens a combine step stages, or 0 where this path does not apply.

  Above COMBINE_MIN_TOKENS, returns a step width `tb` that satisfies the
  4-parity pipelined schedule (`_combine_is_pipelined`). For smaller batch
  sizes (`8 <= t_local < COMBINE_MIN_TOKENS`, `t_local % 8 == 0`), returns a
  single-parity step width `tb <= COMBINE_TOKENS` dividing `t_local` so the
  Pallas combine kernel runs at decode batch sizes too (no XLA gather
  fallback at any t bucket).

  Args:
    t_local: Tokens per shard.

  Returns:
    The step width `tb`, or 0 where the Pallas combine does not apply.
  """
  if t_local < U32_SUBLANE_TILE or t_local % U32_SUBLANE_TILE:
    return 0
  tb = COMBINE_TOKENS
  while tb >= COMBINE_GROUP:
    if _combine_is_pipelined(t_local, tb):
      return tb
    tb //= 2
  tb = min(COMBINE_TOKENS, t_local)
  while tb >= U32_SUBLANE_TILE:
    if not t_local % tb:
      return tb
    tb //= 2
  return 0


@dataclasses.dataclass(frozen=True)
class Config:
  """Static configuration for the arrival combine kernel."""

  t_local: int
  topk: int
  hidden: int
  lane_blocks: int
  wire_dtype: jax.typing.DTypeLike
  out_dtype: jax.typing.DTypeLike
  tb: int
  pipelined: bool
  steps: int
  gt: int
  groups: int
  chunk_w: int
  parities: int
  lanes: int = HIDDEN_LANE_BLOCK
  evenly_distribute_critical_nodes: bool = False
  annotate_no_hazard: bool = False
  fuse_scale_gather: str = "off"
  decode_double_buffer: bool = False
  mirror_sublanes: int = 0
  mirror_tile_m: int = 0
  recv_rows: int = 0

  @classmethod
  def create(
      cls,
      *,
      t_local: int,
      topk: int,
      hidden: int,
      lane_blocks: int,
      wire_dtype: jax.typing.DTypeLike,
      out_dtype: jax.typing.DTypeLike,
      evenly_distribute_critical_nodes: bool = False,
      annotate_no_hazard: bool = False,
      fuse_scale_gather: Any = False,
      decode_double_buffer: bool = False,
      mirror_sublanes: int = 0,
      mirror_tile_m: int = 0,
      recv_rows: int = 0,
  ):
    """Derives the combine kernel's step, group and chunk sizes.

    Args:
      t_local: Tokens per shard.
      topk: Experts per token.
      hidden: Model width.
      lane_blocks: 128-lane blocks per row.
      wire_dtype: Element type of the arrived rows.
      out_dtype: Element type of the combined output.
      evenly_distribute_critical_nodes: Compiler scheduling hint.
      annotate_no_hazard: Annotate VMEM staging refs hazard-free.
      fuse_scale_gather: 'off'/False, 'vmem'/True, or 'smem' (auto-falls back
        to 'vmem' if `arrival_scales` exceeds `COMBINE_SMEM_BUDGET_BYTES`).
      decode_double_buffer: Double-buffer the non-pipelined decode loop when
        `steps >= 2`.
      mirror_sublanes: Height of `arrival_scales` when fusing scale gather.
      mirror_tile_m: Width of `arrival_scales` when fusing scale gather.
      recv_rows: Height of `arrivals` for in-kernel clamping when fusing scale
        gather.

    Returns:
      The Config.
    """
    tb = combine_step_tokens(t_local)
    pipelined = _combine_is_pipelined(t_local, tb)
    steps = t_local // tb
    if (
        bool(decode_double_buffer)
        and (not pipelined)
        and steps == 1
        and tb >= 2 * COMBINE_GROUP
    ):
      # Split single-step decode buckets (e.g. t=32 -> 2x16, t=48 -> 3x16,
      # t=64 -> 2x32) so input row DMAs and output stores overlap reduction.
      start = ((tb // 2) // COMBINE_GROUP) * COMBINE_GROUP
      for cand in range(start, COMBINE_GROUP - 1, -COMBINE_GROUP):
        if t_local % cand == 0:
          tb = cand
          steps = t_local // tb
          break
    gt = COMBINE_GROUP if pipelined else min(COMBINE_GROUP, tb)
    groups = tb // gt
    chunk_w = COMBINE_CHUNK if pipelined else min(COMBINE_CHUNK, tb)
    ddb = bool(decode_double_buffer) and (not pipelined) and steps >= 2
    parities = COMBINE_PARITIES if pipelined else (2 if ddb else 1)
    fsg = _normalize_fuse_scale_gather(fuse_scale_gather)
    if fsg != "off" and (mirror_sublanes <= 0 or mirror_tile_m <= 0):
      raise ValueError(
          "fuse_scale_gather requires positive mirror_sublanes and "
          f"mirror_tile_m; got ({mirror_sublanes}, {mirror_tile_m})"
      )
    if fsg == "smem":
      scales_rows = align_up(mirror_sublanes, U32_SUBLANE_TILE)
      smem_bytes = _smem_padded_bytes(
          (scales_rows, mirror_tile_m)
      ) + 3 * _smem_padded_bytes((t_local * topk,))
      if smem_bytes > COMBINE_SMEM_BUDGET_BYTES:
        fsg = "vmem"
    return cls(
        t_local=t_local,
        topk=topk,
        hidden=hidden,
        lane_blocks=lane_blocks,
        wire_dtype=wire_dtype,
        out_dtype=out_dtype,
        tb=tb,
        pipelined=pipelined,
        steps=steps,
        gt=gt,
        groups=groups,
        chunk_w=chunk_w,
        parities=parities,
        evenly_distribute_critical_nodes=bool(
            evenly_distribute_critical_nodes
        ),
        annotate_no_hazard=bool(annotate_no_hazard),
        fuse_scale_gather=fsg,
        decode_double_buffer=ddb,
        mirror_sublanes=int(mirror_sublanes),
        mirror_tile_m=int(mirror_tile_m),
        recv_rows=int(recv_rows),
    )

  @property
  def kernel_name(self) -> str:
    """The Pallas kernel name encoding this configuration."""
    tags = ""
    if self.fuse_scale_gather == "vmem":
      tags += "_fsgv"
    elif self.fuse_scale_gather == "smem":
      tags += "_fsgs"
    if self.decode_double_buffer:
      tags += "_ddb"
    if self.evenly_distribute_critical_nodes:
      tags += "_edcn"
    if self.annotate_no_hazard:
      tags += "_nh"
    return f"dedup_moe_combine_t{self.t_local}_k{self.topk}_b{self.tb}{tags}"


def _build_combine_kernel(
    *,
    t_local,
    topk,
    hidden,
    lane_blocks,
    wire_dtype,
    out_dtype,
    evenly_distribute_critical_nodes=False,
    annotate_no_hazard=False,
    fuse_scale_gather=False,
    decode_double_buffer=False,
    mirror_sublanes=0,
    mirror_tile_m=0,
    recv_rows=0,
    has_order_after=False,
):
  """out[i] = sum_k coef[i, k] * arrivals[pos[i * topk + k]].

  `pos` is a scalar-prefetch table of arrival rows, already clamped into the
  buffer (or clamped in-kernel when `fuse_scale_gather != 'off'`); `coef` is
  the arrival row's scale folded with the router weight and rides SMEM beside
  it (or is gathered in-kernel from `arrival_scales` via a single async HBM DMA
  overlapped with step 0's arrival row DMAs). The result is [t_local, hidden]
  in the layer's own output layout.

  An arrival row is [lane blocks, 128] -- one register -- while the output
  is [tokens, hidden], which is that layout transposed: a token's hidden
  axis lies along sublanes in the row and along lanes in the output. The sum
  therefore runs in the ROW's layout and only its bf16 result is relaid out,
  so the sublane shuffle sees one bf16 token per group instead of topk
  packed-f8 rows, and the live accumulator is one token wide.

  Args:
    t_local: Tokens per shard.
    topk: Experts per token.
    hidden: Model width.
    lane_blocks: 128-lane blocks per row.
    wire_dtype: Element type of the arrived rows.
    out_dtype: Element type of the output.
    evenly_distribute_critical_nodes: Compiler scheduling hint.
    annotate_no_hazard: Annotate VMEM staging refs hazard-free.
    fuse_scale_gather: 'off'/False, 'vmem'/True, or 'smem'.
    decode_double_buffer: Double-buffer non-pipelined decode loop.
    mirror_sublanes: Height of `arrival_scales` when fusing scale gather.
    mirror_tile_m: Width of `arrival_scales` when fusing scale gather.
    recv_rows: Height of `arrivals` for in-kernel clamping.
    has_order_after: Whether an HBM ordering dependency input is passed.

  Returns:
    `fn(arrivals, coef, pos, order_after=None)` (when
    `fuse_scale_gather == 'off'`) or `fn(arrivals, topk_weights, pos,
    arrival_scales, mirror_pos, order_after=None)` returning [t_local, hidden].
  """
  cfg = Config.create(
      t_local=t_local,
      topk=topk,
      hidden=hidden,
      lane_blocks=lane_blocks,
      wire_dtype=wire_dtype,
      out_dtype=out_dtype,
      evenly_distribute_critical_nodes=evenly_distribute_critical_nodes,
      annotate_no_hazard=annotate_no_hazard,
      fuse_scale_gather=fuse_scale_gather,
      decode_double_buffer=decode_double_buffer,
      mirror_sublanes=mirror_sublanes,
      mirror_tile_m=mirror_tile_m,
      recv_rows=recv_rows,
  )
  tb = cfg.tb
  pipelined = cfg.pipelined
  steps = cfg.steps
  gt = cfg.gt
  groups = cfg.groups
  chunk_w = cfg.chunk_w
  parities = cfg.parities
  lanes = cfg.lanes
  fsg = cfg.fuse_scale_gather
  fused_scales = fsg != "off"
  if fused_scales:
    tile_shift = pow2_shift(cfg.mirror_tile_m, "the mirror's lane count")
    mirror_len = cfg.mirror_sublanes * cfg.mirror_tile_m
    scales_buf_rows = align_up(cfg.mirror_sublanes, U32_SUBLANE_TILE)
  else:
    tile_shift = 0
    mirror_len = 0
    scales_buf_rows = 0

  def kernel(*args):
    args_it = iter(args)
    pos_sm = next(args_it)
    if fused_scales:
      mpos_sm = next(args_it)
      w_sm = next(args_it)
      coef_sm = None
      arr_hbm = next(args_it)
      scales_hbm = next(args_it)
    else:
      mpos_sm = None
      w_sm = None
      coef_sm = next(args_it)
      arr_hbm = next(args_it)
      scales_hbm = None
    if has_order_after:
      next(args_it)  # Ordering dependency only; never read.
    out_hbm = next(args_it)
    rows_vm = _maybe_annotate_no_hazard(
        next(args_it), enabled=cfg.annotate_no_hazard
    )
    tile_vm = next(args_it)
    out_vm = _maybe_annotate_no_hazard(
        next(args_it), enabled=cfg.annotate_no_hazard
    )
    row_sems = next(args_it)
    out_sems = next(args_it)
    if fused_scales:
      scales_buf = next(args_it)
      scl_sem = next(args_it)
      scl_copy = pltpu.make_async_copy(
          scales_hbm,
          scales_buf.at[pl.ds(0, cfg.mirror_sublanes)],
          scl_sem,
      )
    else:
      scales_buf = None
      scl_copy = None

    def start_row(base, parity, i, k):
      # Alternate queues by slot: this kernel is one 4 KiB descriptor per
      # arrival row and an in-order queue retires descriptors at a fixed
      # rate, which for a row this small is slower than the row's own
      # bytes. Both queues signal the one semaphore the step waits on,
      # which counts bytes and not descriptors.
      row_idx = pos_sm[(base + i) * topk + k]
      if fused_scales and cfg.recv_rows > 0:
        row_idx = jnp.minimum(row_idx, jnp.int32(cfg.recv_rows - 1))
      pltpu.make_async_copy(
          arr_hbm.at[row_idx],
          rows_vm.at[parity, k * tb + i],
          row_sems.at[parity],
      ).start(priority=k % 2)

    use_vmem_tile_mul = (
        fsg == "vmem"
        and cfg.mirror_tile_m == lanes
        and lane_blocks % U32_SUBLANE_TILE == 0
    )

    def load_coef_tile(idx):
      assert mpos_sm is not None and w_sm is not None and scales_buf is not None
      scl = jnp.minimum(mpos_sm[idx], jnp.int32(mirror_len - 1))
      sub = jnp.right_shift(scl, tile_shift)
      lane = jnp.bitwise_and(scl, cfg.mirror_tile_m - 1)
      sub_a = pl.multiple_of(
          jnp.bitwise_and(sub, -U32_SUBLANE_TILE), U32_SUBLANE_TILE
      )
      sub_off = sub - sub_a
      if cfg.mirror_tile_m > lanes:
        lane_a = pl.multiple_of(jnp.bitwise_and(lane, -lanes), lanes)
        lane_off = lane - lane_a
        tile = scales_buf[
            pl.ds(sub_a, U32_SUBLANE_TILE), pl.ds(lane_a, lanes)
        ]
        width = lanes
      else:
        lane_off = lane
        tile = scales_buf[pl.ds(sub_a, U32_SUBLANE_TILE), :]
        width = cfg.mirror_tile_m
      s0 = jnp.take_along_axis(
          tile,
          jnp.broadcast_to(sub_off, (U32_SUBLANE_TILE, width)),
          axis=0,
      )
      s1 = jnp.take_along_axis(
          s0,
          jnp.broadcast_to(lane_off, (U32_SUBLANE_TILE, width)),
          axis=1,
      )
      return s1 * w_sm[idx]

    def reduce_token(base, parity, i):
      """One token's weighted sum, in the arrival rows' own layout."""
      acc: Any = None
      for k in range(topk):
        idx = (base + i) * topk + k
        if use_vmem_tile_mul:
          coef_tile = load_coef_tile(idx)
          coef = jnp.concatenate(
              [coef_tile] * (lane_blocks // U32_SUBLANE_TILE), axis=0
          )
        elif fsg == "smem":
          assert (
              mpos_sm is not None
              and w_sm is not None
              and scales_buf is not None
          )
          scl = jnp.minimum(mpos_sm[idx], jnp.int32(mirror_len - 1))
          sub = jnp.right_shift(scl, tile_shift)
          lane = jnp.bitwise_and(scl, cfg.mirror_tile_m - 1)
          coef = scales_buf[sub, lane] * w_sm[idx]
        elif fsg == "vmem":
          coef = load_coef_tile(idx)[0, 0]
        else:
          assert coef_sm is not None
          coef = coef_sm[idx]
        term = rows_vm[parity, k * tb + i].astype(jnp.float32) * coef
        acc = term if acc is None else acc + term
      tile_vm[i] = acc.astype(out_dtype)

    if scl_copy is not None:
      scl_copy.start()

    if not pipelined:
      if cfg.decode_double_buffer:
        # Prologue: issue step 0's arrival row DMAs into parity 0.
        for i in range(tb):
          for k in range(topk):
            start_row(0, 0, i, k)
        for step in range(steps):
          base = step * tb
          parity = step & 1
          npar = 1 - parity
          pltpu.make_async_copy(
              rows_vm.at[parity], rows_vm.at[parity], row_sems.at[parity]
          ).wait()
          if step == 0 and scl_copy is not None:
            scl_copy.wait()
          if step >= parities:
            pltpu.make_async_copy(
                out_vm.at[parity], out_vm.at[parity], out_sems.at[parity]
            ).wait()
          if step + 1 < steps:
            nxt_base = (step + 1) * tb

            def one_chunk_ddb(
                chunk,
                carry,
                base=base,
                nxt_base=nxt_base,
                parity=parity,
                npar=npar,
            ):
              for u in range(chunk_w):
                i = chunk * chunk_w + u
                for k in range(topk):
                  start_row(nxt_base, npar, i, k)
                reduce_token(base, parity, i)
              return carry

            lax.fori_loop(0, tb // chunk_w, one_chunk_ddb, jnp.int32(0))
          else:
            def one_chunk_last(chunk, carry, base=base, parity=parity):
              for u in range(chunk_w):
                reduce_token(base, parity, chunk * chunk_w + u)
              return carry

            lax.fori_loop(0, tb // chunk_w, one_chunk_last, jnp.int32(0))
          for g in range(groups):
            out_vm[parity, pl.ds(g * gt, gt)] = tile_vm[
                pl.ds(g * gt, gt)
            ].reshape(gt, hidden)
          pltpu.make_async_copy(
              out_vm.at[parity],
              out_hbm.at[pl.ds(step * tb, tb)],
              out_sems.at[parity],
          ).start()
        for p in range(parities):
          pltpu.make_async_copy(
              out_vm.at[p], out_vm.at[p], out_sems.at[p]
          ).wait()
        return

      for step in range(steps):
        base = step * tb
        # Step 1: Issue arrival row DMAs for the current step.
        for i in range(tb):
          for k in range(topk):
            start_row(base, 0, i, k)
        # Step 2: Wait for arrival row DMAs (and step 0's scale mirror DMA).
        pltpu.make_async_copy(
            rows_vm.at[0], rows_vm.at[0], row_sems.at[0]
        ).wait()
        if step == 0 and scl_copy is not None:
          scl_copy.wait()

        # Step 3: Reduce top-k arrival rows for each token in chunks.
        def one_chunk_small(chunk, carry, base=base):
          for u in range(chunk_w):
            reduce_token(base, 0, chunk * chunk_w + u)
          return carry

        lax.fori_loop(0, tb // chunk_w, one_chunk_small, jnp.int32(0))
        # Step 4: Transpose reduced token groups into output VMEM layout.
        for g in range(groups):
          out_vm[0, pl.ds(g * gt, gt)] = tile_vm[pl.ds(g * gt, gt)].reshape(
              gt, hidden
          )
        # Step 5: Store output step from VMEM to HBM and wait.
        pltpu.make_async_copy(
            out_vm.at[0],
            out_hbm.at[pl.ds(step * tb, tb)],
            out_sems.at[0],
        ).start()
        pltpu.make_async_copy(out_vm.at[0], out_vm.at[0], out_sems.at[0]).wait()
      return

    def one_step(step, parity):
      # Step 1: Compute next prefetch batch offset and parity.
      # The step's rows were started a step ago; the next step's are
      # started beside this one's reduction, so their descriptor issue
      # rides in slots the vector work leaves empty. The last step
      # re-starts its own rows rather than branching -- the copy is never
      # read and is drained below.
      nxt = jnp.minimum(step + COMBINE_LEAD, steps - 1) * tb
      base = step * tb
      npar = (parity + COMBINE_LEAD) % COMBINE_PARITIES
      # Step 2: Wait for the input DMA of this parity and the output DMA of
      # the reused parity.
      pltpu.make_async_copy(
          rows_vm.at[parity], rows_vm.at[parity], row_sems.at[parity]
      ).wait()
      if scl_copy is not None:
        @pl.when(step == 0)
        def _():
          scl_copy.wait()

      @pl.when(step >= COMBINE_PARITIES)
      def _():
        pltpu.make_async_copy(
            out_vm.at[parity], out_vm.at[parity], out_sems.at[parity]
        ).wait()

      # Step 3: Reduce top-k arrival rows while issuing prefetch DMAs for `nxt`.
      def one_chunk(chunk, carry):
        for u in range(COMBINE_CHUNK):
          i = chunk * COMBINE_CHUNK + u
          for k in range(topk):
            start_row(nxt, npar, i, k)
          reduce_token(base, parity, i)
        return carry

      lax.fori_loop(0, tb // COMBINE_CHUNK, one_chunk, jnp.int32(0))
      # Step 4: Relayout reduced token groups into `[gt, hidden]` output VMEM.
      for g in range(groups):
        out_vm[parity, pl.ds(g * gt, gt)] = tile_vm[pl.ds(g * gt, gt)].reshape(
            gt, hidden
        )
      # Step 5: Start async output DMA from VMEM to HBM.
      pltpu.make_async_copy(
          out_vm.at[parity],
          out_hbm.at[pl.ds(step * tb, tb)],
          out_sems.at[parity],
      ).start()

    def step_pair(pair, carry):
      for parity in range(COMBINE_PARITIES):
        one_step(pair * COMBINE_PARITIES + parity, parity)
      return carry

    # Prologue: Prefetch first COMBINE_LEAD steps of arrival rows.
    for p in range(COMBINE_LEAD):
      for i in range(tb):
        for k in range(topk):
          start_row(p * tb, p, i, k)
    # Body: Main pipelined reduction loop over 4-parity groups.
    lax.fori_loop(0, steps // COMBINE_PARITIES, step_pair, jnp.int32(0))
    # Epilogue: The last COMBINE_LEAD steps re-start the final step's rows into
    # the buffers the loop no longer reads; drain them, and the stores.
    for p in range(COMBINE_LEAD):
      pltpu.make_async_copy(rows_vm.at[p], rows_vm.at[p], row_sems.at[p]).wait()
    for p in range(COMBINE_PARITIES):
      pltpu.make_async_copy(out_vm.at[p], out_vm.at[p], out_sems.at[p]).wait()

  hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
  scratch_shapes: list[Any] = [
      pltpu.VMEM((parities, topk * tb, lane_blocks, lanes), wire_dtype),
      pltpu.VMEM((tb, lane_blocks, lanes), out_dtype),
      pltpu.VMEM((parities, tb, hidden), out_dtype),
      pltpu.SemaphoreType.DMA((parities,)),
      pltpu.SemaphoreType.DMA((parities,)),
  ]
  if fused_scales:
    if fsg == "smem":
      scratch_shapes.append(
          pltpu.SMEM((scales_buf_rows, cfg.mirror_tile_m), jnp.float32)
      )
    else:
      scratch_shapes.append(
          pltpu.VMEM((scales_buf_rows, cfg.mirror_tile_m), jnp.float32)
      )
    scratch_shapes.append(pltpu.SemaphoreType.DMA(()))
  call = pl.pallas_call(
      kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3 if fused_scales else 2,
          in_specs=([hbm, hbm] if fused_scales else [hbm])
          + ([hbm] if has_order_after else []),
          out_specs=hbm,
          scratch_shapes=tuple(scratch_shapes),
          grid=(),
      ),
      out_shape=jax.ShapeDtypeStruct((t_local, hidden), out_dtype),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=fused_host.vmem_limit(),
          disable_bounds_checks=True,
          flags=(
              {"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True}
              if cfg.evenly_distribute_critical_nodes
              else None
          ),
      ),
      name=cfg.kernel_name,
  )

  if fused_scales:
    def fn_fused(
        arrivals, topk_weights, pos, arrival_scales, mirror_pos,
        order_after=None,
    ):
      if (
          pos.shape != (t_local, topk)
          or mirror_pos.shape != (t_local, topk)
          or topk_weights.shape != (t_local, topk)
      ):
        raise ValueError(
            "the combine takes token-major "
            f"[{t_local}, {topk}] tables, got pos {pos.shape}, "
            f"mirror_pos {mirror_pos.shape}, weights {topk_weights.shape}"
        )
      extra = (order_after,) if has_order_after else ()
      return call(
          pos.astype(jnp.int32).reshape(-1),
          mirror_pos.astype(jnp.int32).reshape(-1),
          topk_weights.astype(jnp.float32).reshape(-1),
          arrivals,
          arrival_scales,
          *extra,
      )

    return fn_fused

  def fn(arrivals, coef, pos, order_after=None):
    # Both tables flatten TOKEN-major, so a token's topk entries are one
    # contiguous SMEM run and its 2 * topk scalar reads share a single
    # address computation. That is also the order the plan builds them in,
    # so neither flatten is a transpose.
    if pos.shape != (t_local, topk) or coef.shape != (t_local, topk):
      raise ValueError(
          "the combine takes token-major "
          f"[{t_local}, {topk}] tables, got pos "
          f"{pos.shape} and coef {coef.shape}"
      )
    extra = (order_after,) if has_order_after else ()
    return call(
        pos.astype(jnp.int32).reshape(-1), coef.reshape(-1), arrivals, *extra
    )

  return fn


_COMBINE_CACHE = {}
_COMBINE_CACHE_LOCK = threading.Lock()


def build_combine_kernel(**kwargs):
  """Memoizing front door (as fused_kernel.kernel.build_dedup_moe_kernel)."""
  key = tuple(sorted((k, str(v)) for k, v in kwargs.items()))
  fn = _COMBINE_CACHE.get(key)
  if fn is None:
    with _COMBINE_CACHE_LOCK:
      fn = _COMBINE_CACHE.get(key)
      if fn is None:
        fn = _build_combine_kernel(**kwargs)
        _COMBINE_CACHE[key] = fn
  return fn


def combine_arrivals(
    arrivals,
    arrival_scales,
    pos,
    mirror_pos,
    topk_weights,
    out_dtype,
    *,
    order_after: Any = None,
    combine_options: Mapping[str, Any] | None = None,
):
  """Combine arrivals [rows, lane blocks, 128] into [t_local, hidden].

  This is the layer's combine: every routed row the fused kernel pushed to
  this shard is weighted by its router weight and summed into its token.
  Each of a token's topk selections lands as its own arrival row (the
  combine is not de-duplicated), so `pos` [t_local, topk] names one
  arrival row per selection slot.

  Two tables index two different objects, so each owns its own clamp.
  `pos` is the arrival ROW: a row of `arrivals`, and on the kernel path
  below it is a DMA address. `mirror_pos` is a position in the wire's scale
  mirror, which is [sublanes, tile_m] because a transport can only address
  the mirror a sublane at a time and a sublane holds tile_m f32 whatever is
  written in it -- so a whole source TILE's scales are one sublane and the
  mirror position is NOT the arrival row. An unquantized (bf16) wire
  carries no scales: the kernel moves no mirror then, and neither table is
  read for it.

  Wherever t_local is a multiple of 8 (every t bucket) the row gather and
  the weighted sum are one Mosaic call (combine_step_tokens): XLA
  answers `arrivals[rows]` with an offloaded gather whose output is in HBM
  at any size, so the rows would be written out and read straight back
  before the sum sees them. Any other t_local takes the fused XLA epilogue
  below.

  Both paths fold the arrival row's scale and the router weight into one
  coefficient over K * t_local values, so each of the K * t_local * hidden
  elements is multiplied once rather than twice.

  Args:
    arrivals: [rows, lane blocks, 128] arrived rows.
    arrival_scales: [sublanes, tile_m] f32 scale mirror, or None.
    pos: [t_local, topk] arrival row of each selection.
    mirror_pos: [t_local, topk] scale-mirror position of each selection.
    topk_weights: [t_local, topk] router weights.
    out_dtype: Output element type.
    order_after: Optional HBM array to order the combine pallas_call after.
    combine_options: Optional extra keyword arguments for
      `build_combine_kernel`.

  Returns:
    [t_local, hidden] combined tokens.
  """
  t_local, topk = pos.shape
  recv_rows, lane_blocks, lanes = arrivals.shape
  hidden = lane_blocks * lanes
  has_scales = arrival_scales is not None and arrivals.dtype != jnp.bfloat16
  # Passed only when set, so the default build key is unchanged.
  order_kw: dict[str, Any] = (
      {} if order_after is None else {"has_order_after": True}
  )
  order_arg: dict[str, Any] = (
      {} if order_after is None else {"order_after": order_after}
  )
  combine_kw = dict(combine_options) if combine_options else {}
  fuse_mode = _normalize_fuse_scale_gather(
      combine_kw.get("fuse_scale_gather", False)
  )
  if combine_step_tokens(t_local) and has_scales and fuse_mode != "off":
    assert arrival_scales is not None
    mirror_sublanes, tile_m = arrival_scales.shape
    pow2_shift(tile_m, "the mirror's lane count")
    combine = build_combine_kernel(
        t_local=t_local,
        topk=topk,
        hidden=hidden,
        lane_blocks=lane_blocks,
        wire_dtype=arrivals.dtype,
        out_dtype=out_dtype,
        mirror_sublanes=mirror_sublanes,
        mirror_tile_m=tile_m,
        recv_rows=recv_rows,
        **order_kw,
        **combine_kw,
    )
    return combine(
        arrivals, topk_weights, pos, arrival_scales, mirror_pos, **order_arg
    )
  # A gather clamps an out-of-range index to the last one; a DMA does not,
  # and a sublane index clamped on its own would pair the last sublane with
  # the wrong lane. Neither position is ever negative.
  rows = jnp.minimum(pos, recv_rows - 1)
  if not has_scales:
    # Unquantized wire rows: there is no row scale to apply.
    coef = topk_weights.astype(jnp.float32)
  else:
    assert arrival_scales is not None
    mirror_sublanes, tile_m = arrival_scales.shape
    pow2_shift(tile_m, "the mirror's lane count")
    scl = jnp.minimum(mirror_pos, mirror_sublanes * tile_m - 1)
    row_scales = jnp.take(arrival_scales.reshape(-1), scl, axis=0)
    coef = row_scales * topk_weights.astype(jnp.float32)
  if combine_step_tokens(t_local):
    non_fused_kw = dict(combine_kw)
    non_fused_kw.pop("fuse_scale_gather", None)
    combine = build_combine_kernel(
        t_local=t_local,
        topk=topk,
        hidden=hidden,
        lane_blocks=lane_blocks,
        wire_dtype=arrivals.dtype,
        out_dtype=out_dtype,
        **order_kw,
        **non_fused_kw,
    )
    return combine(arrivals, coef, rows, **order_arg)
  rows_fp8 = arrivals[pos.T.reshape(-1)]  # f8 [K*t, lane blocks, 128]
  coef_k = coef.T.reshape(-1)  # k-major [K*t_local]
  terms = []
  for k in range(topk):
    slot_rows = lax.slice(
        rows_fp8, (k * t_local, 0, 0), ((k + 1) * t_local, lane_blocks, lanes)
    )
    slot_coef = lax.slice(coef_k, (k * t_local,), ((k + 1) * t_local,))
    terms.append(slot_rows.astype(jnp.float32) * slot_coef[:, None, None])
  total = terms[0]
  for term in terms[1:]:
    total = total + term
  return total.astype(out_dtype).reshape(t_local, hidden)

