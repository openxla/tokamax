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
"""Low-latency Pallas ICI output collectives for small MoE token batches.

Uses direct remote VMEM RDMA pushes behind a single hardware barrier semaphore
to reduce collective latency and free SparseCore collective channels for
shared-expert overlap on TPU v7x. Supports multi-axis collective groups while
isolating orthogonal mesh axes via per-axis Mosaic `device_id` dictionaries.
"""

from collections.abc import Callable, Sequence
import dataclasses
import math
import typing
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.collective.small_output import config as small_config
from tokamax._src.ops.experimental.routing_moe.collective.small_output import plan as small_plan
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CollectiveCtx:
  """Multi-axis mesh addressing, barrier, and remote DMA helpers."""

  axes: tuple[tuple[str, int], ...]
  is_single_axis: bool

  @property
  def num_cores(self) -> int:
    return math.prod(size for _, size in self.axes)

  def me(self) -> jax.Array:
    idx = jnp.int32(0)
    for axis, size in self.axes:
      idx = idx * jnp.int32(size) + jax.lax.axis_index(axis)
    return idx

  def device_id(self, idx: int | jax.Array) -> dict[str, jax.Array]:
    """Converts a flat linear shard index to a Mosaic `device_id` dict."""
    if self.is_single_axis:
      return {self.axes[0][0]: jnp.int32(idx)}
    rem = jnp.int32(idx)
    coords: dict[str, jax.Array] = {}
    for axis, size in reversed(self.axes):
      coords[axis] = rem % jnp.int32(size)
      rem = rem // jnp.int32(size)
    return {axis: coords[axis] for axis, _ in self.axes}

  def barrier(self) -> None:
    sem = pltpu.get_barrier_semaphore()
    n = self.num_cores
    for j in range(n):
      pl.semaphore_signal(sem, 1, device_id=self.device_id(j))
    pl.semaphore_wait(sem, n)

  def push(
      self,
      src: jax.Ref,
      dst: jax.Ref,
      send_sem: jax.Ref,
      recv_sem: jax.Ref,
      peer: int | jax.Array,
  ) -> None:
    pltpu.make_async_remote_copy(
        src_ref=src,
        dst_ref=dst,
        send_sem=send_sem,
        recv_sem=recv_sem,
        device_id=self.device_id(peer),
    ).start()


def _wait_bytes_of(ref_slice: jax.Ref, sem: jax.Ref) -> None:
  """Blocks until `sem` has counted the byte size of `ref_slice`."""
  pltpu.make_async_copy(ref_slice, ref_slice, sem).wait()


def _sum_slots(slots: jax.Ref, n: int) -> jax.Array:
  """Computes the float32 sum over leading `n` slots of a VMEM ref."""
  acc = slots[0].astype(jnp.float32)
  for j in range(1, n):
    acc = acc + slots[j].astype(jnp.float32)
  return acc


def _call_2d(
    kernel: Callable[..., None],
    x: jax.Array,
    out_shape: tuple[int, ...],
    scratch: Sequence[Any],
    collective_id: int,
    name: str,
) -> jax.Array:
  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct(out_shape, x.dtype),
      in_specs=[pl.BlockSpec()],
      scratch_shapes=scratch,
      compiler_params=pltpu.CompilerParams(collective_id=collective_id),
      name=name,
  )(x)


def _all_reduce_oneshot_xor(
    x: jax.Array, ctx: _CollectiveCtx, collective_id: int
) -> jax.Array:
  """Branch-free 1-stage all-reduce using XOR peer addressing (`me ^ k`)."""
  rows, hidden = x.shape
  n = ctx.num_cores

  def kernel(x_ref, o_ref, arrivals, send_sem, recv_sem):
    me = ctx.me()
    ctx.barrier()
    for k in range(1, n):
      ctx.push(x_ref, arrivals.at[k - 1], send_sem, recv_sem, me ^ jnp.int32(k))
    acc = x_ref[...].astype(jnp.float32)
    _wait_bytes_of(arrivals, recv_sem)
    for k in range(n - 1):
      acc = acc + arrivals[k].astype(jnp.float32)
    o_ref[...] = acc.astype(o_ref.dtype)
    _wait_bytes_of(arrivals, send_sem)

  scratch = [
      pltpu.VMEM((n - 1, rows, hidden), x.dtype),
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
  ]
  return _call_2d(
      kernel,
      x,
      (rows, hidden),
      scratch,
      collective_id,
      f"small_all_reduce_oneshot_xor_r{rows}",
  )


def _all_reduce_hier_halves(
    x: jax.Array, ctx: _CollectiveCtx, collective_id: int
) -> jax.Array:
  """3-stage intra-chip RS -> 4-chip AR -> intra-chip AG on 8 dual-core TPU."""
  rows, hidden = x.shape
  half = hidden // 2

  def kernel(
      x_ref,
      o_ref,
      s1_recv,
      s2_send,
      s2_recv,
      send1,
      recv1,
      send2,
      recv2,
      send3,
      recv3,
  ):
    me = ctx.me()
    ctx.barrier()
    subcore = me & jnp.int32(1)
    partner = me ^ jnp.int32(1)

    for sc in (0, 1):

      @pl.when(subcore == sc)
      def _(sc=sc):
        peer_sl = x_ref.at[:, pl.ds((1 - sc) * half, half)]
        ctx.push(peer_sl, s1_recv, send1, recv1, partner)

    _wait_bytes_of(s1_recv, recv1)

    for sc in (0, 1):

      @pl.when(subcore == sc)
      def _(sc=sc):
        own = x_ref[:, pl.ds(sc * half, half)].astype(jnp.float32)
        s2_send[...] = (own + s1_recv[...].astype(jnp.float32)).astype(
            x_ref.dtype
        )

    for s in (1, 2, 3):
      ctx.push(s2_send, s2_recv.at[s - 1], send2, recv2, me ^ jnp.int32(2 * s))
    acc = s2_send[...].astype(jnp.float32)
    _wait_bytes_of(s2_recv, recv2)
    for s in range(3):
      acc = acc + s2_recv[s].astype(jnp.float32)
    final_half = acc.astype(o_ref.dtype)

    for sc in (0, 1):

      @pl.when(subcore == sc)
      def _(sc=sc):
        o_ref[:, pl.ds(sc * half, half)] = final_half
        sl = o_ref.at[:, pl.ds(sc * half, half)]
        ctx.push(sl, sl, send3, recv3, partner)

    _wait_bytes_of(s1_recv, recv3)
    _wait_bytes_of(s1_recv, send1)
    _wait_bytes_of(s2_recv, send2)
    _wait_bytes_of(s1_recv, send3)

  scratch = [
      pltpu.VMEM((rows, half), x.dtype),
      pltpu.VMEM((rows, half), x.dtype),
      pltpu.VMEM((3, rows, half), x.dtype),
      *[pltpu.SemaphoreType.DMA] * 6,
  ]
  return _call_2d(
      kernel,
      x,
      (rows, hidden),
      scratch,
      collective_id,
      f"small_all_reduce_hier_halves_r{rows}",
  )


def _all_reduce_twoshot(
    x: jax.Array, ctx: _CollectiveCtx, collective_id: int
) -> jax.Array:
  """2-stage column-sharded reduce-scatter + all-gather."""
  rows, hidden = x.shape
  n = ctx.num_cores
  own = hidden // n

  def kernel(x_ref, o_ref, mine, slices, gathered, send1, recv1, send2, recv2):
    me = ctx.me()
    ctx.barrier()
    for j in range(n):
      mine[j] = x_ref[:, pl.ds(j * own, own)]
    for j in range(n):

      @pl.when(jnp.int32(j) != me)
      def _(j=j):
        ctx.push(mine.at[j], slices.at[me], send1, recv1, j)

    slices[pl.ds(me, 1)] = mine[pl.ds(me, 1)]
    _wait_bytes_of(slices.at[pl.ds(0, n - 1)], recv1)
    gathered[pl.ds(me, 1)] = _sum_slots(slices, n).astype(gathered.dtype)[None]
    for j in range(n):

      @pl.when(jnp.int32(j) != me)
      def _(j=j):
        ctx.push(gathered.at[me], gathered.at[me], send2, recv2, j)

    _wait_bytes_of(gathered.at[pl.ds(0, n - 1)], recv2)
    for j in range(n):
      o_ref[:, pl.ds(j * own, own)] = gathered[j]
    _wait_bytes_of(slices.at[pl.ds(0, n - 1)], send1)
    _wait_bytes_of(gathered.at[pl.ds(0, n - 1)], send2)

  scratch = [
      pltpu.VMEM((n, rows, own), x.dtype),
      pltpu.VMEM((n, rows, own), x.dtype),
      pltpu.VMEM((n, rows, own), x.dtype),
      *[pltpu.SemaphoreType.DMA] * 4,
  ]
  return _call_2d(
      kernel,
      x,
      (rows, hidden),
      scratch,
      collective_id,
      f"small_all_reduce_twoshot_r{rows}",
  )


def _hier_2stage_intra_chip_reduce(
    ctx: _CollectiveCtx,
    x_ref: jax.Ref,
    s1_send: jax.Ref,
    s1_recv: jax.Ref,
    s1_sum: jax.Ref,
    send1: jax.Ref,
    recv1: jax.Ref,
    *,
    subcore: jax.Array,
    partner: jax.Array,
    half: int,
) -> None:
  """Exchanges and sums opposing hidden halves with the intra-chip partner."""
  for sc in (0, 1):

    @pl.when(subcore == sc)
    def _(sc=sc):
      s1_send[...] = x_ref[:, pl.ds((1 - sc) * half, half)]

  ctx.push(s1_send, s1_recv, send1, recv1, partner)
  _wait_bytes_of(s1_recv, recv1)

  for sc in (0, 1):

    @pl.when(subcore == sc)
    def _(sc=sc):
      own_sl = x_ref[:, pl.ds(sc * half, half)].astype(jnp.float32)
      s1_sum[...] = (own_sl + s1_recv[...].astype(jnp.float32)).astype(
          x_ref.dtype
      )


def _hier_2stage_intra_chip_gather(
    ctx: _CollectiveCtx,
    o_ref: jax.Ref,
    s4_send: jax.Ref,
    s4_recv: jax.Ref,
    send4: jax.Ref,
    recv4: jax.Ref,
    *,
    subcore: jax.Array,
    partner: jax.Array,
    half: int,
) -> None:
  """Writes the local reduced half and gathers the partner half into `o_ref`."""
  ctx.push(s4_send, s4_recv, send4, recv4, partner)
  for sc in (0, 1):

    @pl.when(subcore == sc)
    def _(sc=sc):
      o_ref[:, pl.ds(sc * half, half)] = s4_send[...]

  _wait_bytes_of(s4_recv, recv4)
  for sc in (0, 1):

    @pl.when(subcore == sc)
    def _(sc=sc):
      o_ref[:, pl.ds((1 - sc) * half, half)] = s4_recv[...]


def _all_reduce_hier_2stage(
    x: jax.Array, ctx: _CollectiveCtx, collective_id: int
) -> jax.Array:
  """4-step hierarchical RS + AG on 8 cores (4 chips x 2 cores/chip)."""
  rows, hidden = x.shape
  half = hidden // 2
  own = hidden // ctx.num_cores

  def kernel(
      x_ref,
      o_ref,
      s1_send,
      s1_recv,
      s1_sum,
      s2_mine,
      s2_slices,
      s3_gathered,
      s4_send,
      s4_recv,
      send1,
      recv1,
      send2,
      recv2,
      send3,
      recv3,
      send4,
      recv4,
  ):
    me = ctx.me()
    ctx.barrier()
    subcore = me & jnp.int32(1)
    chip = me >> jnp.int32(1)
    partner = me ^ jnp.int32(1)

    _hier_2stage_intra_chip_reduce(
        ctx,
        x_ref,
        s1_send,
        s1_recv,
        s1_sum,
        send1,
        recv1,
        subcore=subcore,
        partner=partner,
        half=half,
    )

    for c in range(4):
      s2_mine[c] = s1_sum[:, pl.ds(c * own, own)]
    for c in range(4):

      @pl.when(jnp.int32(c) != chip)
      def _(c=c):
        peer = (jnp.int32(c) << jnp.int32(1)) | subcore
        ctx.push(s2_mine.at[c], s2_slices.at[chip], send2, recv2, peer)

    s2_slices[pl.ds(chip, 1)] = s2_mine[pl.ds(chip, 1)]
    _wait_bytes_of(s2_slices.at[pl.ds(0, 3)], recv2)
    s3_gathered[pl.ds(chip, 1)] = _sum_slots(s2_slices, 4).astype(x_ref.dtype)[
        None
    ]

    for c in range(4):

      @pl.when(jnp.int32(c) != chip)
      def _(c=c):
        peer = (jnp.int32(c) << jnp.int32(1)) | subcore
        ctx.push(s3_gathered.at[chip], s3_gathered.at[chip], send3, recv3, peer)

    _wait_bytes_of(s3_gathered.at[pl.ds(0, 3)], recv3)
    for c in range(4):
      s4_send[:, pl.ds(c * own, own)] = s3_gathered[c]

    _hier_2stage_intra_chip_gather(
        ctx,
        o_ref,
        s4_send,
        s4_recv,
        send4,
        recv4,
        subcore=subcore,
        partner=partner,
        half=half,
    )

    _wait_bytes_of(s1_send, send1)
    _wait_bytes_of(s2_slices.at[pl.ds(0, 3)], send2)
    _wait_bytes_of(s3_gathered.at[pl.ds(0, 3)], send3)
    _wait_bytes_of(s4_send, send4)

  scratch = [
      pltpu.VMEM((rows, half), x.dtype),
      pltpu.VMEM((rows, half), x.dtype),
      pltpu.VMEM((rows, half), x.dtype),
      pltpu.VMEM((4, rows, own), x.dtype),
      pltpu.VMEM((4, rows, own), x.dtype),
      pltpu.VMEM((4, rows, own), x.dtype),
      pltpu.VMEM((rows, half), x.dtype),
      pltpu.VMEM((rows, half), x.dtype),
      *[pltpu.SemaphoreType.DMA] * 8,
  ]
  return _call_2d(
      kernel,
      x,
      (rows, hidden),
      scratch,
      collective_id,
      f"small_all_reduce_hier_2stage_r{rows}",
  )


def small_all_reduce(
    x: jax.Array,
    *,
    axis_name: tuple[str, ...],
    form: str | None = None,
    dual_core_chips: bool = True,
    collective_id: int | None = None,
) -> jax.Array:
  """Sums `x` (`[rows, hidden]`) across `axis_name` via a Pallas ICI kernel."""
  cfg = small_config.create_config(
      small_plan.OutputCollectiveOp.ALL_REDUCE,
      shape=x.shape,
      itemsize=x.dtype.itemsize,
      axis_name=axis_name,
      form=form,
      dual_core_chips=dual_core_chips,
      collective_id=collective_id,
  )
  if cfg.is_single_core:
    return x
  ctx = _CollectiveCtx(axes=cfg.axes, is_single_axis=cfg.is_single_axis)
  x_in = (
      jnp.pad(x, ((0, cfg.padded_rows - cfg.rows), (0, 0)))
      if cfg.needs_pad
      else x
  )
  match cfg.form:
    case small_config.AllReduceForm.ONESHOT_XOR:
      out = _all_reduce_oneshot_xor(x_in, ctx, cfg.collective_id)
    case small_config.AllReduceForm.HIER_HALVES:
      out = _all_reduce_hier_halves(x_in, ctx, cfg.collective_id)
    case small_config.AllReduceForm.TWOSHOT:
      out = _all_reduce_twoshot(x_in, ctx, cfg.collective_id)
    case small_config.AllReduceForm.HIER_2STAGE:
      out = _all_reduce_hier_2stage(x_in, ctx, cfg.collective_id)
    case _:
      typing.assert_never(cfg.form)
  return out[: cfg.rows] if cfg.needs_pad else out


def _reduce_scatter_flat(
    x: jax.Array, ctx: _CollectiveCtx, collective_id: int
) -> jax.Array:
  """Flat 1-stage reduce-scatter over `axis_name`."""
  total, hidden = x.shape
  n = ctx.num_cores
  rows = total // n

  def kernel(x_ref, o_ref, slices, send_sem, recv_sem):
    me = ctx.me()
    ctx.barrier()
    for c in range(n):

      @pl.when(jnp.int32(c) != me)
      def _(c=c):
        src = x_ref.at[pl.ds(c * rows, rows)]
        ctx.push(src, slices.at[me], send_sem, recv_sem, c)

    for c in range(n):

      @pl.when(jnp.int32(c) == me)
      def _(c=c):
        slices[pl.ds(me, 1)] = x_ref[pl.ds(c * rows, rows), :][None]

    _wait_bytes_of(slices.at[pl.ds(0, n - 1)], recv_sem)
    o_ref[...] = _sum_slots(slices, n).astype(o_ref.dtype)
    _wait_bytes_of(slices.at[pl.ds(0, n - 1)], send_sem)

  scratch = [
      pltpu.VMEM((n, rows, hidden), x.dtype),
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
  ]
  return _call_2d(
      kernel,
      x,
      (rows, hidden),
      scratch,
      collective_id,
      f"small_reduce_scatter_flat_r{rows}",
  )


def _reduce_scatter_hier(
    x: jax.Array, ctx: _CollectiveCtx, collective_id: int
) -> jax.Array:
  """2-stage intra-chip + 4-chip reduce-scatter on 8 cores (4x2 dual-core)."""
  total, hidden = x.shape
  rows = total // ctx.num_cores

  def kernel(
      x_ref, o_ref, s1_recv, chip_blocks, s2_recv, send1, recv1, send2, recv2
  ):
    me = ctx.me()
    ctx.barrier()
    subcore = me & jnp.int32(1)
    chip = me >> jnp.int32(1)
    partner = me ^ jnp.int32(1)

    for sc in (0, 1):

      @pl.when(subcore == sc)
      def _(sc=sc):
        for c in range(4):
          src = x_ref.at[pl.ds((2 * c + (1 - sc)) * rows, rows)]
          ctx.push(src, s1_recv.at[c], send1, recv1, partner)

    _wait_bytes_of(s1_recv, recv1)

    for sc in (0, 1):

      @pl.when(subcore == sc)
      def _(sc=sc):
        for c in range(4):
          own = x_ref[pl.ds((2 * c + sc) * rows, rows), :].astype(jnp.float32)
          chip_blocks[c] = (own + s1_recv[c].astype(jnp.float32)).astype(
              x_ref.dtype
          )

    for c in range(4):

      @pl.when(jnp.int32(c) != chip)
      def _(c=c):
        peer = (jnp.int32(c) << jnp.int32(1)) | subcore
        ctx.push(chip_blocks.at[c], s2_recv.at[chip], send2, recv2, peer)

    s2_recv[pl.ds(chip, 1)] = chip_blocks[pl.ds(chip, 1)]
    _wait_bytes_of(s2_recv.at[pl.ds(0, 3)], recv2)
    o_ref[...] = _sum_slots(s2_recv, 4).astype(o_ref.dtype)
    _wait_bytes_of(s1_recv, send1)
    _wait_bytes_of(s2_recv.at[pl.ds(0, 3)], send2)

  scratch = [
      pltpu.VMEM((4, rows, hidden), x.dtype),
      pltpu.VMEM((4, rows, hidden), x.dtype),
      pltpu.VMEM((4, rows, hidden), x.dtype),
      *[pltpu.SemaphoreType.DMA] * 4,
  ]
  return _call_2d(
      kernel,
      x,
      (rows, hidden),
      scratch,
      collective_id,
      f"small_reduce_scatter_hier_r{rows}",
  )


def small_reduce_scatter(
    x: jax.Array,
    *,
    axis_name: tuple[str, ...],
    form: str | None = None,
    dual_core_chips: bool = True,
    collective_id: int | None = None,
) -> jax.Array:
  """Reduce-scatters `x` (`[n * rows, hidden]`) along axis 0 over `axis_name`."""
  cfg = small_config.create_config(
      small_plan.OutputCollectiveOp.REDUCE_SCATTER,
      shape=x.shape,
      axis_name=axis_name,
      form=form,
      dual_core_chips=dual_core_chips,
      collective_id=collective_id,
  )
  if cfg.is_single_core:
    return x
  ctx = _CollectiveCtx(axes=cfg.axes, is_single_axis=cfg.is_single_axis)
  n = ctx.num_cores
  hidden = x.shape[1]
  if cfg.needs_pad:
    x_in = jnp.pad(
        x.reshape(n, cfg.rows, hidden),
        ((0, 0), (0, cfg.padded_rows - cfg.rows), (0, 0)),
    ).reshape(n * cfg.padded_rows, hidden)
  else:
    x_in = x
  match cfg.form:
    case small_config.CollectiveForm.HIER:
      out = _reduce_scatter_hier(x_in, ctx, cfg.collective_id)
    case small_config.CollectiveForm.FLAT:
      out = _reduce_scatter_flat(x_in, ctx, cfg.collective_id)
    case _:
      typing.assert_never(cfg.form)
  return out[: cfg.rows] if cfg.needs_pad else out


def _all_gather_flat(
    x: jax.Array,
    ctx: _CollectiveCtx,
    collective_id: int,
    peer_cores: tuple[tuple[int, ...], ...],
) -> jax.Array:
  """Zero-scratch 1-stage direct-to-output all-gather over `axis_name`."""
  rows, hidden = x.shape
  n = ctx.num_cores

  def kernel(x_ref, o_ref, send_sem, recv_sem):
    me = ctx.me()
    ctx.barrier()
    for c, peers in enumerate(peer_cores):

      @pl.when(jnp.int32(c) == me)
      def _(c=c, peers=peers):
        for j in peers:
          ctx.push(x_ref, o_ref.at[c], send_sem, recv_sem, j)
        o_ref[c] = x_ref[...]

    _wait_bytes_of(o_ref.at[pl.ds(0, n - 1)], recv_sem)
    _wait_bytes_of(o_ref.at[pl.ds(0, n - 1)], send_sem)

  scratch = [pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA]
  out = _call_2d(
      kernel,
      x,
      (n, rows, hidden),
      scratch,
      collective_id,
      f"small_all_gather_flat_r{rows}",
  )
  return out.reshape(n * rows, hidden)


def _all_gather_hier_push_to_chips(
    ctx: _CollectiveCtx,
    x_ref: jax.Ref,
    o_ref: jax.Ref,
    send_sem: jax.Ref,
    recv_sem: jax.Ref,
    core: int,
    peer_chips: tuple[int, ...],
) -> None:
  """Pushes `x_ref` from `core` to matching subcores on the other 3 chips."""
  my_sub = core & 1
  for peer_chip in peer_chips:
    peer = (peer_chip << 1) | my_sub
    ctx.push(x_ref, o_ref.at[core], send_sem, recv_sem, peer)
  o_ref[core] = x_ref[...]


def _all_gather_hier(
    x: jax.Array,
    ctx: _CollectiveCtx,
    collective_id: int,
    peer_chips: tuple[tuple[int, ...], ...],
) -> jax.Array:
  """2-stage 4-chip + intra-chip direct-to-output all-gather on 8 cores."""
  rows, hidden = x.shape
  n = ctx.num_cores

  def kernel(x_ref, o_ref, send1, recv1, send2, recv2):
    me = ctx.me()
    ctx.barrier()
    subcore = me & jnp.int32(1)
    partner = me ^ jnp.int32(1)

    for c in range(n):

      @pl.when(jnp.int32(c) == me)
      def _(c=c):
        _all_gather_hier_push_to_chips(
            ctx, x_ref, o_ref, send1, recv1, c, peer_chips[c >> 1]
        )

    _wait_bytes_of(o_ref.at[pl.ds(0, 3)], recv1)

    for sc in (0, 1):

      @pl.when(subcore == sc)
      def _(sc=sc):
        for chip in range(4):
          sl = o_ref.at[2 * chip + sc]
          ctx.push(sl, sl, send2, recv2, partner)

    _wait_bytes_of(o_ref.at[pl.ds(0, 4)], recv2)
    _wait_bytes_of(o_ref.at[pl.ds(0, 3)], send1)
    _wait_bytes_of(o_ref.at[pl.ds(0, 4)], send2)

  scratch = [pltpu.SemaphoreType.DMA] * 4
  out = _call_2d(
      kernel,
      x,
      (n, rows, hidden),
      scratch,
      collective_id,
      f"small_all_gather_hier_r{rows}",
  )
  return out.reshape(n * rows, hidden)


def small_all_gather(
    x: jax.Array,
    *,
    axis_name: tuple[str, ...],
    form: str | None = None,
    dual_core_chips: bool = True,
    collective_id: int | None = None,
) -> jax.Array:
  """All-gathers `x` (`[rows, hidden]`) along axis 0 across `axis_name`."""
  cfg = small_config.create_config(
      small_plan.OutputCollectiveOp.ALL_GATHER,
      shape=x.shape,
      axis_name=axis_name,
      form=form,
      dual_core_chips=dual_core_chips,
      collective_id=collective_id,
  )
  if cfg.is_single_core:
    return x
  ctx = _CollectiveCtx(axes=cfg.axes, is_single_axis=cfg.is_single_axis)
  n = ctx.num_cores
  hidden = x.shape[1]
  x_pad = jnp.pad(x, ((0, cfg.padded_rows - cfg.rows), (0, 0)))
  match cfg.form:
    case small_config.CollectiveForm.HIER:
      out = _all_gather_hier(x_pad, ctx, cfg.collective_id, cfg.peer_chips)
    case small_config.CollectiveForm.FLAT:
      out = _all_gather_flat(x_pad, ctx, cfg.collective_id, cfg.peer_cores)
    case _:
      typing.assert_never(cfg.form)
  return out.reshape(n, cfg.padded_rows, hidden)[:, : cfg.rows, :].reshape(
      n * cfg.rows, hidden
  )


def output_all_reduce(
    x: jax.Array,
    *,
    axis_name: tuple[str, ...],
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> jax.Array:
  """All-reduces MoE outputs via Pallas ICI on eligible small TPU v7x shapes."""
  plan = small_plan.OutputCollectivePlan.create(
      small_plan.OutputCollectiveOp.ALL_REDUCE,
      shape=x.shape,
      dtype=x.dtype,
      axis_name=axis_name,
      tpu_info=tpu_info,
  )
  match plan.backend:
    case small_plan.OutputBackend.SINGLE_CORE:
      return x
    case small_plan.OutputBackend.PALLAS:
      return small_all_reduce(x, axis_name=axis_name, dual_core_chips=True)
    case small_plan.OutputBackend.XLA:
      return jax.lax.psum(x, axis_name=axis_name)
    case _:
      typing.assert_never(plan.backend)


def output_reduce_scatter(
    x: jax.Array,
    *,
    axis_name: tuple[str, ...],
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> jax.Array:
  """Reduce-scatters MoE outputs via Pallas ICI on eligible TPU v7x shapes."""
  plan = small_plan.OutputCollectivePlan.create(
      small_plan.OutputCollectiveOp.REDUCE_SCATTER,
      shape=x.shape,
      dtype=x.dtype,
      axis_name=axis_name,
      tpu_info=tpu_info,
  )
  match plan.backend:
    case small_plan.OutputBackend.SINGLE_CORE:
      return x
    case small_plan.OutputBackend.PALLAS:
      return small_reduce_scatter(x, axis_name=axis_name, dual_core_chips=True)
    case small_plan.OutputBackend.XLA:
      return jax.lax.psum_scatter(
          x, axis_name=axis_name, scatter_dimension=0, tiled=True
      )
    case _:
      typing.assert_never(plan.backend)


def output_all_gather(
    x: jax.Array,
    *,
    axis_name: tuple[str, ...],
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> jax.Array:
  """All-gathers MoE outputs via Pallas ICI on eligible small TPU v7x shapes."""
  plan = small_plan.OutputCollectivePlan.create(
      small_plan.OutputCollectiveOp.ALL_GATHER,
      shape=x.shape,
      dtype=x.dtype,
      axis_name=axis_name,
      tpu_info=tpu_info,
  )
  match plan.backend:
    case small_plan.OutputBackend.SINGLE_CORE:
      return x
    case small_plan.OutputBackend.PALLAS:
      return small_all_gather(x, axis_name=axis_name, dual_core_chips=True)
    case small_plan.OutputBackend.XLA:
      return jax.lax.all_gather(x, axis_name=axis_name, axis=0, tiled=True)
    case _:
      typing.assert_never(plan.backend)
