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
"""Manual 3-input / 2-output VMEM buffering pipeline loop for Batched RPA.

In attention over Q tiles x K tiles, most steps are fully visible interior
tiles rather than boundary tiles:

        K0         K1         K2         K3
Q0   [boundary]
Q1   [interior] [boundary]
Q2   [interior] [interior] [boundary]
Q3   [interior] [interior] [interior] [boundary]

- Interior: every lane attends to all keys (no mask), writes no KV cache, and
  commits no output.
- Boundary: any lane needs masking (causal diagonal, sliding window, partial KV
  tail, page bitmask), KV stitch/writeback, or final output commit.
"""

from collections.abc import Callable
from typing import Any

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
from tokamax._src.ops.batched_rpa.kernel import memory_ref
from tokamax._src.ops.batched_rpa.kernel import paging


def _rem(val: int | jax.Array, n: int) -> int | jax.Array:
  """Computes remainder modulo `n` for Python ints and JAX arrays/tracers."""
  if isinstance(val, int):
    return val % n
  return jax.lax.rem(val.astype(jnp.int32), n)


def run_manual_triple_buffer(
    total_steps: int | jax.Array,
    compute_fn: Callable[..., Any],
    q_bref: memory_ref.BypassRef,
    o_bref: memory_ref.BypassRef,
    kv_bref: memory_ref.BypassRef,
    lse_bref: memory_ref.BypassRef | None = None,
    page_bitmask_bref: memory_ref.BypassRef | None = None,
    *,
    page_buf: paging.PageIndexBuffer,
    is_interior_step: Callable[[Any], Any] = lambda _: False,
    init_slot_fn: Callable[[int], None] | None = None,
    post_init_fn: Callable[[], None] | None = None,
) -> None:
  """Executes an explicit 3-input / 2-output buffered pipeline over `total_steps`.

  Inputs rotate over `q_bref.in_buffer_count` (3) physical slots:
  - comp_slot = step % in_slots       (slot being computed on)
  - comm_slot = (step + 2) % in_slots (slot fetched two steps ahead)

  Outputs rotate independently over `o_bref.out_buffer_count` (2) slots:
  - out_slot = step % out_slots            (slot being written)
  - wait_out_slot = (step - 2) % out_slots (slot whose writeback is awaited
    before it is reused)

  Page table entries are streamed into SMEM `page_buffer_lead` steps ahead of
  the KV fetch that reads them: while computing `step`, the page windows of
  `step + 2` are awaited right before the KV fetch of `step + 2` is issued, and
  those of `step + 2 + page_buffer_lead` are issued right after it.

  Args:
    total_steps: Total number of pipeline steps to execute.
    compute_fn: Per-step kernel body. Receives `is_interior=True` on interior
      steps and `is_interior=False` on boundary steps.
    q_bref: Fetch-only ref for Q blocks.
    o_bref: Writeback-only ref for attention output.
    kv_bref: Input/output ref for KV cache.
    lse_bref: Optional writeback-only ref for log-sum-exp values, or `None` when
      LSE output is disabled.
    page_bitmask_bref: Optional fetch-only ref for page bitmasks, rotated with
      the Q and KV input slots, or `None` when page bitmasking is disabled.
    page_buf: SMEM buffer of the page table entries `kv_bref` addresses.
    is_interior_step: Predicate `step -> bool` selecting `run_interior` for
      interior steps and `run_boundary` for boundary steps.
    init_slot_fn: Optional callback `init_slot_fn(slot)` invoked right before
      the prologue `copy_in` of input slot `slot` (`slot` in `{0, 1}`), so slot
      1 initialization overlaps with slot 0's prologue DMAs.
    post_init_fn: Optional callback invoked right after both prologue `copy_in`
      pairs are issued, so the remaining initialization overlaps with both
      in-flight prologue DMAs.
  """
  in_slots = q_bref.in_buffer_count
  out_slots = o_bref.out_buffer_count
  assert (in_slots, kv_bref.in_buffer_count, out_slots) == (3, 3, 2)
  page_lead = page_buf.cfgs.page_buffer_lead
  page_head = page_buf.cfgs.page_prefetch_steps
  assert page_lead >= 1
  assert page_head == 2
  assert page_buf.cfgs.page_buffer_slots >= in_slots + page_lead
  if lse_bref is not None:
    assert lse_bref.out_buffer_count == out_slots

  if page_bitmask_bref is not None:
    assert page_bitmask_bref.in_buffer_count == in_slots

  for bref in (q_bref, kv_bref, o_bref, lse_bref, page_bitmask_bref):
    if bref is not None:
      bref.open()

  with jax.named_scope("ep_initialize"):
    page_buf.copy_in_head(total_steps)
    for page_step in range(page_head, 2 + page_lead):
      page_buf.copy_in(page_step, total_steps)
    for slot in range(2):
      if init_slot_fn is not None:
        init_slot_fn(slot)
      q_bref.copy_in(slot, slot, total_steps)
      page_buf.wait_in_head(slot)
      kv_bref.copy_in(slot, slot, total_steps)
      if page_bitmask_bref is not None:
        page_bitmask_bref.copy_in(slot, slot, total_steps)
    if post_init_fn is not None:
      post_init_fn()

  @pl.loop(0, total_steps)
  def steady_state(step):
    comp_slot = _rem(step, in_slots)
    comm_slot = _rem(step + 2, in_slots)
    out_slot = _rem(step, out_slots)
    wait_out_slot = _rem(step - 2, out_slots)

    with jax.named_scope("wait_in_q_kv"):
      q_bref.wait_in(step, comp_slot, total_steps)
      kv_bref.wait_in(step, comp_slot, total_steps)
      if page_bitmask_bref is not None:
        page_bitmask_bref.wait_in(step, comp_slot, total_steps)

    with jax.named_scope("wait_out_o"):
      o_bref.wait_out(step - 2, wait_out_slot, total_steps)
      if lse_bref is not None:
        lse_bref.wait_out(step - 2, wait_out_slot, total_steps)

    def start_next_fetch():
      q_bref.copy_in(step + 2, comm_slot, total_steps)
      page_buf.wait_in(step + 2)
      kv_bref.copy_in(step + 2, comm_slot, total_steps)
      if page_bitmask_bref is not None:
        page_bitmask_bref.copy_in(step + 2, comm_slot, total_steps)
      page_buf.copy_in(step + 2 + page_lead, total_steps)

    def run_interior():
      with jax.named_scope("ep_run_interior_kernel"):
        compute_fn(
            step,
            comp_slot,
            total_steps,
            out_slot=out_slot,
            start_next_fetch=start_next_fetch,
            start_kv_writeback=lambda: None,
            is_interior=True,
        )

    def run_boundary():
      with jax.named_scope("ep_run_kernel"):
        compute_fn(
            step,
            comp_slot,
            total_steps,
            out_slot=out_slot,
            start_next_fetch=start_next_fetch,
            start_kv_writeback=lambda: kv_bref.copy_out(
                step, comp_slot, total_steps
            ),
            is_interior=False,
        )
        with jax.named_scope("wait_out_kv"):
          kv_bref.wait_out(step, comp_slot, total_steps)
        o_bref.copy_out(step, out_slot, total_steps)
        if lse_bref is not None:
          lse_bref.copy_out(step, out_slot, total_steps)

    jax.lax.cond(is_interior_step(step), run_interior, run_boundary)

  with jax.named_scope("epilogue"):
    last_two = total_steps - 2
    last_one = total_steps - 1
    o_bref.wait_out(last_two, _rem(last_two, out_slots), total_steps)
    if lse_bref is not None:
      lse_bref.wait_out(last_two, _rem(last_two, out_slots), total_steps)
    o_bref.wait_out(last_one, _rem(last_one, out_slots), total_steps)
    if lse_bref is not None:
      lse_bref.wait_out(last_one, _rem(last_one, out_slots), total_steps)
    for i in range(page_lead):
      page_buf.wait_in(total_steps + 2 + i)

  for bref in (q_bref, kv_bref, o_bref, lse_bref, page_bitmask_bref):
    if bref is not None:
      bref.close()
