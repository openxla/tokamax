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
"""Test helpers: write and read PLE conv windows in pool blocks.

Pallas calls, like the kernel: XLA ops that produce fp8 arrays canonicalize NaN
and subnormal bytes, so only DMAs may touch the pool's raw bits.
"""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.ple import ple_gate_conv

# pylint: disable=protected-access


def windows_to_pool(
    pool: jax.Array,
    block_ids: jax.Array,
    windows: jax.Array,
    context: jax.Array,
) -> jax.Array:
  """Writes bf16 [R, W, SD] windows and i32 [R, 2] contexts into their blocks."""

  def body(ids_ref, ctx_ref, win_ref, _, pool_ref, buf, sem):
    r = pl.program_id(0)

    @_for_window_cols(win_ref.shape[-1])
    def _(cols):
      ple_gate_conv._BlockView(buf).write_tile(cols, win_ref[0, :, cols])

    ple_gate_conv._BlockView(buf).write_context(ctx_ref[r, 0], ctx_ref[r, 1])
    _sync_copy(buf, _pool_window(pool_ref, ids_ref[r], buf), sem)

  return _pool_window_call(
      body, pool, (block_ids, context.astype(jnp.int32)), windows, write=True
  )


def pool_to_windows(
    pool: jax.Array, block_ids: jax.Array, hc_hidden: int, window: int = 9
) -> jax.Array:
  """bf16 [R, window, SD] windows of the given blocks."""

  def body(ids_ref, pool_ref, win_ref, buf, sem):
    _sync_copy(_pool_window(pool_ref, ids_ref[pl.program_id(0)], buf), buf, sem)

    @_for_window_cols(hc_hidden)
    def _(cols):
      win_ref[0, :, cols] = ple_gate_conv._BlockView(buf).read_tile(cols)[
          :window
      ]

  windows = jax.ShapeDtypeStruct(
      (len(block_ids), window, hc_hidden), jnp.bfloat16
  )
  return _pool_window_call(body, pool, (block_ids,), windows, write=False)


def _pool_window_call(body, pool, scalars, windows, *, write: bool):
  """One grid step per request: VMEM block buffer <-> its pool block."""
  rows = ple_gate_conv._window_rows(pool, windows.shape[-1]) + 1  # + context.
  any_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  win_spec = pl.BlockSpec((1, *windows.shape[1:]), lambda r, *_: (r, 0, 0))
  return pl.pallas_call(
      body,
      out_shape=pool if write else windows,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=len(scalars),
          grid=(len(scalars[0]),),
          in_specs=[win_spec, any_spec] if write else [any_spec],
          out_specs=any_spec if write else win_spec,
          scratch_shapes=[
              pltpu.VMEM((rows, *pool.shape[2:]), pool.dtype),
              pltpu.SemaphoreType.DMA,
          ],
      ),
      input_output_aliases={len(scalars) + 1: 0} if write else {},
  )(*scalars, *((windows, pool) if write else (pool,)))


def _pool_window(pool_ref, block, buf):
  return pool_ref.at[block, pl.ds(0, buf.shape[0])]


def _sync_copy(src, dst, sem) -> None:
  copy = pltpu.make_async_copy(src, dst, sem)
  copy.start()
  copy.wait()


def _for_window_cols(hc_hidden: int):
  """Decorator: runs body_fn(cols) for each lane column block."""
  lanes = pltpu.get_tpu_info().num_lanes

  def run(body_fn):
    @pl.loop(0, hc_hidden // lanes)
    def _(c):
      body_fn(pl.ds(pl.multiple_of(c * lanes, lanes), lanes))

  return run
