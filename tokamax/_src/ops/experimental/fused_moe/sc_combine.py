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
"""SparseCore Pallas kernel for fused_moe decode combine row gather."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from . import sc_routing

# Rows of 32-bit words one subcore gathers per indirect DMA. Bounded so the
# staging buffer (rows x 128 lanes x 4 bytes) stays well inside a subcore's
# VMEM at any caller size.
_SC_ROW_GATHER_MAX_CHUNK = 128


def sc_gather_rows(arrivals: jax.Array, rows: jax.Array) -> jax.Array:
  """`arrivals[rows]` for 8-bit/16-bit [R, lane_blocks, 128] rows, on SC.

  XLA does not offload this gather on its own (its SparseCore gather offload
  takes 32-bit elements only), so at decode sizes it runs as a TensorCore
  fusion. One arrival row is `lane_blocks` sublanes of one TC tile column, so
  the 2D view [R * lane_blocks, 128] has the same bytes in the same order, and
  inside the kernel a 32-bit view of it packs `32 // bits` sublanes per word
  (SparseCore row packing). An arrival row is then `lane_blocks * bits / 32`
  whole 32-bit rows, so the gather moves whole packed rows with no byte
  extraction: index `row * per + j` for `j < per`.

  Args:
    arrivals: [R, lane_blocks, 128] array of an 8-bit (or 4/16-bit) dtype.
    rows: int32 [n] row indices, each in [0, R).

  Returns:
    [n, lane_blocks, 128] array, `arrivals[rows]`.
  """
  recv_rows, lane_blocks, lanes = arrivals.shape
  dtype = arrivals.dtype
  pack = 32 // jax.dtypes.itemsize_bits(dtype)
  if lane_blocks % pack:
    raise ValueError(
        f"lane_blocks {lane_blocks} must be a multiple of the 32-bit packing "
        f"{pack} so an arrival row is whole packed rows"
    )
  n = rows.size
  if n == 0:
    return jnp.empty((0, lane_blocks, lanes), dtype)
  if recv_rows == 0:
    raise ValueError("arrivals must be non-empty when rows is non-empty.")

  mesh, sc_info = sc_routing._vector_subcore_mesh()  # pylint: disable=protected-access
  total_subcores = sc_info.num_cores * sc_info.num_subcores
  per = lane_blocks // pack
  max_word_row = jnp.int32(recv_rows * per - 1)
  flat = arrivals.reshape(recv_rows * lane_blocks, lanes)
  idx = (
      rows.reshape(-1, 1).astype(jnp.int32) * per
      + jnp.arange(per, dtype=jnp.int32)[None, :]
  ).reshape(-1)
  total = n * per
  per_subcore = max(1, -(-total // total_subcores))
  chunk = min(
      _SC_ROW_GATHER_MAX_CHUNK,
      sc_routing._align_up(per_subcore, sc_info.num_lanes),  # pylint: disable=protected-access
  )
  padded = sc_routing._align_up(total, total_subcores * chunk)  # pylint: disable=protected-access
  steps = padded // (total_subcores * chunk)
  if padded != total:
    idx = jnp.pad(idx, (0, padded - total), constant_values=0)

  in_ref = jax.new_ref(flat, memory_space=pltpu.HBM)
  idx_ref = jax.new_ref(idx, memory_space=pltpu.HBM)

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((padded * pack, lanes), dtype),
      mesh=mesh,
      scratch_types=(
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.VMEM((chunk, lanes), jnp.int32),
          pltpu.SemaphoreType.DMA((1,)),
      ),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          needs_layout_passes=True,
          disable_bounds_checks=True,
      ),
      name="sc_gather_arrival_rows",
  )
  def gather_kernel(out_ref, idx_vmem, buf_vmem, sems):
    sem = sems.at[0]
    in_words = in_ref.bitcast(jnp.int32)
    out_words = out_ref.bitcast(jnp.int32)
    sc_id = sc_routing._subcore_id(sc_info)  # pylint: disable=protected-access

    @pl.loop(0, steps)
    def _(step):
      base = (sc_id * steps + step) * chunk
      pltpu.async_copy(idx_ref.at[pl.ds(base, chunk)], idx_vmem, sem).wait()
      idx_vmem[...] = jnp.clip(idx_vmem[...], jnp.int32(0), max_word_row)
      pltpu.async_copy(in_words.at[idx_vmem], buf_vmem, sem).wait()
      pltpu.async_copy(buf_vmem, out_words.at[pl.ds(base, chunk)], sem).wait()

  out = gather_kernel()
  return out[: n * lane_blocks].reshape(n, lane_blocks, lanes)
