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


def _row_gather_chunk_and_steps(
    total: int, total_subcores: int, num_lanes: int
) -> tuple[int, int, int]:
  """Picks balanced lane-aligned VMEM chunk and step counts to minimize padding."""
  per_subcore = max(1, (total + total_subcores - 1) // total_subcores)
  steps = max(
      1,
      (per_subcore + _SC_ROW_GATHER_MAX_CHUNK - 1) // _SC_ROW_GATHER_MAX_CHUNK,
  )
  per_step = (per_subcore + steps - 1) // steps
  chunk = sc_routing.align_up(per_step, num_lanes)
  padded = total_subcores * chunk * steps
  return chunk, padded, steps


def can_sc_gather_rows(lane_blocks: int, dtype) -> bool:
  """Returns whether `sc_gather_rows` supports `(lane_blocks, dtype)`."""
  if not sc_routing.supports_hbm4b_sc() or lane_blocks <= 0:
    return False
  bits = jax.dtypes.itemsize_bits(dtype)
  return bits <= 32 and 32 % bits == 0 and lane_blocks % (32 // bits) == 0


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
  if arrivals.ndim != 3:
    raise ValueError(
        f"arrivals must be 3D [R, lane_blocks, 128]; got shape {arrivals.shape}"
    )
  recv_rows, lane_blocks, lanes = arrivals.shape
  if lanes != 128:
    raise ValueError(f"arrivals last dim must be 128; got {lanes}")
  dtype = arrivals.dtype
  bits = jax.dtypes.itemsize_bits(dtype)
  if bits > 32 or 32 % bits != 0:
    raise ValueError(
        f"dtype {dtype} ({bits}-bit) is not supported; bit width must divide 32"
    )
  pack = 32 // bits
  if lane_blocks <= 0 or lane_blocks % pack:
    raise ValueError(
        f"lane_blocks {lane_blocks} must be a positive multiple of the 32-bit "
        f"packing {pack} so an arrival row is whole packed rows"
    )
  n = rows.size
  if n == 0:
    return jnp.empty((0, lane_blocks, lanes), dtype)
  if recv_rows == 0:
    raise ValueError("arrivals must be non-empty when rows is non-empty.")

  mesh, sc_info = sc_routing.vector_subcore_mesh()
  total_subcores = sc_info.num_cores * sc_info.num_subcores
  per = lane_blocks // pack
  flat = arrivals.reshape(recv_rows * lane_blocks, lanes)
  clamped_rows = jnp.clip(
      rows.reshape(-1).astype(jnp.int32), jnp.int32(0), jnp.int32(recv_rows - 1)
  )
  idx = (
      clamped_rows[:, None] * per
      + jnp.arange(per, dtype=jnp.int32)[None, :]
  ).reshape(-1)
  total = n * per
  chunk, padded, steps = _row_gather_chunk_and_steps(
      total, total_subcores, sc_info.num_lanes
  )
  if padded != total:
    # Spread padded indices across valid rows to avoid HBM bank conflicts on
    # row 0; these tail outputs are sliced off below.
    pad_idx = jnp.arange(padded - total, dtype=jnp.int32) % (recv_rows * per)
    idx = jnp.concatenate([idx, pad_idx], axis=0)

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
    sc_id = sc_routing.subcore_id(sc_info)

    @pl.loop(0, steps)
    def _(step):
      base = (sc_id * steps + step) * chunk
      pltpu.async_copy(idx_ref.at[pl.ds(base, chunk)], idx_vmem, sem).wait()
      pltpu.async_copy(in_words.at[idx_vmem], buf_vmem, sem).wait()
      pltpu.async_copy(buf_vmem, out_words.at[pl.ds(base, chunk)], sem).wait()

  out = gather_kernel()
  return out[: n * lane_blocks].reshape(n, lane_blocks, lanes)
