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
"""Fused bitonic union-merge and compaction kernel on TPU TensorCore."""

# Dimensions.
#   B         batch rows
#   N         row length (power of 2 >= MIN_ROW_LEN)
#   G         rows packed per pipeline step (divides B)
#   nb_steps  pipeline grid extent: B // G
#   rows      VMEM sublane rows per step: (N // LANES) * G
#   LANES     128 (fixed TPU VPU lane width)

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import functools
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

LANES = 128
MIN_ROW_LEN = 8 * LANES


@contextlib.contextmanager
def _tpu_mesh_context(interpret: bool):
  """Provides an abstract TPU mesh when running interpret mode off-TPU."""
  if (
      interpret
      and not pltpu.is_tpu_device()
      and jax.sharding.get_abstract_mesh().empty
  ):
    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
      yield
  else:
    yield


def _tensorcore_mesh(interpret: bool) -> pltpu.TensorCoreMesh:
  """Returns the TensorCore mesh, pinning 1 core in interpret mode."""
  # HLO interpret mode (`interpret=True`) executes without a sharded mesh axis
  # environment, so pin 1 core and omit `core_axis_name` below.
  if interpret:
    return pltpu.TensorCoreMesh(axis_name="core", num_cores=1)
  return pltpu.TensorCoreMesh(axis_name="core")


def _run_row_pipeline(
    body: Callable[..., None],
    inputs: Sequence[jax.Array],
    out_dtypes: Sequence[jax.typing.DTypeLike],
    *,
    nb_steps: int,
    rows: int,
    interpret: bool,
    name: str,
) -> Any:
  """Launches a 1D parallel TensorCore pipeline over `[nb_steps, rows, LANES]`."""
  spec = pl.BlockSpec((1, rows, LANES), lambda i: (i, 0, 0))
  in_specs = [spec] * len(inputs)
  if len(out_dtypes) == 1:
    out_specs = spec
    out_type: Any = jax.ShapeDtypeStruct((nb_steps, rows, LANES), out_dtypes[0])
  else:
    out_specs = [spec] * len(out_dtypes)
    out_type = tuple(
        jax.ShapeDtypeStruct((nb_steps, rows, LANES), dtype)
        for dtype in out_dtypes
    )

  with _tpu_mesh_context(interpret):
    mesh = _tensorcore_mesh(interpret)
    core_axis_name = "core" if mesh.num_cores > 1 else None

    def _kernel(*hbm_refs) -> None:
      pltpu.emit_pipeline(
          body,
          grid=(nb_steps,),
          in_specs=in_specs,
          out_specs=out_specs,
          core_axis_name=core_axis_name,
          dimension_semantics=(pltpu.PARALLEL,),
          _explicit_indices=True,
      )(*hbm_refs)

    return pl.kernel(
        _kernel,
        out_type=out_type,
        mesh=mesh,
        interpret=interpret,
        name=name,
    )(*inputs)


def _is_power_of_two(x: int) -> bool:
  return x > 0 and (x & (x - 1)) == 0


def _validate_row_args(b: int, n: int, g: int) -> None:
  if g <= 0:
    raise ValueError(f"Row group g must be positive, got {g}.")
  if b <= 0 or b % g != 0:
    raise ValueError(
        f"Batch rows ({b}) must be positive and divisible by g ({g})."
    )
  if n < MIN_ROW_LEN or n % MIN_ROW_LEN != 0 or not _is_power_of_two(n):
    raise ValueError(
        f"Row length ({n}) must be a power of 2 >= {MIN_ROW_LEN}."
    )


def _stage(
    x: jax.Array,
    d: int,
    size: int,
    ri: jax.Array,
    ci: jax.Array,
    rl: jax.Array,
) -> jax.Array:
  """One compare-exchange stage at distance `d` inside blocks of `size`."""
  rows = x.shape[0]
  if d >= LANES:
    dr = d // LANES
    up = pltpu.roll(x, rows - dr, 0)
    down = pltpu.roll(x, dr, 0)
    upper = (ri & dr) != 0
  else:
    up = pltpu.roll(x, LANES - d, 1)
    down = pltpu.roll(x, d, 1)
    upper = (ci & d) != 0
  partner = jnp.where(upper, down, up)
  if size >= LANES:
    asc = (rl & (size // LANES)) == 0
  else:
    asc = (ci & size) == 0
  keep_min = upper != asc
  return jnp.where(keep_min, jnp.minimum(x, partner), jnp.maximum(x, partner))


def _shl(x: jax.Array, s: int, ci: jax.Array, rows: int) -> jax.Array:
  """Row-major left shift `y[i] = x[i + s]` (wraps; callers mask the tail)."""
  if s >= LANES:
    return pltpu.roll(x, rows - s // LANES, 0)
  a = pltpu.roll(x, LANES - s, 1)
  b = pltpu.roll(a, rows - 1, 0)
  return jnp.where(ci < LANES - s, a, b)


def _shr(x: jax.Array, s: int, ci: jax.Array) -> jax.Array:
  """Row-major right shift `y[i] = x[i - s]` (wraps; callers mask the head)."""
  if s >= LANES:
    return pltpu.roll(x, s // LANES, 0)
  a = pltpu.roll(x, s, 1)
  b = pltpu.roll(a, 1, 0)
  return jnp.where(ci >= s, a, b)


def _compact_body(
    k: jax.Array,
    v: jax.Array,
    keep: jax.Array,
    fi: jax.Array,
    ci: jax.Array,
    rows: int,
    n: int,
    empty: int,
) -> tuple[jax.Array, jax.Array]:
  """Stably compacts kept `(k, v)` entries to the front using log2(n) shifts."""
  hole = 1 - keep
  incl = hole
  s = 1
  while s < n:
    incl = incl + jnp.where(fi >= s, _shr(incl, s, ci), 0)
    s *= 2
  d = incl - hole
  occ = keep
  k = jnp.where(occ == 1, k, empty)
  v = jnp.where(occ == 1, v, 0)
  s, bit = 1, 0
  while s < n:
    mv = occ & jnp.right_shift(d, bit) & 1
    inc = jnp.where(fi + s < n, _shl(mv, s, ci, rows), 0)
    stay = occ & (1 - mv)
    k = jnp.where(
        inc == 1, _shl(k, s, ci, rows), jnp.where(stay == 1, k, empty)
    )
    v = jnp.where(inc == 1, _shl(v, s, ci, rows), jnp.where(stay == 1, v, 0))
    d = jnp.where(inc == 1, _shl(d, s, ci, rows), d)
    occ = inc | stay
    s, bit = s * 2, bit + 1
  return k, v


def _kernel_union(
    step: pltpu.PipelineStep,
    # Inputs.
    x_ref,   # [1, rows, 128] i32  fixed TPU lane width
    # Outputs.
    ko_ref,  # [1, rows, 128] i32
    vo_ref,  # [1, rows, 128] i32
    *,
    n: int,
    run: int,
    r_bits: int,
    qb: int,
    num_keys: int,
    empty: int,
) -> None:
  """Merges sorted packed `(key << r_bits | r)` runs, ORs membership, compacts."""
  del step
  x = x_ref[0]
  rows = x.shape[0]
  ri = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 0)
  ci = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 1)
  rl = ri & (n // LANES - 1)
  fi = rl * LANES + ci
  size = 2 * run
  while size <= n:
    d = size // 2
    while d >= 1:
      x = _stage(x, d, size, ri, ci, rl)
      d //= 2
    size *= 2
  skey = jnp.right_shift(x, r_bits)
  mem = jnp.left_shift(1, x & ((1 << r_bits) - 1))
  step_width = 1
  while step_width < qb:
    sk = jnp.where(fi + step_width < n, _shl(skey, step_width, ci, rows), -1)
    mm = jnp.where(fi + step_width < n, _shl(mem, step_width, ci, rows), 0)
    mem = mem | jnp.where(sk == skey, mm, 0)
    step_width *= 2
  prev = jnp.where(fi >= 1, _shr(skey, 1, ci), -1)
  keep = ((skey != prev) & (skey >= 0) & (skey < num_keys)).astype(jnp.int32)
  ko_ref[0], vo_ref[0] = _compact_body(skey, mem, keep, fi, ci, rows, n, empty)


def union_rows(
    packed: jax.Array,
    run: int,
    *,
    r_bits: int,
    qb: int,
    num_keys: int,
    empty: int,
    g: int = 1,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Fuses bitonic merge, equal-key membership OR, and compaction in VMEM.

  Preconditions:
    - Each row of `packed` must consist of pre-sorted ascending runs of length
      `run` (with invalid sentinel words at each run's tail).
    - Valid keys within each run must be distinct so merged equal-key runs have
      length `<= qb`; longer equal-key runs drop membership bits in the
      `step_width < qb` OR loop.
    - Requires a TPU device unless `interpret=True`.

  Args:
    packed: `[B, n]` int32 packed words `(key << r_bits) | r`, composed of
      ascending runs of length `run`.
    run: Length of each ascending input run (power of 2, `1 <= run <= n`).
    r_bits: Number of low bits holding the in-block query index `r`
      (`1 <= r_bits <= 5`).
    qb: Number of queries per block (`1 <= qb <= 32`, `qb <= 1 << r_bits`).
    num_keys: Total number of valid keys (sentinel key >= `num_keys`).
    empty: Sentinel key written to compacted tail slots.
    g: Number of rows packed per Pallas pipeline step.
    interpret: Whether to run Pallas in interpret mode off-TPU.

  Returns:
    `(ukey, umem)` int32 arrays of shape `[B, n]` with tail `(empty, 0)`.
  """
  if packed.ndim != 2:
    raise ValueError(f"Expected 2D array [B, n], got shape {packed.shape}.")
  if packed.dtype != jnp.int32:
    raise ValueError(f"Expected int32 dtype for packed, got {packed.dtype}.")
  b, n = packed.shape
  _validate_row_args(b, n, g)
  if not _is_power_of_two(run) or run > n:
    raise ValueError(f"run ({run}) must be a power of 2 in [1, {n}].")
  if r_bits <= 0 or r_bits > 5 or qb <= 0 or qb > (1 << r_bits):
    raise ValueError(
        f"Invalid (r_bits={r_bits}, qb={qb}): require 1 <= r_bits <= 5 and"
        " 1 <= qb <= 2^r_bits."
    )
  if num_keys <= 0:
    raise ValueError(f"num_keys must be positive, got {num_keys}.")
  if (num_keys + 1) << r_bits >= 2**31:
    raise ValueError(
        f"num_keys={num_keys} with r_bits={r_bits} overflows signed 32-bit"
        " packing."
    )
  if run < n:
    y = packed.reshape(b, n // (2 * run), 2, run)
    y = jnp.concatenate([y[:, :, :1], y[:, :, 1:, ::-1]], axis=2).reshape(b, n)
  else:
    y = packed
  nb_steps = b // g
  rows = (n // LANES) * g
  ko, vo = _run_row_pipeline(
      functools.partial(
          _kernel_union,
          n=n,
          run=run,
          r_bits=r_bits,
          qb=qb,
          num_keys=num_keys,
          empty=empty,
      ),
      (y.reshape(nb_steps, rows, LANES),),
      (jnp.int32, jnp.int32),
      nb_steps=nb_steps,
      rows=rows,
      interpret=interpret,
      name="sparse_mla_union_rows",
  )
  return ko.reshape(b, n), vo.reshape(b, n)
