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
"""Unit lower-triangular solvers for chunked GDN."""

from collections.abc import Mapping, Sequence
import dataclasses

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.causal_conv1d_gated_delta_rule import fp8_matmul

# Fixed power-of-two scales keeping bounded coupling entries L and block
# inverses M inside the float8_e4m3fn normal range without per-element divides:
#   S_L scales strictly lower coupling L before casting to FP8/BF16,
#   S_D scales diagonal block inverses M and solved outputs u,
#   LY_INV = 1 / (S_L * S_D) removes both factors after (S_L * L) @ (S_D * ...).
S_L = 32.0
S_D = 8.0
LY_INV = 1.0 / (S_L * S_D)

_MM_DIMS = (((1,), (0,)), ((), ()))
# Storage dtypes for `L` and the block inverses: bfloat16 runs the 16-bit
# matrix-unit path, the FP8 dtypes run the two-limb FP8 path.
_SUPPORTED_DTYPES = frozenset({
    jnp.dtype(jnp.bfloat16),
    jnp.dtype(jnp.float8_e4m3fn),
    jnp.dtype(jnp.float8_e5m2),
})


def _check_storage_dtype(dtype: jnp.dtype) -> jnp.dtype:
  """Returns `dtype`, which must be one of `_SUPPORTED_DTYPES`."""
  dtype = jnp.dtype(dtype)
  if dtype not in _SUPPORTED_DTYPES:
    raise ValueError(
        f"dtype must be bfloat16, float8_e4m3fn, or float8_e5m2; got {dtype}."
    )
  return dtype


def _admission_tile_rows(tpu_info: pltpu.TpuInfo) -> int:
  """Rows of the tallest vector tile among the supported storage dtypes.

  Chunk admission uses this for every dtype, so a chunk that is accepted in
  one mode is accepted in the others.
  """
  return max(tpu_info.get_sublane_tiling(dtype) for dtype in _SUPPORTED_DTYPES)


def _block_doubling_geometry_error(
    chunk: int,
    *,
    tpu_info: pltpu.TpuInfo,
    target_block_size: int,
) -> str | None:
  """Returns a validation error for block-doubling geometry, or `None`.

  The hardware sizes (sublanes, lanes, rows per vector tile) come from
  `tpu_info`; see `BlockDoublingSolver.__init__`.
  """
  base_block_size = tpu_info.num_sublanes
  num_lanes = tpu_info.num_lanes
  tile_rows = _admission_tile_rows(tpu_info)
  if base_block_size < 2 or (base_block_size & (base_block_size - 1)):
    return (
        "num_sublanes must be a power of two >= 2; got"
        f" num_sublanes={base_block_size}."
    )
  if num_lanes < base_block_size or (num_lanes & (num_lanes - 1)):
    return (
        "num_lanes must be a power of two >= num_sublanes; got"
        f" num_lanes={num_lanes}, num_sublanes={base_block_size}."
    )
  if (
      chunk < tile_rows
      or chunk % tile_rows
      or (chunk > num_lanes and chunk % num_lanes)
  ):
    return (
        f"Block-doubling GDN requires chunk_size >= {tile_rows}, divisible by"
        f" {tile_rows}, and divisible by {num_lanes} when > {num_lanes}; got"
        f" chunk_size={chunk}."
    )
  min_target = 2 * base_block_size
  if target_block_size < min_target or (
      target_block_size & (target_block_size - 1)
  ):
    return (
        f"target_block_size must be a power of two >= {min_target}; got"
        f" target_block_size={target_block_size}."
    )
  tb = min(target_block_size, chunk)
  if tb < min_target or (tb & (tb - 1)):
    return (
        "Effective target block size min(target_block_size, chunk_size)="
        f"{tb} must be a power of two >= {min_target} (chunk_size={chunk}, "
        f"target_block_size={target_block_size})."
    )
  if chunk % tb:
    return (
        f"chunk_size={chunk} must be divisible by effective target block size"
        f" {tb}."
    )
  return None


def supports_block_doubling_chunk(
    chunk: int,
    *,
    tpu_info: pltpu.TpuInfo,
    target_block_size: int,
) -> bool:
  """Whether `BlockDoublingSolver` admits `chunk` on `tpu_info`, in any mode."""
  return (
      _block_doubling_geometry_error(
          chunk, tpu_info=tpu_info, target_block_size=target_block_size
      )
      is None
  )


@dataclasses.dataclass(frozen=True)
class _PackedBitMask:
  """Packed uint8 or uint16 bitmask for fast bitwise-AND zeroing.

  Attributes:
    u_mask: All-ones/all-zeros uint8 or uint16 bitmask matching the target 1- or
      2-byte dtype width.
  """

  u_mask: jax.Array

  def apply(self, x: jax.Array) -> jax.Array:
    """Zeros false positions of `x` via bitwise AND."""
    u = jax.lax.bitcast_convert_type(x, self.u_mask.dtype)
    return jax.lax.bitcast_convert_type(
        jnp.bitwise_and(u, self.u_mask), x.dtype
    )


def _pack_bitmask(mask: jax.Array, dtype: jnp.dtype) -> _PackedBitMask:
  """Builds a `_PackedBitMask` for 1- or 2-byte `dtype`."""
  itemsize = jnp.dtype(dtype).itemsize
  if itemsize == 1:
    u_mask = jnp.where(mask, jnp.uint8(0xFF), jnp.uint8(0))
  elif itemsize == 2:
    u_mask = jnp.where(mask, jnp.uint16(0xFFFF), jnp.uint16(0))
  else:
    raise ValueError(
        f"_pack_bitmask requires a 1- or 2-byte dtype; got {dtype}."
    )
  return _PackedBitMask(u_mask=u_mask)


def _interleave_odd_blocks(
    x: jax.Array, zero_b: jax.Array, b: int, m: int
) -> jax.Array:
  """Interleaves `m` zero `[b, N]` blocks ahead of the `m` strips of `x`."""
  # Aligns odd-row coupling strips with odd columns of M_odd in [chunk, chunk].
  if m == 1:
    return jnp.concat([zero_b, x], axis=0)
  parts = []
  for p in range(m):
    parts.append(zero_b)
    parts.append(x[p * b : (p + 1) * b])
  return jnp.concat(parts, axis=0)


def _repeat_rows(x: jax.Array, reps: int) -> jax.Array:
  """Stacks `reps` copies of `x` on top of each other."""
  return x if reps == 1 else jnp.concat([x] * reps, axis=0)


def _split_high_low_clamped(
    x: jax.Array, fp8_dtype: jnp.dtype | None
) -> list[jax.Array]:
  """Splits `x` into high/low operands, clamping FP8 values to finite range."""
  if fp8_dtype is not None:
    # Cast to 16-bit bfloat16 before clamping so `clip` uses half as many
    # vector registers; both FP8 maxes (448 and 57344) are exact in bfloat16,
    # and values past them would otherwise cast to NaN (e4m3fn) or +/-inf
    # (e5m2, whose high - low residual then cancels to NaN).
    x = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    limit = jnp.bfloat16(float(jnp.finfo(fp8_dtype).max))
    x = jnp.clip(x, -limit, limit)
  return fp8_matmul.split_high_low(x, fp8_dtype, truncate_e4m3=True)


def _residual_high_low(
    rhs_bf16: jax.Array, ly_raw: jax.Array, fp8_dtype: jnp.dtype | None
) -> list[jax.Array]:
  """Subtracts scaled lower-block coupling and splits into high/low operands."""
  ly_s = ly_raw * LY_INV
  # FP8 mode subtracts in bfloat16 to cut float32 vector register pressure;
  # BF16 mode keeps float32 subtraction before the final cast.
  residual = (
      rhs_bf16 - ly_s.astype(jnp.bfloat16)
      if fp8_dtype is not None
      else rhs_bf16.astype(jnp.float32) - ly_s
  )
  return _split_high_low_clamped(residual, fp8_dtype)


def _pad_block_rows(
    y_limbs: list[jax.Array], bi: int, num_tb: int, tb: int
) -> list[jax.Array]:
  """Zero-pads block `bi` into `[num_tb * tb, v_dim]` for a full-width dot."""
  dtype = y_limbs[0].dtype
  v_dim = y_limbs[0].shape[1]
  z_head = jnp.zeros((bi * tb, v_dim), dtype=dtype) if bi > 0 else None
  z_tail = (
      jnp.zeros(((num_tb - 1 - bi) * tb, v_dim), dtype=dtype)
      if bi + 1 < num_tb
      else None
  )
  return [
      jnp.concat([p for p in (z_head, yl, z_tail) if p is not None], axis=0)
      for yl in y_limbs
  ]


class DoubledSolveState:
  """Per-head solved `S_D * u` state with deferred final-block splitting.

  Holding the final block as float32 until `pop_u_limbs` is called keeps fewer
  8-bit arrays live in on-chip memory (VMEM) during the per-head tail loop.
  """

  def __init__(
      self,
      fp8_dtype: jnp.dtype | None,
      last_du_map: dict[int, jax.Array],
      prefix_u_map: dict[int, list[list[jax.Array]]] | None = None,
  ):
    """Stores solved prefix blocks and the unsplit final block per head.

    Args:
      fp8_dtype: 8-bit FP8 operand dtype, or `None` for 16-bit bfloat16 mode.
      last_du_map: Per-head final-block `S_D * u` values in float32.
      prefix_u_map: Optional per-head already-split `[high, low]` prefix blocks
        preceding the final block.
    """
    self._fp8_dtype = fp8_dtype
    self._last_du_map = last_du_map
    self._prefix_u_map = prefix_u_map

  def pop_u_limbs(self, v: int) -> list[jax.Array]:
    """Pops and returns the `[chunk, v_dim]` high/low operands of `S_D * u`."""
    last_u = _split_high_low_clamped(self._last_du_map.pop(v), self._fp8_dtype)
    if self._prefix_u_map is None:
      return last_u
    parts = self._prefix_u_map.pop(v) + [last_u]
    return [
        jnp.concat([ub[t] for ub in parts], axis=0) for t in range(len(last_u))
    ]


class BlockDoublingSolver:
  """Stage-major matrix-unit Schur block-doubling triangular solver.

  Inverts `base_block_size`-row diagonal blocks on the vector unit (VPU),
  doubles them to `min(target_block_size, chunk)` rows on the matrix unit (MXU)
  via Schur complements (adapting Bao et al.,
  https://arxiv.org/abs/2611.01426), and solves `(I + L) @ u = rhs` across a
  group of heads.

  Attributes:
    chunk: Chunk length in tokens.
    base_block_size: Base diagonal block size inverted on the vector unit (the
      TPU sublane count).
    tile_rows: Rows in one vector tile of `lm_dtype`. Smaller blocks are padded
      up to this height before the matrix-unit dots.
    tb: Effective doubled diagonal block size (`min(target_block_size, chunk)`).
    lm_dtype: Storage dtype for `L` and the doubled diagonal inverses: bfloat16,
      or an FP8 dtype.
    fp8_dtype: `lm_dtype` in FP8 mode, else `None`; the form the `fp8_matmul`
      helpers take.
  """

  def __init__(
      self,
      chunk: int,
      dtype: jnp.dtype,
      *,
      tpu_info: pltpu.TpuInfo,
      target_block_size: int,
  ):
    """Initializes block-size geometry and base diagonal-inverse constants.

    Args:
      chunk: Chunk length in tokens. Must be a multiple of the FP8 tile height
        and of `min(target_block_size, chunk)`, and of the lane count when
        larger than it.
      dtype: Storage dtype for `L` and the block inverses. bfloat16 runs the
        16-bit matrix-unit path; an FP8 dtype runs the two-limb FP8 path.
      tpu_info: The target TPU (`pltpu.get_tpu_info()`, or
        `pltpu.get_tpu_info_for_chip` off-device). Supplies the sublane count
        (the base block size), the lane count, and the rows per vector tile of
        the storage dtype and of bfloat16.
      target_block_size: Largest diagonal block size reached by doubling (power
        of two >= twice the sublane count).
    """
    lm_dtype = _check_storage_dtype(dtype)
    err = _block_doubling_geometry_error(
        chunk, tpu_info=tpu_info, target_block_size=target_block_size
    )
    if err is not None:
      raise ValueError(err)
    base_block_size = tpu_info.num_sublanes
    num_lanes = tpu_info.num_lanes
    self.chunk = chunk
    self.base_block_size = base_block_size
    self.tile_rows = tpu_info.get_sublane_tiling(lm_dtype)
    self.tb = min(target_block_size, chunk)
    self.lm_dtype = lm_dtype
    self.fp8_dtype = lm_dtype if lm_dtype.itemsize == 1 else None
    self._bf16_tile_rows = tpu_info.get_sublane_tiling(jnp.dtype(jnp.bfloat16))
    # A strip holds strip // base_block_size diagonal blocks side by side in
    # one [base_block_size, strip] array (strip <= num_lanes), so the base
    # block inversion runs on all of them at once across the lanes.
    self._strip = min(chunk, num_lanes)

  def _stage_sizes(self) -> list[int]:
    sizes = []
    b = self.base_block_size
    while b < self.tb:
      sizes.append(b)
      b *= 2
    return sizes

  def _pack_mask(self, mask: jax.Array) -> _PackedBitMask:
    return _pack_bitmask(mask, self.lm_dtype)

  def _stage_dtype(self, rows: int) -> jnp.dtype:
    """Returns the dtype a float32 block with `rows` rows is kept in.

    In FP8 mode a block is cast to bfloat16 as soon as its rows fill whole
    bfloat16 tiles; casting a partial tile straight from float32 to FP8 costs
    extra shuffles. Everything else stays float32.
    """
    if self.fp8_dtype is not None and rows % self._bf16_tile_rows == 0:
      return jnp.dtype(jnp.bfloat16)
    return jnp.dtype(jnp.float32)

  # The index arrays below are built when a method runs, not in __init__, so
  # they are traced inside whichever jit or Pallas kernel uses the solver
  # instead of being captured as device buffers from outside it.

  def _chunk_index_grids(self) -> tuple[jax.Array, jax.Array]:
    """Row and column index grids of one `[chunk, chunk]` matrix."""
    shape = (self.chunk, self.chunk)
    return (
        jax.lax.broadcasted_iota(jnp.int32, shape, 0),
        jax.lax.broadcasted_iota(jnp.int32, shape, 1),
    )

  def _strip_index_grids(self) -> tuple[jax.Array, jax.Array]:
    """Row and lane index grids of one `[base_block_size, strip]` strip."""
    shape = (self.base_block_size, self._strip)
    return (
        jax.lax.broadcasted_iota(jnp.int32, shape, 0),
        jax.lax.broadcasted_iota(jnp.int32, shape, 1),
    )

  def _select_block_diag_strip(
      self, strict_lower: jax.Array, block_masks: Sequence[jax.Array]
  ) -> jax.Array:
    base = self.base_block_size
    coef = strict_lower[:base, :]
    for i in range(1, len(block_masks)):
      coef = jnp.where(
          block_masks[i], strict_lower[i * base : (i + 1) * base, :], coef
      )
    return coef

  def select_block_diag(self, mat: jax.Array) -> jax.Array:
    """Extracts side-by-side `[base_block_size, chunk]` diagonal blocks."""
    base, strip = self.base_block_size, self._strip
    _, lanes = self._strip_index_grids()
    # block_masks[i] marks the lanes that belong to block i of the strip.
    block_masks = tuple(lanes // base == i for i in range(strip // base))
    if self.chunk == strip:
      return self._select_block_diag_strip(mat, block_masks)
    return jnp.concat(
        [
            self._select_block_diag_strip(
                mat[s : s + strip, s : s + strip], block_masks
            )
            for s in range(0, self.chunk, strip)
        ],
        axis=1,
    )

  def _invert_strip(
      self,
      coef: jax.Array,
      identity: jax.Array,
      gather_idx: Sequence[jax.Array],
  ) -> jax.Array:
    # Forward substitution on all (strip // base_block_size) diagonal blocks in
    # parallel across TPU lanes, starting from S_D * I so the output is
    # S_D * (I + L)^-1.
    x = identity
    for j in range(self.base_block_size - 1):
      coef_j = jnp.take_along_axis(coef, gather_idx[j], axis=1)
      x = x - coef_j * x[j : j + 1, :]
    return x

  def invert_base_blocks(self, coef_full: jax.Array) -> jax.Array:
    """Returns `S_D * M_base` (`[base_block_size, chunk]`) for all blocks."""
    base, strip = self.base_block_size, self._strip
    rows, lanes = self._strip_index_grids()
    # S_D on every block's diagonal, zero elsewhere.
    identity = jnp.where(
        lanes % base == rows, jnp.float32(S_D), jnp.float32(0.0)
    )
    # gather_idx[j] points every lane at column j of its own block, so one
    # take_along_axis broadcasts that column across the block's lanes.
    lane_block = lanes // base
    gather_idx = tuple(lane_block * base + j for j in range(base - 1))
    if self.chunk == strip:
      return self._invert_strip(coef_full, identity, gather_idx)
    return jnp.concat(
        [
            self._invert_strip(
                coef_full[:, s : s + strip], identity, gather_idx
            )
            for s in range(0, self.chunk, strip)
        ],
        axis=1,
    )

  def slice_coupling(
      self, l_s: jax.Array
  ) -> tuple[dict[int, jax.Array], jax.Array | None]:
    """Pre-slices scaled `S_L * L` (`bfloat16`) for doubling and block solve.

    Args:
      l_s: Scaled strictly lower-triangular matrix `S_L * L` `[chunk, chunk]` in
        bfloat16.

    Returns:
      `(cs_map, lw)` in `self.lm_dtype`, where `cs_map[b]` holds the
      off-diagonal coupling strips for doubling stage `b` and `lw` holds the
      lower-block coupling matrix for `solve_blocks` (or `None` if
      `chunk == tb`).
    """
    chunk, tb, lm_dtype = self.chunk, self.tb, self.lm_dtype
    cs_map: dict[int, jax.Array] = {}
    lw: jax.Array | None = None
    hb = tb // 2
    if chunk == 2 * tb and hb % self.tile_rows == 0:
      # The slices below start on tile boundaries, so one conversion of the
      # tail of L serves both the last doubling strip and the lower-left
      # [tb, tb] block used by the 2-block solve.
      ltail = l_s[hb:, :].astype(lm_dtype)
      cs_map[hb] = jnp.concat([ltail[:hb, :], ltail[2 * hb :, :]], axis=0)
      lw = ltail[hb:, :tb]
    for b in self._stage_sizes():
      if b not in cs_map:
        m = chunk // (2 * b)
        if m == 1:
          cs_s = l_s[b : 2 * b, :]
        else:
          cs_s = jnp.concat(
              [l_s[(2 * p + 1) * b : (2 * p + 2) * b, :] for p in range(m)],
              axis=0,
          )
        cs_map[b] = cs_s.astype(lm_dtype)
    if lw is None and chunk > tb:
      lw_src = l_s[tb:, :tb] if chunk == 2 * tb else l_s[tb:, :]
      lw = lw_src.astype(lm_dtype)
    return cs_map, lw

  def _prepare_d_and_rhs_even(
      self,
      d_v: jax.Array,
      b: int,
      z_b: jax.Array | None,
      rhs_even_mask: _PackedBitMask | None,
      rhs_strip_masks: tuple[_PackedBitMask, ...] | None,
  ) -> tuple[jax.Array, jax.Array]:
    """Converts `d_v` to `lm_dtype` and tiles even-block RHS for `p1`."""
    chunk, lm_dtype = self.chunk, self.lm_dtype
    tile_rows = self.tile_rows
    if b < tile_rows:
      assert z_b is not None
      # Stack the block on top of its zero partner, then repeat that pair until
      # it fills one tile. `_stage_dtype` decides at which of these two steps
      # FP8 mode switches to bfloat16; `z_b` was created in the matching dtype.
      d_v = d_v.astype(self._stage_dtype(d_v.shape[0]))
      pair = jnp.concat([d_v, z_b], axis=0)
      pair = pair.astype(self._stage_dtype(pair.shape[0]))
      d_arr = _repeat_rows(pair, tile_rows // (2 * b)).astype(lm_dtype)
      rep = _repeat_rows(d_arr, chunk // tile_rows)
      rhs_even = rep if rhs_even_mask is None else rhs_even_mask.apply(rep)
      return d_arr, rhs_even

    d_arr = d_v.astype(lm_dtype)
    zb = jnp.zeros_like(d_arr)
    if rhs_strip_masks is None:
      return d_arr, jnp.concat([d_arr, zb], axis=0)
    parts = []
    for sm in rhs_strip_masks:
      parts.append(sm.apply(d_arr))
      parts.append(zb)
    return d_arr, jnp.concat(parts, axis=0)

  def _prepare_rhs_z(
      self,
      z_raw: jax.Array,
      b: int,
      m: int,
      z_b: jax.Array | None,
      z_rhs_mask: _PackedBitMask | None,
      even_mask: _PackedBitMask | None,
  ) -> jax.Array:
    """Converts and masks `p1` output into the `[chunk, chunk]` RHS for `p2`."""
    lm_dtype = self.lm_dtype
    if z_rhs_mask is not None:
      assert z_b is not None
      # Use the zero block's dtype so stacking the two does not upcast.
      z_src = z_raw.astype(z_b.dtype)
      stacked = _interleave_odd_blocks(z_src, z_b, b, m).astype(lm_dtype)
      return z_rhs_mask.apply(stacked)

    assert even_mask is not None
    z_arr = even_mask.apply(z_raw.astype(lm_dtype))
    zb = jnp.zeros((b, z_raw.shape[1]), dtype=lm_dtype)
    return _interleave_odd_blocks(z_arr, zb, b, m)

  def double_inverses(
      self,
      d_map: Mapping[int, jax.Array],
      cs_map: dict[int, dict[int, jax.Array]],
      heads: Sequence[int],
  ) -> dict[int, jax.Array]:
    """Stage-major Schur block doubling of `S_D * M` up to `tb` rows.

    Args:
      d_map: Per-head base block inverses `S_D * M_base` (`[base_block_size,
        chunk]`).
      cs_map: Per-head pre-sliced coupling strips from `slice_coupling`; popped
        per stage to free live buffers early.
      heads: Head indices to process stage-major.

    Returns:
      Per-head doubled block inverse `[tb, chunk]` in `self.lm_dtype`.
    """
    chunk, tb, lm_dtype = self.chunk, self.tb, self.lm_dtype
    tile_rows = self.tile_rows
    iota_r, iota_c = self._chunk_index_grids()
    neg_ly_inv = -LY_INV
    cur = dict(d_map)
    d_inv_out: dict[int, jax.Array] = {}
    stages = self._stage_sizes()

    # Each doubling stage merges adjacent b-row diagonal inverses (M_even,
    # M_odd) coupled by lower-left block C into a 2b-row inverse whose
    # off-diagonal block is -M_odd @ C @ M_even. Two MXU dots compute this as:
    #   p1 = (S_L * C) @ (S_D * M_even)
    #   p2 = (S_D * M_odd) @ p1
    # then scaling by -LY_INV = -1 / (S_L * S_D) gives
    # S_D * (-M_odd @ C @ M_even).
    for b in stages:
      m = chunk // (2 * b)
      is_last = 2 * b == tb
      even_col = ((iota_c[:b, :] // b) % 2) == 0

      # Blocks shorter than one tile are padded to full tiles and the unwanted
      # rows are masked off (rhs_even_mask keeps the even diagonal (2p, 2p)
      # blocks; z_rhs_mask keeps the (2p + 1, 2p) blocks just below them).
      # Blocks that already fill whole tiles need no padding.
      if b < tile_rows:
        rb, cb = iota_r // b, iota_c // b
        rhs_even_mask = (
            self._pack_mask(((rb % 2) == 0) & (cb == rb)) if m > 1 else None
        )
        z_rhs_mask = self._pack_mask(((rb % 2) == 1) & (cb == rb - 1))
        even_mask = None
        rhs_strip_masks = None
        z_b = jnp.zeros((b, chunk), dtype=self._stage_dtype(b))
      else:
        half_r, half_c = iota_r[: chunk // 2, :], iota_c[: chunk // 2, :]
        rhs_even_mask = None
        z_rhs_mask = None
        even_mask = self._pack_mask((half_c // b) == 2 * (half_r // b))
        if m > 1:
          rhs_strip_masks = tuple(
              self._pack_mask((iota_c[:b, :] // b) == 2 * p) for p in range(m)
          )
        else:
          rhs_strip_masks = None
        z_b = None

      # Process all heads through p1, then p2, then combine so the compiler can
      # overlap independent matrix-unit dots across heads.
      dl_map: dict[int, jax.Array] = {}
      p1_map: dict[int, jax.Array] = {}
      for v in heads:
        d_arr, rhs_even = self._prepare_d_and_rhs_even(
            cur[v], b, z_b, rhs_even_mask, rhs_strip_masks
        )
        dl_map[v] = d_arr
        p1_map[v] = fp8_matmul.dot_general(cs_map[v].pop(b), rhs_even, _MM_DIMS)

      p2_map: dict[int, jax.Array] = {}
      for v in heads:
        rhs_z = self._prepare_rhs_z(
            p1_map.pop(v), b, m, z_b, z_rhs_mask, even_mask
        )
        p2_map[v] = fp8_matmul.dot_general(dl_map.pop(v), rhs_z, _MM_DIMS)

      # On the final stage, mask out the upper-right odd columns after casting
      # to lm_dtype so the final [tb, chunk] inverse is strictly block-lower.
      if is_last:
        if b >= tile_rows:
          fuse_mask = self._pack_mask(even_col)
        else:
          fuse_mask = self._pack_mask(
              (iota_r[:tb, :] >= b) | (((iota_c[:tb, :] // b) % 2) == 0)
          )
      else:
        fuse_mask = None

      # Assemble 2b-row inverse [[M_even, 0], [-M_odd @ C @ M_even, M_odd]].
      for v in heads:
        d_v = cur[v]
        p2 = p2_map[v][:b, :] if b < tile_rows else p2_map[v]
        bl_packed = p2 * neg_ly_inv
        if fuse_mask is not None:
          d_bot = jnp.where(even_col, bl_packed, d_v)
          raw = jnp.concat([d_v, d_bot], axis=0).astype(lm_dtype)
          d_inv_out[v] = (
              jnp.concat([fuse_mask.apply(raw[:b, :]), raw[b:, :]], axis=0)
              if b >= tile_rows
              else fuse_mask.apply(raw)
          )
          del cur[v]
        else:
          d_top = jnp.where(even_col, d_v, jnp.float32(0.0))
          d_bot = jnp.where(even_col, bl_packed, d_v)
          cur[v] = jnp.concat([d_top, d_bot], axis=0)

    return d_inv_out

  def _solve_single_block(
      self,
      d_inv_map: dict[int, jax.Array],
      rhs_bf16_map: dict[int, jax.Array],
      heads: Sequence[int],
  ) -> DoubledSolveState:
    """Applies the full `[chunk, chunk]` inverse in one matmul per head."""
    fp8_dtype = self.fp8_dtype
    single_du_map = {
        v: fp8_matmul.dot_general(
            d_inv_map.pop(v),
            _split_high_low_clamped(rhs_bf16_map.pop(v), fp8_dtype),
            _MM_DIMS,
        )
        for v in heads
    }
    return DoubledSolveState(fp8_dtype, single_du_map)

  def _solve_two_blocks(
      self,
      d_inv_map: dict[int, jax.Array],
      lw_map: dict[int, jax.Array | None],
      rhs_bf16_map: dict[int, jax.Array],
      heads: Sequence[int],
  ) -> DoubledSolveState:
    """Solves two `[tb, tb]` diagonal blocks with one coupling subtraction."""
    tb, fp8_dtype = self.tb, self.fp8_dtype
    du0_map: dict[int, jax.Array] = {}
    rhs_tail_map: dict[int, jax.Array] = {}
    for v in heads:
      vd = rhs_bf16_map.pop(v)
      v0, rhs_tail_map[v] = vd[:tb, :], vd[tb:, :]
      du0_map[v] = fp8_matmul.dot_general(
          d_inv_map[v][:, :tb],
          _split_high_low_clamped(v0, fp8_dtype),
          _MM_DIMS,
      )
    prefix_u_map: dict[int, list[list[jax.Array]]] = {}
    ly0_map: dict[int, jax.Array] = {}
    for v in heads:
      u0_l = _split_high_low_clamped(du0_map.pop(v), fp8_dtype)
      prefix_u_map[v] = [u0_l]
      lw = lw_map.pop(v)
      assert lw is not None
      ly0_map[v] = fp8_matmul.dot_general(lw, u0_l, _MM_DIMS)
    du1_map: dict[int, jax.Array] = {}
    # Multiply only the right half of the inverse strip. Cutting the strip
    # mid-tile costs lane shuffles, but zero-padding the residual instead
    # spills more registers and measured slower or equal on every chip and
    # head count tried.
    for v in heads:
      y1_l = _residual_high_low(rhs_tail_map.pop(v), ly0_map.pop(v), fp8_dtype)
      du1_map[v] = fp8_matmul.dot_general(
          d_inv_map.pop(v)[:, tb:], y1_l, _MM_DIMS
      )
    return DoubledSolveState(fp8_dtype, du1_map, prefix_u_map)

  def _solve_multi_block(
      self,
      d_inv_map: dict[int, jax.Array],
      lw_map: dict[int, jax.Array | None],
      rhs_bf16_map: dict[int, jax.Array],
      heads: Sequence[int],
      *,
      num_tb: int,
  ) -> DoubledSolveState:
    """Steps block-by-block when `chunk > 2 * tb`, subtracting prior coupling."""
    tb, fp8_dtype, lm_dtype = self.tb, self.fp8_dtype, self.lm_dtype
    prefix_u_map: dict[int, list[list[jax.Array]]] = {v: [] for v in heads}
    rhs_rem = {v: rhs_bf16_map.pop(v) for v in heads}
    v_dim = rhs_rem[heads[0]].shape[1]
    last_du_map: dict[int, jax.Array] = {}
    for bi in range(num_tb):
      ly_map: dict[int, jax.Array] = {}
      if bi > 0:
        z_tail = jnp.zeros(((num_tb - bi) * tb, v_dim), dtype=lm_dtype)
        for v in heads:
          u_prev = prefix_u_map[v]
          rhs_u = [
              jnp.concat([ub[t] for ub in u_prev] + [z_tail], axis=0)
              for t in range(len(u_prev[0]))
          ]
          lw = lw_map[v]
          assert lw is not None
          ly_map[v] = fp8_matmul.dot_general(
              lw[(bi - 1) * tb : bi * tb, :], rhs_u, _MM_DIMS
          )
      du_map: dict[int, jax.Array] = {}
      for v in heads:
        vd = rhs_rem.pop(v)
        y_cur = vd[:tb, :]
        if bi + 1 < num_tb:
          rhs_rem[v] = vd[tb:, :]
        if bi > 0:
          y_l = _residual_high_low(y_cur, ly_map.pop(v), fp8_dtype)
        else:
          y_l = _split_high_low_clamped(y_cur, fp8_dtype)
        du_map[v] = fp8_matmul.dot_general(
            d_inv_map[v], _pad_block_rows(y_l, bi, num_tb, tb), _MM_DIMS
        )
      if bi + 1 == num_tb:
        last_du_map = du_map
        for v in heads:
          d_inv_map.pop(v)
          lw_map.pop(v)
      else:
        for v in heads:
          prefix_u_map[v].append(_split_high_low_clamped(du_map[v], fp8_dtype))
    return DoubledSolveState(fp8_dtype, last_du_map, prefix_u_map)

  def solve_blocks(
      self,
      d_inv_map: dict[int, jax.Array],
      lw_map: dict[int, jax.Array | None],
      rhs_bf16_map: dict[int, jax.Array],
      heads: Sequence[int],
  ) -> DoubledSolveState:
    """Solves `(I + L) @ u = rhs` across `heads` using doubled block inverses.

    Consumes entries from `d_inv_map`, `lw_map`, and `rhs_bf16_map` as stages
    finish to keep live on-chip memory (VMEM) buffers minimal. In 8-bit FP8
    modes, right-hand sides, block residuals, and scaled outputs `S_D * u` are
    clamped to the target FP8 finite maximum (`[-448, 448]` for `float8_e4m3fn`)
    before splitting so extreme inputs saturate instead of overflowing to NaN;
    callers should still pre-scale `rhs_bf16_map` to avoid clipping accuracy
    loss.

    Args:
      d_inv_map: Per-head doubled block inverse `[tb, chunk]` from
        `double_inverses`.
      lw_map: Per-head lower-block coupling matrix from `slice_coupling`.
      rhs_bf16_map: Per-head `[chunk, v_dim]` bfloat16 right-hand sides.
      heads: Head indices to solve stage-major.

    Returns:
      `DoubledSolveState` yielding per-head `S_D * u` high/low operands via
      `pop_u_limbs(v)`.
    """
    num_tb = self.chunk // self.tb
    if num_tb == 1:
      return self._solve_single_block(d_inv_map, rhs_bf16_map, heads)
    if num_tb == 2:
      return self._solve_two_blocks(d_inv_map, lw_map, rhs_bf16_map, heads)
    return self._solve_multi_block(
        d_inv_map, lw_map, rhs_bf16_map, heads, num_tb=num_tb
    )
