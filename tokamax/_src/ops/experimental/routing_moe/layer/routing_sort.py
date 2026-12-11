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
"""General-shape MoE routing sort and expert-count kernels for TPU."""

from collections.abc import Sequence
from typing import Any

import jax
from jax import lax
# Keep jax.experimental.pallas for tokamax's jax>=0.12.0 compatibility.
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.sorting import all_pairs_sort
from tokamax._src.ops.experimental.sorting import transpose_planar_sort
from tokamax._src.ops.experimental.sorting import vmem_utils


def _align_up(n: int, alignment: int) -> int:
  return ((n + alignment - 1) // alignment) * alignment


def _pad_1d_keys(keys: jax.Array, target_n: int, pad_key: int) -> jax.Array:
  """Pads 1D `int32` keys on the right to `target_n` with `pad_key`."""
  if keys.shape[0] < target_n:
    return jnp.pad(
        keys,
        (0, target_n - keys.shape[0]),
        constant_values=jnp.int32(pad_key),
    )
  return keys


def _can_pack_key_pos(num_rows: int, num_experts: int) -> tuple[bool, int]:
  """Returns `(can_pack, pos_bits)` for packing `(key << pos_bits) | pos`."""
  pos_bits = max(1, (num_rows - 1).bit_length())
  # Keep every valid packed value (including sentinel key `num_experts` and
  # tail padding key `num_experts + 1`) strictly below `0x7FFFFFFF`.
  max_packed = ((num_experts + 2) << pos_bits) - 1
  return max_packed < 0x7FFFFFFF, pos_bits


def _get_tpu_info_or_none() -> extended_tpu_info.ExtendedTpuInfo | None:
  """Returns active `ExtendedTpuInfo`, or None on non-TPU hosts."""
  try:
    return extended_tpu_info.get_extended_tpu_info()
  except (ValueError, RuntimeError):
    return None


def _get_dedicated_sparsecore_lanes(
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None,
) -> int | None:
  """Returns the SparseCore lane count for TPUs with dedicated SparseCores.

  Args:
    tpu_info: Active TPU info, or `None` on non-TPU hosts.

  Returns:
    The SparseCore lane count, or `None` when `tpu_info` is `None`,
    `sparse_core` is unavailable, or TPU generation 8 has fewer than 2 cores.
  """
  if tpu_info is None:
    return None
  sc_info = tpu_info.tpu_info.sparse_core
  if sc_info is None:
    return None
  if tpu_info.generation == 8 and sc_info.num_cores < 2:
    return None
  return sc_info.num_lanes


def _validate_routing_inputs(
    topk_indices_flat: jax.Array,
    num_experts: int,
    *,
    fn_name: str,
) -> jax.Array:
  """Validates 1D integer keys and `num_experts`, returning `int32` keys."""
  if topk_indices_flat.ndim != 1:
    raise ValueError(
        f"{fn_name} expects 1D topk_indices_flat, got"
        f" {topk_indices_flat.shape}."
    )
  if not jnp.issubdtype(topk_indices_flat.dtype, jnp.integer):
    raise ValueError(
        f"{fn_name} expects integer topk_indices_flat, got"
        f" {topk_indices_flat.dtype}."
    )
  i32 = jnp.iinfo(jnp.int32)
  if num_experts < 0 or num_experts > i32.max:
    raise ValueError(
        f"{fn_name} expects 0 <= num_experts <= {i32.max}, got {num_experts}."
    )
  dtype = topk_indices_flat.dtype
  iinfo = jnp.iinfo(dtype)
  if iinfo.min < i32.min or iinfo.max > i32.max:
    # Clamp in the original wider/unsigned dtype before casting to int32 so
    # values outside signed int32 range cannot wrap into valid expert IDs.
    zero = jnp.asarray(0, dtype=dtype)
    sentinel = jnp.asarray(num_experts, dtype=dtype)
    in_bounds = (topk_indices_flat >= zero) & (topk_indices_flat <= sentinel)
    topk_indices_flat = jnp.where(in_bounds, topk_indices_flat, sentinel)
  return topk_indices_flat.astype(jnp.int32)


def _clamp_routing_keys(keys: jax.Array, num_experts: int) -> jax.Array:
  """Maps keys outside `[0, num_experts]` to the sentinel `num_experts`."""
  in_bounds = (keys >= jnp.int32(0)) & (keys <= jnp.int32(num_experts))
  return jnp.where(in_bounds, keys, jnp.int32(num_experts))


def _sanitize_kernel_keys(
    keys: jax.Array,
    pos: jax.Array,
    *,
    n: int,
    padded_n: int,
    num_experts: int,
    pad_key: int,
) -> jax.Array:
  """Clamps active keys (`pos < n`) into `[0, num_experts]` and pads tail."""
  sanitized = _clamp_routing_keys(keys, num_experts)
  if padded_n > n:
    return jnp.where(pos < jnp.int32(n), sanitized, jnp.int32(pad_key))
  return sanitized


def _vmem_out_specs_and_shapes(
    shapes: Sequence[tuple[int, int]],
    *,
    use_grid_index: bool = False,
) -> tuple[tuple[pl.BlockSpec, ...], tuple[jax.ShapeDtypeStruct, ...]]:
  """Builds VMEM output BlockSpecs and `int32` ShapeDtypeStructs."""
  if use_grid_index:
    specs = tuple(
        pl.BlockSpec(shape, lambda _: (0, 0), memory_space=pltpu.VMEM)
        for shape in shapes
    )
  else:
    specs = tuple(pl.BlockSpec(memory_space=pltpu.VMEM) for _ in shapes)
  out_shapes = tuple(jax.ShapeDtypeStruct(shape, jnp.int32) for shape in shapes)
  return specs, out_shapes


def _handle_trivial_sort(
    keys: jax.Array,
    num_experts: int,
    *,
    emit_row_group: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Handles `N == 0` and `N == 1` routing sorts without kernel dispatch."""
  if keys.shape[0] == 0:
    empty = jnp.empty((0,), dtype=jnp.int32)
    row_group = empty if emit_row_group else None
    return row_group, empty, jnp.zeros((num_experts,), dtype=jnp.int32)
  sanitized = _clamp_routing_keys(keys, num_experts)
  group_sizes = jax.nn.one_hot(sanitized, num_experts, dtype=jnp.int32).sum(
      axis=0
  )
  row_group = sanitized if emit_row_group else None
  return row_group, jnp.zeros((1,), dtype=jnp.int32), group_sizes


def _sort_xla_reference_validated(
    keys: jax.Array,
    num_experts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs XLA stable key-value sort and one-hot histogram on validated keys."""
  safe_keys = _clamp_routing_keys(keys, num_experts)
  row_group, order = jax.lax.sort_key_val(
      safe_keys,
      jnp.arange(safe_keys.size, dtype=jnp.int32),
      is_stable=True,
  )
  group_sizes = jax.nn.one_hot(safe_keys, num_experts, dtype=jnp.int32).sum(
      axis=0
  )
  return row_group, order, group_sizes


def sort_xla_reference(
    topk_indices_flat: jax.Array,
    num_experts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Baseline XLA stable key-value sort and expert group sizes.

  Args:
    topk_indices_flat: 1D integer expert IDs in `[0, num_experts]`, where
      `num_experts` is the sentinel for padded/inactive rows. Any out-of-range
      IDs outside `[0, num_experts]` are mapped to `num_experts`.
    num_experts: Number of global routed experts `E` (`0 <= E <= 2^31 - 1`).

  Returns:
    `(row_group, order, group_sizes)` with sorted keys, stable gather indices,
    and per-expert counts of shape `(num_experts,)`.

  Raises:
    ValueError: If `topk_indices_flat` is not a 1D integer array or
      `num_experts` is outside `[0, 2^31 - 1]`.
  """
  keys = _validate_routing_inputs(
      topk_indices_flat, num_experts, fn_name="sort_xla_reference"
  )
  return _sort_xla_reference_validated(keys, num_experts)


def histogram_factored_mxu(
    keys: jax.Array,
    num_experts: int,
) -> jax.Array:
  """Exact `int32` expert histogram via sqrt-factored `bfloat16` MXU dot.

  Args:
    keys: 1D integer expert IDs. Keys outside `[0, num_experts)` are ignored.
    num_experts: Number of global routed experts `E` (`0 <= E <= 2^31 - 1`).

  Returns:
    1D `int32` array of shape `(num_experts,)` containing per-expert counts.

  Raises:
    ValueError: If `keys` is not a 1D integer array or `num_experts` is outside
      `[0, 2^31 - 1]`.
  """
  keys = _validate_routing_inputs(
      keys, num_experts, fn_name="histogram_factored_mxu"
  )
  n = keys.shape[0]
  if n == 0 or num_experts == 0:
    return jnp.zeros((num_experts,), dtype=jnp.int32)
  # `float32` accumulation is exact for every integer count up to `2^24`.
  if num_experts <= 32 or n > (1 << 24):
    return jax.nn.one_hot(keys, num_experts, dtype=jnp.int32).sum(axis=0)
  lo_bits = max(4, min(7, (num_experts - 1).bit_length() // 2))
  lo_size = 1 << lo_bits
  hi_size = (num_experts + lo_size - 1) // lo_size
  valid = (keys >= jnp.int32(0)) & (keys < jnp.int32(num_experts))
  hi = jnp.where(
      valid, lax.shift_right_logical(keys, jnp.int32(lo_bits)), jnp.int32(-1)
  )
  lo = keys & jnp.int32(lo_size - 1)
  lhs = jax.nn.one_hot(hi, hi_size, dtype=jnp.bfloat16)
  rhs = jax.nn.one_hot(lo, lo_size, dtype=jnp.bfloat16)
  counts = lax.dot_general(
      lhs, rhs, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
  ).astype(jnp.int32)
  return counts.reshape((-1,))[:num_experts]


def _mxu_histogram_row_128(
    keys_row_8x128: jax.Array,
    num_experts: int,
) -> jax.Array:
  """Computes exact `[0, num_experts)` counts (`E <= 1024`) for 128 keys."""
  rows_8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
  iota_row = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
  valid = (keys_row_8x128 >= jnp.int32(0)) & (
      keys_row_8x128 < jnp.int32(num_experts)
  )
  hi = jnp.where(
      valid,
      lax.shift_right_logical(keys_row_8x128, jnp.int32(7)),
      jnp.int32(-1),
  )
  lo_col = jnp.transpose(
      jnp.tile(keys_row_8x128 & jnp.int32(127), (16, 1)), (1, 0)
  )
  lhs = (hi == rows_8).astype(jnp.bfloat16)
  rhs = (lo_col == iota_row).astype(jnp.bfloat16)
  return jnp.dot(lhs, rhs, preferred_element_type=jnp.float32).astype(jnp.int32)


def _all_pairs_128_sort_packed(
    k_1d: jax.Array,
    pos: jax.Array,
    *,
    emit_row_group: bool,
) -> tuple[jax.Array, jax.Array | None]:
  """Sorts 128 packed `(key << 7) | pos` entries via all-pairs rank sort."""
  packed = (k_1d << jnp.int32(7)) | pos
  precedes = packed[:, None] < packed[None, :]
  ranks = jnp.sum(precedes.astype(jnp.int32), axis=0, dtype=jnp.int32)
  matches = ranks[:, None] == pos[None, :]
  sorted_packed = jnp.sum(
      jnp.where(matches, packed[:, None], jnp.int32(0)),
      axis=0,
      dtype=jnp.int32,
      keepdims=True,
  )
  order = sorted_packed & jnp.int32(127)
  row_group = None
  if emit_row_group:
    row_group = lax.shift_right_arithmetic(sorted_packed, jnp.int32(7))
  return order, row_group


def _all_pairs_128_sort_unpacked(
    k_1d: jax.Array,
    pos: jax.Array,
    *,
    emit_row_group: bool,
) -> tuple[jax.Array, jax.Array | None]:
  """Sorts 128 unpacked `(key, pos)` entries via all-pairs rank sort."""
  precedes = (k_1d[:, None] < k_1d[None, :]) | (
      (k_1d[:, None] == k_1d[None, :]) & (pos[:, None] < pos[None, :])
  )
  ranks = jnp.sum(precedes.astype(jnp.int32), axis=0, dtype=jnp.int32)
  matches = ranks[:, None] == pos[None, :]
  order = jnp.sum(
      jnp.where(matches, pos[:, None], jnp.int32(0)),
      axis=0,
      dtype=jnp.int32,
      keepdims=True,
  )
  row_group = None
  if emit_row_group:
    row_group = jnp.sum(
        jnp.where(matches, k_1d[:, None], jnp.int32(0)),
        axis=0,
        dtype=jnp.int32,
        keepdims=True,
    )
  return order, row_group


def _unpack_all_pairs_outputs(
    outputs: Sequence[jax.Array],
    keys: jax.Array,
    n: int,
    num_experts: int,
    *,
    emit_row_group: bool,
    fuse_hist: bool,
    padded_len: int,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Extracts `(row_group, order, group_sizes)` from all-pairs outputs."""
  idx = 0
  order = outputs[idx].reshape((padded_len,))[:n]
  idx += 1
  row_group = None
  if emit_row_group:
    row_group = outputs[idx].reshape((padded_len,))[:n]
    idx += 1
  if fuse_hist:
    group_sizes = outputs[idx].reshape((1024,))[:num_experts]
  else:
    group_sizes = histogram_factored_mxu(keys, num_experts)
  return row_group, order, group_sizes


def _sort_all_pairs_128_tpu(
    keys: jax.Array,
    num_experts: int,
    *,
    fuse_hist: bool,
    emit_row_group: bool,
    interpret: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Single-row VPU all-pairs sort + fused MXU histogram for `N <= 128`."""
  n = keys.shape[0]
  can_pack, _ = _can_pack_key_pos(128, num_experts)
  pad_key = num_experts + 1 if can_pack else 0x7FFFFFFF
  keys_128 = _pad_1d_keys(keys, 128, pad_key)
  hist_idx = int(emit_row_group)
  sort_fn = (
      _all_pairs_128_sort_packed if can_pack else _all_pairs_128_sort_unpacked
  )

  def _kernel_128(keys_ref, order_ref, *rest):
    pos = jnp.arange(128, dtype=jnp.int32)
    k_1d = _sanitize_kernel_keys(
        keys_ref[...],
        pos,
        n=n,
        padded_n=128,
        num_experts=num_experts,
        pad_key=pad_key,
    )
    order, row_group = sort_fn(k_1d, pos, emit_row_group=emit_row_group)
    order_ref[...] = order
    if row_group is not None:
      rest[0][...] = row_group
    if fuse_hist:
      keys_8x128 = jnp.broadcast_to(k_1d[None, :], (8, 128))
      rest[hist_idx][...] = _mxu_histogram_row_128(keys_8x128, num_experts)

  shapes = [(1, 128)]
  if emit_row_group:
    shapes.append((1, 128))
  if fuse_hist:
    shapes.append((8, 128))
  out_specs, out_shapes = _vmem_out_specs_and_shapes(
      shapes, use_grid_index=True
  )

  outputs = pl.pallas_call(
      _kernel_128,
      grid=(1,),
      in_specs=[
          pl.BlockSpec((128,), lambda _: (0,), memory_space=pltpu.VMEM)
      ],
      out_specs=out_specs,
      out_shape=out_shapes,
      name="routing_sort_all_pairs_128",
      interpret=interpret,
  )(keys_128)
  return _unpack_all_pairs_outputs(
      outputs,
      keys,
      n,
      num_experts,
      emit_row_group=emit_row_group,
      fuse_hist=fuse_hist,
      padded_len=128,
  )


def _all_pairs_1024_sort(
    k_8x128: jax.Array,
    lin_idx: jax.Array,
    *,
    active_rows: int,
    can_pack_10: bool,
    emit_row_group: bool,
) -> tuple[jax.Array, jax.Array | None]:
  """Sorts an `(8, 128)` tile via multi-row VPU all-pairs rank sort."""
  if can_pack_10:
    packed = (k_8x128 << jnp.int32(10)) | lin_idx
    sorted_packed = all_pairs_sort.vpu_only_all_pairs_sort_multi_block(
        [packed], active_rows=active_rows
    )[0]
    order = sorted_packed & jnp.int32(1023)
    row_group = None
    if emit_row_group:
      row_group = lax.shift_right_arithmetic(sorted_packed, jnp.int32(10))
    return order, row_group

  order = all_pairs_sort.vpu_only_all_pairs_sort_multi_block(
      [k_8x128], active_rows=active_rows, val_blocks=[lin_idx]
  )[0]
  return order, None


def _all_pairs_1024_histogram(
    k_8x128: jax.Array,
    active_rows: int,
    num_experts: int,
) -> jax.Array:
  """Accumulates exact `[0, num_experts)` counts across `active_rows` rows."""
  hist_acc = jnp.zeros((8, 128), dtype=jnp.int32)
  for row_idx in range(active_rows):
    row_bcast = vmem_utils.bcast_row_8x128(k_8x128, row_idx)
    hist_acc = hist_acc + _mxu_histogram_row_128(row_bcast, num_experts)
  return hist_acc


def _sort_all_pairs_1024_tpu(
    keys: jax.Array,
    num_experts: int,
    *,
    fuse_hist: bool,
    emit_row_group: bool,
    interpret: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Multi-row VPU all-pairs sort + fused MXU histogram (`128 < N <= 1024`)."""
  n = keys.shape[0]
  active_rows = (n + 127) // 128
  can_pack_10, _ = _can_pack_key_pos(1024, num_experts)
  pad_key = num_experts + 1 if can_pack_10 else 0x7FFFFFFF
  keys_1024 = _pad_1d_keys(keys, 1024, pad_key).reshape((8, 128))
  emit_row_group_in_kernel = emit_row_group and can_pack_10
  hist_idx = int(emit_row_group_in_kernel)

  def _kernel_1024(keys_ref, order_ref, *rest):
    rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    cols = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    lin_idx = (rows << jnp.int32(7)) | cols
    k_8x128 = _sanitize_kernel_keys(
        keys_ref[...],
        lin_idx,
        n=n,
        padded_n=1024,
        num_experts=num_experts,
        pad_key=pad_key,
    )
    order, row_group = _all_pairs_1024_sort(
        k_8x128,
        lin_idx,
        active_rows=active_rows,
        can_pack_10=can_pack_10,
        emit_row_group=emit_row_group_in_kernel,
    )
    order_ref[...] = order
    if row_group is not None:
      rest[0][...] = row_group
    if fuse_hist:
      rest[hist_idx][...] = _all_pairs_1024_histogram(
          k_8x128, active_rows, num_experts
      )

  out_count = 1 + int(emit_row_group_in_kernel) + int(fuse_hist)
  out_specs, out_shapes = _vmem_out_specs_and_shapes([(8, 128)] * out_count)

  outputs = pl.pallas_call(
      _kernel_1024,
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=out_specs,
      out_shape=out_shapes,
      name=f"routing_sort_all_pairs_{active_rows}x128",
      interpret=interpret,
  )(keys_1024)
  row_group, order, group_sizes = _unpack_all_pairs_outputs(
      outputs,
      keys,
      n,
      num_experts,
      emit_row_group=emit_row_group_in_kernel,
      fuse_hist=fuse_hist,
      padded_len=1024,
  )
  if emit_row_group and not emit_row_group_in_kernel:
    row_group = _clamp_routing_keys(keys, num_experts)[order]
  return row_group, order, group_sizes


def sort_all_pairs_tpu(
    topk_indices_flat: jax.Array,
    num_experts: int,
    *,
    emit_row_group: bool = True,
    interpret: bool = False,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """VPU all-pairs rank sort + fused MXU histogram for `N <= 1024`.

  Args:
    topk_indices_flat: 1D `int32` expert IDs in `[0, num_experts]`, where
      `num_experts` is the sentinel for padded/inactive rows. Any out-of-range
      IDs outside `[0, num_experts]` are mapped to `num_experts`.
    num_experts: Number of global routed experts `E` (`>= 0`).
    emit_row_group: Whether to compute and return sorted keys (`row_group`).
    interpret: Whether to run the Pallas kernel in interpret mode.

  Returns:
    `(row_group, order, group_sizes)` where `row_group` is `None` when
    `emit_row_group=False`.

  Raises:
    ValueError: If `topk_indices_flat` is not a 1D integer array,
      `num_experts` is outside `[0, 2^31 - 1]`, or `N > 1024`.
  """
  keys = _validate_routing_inputs(
      topk_indices_flat, num_experts, fn_name="sort_all_pairs_tpu"
  )
  n = keys.shape[0]
  if n > 1024:
    raise ValueError(f"sort_all_pairs_tpu supports N <= 1024, got {n}.")
  if n <= 1:
    return _handle_trivial_sort(
        keys, num_experts, emit_row_group=emit_row_group
    )

  fuse_hist = num_experts <= 1024
  if n <= 128:
    return _sort_all_pairs_128_tpu(
        keys,
        num_experts,
        fuse_hist=fuse_hist,
        emit_row_group=emit_row_group,
        interpret=interpret,
    )
  return _sort_all_pairs_1024_tpu(
      keys,
      num_experts,
      fuse_hist=fuse_hist,
      emit_row_group=emit_row_group,
      interpret=interpret,
  )


def _num_tp_16k_merge_stages(n: int) -> int:
  """Returns transpose-planar merge stage count for `1024 < n <= 16K`."""
  if n <= 2048:
    return 1
  if n <= 4096:
    return 2
  if n <= 8192:
    return 3
  return 4


def _sort_tp_16k_tile_tpu(
    keys: jax.Array,
    num_experts: int,
    *,
    pos_bits: int,
    emit_row_group: bool,
) -> tuple[jax.Array | None, jax.Array]:
  """Single `(128, 128)` VREG transpose-planar sort (`1,024 < N <= 16,384`)."""
  n = keys.shape[0]
  pad_key = num_experts + 1
  num_merge_stages = _num_tp_16k_merge_stages(n)
  active_blocks = (n + 1023) // 1024
  active_rows = active_blocks * 8
  padded_n = active_blocks * 1024
  pos_mask = (1 << pos_bits) - 1
  keys_2d = _pad_1d_keys(keys, padded_n, pad_key).reshape((active_rows, 128))

  def _kernel_16k(in_ref, order_ref, *rest):
    pos = (
        lax.broadcasted_iota(jnp.int32, (active_rows, 128), 0) << jnp.int32(7)
    ) | lax.broadcasted_iota(jnp.int32, (active_rows, 128), 1)
    k = _sanitize_kernel_keys(
        in_ref[...],
        pos,
        n=n,
        padded_n=padded_n,
        num_experts=num_experts,
        pad_key=pad_key,
    )
    packed_active = (k << jnp.int32(pos_bits)) | pos
    if active_rows < vmem_utils.TILE_ROWS:
      pad_tail = jnp.full(
          (vmem_utils.TILE_ROWS - active_rows, 128),
          vmem_utils.PAD_I32,
          dtype=jnp.int32,
      )
      packed_128 = jnp.concatenate([packed_active, pad_tail], axis=0)
    else:
      packed_128 = packed_active
    sorted_packed = transpose_planar_sort.tp_sort_16k_tile(
        packed_128, num_merge_stages=num_merge_stages
    )[:active_rows, :]
    order_ref[...] = sorted_packed & jnp.int32(pos_mask)
    if emit_row_group:
      (row_group_ref,) = rest
      row_group_ref[...] = lax.shift_right_arithmetic(
          sorted_packed, jnp.int32(pos_bits)
      )

  out_specs, out_shapes = _vmem_out_specs_and_shapes(
      [(active_rows, 128)] * (1 + int(emit_row_group))
  )

  outputs = pl.pallas_call(
      _kernel_16k,
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=out_specs,
      out_shape=out_shapes,
      name=f"routing_sort_tp_16k_{active_blocks}k",
  )(keys_2d)
  order = outputs[0].reshape((-1,))[:n]
  row_group = outputs[1].reshape((-1,))[:n] if emit_row_group else None
  return row_group, order


def _compute_untouched_last_stage_tiles(
    num_tiles: int,
    last_stage_pairs: int,
) -> tuple[int, ...]:
  """Returns tile indices not touched by the final merge-exchange stage."""
  last_pairs = transpose_planar_sort.odd_even_merge_exchange_pairs(num_tiles)[
      -last_stage_pairs:
  ]
  last_touched: set[int] = set()
  for i0, i1 in last_pairs:
    last_touched.add(i0)
    last_touched.add(i1)
  return tuple(
      tile_idx for tile_idx in range(num_tiles) if tile_idx not in last_touched
  )


def _write_unpacked_tile(
    tile: jax.Array,
    row_slice: slice | pl.Slice,
    order_ref: Any,
    row_group_ref: Any | None,
    *,
    pos_mask: int,
    pos_bits: int,
) -> None:
  """Unpacks a packed `(key << pos_bits) | pos` tile into output VMEM refs."""
  order_ref[row_slice, :] = tile & jnp.int32(pos_mask)
  if row_group_ref is not None:
    row_group_ref[row_slice, :] = lax.shift_right_arithmetic(
        tile, jnp.int32(pos_bits)
    )


def _run_merge_exchange_stage(
    order_ref: Any,
    row_group_ref: Any | None,
    stage: tuple[int, int, int, int],
    *,
    unpack_here: bool,
    pos_mask: int,
    pos_bits: int,
) -> None:
  """Runs one Batcher odd-even merge-exchange stage over sorted 16K tiles."""
  p_val, d_val, r_val, n_pairs = stage

  def _stage_pair(idx, _):
    i0, i1 = transpose_planar_sort.merge_exchange_pair_indices(
        idx, p_val, d_val, r_val
    )
    slice_a = pl.ds(i0 * 128, 128)
    slice_b = pl.ds(i1 * 128, 128)
    tile_a = order_ref[slice_a, :]
    tile_b = order_ref[slice_b, :]
    out_a, out_b = transpose_planar_sort.tp_merge_2x16k_sorted_pair(
        tile_a, tile_b
    )
    if unpack_here:
      _write_unpacked_tile(
          out_a,
          slice_a,
          order_ref,
          row_group_ref,
          pos_mask=pos_mask,
          pos_bits=pos_bits,
      )
      _write_unpacked_tile(
          out_b,
          slice_b,
          order_ref,
          row_group_ref,
          pos_mask=pos_mask,
          pos_bits=pos_bits,
      )
    else:
      order_ref[slice_a, :] = out_a
      order_ref[slice_b, :] = out_b
    return None

  lax.fori_loop(0, n_pairs, _stage_pair, None)


def _init_merge_exchange_tiles(
    in_ref: Any,
    order_ref: Any,
    *,
    n: int,
    padded_n: int,
    num_tiles: int,
    num_experts: int,
    pad_key: int,
    pos_bits: int,
) -> None:
  """Sanitizes, packs, and sorts each 16K tile in VMEM."""
  tile_lin = (
      lax.broadcasted_iota(jnp.int32, (128, 128), 0) << jnp.int32(7)
  ) | lax.broadcasted_iota(jnp.int32, (128, 128), 1)

  def _init_tile(t_idx, _):
    tile_slice = pl.ds(t_idx * 128, 128)
    pos = t_idx * jnp.int32(16384) + tile_lin
    raw = _sanitize_kernel_keys(
        in_ref[tile_slice, :],
        pos,
        n=n,
        padded_n=padded_n,
        num_experts=num_experts,
        pad_key=pad_key,
    )
    packed = (raw << jnp.int32(pos_bits)) | pos
    order_ref[tile_slice, :] = transpose_planar_sort.tp_sort_16k_tile(packed)
    return None

  lax.fori_loop(0, num_tiles, _init_tile, None)


def _sort_tp_merge_exchange_tpu(
    keys: jax.Array,
    num_experts: int,
    *,
    pos_bits: int,
    emit_row_group: bool,
) -> tuple[jax.Array | None, jax.Array]:
  """Batcher odd-even merge-exchange over `2..16` `16K` tiles in VMEM."""
  n = keys.shape[0]
  pad_key = num_experts + 1
  num_tiles = (n + 16383) // 16384
  padded_n = num_tiles * 16384
  pos_mask = (1 << pos_bits) - 1
  keys_2d = _pad_1d_keys(keys, padded_n, pad_key).reshape(
      (num_tiles * 128, 128)
  )
  stages = transpose_planar_sort.odd_even_merge_exchange_stages(num_tiles)
  last_stage_idx = len(stages) - 1
  untouched_tiles = _compute_untouched_last_stage_tiles(
      num_tiles, stages[-1][3]
  )

  def _kernel_merge_exchange(in_ref, order_ref, *rest):
    row_group_ref = rest[0] if emit_row_group else None
    _init_merge_exchange_tiles(
        in_ref,
        order_ref,
        n=n,
        padded_n=padded_n,
        num_tiles=num_tiles,
        num_experts=num_experts,
        pad_key=pad_key,
        pos_bits=pos_bits,
    )

    for stage_idx, stage in enumerate(stages):
      _run_merge_exchange_stage(
          order_ref,
          row_group_ref,
          stage,
          unpack_here=stage_idx == last_stage_idx,
          pos_mask=pos_mask,
          pos_bits=pos_bits,
      )

    for t_idx in untouched_tiles:
      row_slice = slice(t_idx * 128, (t_idx + 1) * 128)
      raw = order_ref[row_slice, :]
      _write_unpacked_tile(
          raw,
          row_slice,
          order_ref,
          row_group_ref,
          pos_mask=pos_mask,
          pos_bits=pos_bits,
      )

  out_specs, out_shapes = _vmem_out_specs_and_shapes(
      [(num_tiles * 128, 128)] * (1 + int(emit_row_group))
  )

  outputs = pl.pallas_call(
      _kernel_merge_exchange,
      in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
      out_specs=out_specs,
      out_shape=out_shapes,
      name=f"routing_sort_tp_me_{num_tiles}x16k",
  )(keys_2d)
  order = outputs[0].reshape((-1,))[:n]
  row_group = outputs[1].reshape((-1,))[:n] if emit_row_group else None
  return row_group, order


def _sort_transpose_planar_tpu(
    keys: jax.Array,
    num_experts: int,
    *,
    pos_bits: int,
    emit_row_group: bool,
) -> tuple[jax.Array | None, jax.Array]:
  """Dispatches validated packable keys to 16K-tile or merge-exchange kernel."""
  if keys.shape[0] <= vmem_utils.TILE_ELEMS:
    return _sort_tp_16k_tile_tpu(
        keys, num_experts, pos_bits=pos_bits, emit_row_group=emit_row_group
    )
  return _sort_tp_merge_exchange_tpu(
      keys, num_experts, pos_bits=pos_bits, emit_row_group=emit_row_group
  )


def sort_transpose_planar_fused_tpu(
    topk_indices_flat: jax.Array,
    num_experts: int,
    *,
    emit_row_group: bool = True,
) -> tuple[jax.Array | None, jax.Array]:
  """Single-kernel VMEM transpose-planar sort (`1,024 < N <= 262,144`).

  Args:
    topk_indices_flat: 1D `int32` expert IDs in `[0, num_experts]`, where
      `num_experts` is the sentinel for padded/inactive rows. Any out-of-range
      IDs outside `[0, num_experts]` are mapped to `num_experts`.
    num_experts: Number of global routed experts `E` (`>= 0`).
    emit_row_group: Whether to compute and return sorted keys (`row_group`).

  Returns:
    `(row_group, order)` where `row_group` is `None` when
    `emit_row_group=False`.

  Raises:
    ValueError: If `topk_indices_flat` is not a 1D integer array,
      `num_experts` is outside `[0, 2^31 - 1]`, `N` is outside
      `(1024, 262144]`, or `(N, num_experts)` cannot be packed into signed
      `int32`.
  """
  keys = _validate_routing_inputs(
      topk_indices_flat, num_experts, fn_name="sort_transpose_planar_fused_tpu"
  )
  n = keys.shape[0]
  if n <= 1024 or n > 262144:
    raise ValueError(
        f"sort_transpose_planar_fused_tpu supports 1024 < N <= 262144, got {n}."
    )
  can_pack, pos_bits = _can_pack_key_pos(n, num_experts)
  if not can_pack:
    raise ValueError(f"Cannot pack (N={n}, E={num_experts}) into signed int32.")
  return _sort_transpose_planar_tpu(
      keys, num_experts, pos_bits=pos_bits, emit_row_group=emit_row_group
  )


def _sort_xla_sc_aligned(
    keys: jax.Array,
    num_experts: int,
    *,
    lane_align: int = 16,
) -> tuple[jax.Array, jax.Array]:
  """Pads `keys` to `lane_align` so XLA offloads 1D sort to SparseCore."""
  n = keys.shape[0]
  target_n = _align_up(n, lane_align)
  safe_keys = _clamp_routing_keys(keys, num_experts)
  pad_key = min(num_experts + 1, 0x7FFFFFFF)
  keys_pad = _pad_1d_keys(safe_keys, target_n, pad_key)
  row_group_pad, order_pad = jax.lax.sort_key_val(
      keys_pad, jnp.arange(target_n, dtype=jnp.int32), is_stable=True
  )
  return row_group_pad[:n], order_pad[:n]


def _sc_sort_threshold(
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> int:
  """Returns minimum `N` where XLA SparseCore 1D sort beats VMEM TC sort."""
  # XLA offloads 1D `sort_key_val` to SparseCore starting at 128K on TPU v7+
  # (256K pre-v7). Below that threshold, fused VMEM transpose-planar sort on TC
  # avoids both slow TC bitonic sort and SparseCore all-gather contention.
  return 131072 if tpu_info.generation >= 7 else 262144


def _sort_large_tpu(
    keys: jax.Array,
    num_experts: int,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
    *,
    need_row_group: bool,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Dispatches TPU routing sort for `N > 1024` across TC VMEM and SC paths."""
  n = keys.shape[0]
  sc_lanes = _get_dedicated_sparsecore_lanes(tpu_info)
  can_pack, pos_bits = _can_pack_key_pos(n, num_experts)

  if sc_lanes is not None and n >= _sc_sort_threshold(tpu_info):
    row_group, order = _sort_xla_sc_aligned(
        keys, num_experts, lane_align=sc_lanes
    )
  elif n <= 262144 and can_pack:
    row_group, order = _sort_transpose_planar_tpu(
        keys, num_experts, pos_bits=pos_bits, emit_row_group=need_row_group
    )
  else:
    safe_keys = _clamp_routing_keys(keys, num_experts)
    row_group, order = jax.lax.sort_key_val(
        safe_keys, jnp.arange(n, dtype=jnp.int32), is_stable=True
    )

  group_sizes = histogram_factored_mxu(keys, num_experts)
  return row_group if need_row_group else None, order, group_sizes


def sort_routing_indices(
    topk_indices_flat: jax.Array,
    num_experts: int,
    *,
    need_row_group: bool = True,
    tpu_info: extended_tpu_info.ExtendedTpuInfo | None = None,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
  """Stably sorts MoE routing indices and computes per-expert group sizes.

  Dispatches across general-shape TPU backends based on `N` and hardware:
    - `N <= 1,024`: Single-kernel TC VPU all-pairs rank sort + fused MXU
      histogram.
    - `1,024 < N < sc_threshold` (packable, `<= 256K`): Single-kernel fused VMEM
      transpose-planar sort + TensorCore sqrt-factored MXU histogram with zero
      SparseCore contention, allowing overlap with SP activation all-gather.
    - `N >= sc_threshold`: Lane-aligned XLA `sort_key_val` (offloaded to
      SparseCore 1D dynamic-digit radix sort) overlapped with TensorCore
      sqrt-factored MXU histogram.
    - Non-TPU or extreme unpacked shapes: XLA `sort_key_val` + histogram.

  Args:
    topk_indices_flat: 1D `int32` expert IDs in `[0, num_experts]`, where
      `num_experts` is the sentinel for padded/inactive rows. Any out-of-range
      IDs outside `[0, num_experts]` are mapped to `num_experts`.
    num_experts: Number of global routed experts `E` (`>= 0`).
    need_row_group: Whether sorted keys (`row_group`) are needed by the caller.
    tpu_info: Target TPU hardware info, or `None` to query the active TPU
      device via `get_extended_tpu_info()` (falling back to the XLA reference
      path on non-TPU hosts).

  Returns:
    `(row_group, topk_argsort_indices, group_sizes)` where `row_group` is `None`
    when `need_row_group=False`.

  Raises:
    ValueError: If `topk_indices_flat` is not a 1D integer array or
      `num_experts` is outside `[0, 2^31 - 1]`.
  """
  keys = _validate_routing_inputs(
      topk_indices_flat, num_experts, fn_name="sort_routing_indices"
  )
  n = keys.shape[0]
  if n <= 1:
    return _handle_trivial_sort(
        keys, num_experts, emit_row_group=need_row_group
    )

  if tpu_info is None:
    tpu_info = _get_tpu_info_or_none()
  if tpu_info is None:
    row_group, order, group_sizes = _sort_xla_reference_validated(
        keys, num_experts
    )
    return row_group if need_row_group else None, order, group_sizes

  if n <= 1024:
    return sort_all_pairs_tpu(keys, num_experts, emit_row_group=need_row_group)

  return _sort_large_tpu(
      keys, num_experts, tpu_info, need_row_group=need_row_group
  )
