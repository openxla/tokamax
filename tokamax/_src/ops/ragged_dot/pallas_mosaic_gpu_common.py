# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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

"""Common Pallas Mosaic GPU utilities."""

from collections.abc import Sequence
import dataclasses
import enum
from typing import Annotated, Any, Literal, Self, TYPE_CHECKING

from absl import logging
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend import backend
import jax.numpy as jnp
from jaxlib.mlir import ir
import numpy as np
import pydantic
from tokamax._src import mosaic_gpu as mgpu_lib
from tokamax._src.ops.ragged_dot import base

SMEM_CAPACITY_MAP = {
    "sm_120": (100 - 1) * 1024,
    "sm_107": (228 - 1) * 1024,
    "sm_103": (228 - 1) * 1024,
    "sm_100": (228 - 1) * 1024,
    "sm_90": (228 - 1) * 1024,
    "sm_80": (164 - 1) * 1024,
    "sm_86": (100 - 1) * 1024,
    "sm_89": (100 - 1) * 1024,
}


class MatmulDimension(enum.IntEnum):
  M = 0
  N = 1


@pydantic.dataclasses.dataclass(frozen=True, slots=True)
class Config:
  """Configuration for the ragged dot kernel."""

  block_m: Annotated[int, pydantic.Field(multiple_of=8, gt=0)]
  block_n: pydantic.PositiveInt
  block_k: pydantic.PositiveInt
  num_stages: pydantic.PositiveInt
  split_k: pydantic.PositiveInt
  split_m: pydantic.PositiveInt = 1
  persistent: bool = True
  post_scale: bool = False
  # B200 collective MMA
  collective: bool = False
  # indicates the fastest changing dim.
  grid_minor_dim: MatmulDimension = MatmulDimension.N
  # The width of tiles along the fastest changing dim.
  grid_tile_width: int = 1
  # If set, the fp8xint4 SM100 kernel quantizes its bf16 epilogue output to fp8
  # in-register and returns a QArray instead of a dense array. The scale tiling
  # is (1, epilogue_quant_subchannel_size). Normalized to a dtype-name string so
  # the config stays JSON-serializable for the autotuning cache.
  epilogue_quant_qtype: Any | None = None
  epilogue_quant_subchannel_size: int | None = None
  # Number of weight-dequantization warpgroups (SM100 fp8/int8 x int4 only).
  # `None` uses the kernel default (`1` if `lhs.shape[0] >= 8192`, else `2`).
  dequant_warpgroups: Literal[1, 2] | None = None
  # Number of epilogue/store warpgroups (SM100 fp8/int8 x int4 only).
  # `None` uses 1 store warpgroup.
  store_warpgroups: Literal[1, 2] | None = None

  @pydantic.field_validator("epilogue_quant_qtype")
  @classmethod
  def _normalize_qtype(cls, v):
    return None if v is None else jnp.dtype(v).name


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class PrecomputedGroupInfo:
  """Precomputed `GroupInfo` paired with its tiling geometry."""

  group_info: "GroupInfo"
  tile: int = dataclasses.field(metadata=dict(static=True))
  tid_size: int = dataclasses.field(metadata=dict(static=True))
  align_tile: int = dataclasses.field(default=8, metadata=dict(static=True))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True, init=False, eq=False)
class PallasMosaicGpuGroupSizes(base.GroupSizes):
  """`GroupSizes` carrying optional precomputed Mosaic GPU `GroupInfo`."""

  precomputed_group_info: tuple[PrecomputedGroupInfo, ...] = ()

  def __init__(
      self,
      value: jax.Array | np.ndarray | jax.ShapeDtypeStruct,
      repr_value_or_total_size: Sequence[int] | int,
      precomputed_group_info: Sequence[PrecomputedGroupInfo] = (),
  ):
    # When `base.GroupSizes.__init__` synthesizes representative group sizes for
    # abstract `ShapeDtypeStruct`/`BatchedShapeDtype` inputs (such as online
    # autotuning), drop precomputed tables so they neither mismatch the
    # synthesized `value` nor get randomly initialized by the autotuner.
    is_abstract_struct = not isinstance(
        value, (jax.Array, np.ndarray, jax.core.ShapedArray)
    )
    # Explicit super() avoids CPython gh-90562 with slots=True on Python 3.12.
    super(PallasMosaicGpuGroupSizes, self).__init__(
        value, repr_value_or_total_size
    )
    object.__setattr__(
        self,
        "precomputed_group_info",
        () if is_abstract_struct else tuple(precomputed_group_info),
    )


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class GroupInfo:
  """Information regarding the group being processed in a block."""

  group_id: jax.Array
  block_start: jax.Array
  actual_start: jax.Array
  actual_end: jax.Array
  start_within_block: jax.Array
  actual_size: jax.Array
  # Kept out of dataclass fields (and __slots__) so dataclasses.astuple() stays
  # a 6-tuple; dataclasses.replace() resets it to None unless passed explicitly.
  precomputed_num_non_empty_blocks: dataclasses.InitVar[jax.Array | None] = None
  if TYPE_CHECKING:
    _precomputed_num_non_empty_blocks: jax.Array | None = dataclasses.field(
        init=False, repr=False, compare=False
    )

  def __post_init__(
      self, precomputed_num_non_empty_blocks: jax.Array | None
  ) -> None:
    object.__setattr__(
        self,
        "_precomputed_num_non_empty_blocks",
        precomputed_num_non_empty_blocks,
    )

  def tree_flatten(self):
    """Flattens fields and cached block count as PyTree leaves."""
    # Include `_precomputed_num_non_empty_blocks` explicitly because
    # `register_dataclass` skips `InitVar`s; avoid `dataclasses.astuple` because
    # it deep-copies tracers.
    children = (
        self.group_id,
        self.block_start,
        self.actual_start,
        self.actual_end,
        self.start_within_block,
        self.actual_size,
        self._precomputed_num_non_empty_blocks,
    )
    return children, None

  @classmethod
  def tree_unflatten(cls, aux_data, children) -> Self:
    """Reconstructs an instance from flattened PyTree leaves."""
    del aux_data
    (
        group_id,
        block_start,
        actual_start,
        actual_end,
        start_within_block,
        actual_size,
        precomputed_num_non_empty_blocks,
    ) = children
    return cls(
        group_id,
        block_start,
        actual_start,
        actual_end,
        start_within_block,
        actual_size,
        precomputed_num_non_empty_blocks=precomputed_num_non_empty_blocks,
    )

  @property
  def cached_num_non_empty_blocks(self) -> jax.Array | None:
    return self._precomputed_num_non_empty_blocks

  @property
  def num_non_empty_blocks(self) -> jax.Array:
    if self._precomputed_num_non_empty_blocks is not None:
      return self._precomputed_num_non_empty_blocks.reshape(())
    return (self.actual_size > 0).sum().astype(jnp.int32)

  @classmethod
  def get_precomputed(
      cls, group_sizes: jax.Array
  ) -> tuple[PrecomputedGroupInfo, ...]:
    """Returns active precomputed `GroupInfo` entries matching `group_sizes`."""
    del group_sizes
    return ()

  @classmethod
  def create_aligned(
      cls,
      group_sizes: jax.Array,
      tile: int,
      tid_size: int,
      align_tile: int = 8,
  ) -> "GroupInfo":
    """Creates a GroupInfo instance with block-aligned task assignments.

    This method calculates task assignments for processing a ragged tensor,
    ensuring that each block starts at an offset aligned with `align_tile`.

    Example:
     group_sizes=[17, 31, 24], block_m=32
     The `create` method will generate 5 blocks, starting at [ 0, 0, 32, 32, 64]
     `create_aligned` with align_tile=8 we will generate just three blocks at
     [0,  16,  48], thus avoiding wasting compute.


    Args:
      group_sizes: The sizes of each group.
      tile: The size of the processing tile (e.g., block_m).
      tid_size: Max number of tasks available - usually calculated as
        `pl.cdiv(m, block_m) + len(group_sizes) - 1`.
      align_tile: The alignment boundary for the start of each block. Block
        starts will be multiples of this value. Defaults to 8.

    Returns:
      A GroupInfo instance containing the calculated information for each task.
      Note, that block array is always None.
    """
    group_sizes = lax.max(jnp.zeros_like(group_sizes), group_sizes)
    group_sizes = group_sizes.astype(jnp.int32)
    group_starts = jnp.cumulative_sum(group_sizes, include_initial=True)
    group_starts_aligned = (
        mgpu_lib.udiv(group_starts[:-1], align_tile) * align_tile
    )
    # We could use `group_starts[1:]`, but XLA fuses this better.
    group_ends = group_starts[:-1] + group_sizes
    group_num_blocks = jnp.where(
        group_sizes == 0,
        0,
        mgpu_lib.ucdiv(group_ends - group_starts_aligned, tile),
    )
    group_start_tasks = jnp.cumulative_sum(
        group_num_blocks, include_initial=True
    )
    group_start_tasks = jax.lax.optimization_barrier(group_start_tasks)
    group_end_tasks = group_start_tasks[:-1] + group_num_blocks  # As above.
    task_idx = jnp.arange(tid_size)
    # `method="scan_unrolled"` should be better, particularly for larger numbers
    # of groups, but XLA doesn't fuse it into a single fusion.
    task_group_idx = jnp.searchsorted(
        group_end_tasks[:-1], task_idx, "right", method="compare_all"
    )
    task_block_idx = task_idx - group_start_tasks[task_group_idx]
    task_starts = group_starts_aligned[task_group_idx] + tile * task_block_idx
    task_valid_starts = lax.max(task_starts, group_starts[task_group_idx])
    task_valid_ends = lax.min(task_starts + tile, group_ends[task_group_idx])
    task_valid_size = lax.max(0, task_valid_ends - task_valid_starts)
    return cls(
        task_group_idx,
        task_starts,
        task_valid_starts,
        task_valid_ends,
        task_valid_starts - task_starts,
        task_valid_size,
    )


def resolve_group_info(
    group_sizes: jax.Array,
    tile: int,
    tid_size: int,
    align_tile: int = 8,
    precomputed: Sequence[PrecomputedGroupInfo] = (),
) -> GroupInfo:
  """Returns a matching precomputed `GroupInfo` or computes one."""
  if precomputed:
    for entry in precomputed:
      gi = entry.group_info
      cached_blocks = gi.cached_num_non_empty_blocks
      if (
          entry.tile == tile
          and entry.tid_size == tid_size
          and entry.align_tile == align_tile
          and all(
              arr.shape == (tid_size,)
              for arr in (
                  gi.group_id,
                  gi.block_start,
                  gi.actual_start,
                  gi.actual_end,
                  gi.start_within_block,
                  gi.actual_size,
              )
          )
          and (cached_blocks is None or cached_blocks.shape in ((), (1,)))
      ):
        return gi
    active_geoms = ", ".join(
        f"(tile={e.tile}, tid_size={e.tid_size}, align_tile={e.align_tile})"
        for e in precomputed
    )
    logging.warning(
        "Precomputed GroupInfo geometry mismatch: requested"
        " (tile=%d, tid_size=%d, align_tile=%d), precomputed override(s) have"
        " %s; falling back to computing GroupInfo.",
        tile,
        tid_size,
        align_tile,
        active_geoms,
    )
  return GroupInfo.create_aligned(
      group_sizes=group_sizes,
      tile=tile,
      tid_size=tid_size,
      align_tile=align_tile,
  )


def ragged_contracting_dim_dot(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    precision: base.CanonicalPrecision,
    preferred_element_type: jnp.dtype | None,
) -> jax.Array:
  """Computes `out[g] = lhs[rows of g].T @ rhs[rows of g]` with a JAX loop.

  For GPUs without a ragged contracting dim kernel. It loops over blocks of
  rows, one group at a time, and accumulates each group in f32.
  """
  m, k = lhs.shape
  n = rhs.shape[1]
  num_groups = group_sizes.shape[0]
  out_dtype = preferred_element_type or jnp.result_type(lhs, rhs)

  # `zeros_like` keeps the `shard_map` axes of `rhs`, which `scan` needs.
  acc = jnp.zeros_like(rhs, jnp.float32, (k, n))
  out = jnp.zeros_like(rhs, out_dtype, (num_groups, k, n))
  if m == 0 or num_groups == 0:
    return out

  # Mean group size: small blocks update `acc` more, large ones mask more rows.
  # 128: for large `[k, n]`, a step of fewer rows is almost only `acc` updates.
  # 4096: limits the memory for the masked copies of the rows.
  # Neither limit was tuned on a GPU.
  block_m = min(max(m // num_groups, 128), 4096, m)
  # Blocks aligned to `block_m` cover each group, so this many tasks suffice.
  tid_size = pl.cdiv(m, block_m) + num_groups - 1
  info = GroupInfo.create_aligned(group_sizes, block_m, tid_size, block_m)

  def body(carry, task):
    acc, out = carry
    group_id, new_group, block_start, actual_start, actual_end = task
    # Clamp as `dynamic_slice` does, then mask rows by their actual index.
    block_start = jnp.minimum(block_start, m - block_m)
    rows = block_start + jnp.arange(block_m)
    mask = ((rows >= actual_start) & (rows < actual_end))[:, None]
    x = lax.dynamic_slice_in_dim(lhs, block_start, block_m)
    y = lax.dynamic_slice_in_dim(rhs, block_start, block_m)
    dot = lax.dot_general(
        jnp.where(mask, x, 0),
        jnp.where(mask, y, 0),
        (((0,), (0,)), ((), ())),
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    acc = jnp.where(new_group, 0, acc) + dot
    # The last write of a group holds its full sum, so it is rounded once.
    out = lax.dynamic_update_index_in_dim(
        out, acc.astype(out_dtype), group_id, axis=0
    )
    return (acc, out), None

  # Tasks are sorted by group. The unused ones at the end have no rows.
  new_group = info.group_id != jnp.roll(info.group_id, 1)
  tasks = (
      info.group_id,
      new_group,
      info.block_start,
      info.actual_start,
      info.actual_end,
  )
  # Fixed length: `grad` rejects a dynamic trip count, which also slows `vmap`.
  (_, out), _ = lax.scan(body, (acc, out), tasks)
  return out


_READ_ONLY_REF = (
    plgpu.RefType(write=False)
    if hasattr(plgpu.RefType, "write")
    else plgpu.RefType()
)


def _load_acquire_i32(ptr: ir.Value) -> mgpu.FragmentedArray:
  val = mgpu.utils.inline_ptx(
      "ld.acquire.gpu.global.s32 $0, [$1];",
      ptr,
      result_types=ir.IntegerType.get_signless(32),
      has_side_effects=True,
  )
  return mgpu.FragmentedArray.splat(
      val, shape=(), layout=mgpu.WGSplatFragLayout(), is_signed=True
  )


def _check_gmem_memref(
    ref_ir: ir.Value, *, expected_rank: int
) -> ir.MemRefType:
  """Verifies an MLIR memref points to GMEM and has the expected rank."""
  memref_ty = ir.MemRefType(ref_ir.type)
  mem_space = memref_ty.memory_space
  if (
      mem_space is not None
      and str(mem_space) != "#gpu.address_space<global>"
      and not (isinstance(mem_space, ir.IntegerAttr) and mem_space.value == 1)
  ):
    raise ValueError(
        f"Expected GMEM GroupInfo ref, got MLIR memory space {mem_space}."
    )
  if len(memref_ty.shape) != expected_rank:
    raise ValueError(
        f"Expected rank-{expected_rank} GroupInfo ref, got shape"
        f" {tuple(memref_ty.shape)}."
    )
  return memref_ty


@plgpu.inline_mgpu(
    arg_types=(_READ_ONLY_REF,),
    return_type=plgpu.ShapeDtypeStruct(
        (), jnp.dtype(jnp.int32), layout=plgpu.Layout.WG_SPLAT
    ),
)
def _load_group_info_scalar_i32(_, ref_ir):
  """Loads a 0D int32 GroupInfo ref via `ld.acquire.gpu.global.s32`."""
  _check_gmem_memref(ref_ir, expected_rank=0)
  return _load_acquire_i32(mgpu.utils.memref_ptr(ref_ir))


@plgpu.inline_mgpu(
    arg_types=(_READ_ONLY_REF, plgpu.Layout.WG_SPLAT),
    return_type=plgpu.ShapeDtypeStruct(
        (), jnp.dtype(jnp.int32), layout=plgpu.Layout.WG_SPLAT
    ),
)
def _load_group_info_elem_i32(_, ref_ir, idx_fa):
  """Loads an element of a 1D int32 GroupInfo ref via GPU-acquire PTX."""
  i32 = ir.IntegerType.get_signless(32)
  memref_ty = _check_gmem_memref(ref_ir, expected_rank=1)
  strides, _ = memref_ty.get_strides_and_offset()
  if strides != [1]:
    raise ValueError(f"Expected contiguous 1D GroupInfo ref, got {strides}.")
  ptr = mgpu.utils.getelementptr(
      mgpu.utils.memref_ptr(ref_ir), [idx_fa.registers.item()], i32
  )
  return _load_acquire_i32(ptr)


_GMEM_MEMORY_SPACES = (None, pl.ANY, pl.MemorySpace.DEFAULT, plgpu.GMEM)


def _ref_memory_space(ref: Any) -> Any:
  """Returns the Pallas memory space of a ref or transformed ref."""
  if isinstance(ref, jax.core.Tracer):
    return getattr(jax.typeof(ref), "memory_space", None)
  return getattr(ref, "memory_space", None)


def load_group_info_i32(
    ref: Any,
    idx: jax.Array | None = None,
    *,
    bypass_l1: bool,
) -> jax.Array:
  """Loads a scalar int32 from a GroupInfo GMEM ref.

  An early-PDL producer must publish the metadata before signaling. The
  launch signal alone does not invalidate cached lines on the consumer SM.

  Args:
    ref: Contiguous scalar or 1D int32 GMEM ref.
    idx: Element index for 1D refs, or None for scalar refs.
    bypass_l1: Whether to emit `ld.acquire.gpu.global.s32` to bypass stale
      consumer SM L1 lines for early-PDL producers.

  Returns:
    Loaded scalar int32 value in WG_SPLAT layout.

  Raises:
    ValueError: If `bypass_l1` is enabled and `ref` is not an `int32` GMEM ref
      of the expected rank (0D when `idx is None`, contiguous 1D otherwise).
  """
  if not bypass_l1:
    if idx is None:
      return plgpu.load(ref, layout=plgpu.Layout.WG_SPLAT)
    return ref[idx]

  if jnp.dtype(ref.dtype) != jnp.dtype(jnp.int32):
    raise ValueError(f"Expected int32 GroupInfo ref, got {ref.dtype}.")

  memory_space = _ref_memory_space(ref)
  if memory_space not in _GMEM_MEMORY_SPACES:
    raise ValueError(
        f"Expected GMEM GroupInfo ref, got memory space {memory_space}."
    )

  if idx is None:
    if len(ref.shape) != 0:
      raise ValueError(
          "Expected scalar (0D) GroupInfo ref when idx is None, got shape"
          f" {ref.shape}."
      )
    return _load_group_info_scalar_i32(ref)

  if len(ref.shape) != 1:
    raise ValueError(
        "Expected 1D GroupInfo ref when idx is provided, got shape"
        f" {ref.shape}."
    )

  idx_i32 = idx if idx.dtype == jnp.int32 else idx.astype(jnp.int32)
  return _load_group_info_elem_i32(ref, idx_i32)


def tiled_swizzled_smem(
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    what: str = "",
    *,
    swizzle: int | None = None,
    tiling_prefix: tuple[int, ...] = (8,),
) -> pl.MemoryRef:
  """Returns a tiled and swizzled SMEM reference."""
  try:
    return mgpu_lib.tiled_swizzled_smem(
        shape, dtype, what, swizzle=swizzle, tiling_prefix=tiling_prefix
    )
  except ValueError as e:
    raise NotImplementedError("No possible swizzle.") from e


def get_smem_capacity() -> int:
  """Returns the shared memory capacity of the device."""
  device = backend.get_default_device()

  if device.platform != "gpu":
    raise NotImplementedError(f"Unsupported device platform: {device}")
  capacity = int(float(getattr(device, "compute_capability", 0)) * 10)
  sm_version = f"sm_{capacity}"
  if sm_version not in SMEM_CAPACITY_MAP:
    raise NotImplementedError(
        f"Unsupported device compute capability: {device} {sm_version}"
    )
  return SMEM_CAPACITY_MAP[sm_version]


def copy_ragged_smem_to_gmem(
    out_smem: Any,
    out_gmem: Any,
    *,
    block_start: jax.Array,
    start_within_block: jax.Array,
    actual_size: jax.Array,
    ns: pl.Slice,
    max_rows: int,
    col_stride: int | None = None,
    wait: bool = True,
) -> None:
  """Copies `actual_size` rows from `out_smem` to `out_gmem` in power-of-2 steps."""
  offset = start_within_block
  size = 1 << (max_rows.bit_length() - 1)
  while size > 0:

    @pl.when((actual_size & size) != 0)
    def _():
      ms = pl.ds(block_start + offset, size)
      if out_smem.ndim == 2:
        plgpu.copy_smem_to_gmem(
            out_smem.at[pl.ds(offset, size)],
            out_gmem.at[ms, ns],
            commit_group=False,
        )
      else:
        num_tiles, _, tile_n = out_smem.shape
        stride = tile_n if col_stride is None else col_stride
        for i in range(num_tiles):
          ns_ = pl.ds(ns.start + i * stride, ns.size)
          plgpu.copy_smem_to_gmem(
              out_smem.at[i, pl.ds(offset, size)],
              out_gmem.at[ms, ns_],
              commit_group=False,
          )

    offset += actual_size & size
    size //= 2
  plgpu.commit_smem_to_gmem_group()
  if wait:
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)


def check_bf16xbf16_or_f16xf16(lhs: jax.Array, rhs: jax.Array):
  if lhs.dtype != rhs.dtype:
    raise NotImplementedError(
        f"lhs and rhs must have same dtype (got {lhs.dtype=}, {rhs.dtype=})."
    )

  if lhs.dtype not in (jnp.bfloat16, jnp.float16):
    raise NotImplementedError(
        f"Only bfloat16/float16 inputs are supported (got {lhs.dtype=})."
    )

