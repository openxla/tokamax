# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Mosaic-GPU utils."""

from collections.abc import Callable
import dataclasses
import enum
import functools
import inspect
import math
from typing import Any, cast, overload

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend import backend
import jax.numpy as jnp
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import llvm
from jaxlib.mlir.dialects import nvvm
import numpy as np
from tokamax._src import gpu_utils


# Fallback for JAX < 0.12.2.
RefUnion = pl.RefUnion if hasattr(pl, "RefUnion") else plgpu.RefUnion


def num_bits(dtype: jax.typing.DTypeLike) -> int:
  fn = jnp.finfo if jnp.issubdtype(dtype, jnp.floating) else jnp.iinfo
  return fn(dtype).bits


@overload
def udiv(a: int, b: int) -> int:
  ...


@overload
def udiv(a: int | jax.Array, b: int | jax.Array) -> jax.Array:
  ...


def udiv(a: int | jax.Array, b: int | jax.Array) -> int | jax.Array:
  """Unsigned integer division for non-negative int32/uint32 operands."""
  if isinstance(a, int) and isinstance(b, int):
    return a // b
  dtype = jnp.result_type(a, b)
  u_dtype = jnp.uint32 if dtype == jnp.int32 else dtype
  return lax.div(jnp.asarray(a, u_dtype), jnp.asarray(b, u_dtype)).astype(dtype)


@overload
def urem(a: int, b: int) -> int:
  ...


@overload
def urem(a: int | jax.Array, b: int | jax.Array) -> jax.Array:
  ...


def urem(a: int | jax.Array, b: int | jax.Array) -> int | jax.Array:
  """Unsigned integer remainder for non-negative int32/uint32 operands."""
  if isinstance(a, int) and isinstance(b, int):
    return a % b
  dtype = jnp.result_type(a, b)
  u_dtype = jnp.uint32 if dtype == jnp.int32 else dtype
  return lax.rem(jnp.asarray(a, u_dtype), jnp.asarray(b, u_dtype)).astype(dtype)


@overload
def ucdiv(a: int, b: int) -> int:
  ...


@overload
def ucdiv(a: int | jax.Array, b: int | jax.Array) -> jax.Array:
  ...


def ucdiv(a: int | jax.Array, b: int | jax.Array) -> int | jax.Array:
  """Unsigned ceiling division for non-negative int32/uint32 operands."""
  return udiv(a + (b - 1), b)


def tile_swizzle_transforms(
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    what: str = "",
    *,
    swizzle: int | None = None,
    tiling_prefix: tuple[int, ...] = (8,),
) -> tuple[plgpu.TilingTransform, plgpu.SwizzleTransform]:
  """Returns tiling and swizzling transforms."""
  elem_bits = num_bits(dtype)
  if swizzle is None:
    swizzle = plgpu.find_swizzle(shape[-1] * elem_bits, what)
  tiling = (*tiling_prefix, 8 * swizzle // elem_bits)
  return plgpu.TilingTransform(tiling), plgpu.SwizzleTransform(swizzle)


def tiled_swizzled_smem(
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    what: str = "",
    *,
    swizzle: int | None = None,
    tiling_prefix: tuple[int, ...] = (8,),
) -> pl.MemoryRef:
  """Returns a memory reference to a tiled and swizzled shared memory array."""
  transforms = tile_swizzle_transforms(
      shape, dtype, what, swizzle=swizzle, tiling_prefix=tiling_prefix
  )
  return plgpu.SMEM(shape, dtype, transforms=transforms)


def tiled_swizzled_block_spec(
    shape, dtype, index_map, what="", **kwargs
) -> plgpu.BlockSpec:
  """Returns a block spec with tiling and swizzling transforms."""
  transforms = tile_swizzle_transforms(shape, dtype, what)
  return plgpu.BlockSpec(shape, index_map, transforms=transforms, **kwargs)


class _L2CacheHint(enum.IntEnum):
  """Fallback L2 eviction priority enum when JAX lacks `plgpu.L2CacheHint`.

  Values match NVIDIA's `libcu++` `__l2_evict_t` numbering and
  `plgpu.L2CacheHint`.
  """

  EVICT_UNCHANGED = 0
  EVICT_FIRST = 1
  EVICT_LAST = 2
  EVICT_NORMAL = 3


# Per-SM-architecture `(full_core_count, min_full_core_count, l2_bytes)` for
# TMA-capable Hopper+ datacenter GPUs (from XLA GPU target specs).
_L2_CACHE_SPECS: dict[str, tuple[int, int, int]] = {
    "sm_107": (212, 212, 132_120_576),
    "sm_103": (152, 148, 135_528_448),
    "sm_100": (148, 148, 132_644_864),
    "sm_90": (132, 114, 52_428_800),
}


def get_l2_cache_capacity(
    device: jax.Device | jax.sharding.AbstractDevice | None = None,
) -> int | None:
  """Returns L2 cache capacity in bytes for TMA-capable GPUs, or None."""
  if device is None:
    device = backend.get_default_device()
  if device.platform != "gpu":
    return None
  l2 = getattr(device, "l2_cache_size", None)
  if isinstance(l2, int) and not isinstance(l2, bool) and l2 > 0:
    return l2
  try:
    cc = gpu_utils._compute_capability(device)  # pylint: disable=protected-access
    sm_version = f"sm_{round(cc * 10)}" if cc is not None else None
  except (TypeError, ValueError, OverflowError):
    sm_version = None
  spec = _L2_CACHE_SPECS.get(sm_version) if sm_version is not None else None
  if spec is None:
    return None
  full_cores, min_full_cores, l2_bytes = spec
  core_count = getattr(device, "core_count", None)
  if (
      isinstance(core_count, int)
      and not isinstance(core_count, bool)
      and 0 < core_count < min_full_cores
  ):
    return (l2_bytes * core_count) // full_cores
  return l2_bytes


# Prefer `plgpu.L2CacheHint` once available in JAX; fall back to `_L2CacheHint`
# on older JAX builds where `supports_l2_cache_hint()` returns False.
L2CacheHint: type[_L2CacheHint] = getattr(
    plgpu,
    "L2CacheHint",
    getattr(mgpu, "L2CacheHint", _L2CacheHint),
)


@functools.lru_cache(maxsize=8)
def _has_l2_cache_hint_param(fn: Any) -> bool:
  return "l2_cache_hint" in inspect.signature(fn).parameters


def supports_l2_cache_hint(
    *,
    warpgroup_semantics: bool = True,
    device: jax.Device | jax.sharding.AbstractDevice | None = None,
) -> bool:
  """Returns whether `plgpu.copy_gmem_to_smem` supports `l2_cache_hint`."""
  if not _has_l2_cache_hint_param(plgpu.copy_gmem_to_smem):
    return False
  try:
    cc = gpu_utils._compute_capability(device)  # pylint: disable=protected-access
  except (TypeError, ValueError):
    cc = None
  if cc is not None and cc < 9.0:
    return False
  if not warpgroup_semantics:
    return True
  dialect = getattr(mgpu, "dialect", None)
  return hasattr(getattr(dialect, "AsyncLoadOp", None), "l2_cache_hint")


def _validate_l2_cache_hint(l2_cache_hint: enum.IntEnum | jax.Array) -> None:
  """Validates a static enum or dynamic scalar integer L2 cache hint."""
  if isinstance(l2_cache_hint, jax.Array):
    if (
        l2_cache_hint.ndim != 0
        or not jnp.issubdtype(l2_cache_hint.dtype, jnp.integer)
        or jnp.iinfo(l2_cache_hint.dtype).bits < 3
    ):
      raise ValueError(
          "Dynamic l2_cache_hint must be a scalar integer jax.Array with"
          f" width >= 3 bits, got shape={l2_cache_hint.shape},"
          f" dtype={l2_cache_hint.dtype}"
      )
  elif not isinstance(l2_cache_hint, L2CacheHint):
    raise TypeError(
        "Expected an L2CacheHint or a scalar integer jax.Array,"
        f" got {l2_cache_hint!r}"
    )


def copy_gmem_to_smem_with_l2_hint(
    src: Any,
    dst: Any,
    barrier: Any = None,
    *,
    l2_cache_hint: enum.IntEnum | jax.Array | None = None,
    warpgroup_semantics: bool = True,
    **kwargs: Any,
) -> None:
  """Issues a TMA load, forwarding `l2_cache_hint` when supported by JAX."""
  if l2_cache_hint is not None:
    _validate_l2_cache_hint(l2_cache_hint)
    if barrier is not None and supports_l2_cache_hint(
        warpgroup_semantics=warpgroup_semantics
    ):
      kwargs["l2_cache_hint"] = l2_cache_hint
  cast(Any, plgpu.copy_gmem_to_smem)(src, dst, barrier=barrier, **kwargs)


def warp_map_when(
    pred: jax.Array | bool,
) -> Callable[[Callable[[jax.Array], None]], None]:
  """Runs a function with single warp semantics when the condition is true."""
  return lambda body: pl.when(pred)(lambda: plgpu.warp_map(body))


warpgroup_barrier = plgpu.inline_mgpu()(lambda _: mgpu.warpgroup_barrier())
warp_barrier = plgpu.inline_mgpu()(lambda _: mgpu.utils.warp_barrier())


@plgpu.inline_mgpu()
def tcgen05_wait_ld(_):
  nvvm.tcgen05_wait(nvvm.Tcgen05WaitKind.LOAD)


@plgpu.inline_mgpu()
def tcgen05_wait_st(_):
  nvvm.tcgen05_wait(nvvm.Tcgen05WaitKind.STORE)


@plgpu.inline_mgpu()
def tcgen05_fence_before_thread_sync(_):
  nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)


@plgpu.inline_mgpu()
def tcgen05_fence_after_thread_sync(_):
  nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)


@plgpu.inline_mgpu()
def fence_async_shared_cta(_):
  space = nvvm.SharedSpace.shared_cta
  nvvm.fence_proxy(nvvm.ProxyKind.async_shared, space=space)


def _bar_operation(
    operation: str,
    barrier_id: int | jax.Array,
    num_threads: int,
    predicate: bool | jax.Array | None = None,
    *,
    aligned: bool = True,
):
  """Performs a PTX CTA barrier op (`bar.*` if aligned, else `barrier.*`)."""
  if isinstance(predicate, (bool, np.bool_)):
    if not predicate:
      return
    predicate = None

  if isinstance(barrier_id, int):
    args, bar_id = [], barrier_id
  else:
    args, bar_id = [barrier_id], "$0"

  if predicate is not None:
    args.append(predicate)

  instr = "bar" if aligned else "barrier"

  @plgpu.inline_mgpu(arg_types=(plgpu.Layout.WG_SPLAT,) * len(args))
  def bar_op(_, *args):
    args = [a.registers[()] for a in args]
    pred = None if predicate is None else args.pop()
    mgpu.utils.inline_ptx(
        f"{instr}.{operation} {bar_id}, {num_threads};",
        *args,
        predicate=pred,
        convergent=True,
    )

  bar_op(*args)


bar_arrive = functools.partial(_bar_operation, "arrive")
bar_sync = functools.partial(_bar_operation, "sync")


def apply_int4_to_fp8_offline_permute(x: jax.Array, axis: int) -> jax.Array:
  """Permutes an int4 array offline for the permute-free int4 -> fp8 upcast.

  This is the layout `int4_as_biased_f8e4m3fn(offline_permuted=True)` expects:
  within every aligned group of 8 elements along `axis`, storage slot `p` holds
  original element `(0, 4, 1, 5, 2, 6, 3, 7)[p]` (the two halves of the group
  interleaved), so each packed byte `i` becomes `(e[i + 4] << 4) | e[i]` and the
  upcast needs no byte permutes. Uses reshape + transpose rather than a gather
  so that it also works under symbolic checkpoint evaluation.

  Args:
    x: The int4 array.
    axis: The contraction axis to permute along.

  Returns:
    The permuted array, with the same shape and dtype as `x`.
  """
  axis = axis % x.ndim
  k = x.shape[axis]
  if k % 8:
    raise ValueError(f"Contraction dim must be a multiple of 8, got {k}.")
  x8 = x.astype(jnp.int8)
  x8 = x8.reshape(*x.shape[:axis], k // 8, 2, 4, *x.shape[axis + 1 :])
  x8 = jnp.swapaxes(x8, axis + 1, axis + 2)
  return x8.reshape(x.shape).astype(x.dtype)


def int4_as_biased_f8e4m3fn(
    x: jax.Array, layout: Any, *, offline_permuted: bool = False
) -> jax.Array:
  """Encodes a packed `int4` array as an `f8e4m3fn` array with an implicit +8 bias.

  Mathematically, for any int4 value `x` in the range [-8, 7], this encoding
  ensures:
      x_f32 = (biased_fp8_value * 512.0) - 8.0)

  Implementation Details:
  -----------------------
  We map the signed int4 range [-8, 7] to the unsigned range [0, 15] by flipping
  the sign bit (XOR 0x8).
  This unsigned integer bit pattern is then reinterpreted directly as FP8 bits.

  How this works:
  1. The bit patterns for integers 0-15 correspond to f8e4m3fn values with E -6.
    - 0..7 become f8e4m3fn subnormals (E=0, M=0..7)-> Value = 0.Mantissa * 2^-6.
    - 8..15 become f8e4m3fn normals (E=1, M=0..7)  -> Value = 1.Mantissa * 2^-6.
    Note that in E4M3, the transition from Subnormal Max (0.875 * 2^-6) to
    Normal Min (1.0 * 2^-6) is linear.
  2. The hardware interprets these bits as `(Integer_Value / 8) * 2^-6`.
  3. To recover the original signed number:
    3.1 Rescale the f8e4m3fn value:
        Value * 512 = (Unsigned / 2^3 * 2^-6) * 2^9
                    = Unsigned * 2^-9 * 2^9
                    = Unsigned (0..15)
    3.2 Debias the result:
        Original_Value = Unsigned - 8

  Mapping Examples with debiasing:
      -8 (1000)->XOR 8->  0 (0000)->FP8 0.000       -> * 512 = 0.0 - 8 = -8.0
      -2 (1110)->XOR 8->  6 (0110)->FP8 0.750 * 2^-6-> * 512 = 6.0 - 8 = -2.0
      0 (0000) ->XOR 8->  8 (1000)->FP8 1.000 * 2^-6-> * 512 = 8.0 - 8 =  0.0
      7 (0111) ->XOR 8-> 15 (1111)->FP8 1.875 * 2^-6-> * 512 =15.0 - 8 =  7.0


  MMA Usage & De-biasing:
  -----------------------
  This encoding allows int4 operands to be used on FP8 tensor cores as f8e4m3fn
  with less conversion ALU overhead for upcasting. The operation `D = A @ B` can
  be recovered by adjusting the accumulator based on which operands are biased.

  Let `S=512=2^9` (Scale) and `Z=8` (Bias).

  1. B is Biased (Standard A @ Int4 B):
     Decomposes to: `S * (A @ B_enc) - Z * sum(A, axis=contracting_dim)`

  2. A is Biased (Int4 A @ Standard B):
     Decomposes to: `S * (A_enc @ B) - Z * sum(B, axis=contracting_dim)`

  3. Both Biased (Int4 A @ Int4 B):
     Decomposes to:
     `S^2(A_enc @ B_enc) - S*Z(row_sums(A_enc)) - S*Z(col_sums(B_enc)) + Z^2*K`
     where K is the size of the contraction dimension.

  *Note: For block scaling (MXFP8), the scale S=512 can be absorbed into the
  `ue8m0` exponent format scales.*

  Args:
    x: A `jax.Array` containing packed int4 values.
    layout: The `plgpu.Layout` of the fragmented array `x`.
    offline_permuted: Whether `x` was permuted offline with
      `apply_int4_to_fp8_offline_permute` along the contraction dim. Saves two
      `prmt` per 8 elements.

  Returns:
    A `jax.Array` containing the encoded values in biased `f8e4m3fn` format
    with the specified layout.
  """
  if offline_permuted:
    # byte i = (e[i + 4] << 4) | e[i]: lo/hi nibbles already are [e0..e3] and
    # [e4..e7], so only the mask and the +8 bias (xor) remain.
    asm = """
        {{
        .reg .b32 hi_raw, c_mask;
        mov.b32 c_mask, 0x0F0F0F0F;
        shr.u32 hi_raw, $2, 4;
        lop3.b32 $0, $2, 0x08080808, c_mask, 0x6c;
        lop3.b32 $1, hi_raw, 0x08080808, c_mask, 0x6c;
        }}
        """
  else:
    asm = """
        {{
        .reg .b32 odds_raw, c_mask;
        mov.b32 c_mask, 0x0F0F0F0F;
        shr.u32 odds_raw, $2, 4;
        prmt.b32 $0, $2, odds_raw, 0x5140;
        prmt.b32 $1, $2, odds_raw, 0x7362;
        lop3.b32 $0, $0, 0x08080808, c_mask, 0x6c;
        lop3.b32 $1, $1, 0x08080808, c_mask, 0x6c;
        }}
        """

  @plgpu.inline_mgpu(
      arg_types=(layout,),
      return_type=plgpu.ShapeDtypeStruct(x.shape, jnp.float8_e4m3fn, layout),  # pyrefly: ignore[bad-argument-type]
  )
  def encode(_, fa: mgpu.FragmentedArray):
    [vector_len] = ir.VectorType(fa.registers.flat[0].type).shape
    if vector_len != 8:
      raise NotImplementedError("Only vector_length=8 is supported")
    i32 = ir.IntegerType.get_signless(32)
    i8 = ir.IntegerType.get_signless(8)
    new_registers = np.empty_like(fa.registers)
    f8e4m3fn = ir.Float8E4M3FNType.get()
    out_vec_ty = ir.VectorType.get((vector_len,), f8e4m3fn)

    def upcast_i4_to_fp8_biased(reg: ir.Value):

      out_struct = cast(
          ir.Value,
          llvm.inline_asm(
              llvm.StructType.get_literal((i32, i32)),
              [reg],
              asm,
              "=r,=r,r",
          ),
      )

      lo_i32 = llvm.extractvalue(i32, out_struct, (0,))
      hi_i32 = llvm.extractvalue(i32, out_struct, (1,))

      vec_ty_4 = ir.VectorType.get((4,), i8)
      lo_vec = mgpu.utils.bitcast(lo_i32, vec_ty_4)
      hi_vec = mgpu.utils.bitcast(hi_i32, vec_ty_4)

      return mgpu.utils.vector_concat([lo_vec, hi_vec])

    for idx, reg in np.ndenumerate(fa.registers):
      reg_as_int = mgpu.utils.bitcast(reg, i32)
      new_registers[idx] = mgpu.utils.bitcast(
          upcast_i4_to_fp8_biased(reg_as_int), out_vec_ty
      )

    return mgpu.FragmentedArray(
        _registers=new_registers, _layout=layout.to_mgpu(), _is_signed=None
    )

  return encode(x)


def _get_smem_bytes(x: Any) -> int:
  """Returns the aligned SMEM usage in bytes for a single scratch item."""
  if isinstance(x, (plgpu.Barrier, plgpu.ClusterBarrier)):
    return (n if isinstance(n := x.num_barriers, int) else math.prod(n)) * 8

  if isinstance(x, RefUnion):
    if x.memory_space != plgpu.SMEM:
      return 0
    is_ref_union = lambda y: isinstance(y, RefUnion)
    return max(
        (
            sum(map(_get_smem_bytes, jax.tree.leaves(g, is_leaf=is_ref_union)))
            for g in x.refs
        ),
        default=0,
    )

  if getattr(x, "memory_space", None) == plgpu.SMEM:
    size_bytes = math.prod(x.shape) * num_bits(x.dtype) // 8
    return pl.cdiv(size_bytes, 1024) * 1024

  return 0


def estimate_smem_bytes(
    scratch_types: Any, uses_dynamic_scheduling_loop: bool = False
) -> int:
  """Estimates the total SMEM usage in bytes for the given scratch types."""
  if uses_dynamic_scheduling_loop:
    scratch_types = (
        scratch_types,
        plgpu.TryClusterCancelResult(2),
        plgpu.Barrier(num_barriers=2),  # try cancel barrier
        plgpu.Barrier(num_barriers=2),  # cancel used barrier
    )

  is_ref_union = lambda x: isinstance(x, RefUnion)
  flat = jax.tree.leaves(scratch_types, is_leaf=is_ref_union)
  # TMEM allocation uses 4 bytes of SMEM to return the address.
  uses_tmem = any(getattr(x, "memory_space", None) == plgpu.TMEM for x in flat)
  return sum(map(_get_smem_bytes, flat)) + (4 if uses_tmem else 0)


def _batched_persistent_body(body, in_batched, out_batched):

  def batched_body(batched_grid_loop, **scratch_ref_kwargs):

    def grid_loop[T](init_carry: T = None) -> Callable[[Callable[..., T]], T]:

      def decorator(body: Callable[..., T]) -> T:

        def wrapper(refs, batched_loop_info: plgpu.NDLoopInfo, carry: T) -> T:
          batch_idx, *idx = batched_loop_info.index
          slice_ref = lambda r, b: (r.at[batch_idx] if b else r)
          if isinstance(out_batched, (tuple, list)):
            batched = (*in_batched, *out_batched)
          else:
            batched = (*in_batched, out_batched)
          refs = jax.tree.map(slice_ref, refs, batched)
          loop_info = dataclasses.replace(batched_loop_info, index=tuple(idx))
          return body(refs, loop_info, carry)

        return batched_grid_loop(init_carry=init_carry)(wrapper)

      return decorator

    return body(grid_loop, **scratch_ref_kwargs)

  return batched_body


def _persistent_kernel(
    recurse_fn: Callable[..., Any],
    loop_fn: Callable[..., Any],
    body: Callable[..., None],
    out_type: Any = (),
    *,
    grid: tuple[int, ...] = (),
    grid_names: tuple[str, ...] = (),
    launch_grid: tuple[int, ...] = (),
    launch_grid_names: tuple[str, ...] = (),
    **kwargs: Any,
) -> Callable[..., Any]:

  @jax.custom_batching.custom_vmap
  def wrapper(*args):

    def wrapped_body(*refs, **scratch_ref_kwargs):

      def run_body(loop_fn):

        def grid_loop[T](
            init_carry: T = None,
        ) -> Callable[[Callable[..., T]], T]:
          return lambda body: loop_fn(init_carry=init_carry)(
              functools.partial(body, refs)
          )

        return body(grid_loop, **scratch_ref_kwargs)

      if "allocations" not in inspect.signature(loop_fn).parameters:
        return run_body(loop_fn)

      # The loop state is allocated once, so that each thread can run its own
      # `grid_loop`.
      return pl.run_scoped(
          lambda allocs: run_body(
              functools.partial(loop_fn, allocations=allocs)
          ),
          allocs=loop_fn().get_allocations(),
          collective_axes=kwargs.get("thread_name"),
      )

    return plgpu.kernel(
        wrapped_body,
        out_type=out_type,
        grid=launch_grid,
        grid_names=launch_grid_names,
        **kwargs,
    )(*args)

  @wrapper.def_vmap
  def vmap_rule(axis_size, in_batched, *args):
    out_batched = jax.tree.map(lambda _: True, out_type)
    batched_body = _batched_persistent_body(body, in_batched, out_batched)
    add_batch_dim = lambda x: x.update(shape=(axis_size, *x.shape))
    out = recurse_fn(
        batched_body,
        out_type=jax.tree.map(add_batch_dim, out_type),
        grid=(axis_size, *grid),
        grid_names=(f"$$__batch_{len(grid_names)}__$$", *grid_names),
        **kwargs,
    )(*args)
    return out, out_batched

  return wrapper


def static_scheduling_persistent_kernel(
    body: Callable[..., None],
    out_type: Any = (),
    *,
    grid: tuple[int, ...] = (),
    cluster: tuple[int, ...] = (),
    **kwargs: Any,
) -> Callable[..., Any]:
  """Entry point for defining a static scheduling persistent Mosaic GPU kernel."""
  cluster_size = math.prod(cluster)
  launch_grid_name = "$$__sm__$$" if cluster_size == 1 else "$$__cluster__$$"

  return _persistent_kernel(
      static_scheduling_persistent_kernel,
      functools.partial(plgpu.nd_loop, grid, collective_axes=launch_grid_name),
      body,
      out_type,
      grid=grid,
      launch_grid=(backend.get_default_device().core_count // cluster_size,),
      launch_grid_names=(launch_grid_name,),
      cluster=cluster,
      **kwargs,
  )


def dynamic_scheduling_persistent_kernel(
    body: Callable[..., None],
    out_type: Any = (),
    *,
    grid: tuple[int, ...] = (),
    grid_names: tuple[str, ...] = (),
    cluster: tuple[int, ...] = (),
    cluster_names: tuple[str, ...] = (),
    thread_name: str | None = None,
    **kwargs: Any,
) -> Callable[..., Any]:
  """Entry point for defining a dynamic scheduling persistent Mosaic GPU kernel."""
  return _persistent_kernel(
      dynamic_scheduling_persistent_kernel,
      functools.partial(
          plgpu.dynamic_scheduling_loop,
          grid_names=grid_names,
          thread_axis=thread_name,
          cluster_axes=cluster_names,
      ),
      body,
      out_type,
      grid=grid,
      grid_names=grid_names,
      launch_grid=grid,
      launch_grid_names=grid_names,
      cluster=cluster,
      cluster_names=cluster_names,
      thread_name=thread_name,
      **kwargs,
  )


def not_persistent_grid_loop_kernel(
    body: Callable[..., None], *, grid_names: tuple[str, ...] = (), **kwargs
):
  """A standard kernel that can swapped in for the persistent kernels."""

  def wrapped_body(*args, **kwargs):
    idx = tuple(map(jax.lax.axis_index, grid_names))
    loop_info = plgpu.NDLoopInfo(idx, local_index=0, num_local_steps=1)
    grid_loop = lambda init_carry: lambda f: f(args, loop_info, init_carry)
    return body(grid_loop, **kwargs)

  return plgpu.kernel(wrapped_body, grid_names=grid_names, **kwargs)
