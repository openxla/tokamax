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
"""Pallas Mosaic TPU forward and SparseCore staging kernels for SparseMLA."""

# Dimensions.
#   T       queries per sequence
#   S       keys per sequence
#   H       attention heads
#   D_nope  latent KV / value head dimension (multiple of 256 on TPU)
#   D_rope  RoPE key head dimension (0 or multiple of 64 on TPU)
#   D_tot   D_nope + D_rope
#   W       (D_nope + D_rope) // 2 packed u32 words per latent row
#   W_pad   W rounded up to a 128-lane multiple for indirect SC gathers
#   QB      queries per block (<= 32)
#   NB      query blocks: T // QB
#   M       rows per query block: QB * H
#   SEG     union slots per segment (multiple of 128)
#   cap     static segment capacity per query chunk
#   NL      output stats lanes (2: [lse, max_logit], or 3 with lse_ns)

from collections.abc import Iterator, Sequence
import contextlib
import dataclasses
import functools
import math
from typing import Any, Literal, overload

import jax
from jax.experimental import checkify
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
from tokamax._src.ops.sparse_mla import training_meta
from tokamax._src.ops.sparse_mla import training_reference

NEG_INF = float("-inf")
M_FLOOR = training_reference.M_FLOOR
LANES = 128
QB_CANDIDATES = (32, 16, 8, 4, 2, 1)
SEG_CANDIDATES = (512, 256, 128)
TARGET_BLOCK_ROWS = 1024
# Small top-k workloads (k <= 512) run faster with a tighter qb * h cap.
SMALL_K_TARGET_BLOCK_ROWS = 512
SMALL_K_ROW_CAP_THRESHOLD = 512
# Largest (running max with sink) - (max logit without sink) for which lse_ns
# rescales from the sink-inclusive softmax sum before recomputing directly.
_OWN_MAX_GAP = 40.0
# Default TPU VMEM cap (63 MiB) when querying hardware info is unavailable.
_FALLBACK_VMEM_LIMIT_BYTES = 63 * 2**20
# SMEM scalar-prefetch capacity budget (matching Splash Attention's ~0.6 MiB).
MAX_SCALAR_PREFETCH_BYTES = 576 * 1024
# Default per-chunk HBM cap (4 GiB) when sizing partial dL buffers.
DEFAULT_MAX_PARTIAL_BYTES = 4 * 2**30
# Target VMEM ceiling for the single-pass Pallas latent packer tile.
_PACK_TILE_MAX_BYTES = 4 * 2**20
_PACK_BLOCK_ROWS = (512, 256, 128, 64, 32, 16, 8)
# Prime stride to spread padded gather slots across distinct keys in HBM.
_PAD_SCATTER_PRIME = 104729
_NUM_SCALAR_PREFETCH = 2
# Minimum scheduling cost estimate (3 ms floor) for dynamic-grid TensorCore
# kernels so XLA's latency-hiding scheduler does not mis-order collectives or
# SparseCore gathers around them.
MIN_TC_COST_US = 3000.0
DEFAULT_FWD_US_PER_SEG = 20.0
_TPU_PEAK_FLOPS_PER_SEC = 996e12


def estimate_tc_cost(
    cap: int,
    *,
    us_per_seg: float,
    min_us: float = MIN_TC_COST_US,
) -> pl.CostEstimate:
  """Returns a scheduling `CostEstimate` enforcing at least `min_us` us."""
  _require(cap > 0, f"cap ({cap}) must be positive.")
  _require(us_per_seg > 0.0, f"us_per_seg ({us_per_seg}) must be positive.")
  _require(min_us > 0.0, f"min_us ({min_us}) must be positive.")
  us = max(min_us, cap * us_per_seg)
  return pl.CostEstimate(
      flops=int(us * 1e-6 * _TPU_PEAK_FLOPS_PER_SEC),
      transcendentals=0,
      bytes_accessed=0,
  )


def _tie_kernel(
    # Inputs.
    idx_ref,  # [*] any  HBM aliased passthrough buffer
    dep_ref,  # [1] any  HBM 1-element dependency token
    # Outputs.
    out_ref,  # [*] any  HBM aliased to idx_ref
) -> None:
  del idx_ref, dep_ref, out_ref


def _tie_tpu(i_arr: jax.Array, d_arr: jax.Array) -> jax.Array:
  # Empty aliased custom call orders TPU HBM phases without copying `i_arr`.
  return pl.pallas_call(
      _tie_kernel,
      in_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec(memory_space=pl.ANY),
      ],
      out_specs=pl.BlockSpec(memory_space=pl.ANY),
      out_shape=jax.ShapeDtypeStruct(i_arr.shape, i_arr.dtype),
      input_output_aliases={0: 0},
      name="sparse_mla_after_tie",
  )(i_arr, d_arr)


def _tie_plain(i_arr: jax.Array, d_arr: jax.Array) -> jax.Array:
  return jax.lax.optimization_barrier((i_arr, d_arr))[0]


def after(idx: jax.Array, dep: jax.Array) -> jax.Array:
  """Returns `idx` unchanged with a scheduling dependency on `dep`."""
  token = dep[(0,) * dep.ndim].reshape(1)
  return jax.lax.platform_dependent(
      idx, token, tpu=_tie_tpu, default=_tie_plain
  )


def _require(cond: bool, msg: str) -> None:
  if not cond:
    raise ValueError(msg)


def align_up(x: int, multiple: int) -> int:
  """Rounds positive integer `x` up to a multiple of `multiple`."""
  return -(-x // multiple) * multiple


def min_num_chunks(
    nb: int,
    qb: int,
    k: int,
    seg: int,
    *,
    partial_row_bytes: int | None = None,
    max_partial_bytes: int = DEFAULT_MAX_PARTIAL_BYTES,
) -> int | None:
  """Returns the smallest divisor of `nb` fitting SMEM and optional HBM caps.

  Args:
    nb: Total number of query blocks (`T // qb`).
    qb: Queries per block (`<= 32`).
    k: Selected top-k keys per query.
    seg: Union slots per segment.
    partial_row_bytes: Optional per-row staged/partial buffer size in bytes;
      when provided, enforces `cap * seg * partial_row_bytes <=
      max_partial_bytes`.
    max_partial_bytes: Per-chunk HBM staging budget in bytes.

  Returns:
    The smallest divisor of `nb` satisfying both SMEM and HBM caps, or `None`
    if no divisor fits.
  """
  worst_per_block = align_up(qb * k, seg) // seg
  max_cap = MAX_SCALAR_PREFETCH_BYTES // 16
  if partial_row_bytes is not None:
    _require(
        partial_row_bytes > 0,
        f"partial_row_bytes ({partial_row_bytes}) must be positive.",
    )
    max_cap = min(max_cap, max_partial_bytes // (seg * partial_row_bytes))
  if max_cap < 8:
    return None
  start_chunks = max(1, -(-(nb * worst_per_block) // max_cap))
  return next(
      (
          d
          for d in range(start_chunks, nb + 1)
          if nb % d == 0
          and max(8, align_up((nb // d) * worst_per_block, 8)) <= max_cap
      ),
      None,
  )


def select_heuristic_qb_seg(t: int, h: int, k: int) -> tuple[int, int]:
  """Selects heuristic `(qb, seg)` for query length `t`, heads `h`, and `k`."""
  row_cap = (
      SMALL_K_TARGET_BLOCK_ROWS
      if k <= SMALL_K_ROW_CAP_THRESHOLD
      else TARGET_BLOCK_ROWS
  )
  caps = (
      (row_cap, TARGET_BLOCK_ROWS, None)
      if row_cap < TARGET_BLOCK_ROWS
      else (row_cap, None)
  )
  qb = None
  for cap in caps:
    qb = next(
        (
            c
            for c in QB_CANDIDATES
            if t % c == 0 and (c * h) % 8 == 0 and (cap is None or c * h <= cap)
        ),
        None,
    )
    if qb is not None:
      break
  if qb is None:
    raise NotImplementedError(
        f"No valid query block size qb <= 32 divides T={t} with (qb * H) % 8"
        f" == 0 for H={h}."
    )
  seg = next((c for c in SEG_CANDIDATES if c <= max(128, qb * k)), 128)
  return qb, seg


def iter_autotuning_candidates(
    t: int,
    h: int,
    k: int,
    *,
    partial_row_bytes: int | None,
) -> Iterator[tuple[int, int, int, bool]]:
  """Yields `(qb, seg, num_chunks, use_gather_slots)` autotuning tuples."""
  valid_qbs = (
      qb
      for qb in QB_CANDIDATES
      if t % qb == 0 and (qb * h) % 8 == 0 and qb * h <= TARGET_BLOCK_ROWS
  )
  for qb in valid_qbs:
    nb = t // qb
    for seg in SEG_CANDIDATES:
      if seg > max(128, qb * k):
        continue
      num_chunks = min_num_chunks(
          nb, qb, k, seg, partial_row_bytes=partial_row_bytes
      )
      if num_chunks is None:
        continue
      slot_choices = (True, False) if num_chunks > 2 else (True,)
      for use_gather_slots in slot_choices:
        yield qb, seg, num_chunks, use_gather_slots


def resolve_segment_capacity(
    t: int,
    *,
    qb: int,
    seg: int,
    topk: int,
    num_chunks: int,
    cap_frac: float | None,
    partial_row_bytes: int,
) -> int | None:
  """Validates and returns static segment capacity (`None` for worst-case)."""
  nb_c = (t // qb) // num_chunks
  if cap_frac is not None:
    cap = training_meta.segment_capacity(
        t,
        qb=qb,
        seg=seg,
        topk=topk,
        num_chunks=num_chunks,
        cap_frac=cap_frac,
        partial_row_bytes=partial_row_bytes,
    )
    effective_cap = cap
  else:
    cap = None
    worst_cap = nb_c * align_up(qb * topk, seg) // seg
    effective_cap = max(8, align_up(worst_cap, 8))
  max_cap = MAX_SCALAR_PREFETCH_BYTES // 16
  if effective_cap < nb_c or effective_cap > max_cap:
    raise NotImplementedError(
        f"Segment capacity {effective_cap} out of supported range"
        f" [{nb_c}, {max_cap}] for T={t}, qb={qb}, seg={seg},"
        f" num_chunks={num_chunks}."
    )
  return cap


def packed_row_width(d_nope: int, d_rope: int = 0) -> tuple[int, int]:
  """Returns `(w_used, w_pad)` uint32 word widths for `(d_nope, d_rope)`."""
  _require(
      d_nope > 0 and d_nope % 2 == 0 and d_rope >= 0 and d_rope % 2 == 0,
      f"Expected positive even d_nope and non-negative even d_rope, got"
      f" {(d_nope, d_rope)}.",
  )
  w_used = (d_nope + d_rope) // 2
  w_pad = align_up(w_used, LANES)
  return w_used, w_pad


def default_vmem_limit_bytes() -> int:
  """Queries TPU VMEM capacity with 1 MiB headroom, falling back to 63 MiB."""
  try:
    vmem_cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    if vmem_cap > 2**20:
      return vmem_cap - 2**20
  except (ValueError, AttributeError):
    pass
  return _FALLBACK_VMEM_LIMIT_BYTES


def has_sparse_core() -> bool:
  """Returns True when the active TPU device or abstract mesh has SparseCore."""
  if not pltpu.is_tpu_device():
    return False
  try:
    return pltpu.get_tpu_info().sparse_core is not None
  except ValueError:
    return False


def desc_rows(
    loa: jax.Array,
    k: jax.Array | int,
    rpd: int,
    n_rows: int,
    *,
    align: int = 8,
) -> tuple[jax.Array, jax.Array]:
  """Clamps a `rpd`-row descriptor DMA start inside `[0, n_rows - rpd]`."""
  logical_start = loa + k * rpd
  r0 = pl.multiple_of(jnp.minimum(logical_start, n_rows - rpd), align)
  return r0, logical_start


def require_scatter_rows(
    name: str,
    dls: Sequence[jax.Array],
    keyss: Sequence[jax.Array],
    rpd: int,
    *,
    align: int = 8,
) -> None:
  """Validates partial-row buffers for aligned tail-safe SC scatter-add."""
  _require(
      align > 0,
      f"{name}: align ({align}) must be positive.",
  )
  _require(
      rpd > 0 and rpd % align == 0,
      f"{name}: rows_per_desc ({rpd}) must be a positive multiple of {align}.",
  )
  _require(len(dls) == len(keyss), f"{name}: dls and keyss length mismatch.")
  for dl, keys in zip(dls, keyss, strict=True):
    n_rows = dl.shape[0]
    _require(
        n_rows >= rpd and n_rows % align == 0,
        f"{name}: buffer rows ({n_rows}) must be >= {rpd} and a multiple of"
        f" {align}.",
    )
    _require(
        keys.shape == (n_rows,),
        f"{name}: keys shape {keys.shape} != ({n_rows},).",
    )


def _pack_latent_padded_xla(
    k_nope: jax.Array, k_rope: jax.Array | None = None
) -> jax.Array:
  """XLA elementwise fallback for `pack_latent_padded`."""
  d_nope = k_nope.shape[-1]
  d_rope = 0 if k_rope is None else k_rope.shape[-1]
  w_used, w_pad = packed_row_width(d_nope, d_rope)
  packed = training_meta.pack_latent(k_nope, k_rope)
  if w_pad == w_used:
    return packed
  return jnp.pad(packed, ((0, 0), (0, w_pad - w_used)))


@contextlib.contextmanager
def _tpu_pack_context():
  """Provides a TPU7x abstract mesh when tracing the TPU branch off-TPU."""
  if not pltpu.is_tpu_device():
    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
      yield
  else:
    yield


def _launch_pack_kernel(
    body: Any,
    inputs: Sequence[jax.Array],
    in_specs: Sequence[pl.BlockSpec],
    out_spec: pl.BlockSpec,
    out_type: jax.ShapeDtypeStruct,
    n_steps: int,
) -> jax.Array:
  """Launches a parallel TensorCore pipeline for latent row packing."""
  with _tpu_pack_context():
    mesh = pltpu.TensorCoreMesh(axis_name="core")
    if mesh.num_cores > 1 and n_steps < mesh.num_cores:
      mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)
    core_axis_name = "core" if mesh.num_cores > 1 else None

    def _kernel(*hbm_refs) -> None:
      pltpu.emit_pipeline(
          body,
          grid=(n_steps,),
          in_specs=in_specs,
          out_specs=out_spec,
          core_axis_name=core_axis_name,
          dimension_semantics=(pltpu.PARALLEL,),
          _explicit_indices=True,
      )(*hbm_refs)

    return pl.kernel(
        _kernel,
        out_type=out_type,
        mesh=mesh,
        name="sparse_mla_pack_latent_u32",
    )(*inputs)


def pack_latent_padded(
    k_nope: jax.Array, k_rope: jax.Array | None = None
) -> jax.Array:
  """Packs `[S, D_nope]` + optional `[S, D_rope]` bf16 into `[S, W_pad]` u32.

  Uses a single-pass Pallas VMEM kernel on TPU for aligned shapes (`D_nope %
  256 == 0`, `D_rope % 64 == 0`, and `S` divisible by 8) to avoid multi-pass
  XLA u16/u32 fusion copies, with a bitwise-identical XLA fallback off-TPU or
  on unaligned shapes.

  Args:
    k_nope: `[S, D_nope]` latent KV array.
    k_rope: Optional `[S, D_rope]` RoPE key array (`None` sets `D_rope = 0`).

  Returns:
    `[S, W_pad]` uint32 packed latent rows zero-padded to a 128-lane width.
  """
  _require(
      k_nope.ndim == 2,
      f"pack_latent_padded: expected 2D k_nope [S, D_nope], got"
      f" {k_nope.shape}.",
  )
  s, d_nope = k_nope.shape
  if k_rope is None:
    d_rope = 0
  else:
    _require(
        k_rope.ndim == 2 and k_rope.shape[0] == s and k_rope.shape[1] > 0,
        f"pack_latent_padded: expected k_rope shape ({s}, D_rope > 0), got"
        f" {k_rope.shape}.",
    )
    d_rope = k_rope.shape[1]
  w_used, w_pad = packed_row_width(d_nope, d_rope)
  row_bytes = (d_nope + d_rope) * 2 + w_pad * 4
  br = next(
      (
          b
          for b in _PACK_BLOCK_ROWS
          if s % b == 0 and b * row_bytes <= _PACK_TILE_MAX_BYTES
      ),
      0,
  )
  if s == 0 or br == 0 or d_nope % 256 != 0 or d_rope % 64 != 0:
    return _pack_latent_padded_xla(k_nope, k_rope)

  half_nope = d_nope // 2
  out_type = jax.ShapeDtypeStruct((s, w_pad), jnp.uint32)
  out_spec = pl.BlockSpec((br, w_pad), lambda i: (i, 0))
  n_steps = s // br
  if k_rope is None:

    def _pallas_nope(cn_: jax.Array) -> jax.Array:
      def _kern(step, c_ref, out_ref) -> None:
        del step
        cu = jax.lax.bitcast_convert_type(c_ref[...], jnp.uint16).astype(
            jnp.uint32
        )
        out_ref[...] = cu[:, :half_nope] | (cu[:, half_nope:] << 16)

      return _launch_pack_kernel(
          _kern,
          (cn_.astype(jnp.bfloat16),),
          [pl.BlockSpec((br, d_nope), lambda i: (i, 0))],
          out_spec,
          out_type,
          n_steps,
      )

    return jax.lax.platform_dependent(
        k_nope,
        tpu=_pallas_nope,
        default=lambda cn_: _pack_latent_padded_xla(cn_, None),
    )

  half_rope = d_rope // 2

  def _pallas_both(cn_: jax.Array, kr_: jax.Array) -> jax.Array:
    def _kern(step, c_ref, kpe_ref, out_ref) -> None:
      del step
      cu = jax.lax.bitcast_convert_type(c_ref[...], jnp.uint16).astype(
          jnp.uint32
      )
      ku = jax.lax.bitcast_convert_type(kpe_ref[...], jnp.uint16).astype(
          jnp.uint32
      )
      lo = jnp.concatenate([cu[:, :half_nope], ku[:, :half_rope]], axis=1)
      hi = jnp.concatenate([cu[:, half_nope:], ku[:, half_rope:]], axis=1)
      packed = lo | (hi << 16)
      if w_pad > w_used:
        out_ref[...] = jnp.concatenate(
            [packed, jnp.zeros((br, w_pad - w_used), jnp.uint32)], axis=1
        )
      else:
        out_ref[...] = packed

    return _launch_pack_kernel(
        _kern,
        (cn_.astype(jnp.bfloat16), kr_.astype(jnp.bfloat16)),
        [
            pl.BlockSpec((br, d_nope), lambda i: (i, 0)),
            pl.BlockSpec((br, d_rope), lambda i: (i, 0)),
        ],
        out_spec,
        out_type,
        n_steps,
    )

  return jax.lax.platform_dependent(
      k_nope, k_rope, tpu=_pallas_both, default=_pack_latent_padded_xla
  )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrainingMeta:
  """Precomputed chunked metadata and overflow status for one sequence.

  Attributes:
    metas: Per-chunk `UnionMeta` tables (length `num_chunks`).
    overflow: `[num_chunks]` bool array marking chunks exceeding `cap`.
    max_needed: Scalar int32 maximum segment count needed across chunks.
    cap: Explicit static capacity passed to `build_training_meta`, or `None`
      when exact worst-case capacity was sized automatically.
  """

  metas: tuple[training_meta.UnionMeta, ...]
  overflow: jax.Array
  max_needed: jax.Array
  cap: int | None = dataclasses.field(default=None, metadata={"static": True})


def build_training_meta(
    topk_indices: jax.Array,
    num_keys: int,
    *,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    use_bitonic: bool = False,
    interpret: bool = False,
) -> TrainingMeta:
  """Builds reusable `TrainingMeta` with explicit non-`checkify` overflow info."""
  metas, overflow, max_needed = build_chunk_metas_fwd(
      topk_indices,
      num_keys,
      qb=qb,
      seg=seg,
      num_chunks=num_chunks,
      cap=cap,
      use_bitonic=use_bitonic,
      interpret=interpret,
  )
  return TrainingMeta(
      metas=metas, overflow=overflow, max_needed=max_needed, cap=cap
  )


def validate_training_meta(
    meta: TrainingMeta,
    *,
    t: int,
    num_keys: int,
    qb: int,
    seg: int,
    num_chunks: int,
    cap: int | None,
) -> None:
  """Validates a precomputed `TrainingMeta` against caller dimensions."""
  _require(
      qb > 0 and num_chunks >= 1 and t % (qb * num_chunks) == 0,
      f"T ({t}) must be divisible by qb * num_chunks ({qb * num_chunks}).",
  )
  nb_c = (t // qb) // num_chunks
  cap0 = meta.metas[0].num_seg_cap if meta.metas else 0
  _require(
      len(meta.metas) == num_chunks
      and (cap is None or meta.cap == cap)
      and all(
          m.nb == nb_c
          and m.qb == qb
          and m.seg == seg
          and m.num_keys == num_keys
          and m.num_seg_cap == cap0
          and m.num_seg_cap >= nb_c
          for m in meta.metas
      ),
      "Precomputed meta must match (T, num_chunks, qb, seg, num_keys, cap).",
  )


def build_chunk_metas_fwd(
    topk_indices: jax.Array,
    num_keys: int,
    *,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    use_bitonic: bool = False,
    interpret: bool = False,
) -> tuple[tuple[training_meta.UnionMeta, ...], jax.Array, jax.Array]:
  """Builds per-chunk forward `UnionMeta` tables for one `[T, K]` sequence.

  Args:
    topk_indices: `[T, K]` int32 selected key indices (`< 0` or `>= num_keys`
      marks invalid).
    num_keys: Total KV length `S`.
    qb: Queries per block (`<= 32`).
    seg: Union slots per segment (multiple of 128).
    num_chunks: Number of query chunks dividing `T // qb`.
    cap: Optional static segment capacity per chunk. Defaults to worst-case
      capacity so no segment is ever dropped; when set, must be `>= (T // qb) //
      num_chunks` so every block keeps at least its first segment on overflow.
    use_bitonic: Whether to use the Pallas bitonic merge kernel when eligible
      (`qb * K >= 1024`, `qb` and `K` powers of 2). Requires each query's
      `topk_indices` row to be pre-sorted ascending with invalid entries at the
      tail; defaults to False so arbitrary unsorted top-k indices are safe.
    interpret: Whether to run Pallas bitonic metadata in interpret mode.

  Returns:
    `(metas, overflow, max_needed)` where `metas` has length `num_chunks`,
    `overflow` is `[num_chunks]` bool, and `max_needed` is scalar int32.
  """
  _require(
      topk_indices.ndim == 2,
      f"Expected 2D topk_indices [T, K], got {topk_indices.shape}.",
  )
  t, k = topk_indices.shape
  _require(
      num_chunks >= 1 and t % (qb * num_chunks) == 0,
      f"T ({t}) must be divisible by qb * num_chunks ({qb * num_chunks}).",
  )
  _require(
      seg > 0 and seg % LANES == 0,
      f"seg ({seg}) must be a multiple of 128.",
  )
  nb = t // qb
  nb_c = nb // num_chunks
  ukey, umem, usize = training_meta.union_core_fast(
      topk_indices,
      num_keys,
      qb,
      seg,
      use_bitonic=use_bitonic,
      interpret=interpret,
  )
  nc = ukey.shape[1]
  worst_cap = nb_c * align_up(qb * k, seg) // seg
  if cap is None:
    cap = max(8, align_up(worst_cap, 8))
  _require(
      cap >= nb_c,
      f"cap ({cap}) must be >= blocks per chunk ({nb_c}).",
  )
  _require(
      4 * cap * 4 <= MAX_SCALAR_PREFETCH_BYTES,
      f"cap ({cap}) exceeds SMEM scalar prefetch budget; use more chunks.",
  )
  nseg_full = jnp.maximum((usize + seg - 1) // seg, 1).astype(jnp.int32)
  need_per_chunk = jnp.sum(nseg_full.reshape(num_chunks, nb_c), axis=1)
  overflow = need_per_chunk > cap
  max_needed = jnp.max(need_per_chunk).astype(jnp.int32)

  ext = (nseg_full - 1).reshape(num_chunks, nb_c)
  kept = jnp.clip((cap - nb_c) - (jnp.cumsum(ext, axis=1) - ext), 0, ext)
  nseg_b = (1 + kept).reshape(-1).astype(jnp.int32)

  cum = jnp.cumsum(nseg_b)
  first_b = (cum - nseg_b).astype(jnp.int32)
  cap_g = num_chunks * cap + cap
  s_ids = jnp.arange(cap_g, dtype=jnp.int32)
  grp = jnp.minimum(jnp.searchsorted(cum, s_ids, side="right"), nb - 1).astype(
      jnp.int32
  )
  j = s_ids - first_b[grp]
  real = s_ids < cum[-1]
  j = jnp.where(real, j, 0)
  start = (j * seg).astype(jnp.int32)
  chunk_idx = grp * nc + j
  rows = jnp.take(ukey.reshape(nb * nc, seg), chunk_idx, axis=0)
  mem = jnp.take(umem.reshape(nb * nc, 1, seg), chunk_idx, axis=0)
  live_slot = real[:, None] & (rows >= 0) & (rows < num_keys)
  scatter = (
      jnp.arange(cap * seg, dtype=jnp.int32).reshape(cap, seg)
      * _PAD_SCATTER_PRIME
  ) % num_keys

  metas = []
  for ci in range(num_chunks):
    b0 = ci * nb_c
    s0 = first_b[b0]
    s1 = first_b[b0 + nb_c] if ci + 1 < num_chunks else cum[-1]
    ns = jnp.minimum(s1 - s0, cap).astype(jnp.int32)
    c_ids = jnp.arange(cap, dtype=jnp.int32)
    c_real = c_ids < ns
    c_grp = jnp.where(
        c_real,
        jax.lax.dynamic_slice(grp, (s0,), (cap,)) - b0,
        nb_c - 1,
    ).astype(jnp.int32)
    c_start = jnp.where(
        c_real, jax.lax.dynamic_slice(start, (s0,), (cap,)), 0
    ).astype(jnp.int32)
    c_rows = jax.lax.dynamic_slice(rows, (s0, 0), (cap, seg))
    c_live = jax.lax.dynamic_slice(live_slot, (s0, 0), (cap, seg))
    c_x_rows = jnp.where(c_live & c_real[:, None], c_rows, scatter).reshape(-1)
    c_x_mem = jnp.where(
        c_real[:, None, None],
        jax.lax.dynamic_slice(mem, (s0, 0, 0), (cap, 1, seg)),
        0,
    )
    metas.append(
        training_meta.UnionMeta(
            ukey=ukey[b0 : b0 + nb_c],
            seg_group=c_grp,
            seg_start=c_start,
            num_seg=ns,
            x_rows=c_x_rows,
            x_mem=c_x_mem,
            qb=qb,
            seg=seg,
            num_seg_cap=cap,
            num_keys=num_keys,
        )
    )
  return tuple(metas), overflow, max_needed


# -----------------------------------------------------------------------------
# SparseCore indirect gather (with XLA fallback off-SparseCore).
# -----------------------------------------------------------------------------


def _gather_call(
    kernel: Any,
    x: jax.Array,
    idx: jax.Array,
    n_valid: jax.Array | int,
    out: jax.Array | None,
    *,
    lanes: int,
    mesh: Any,
    compiler_params: pltpu.CompilerParams,
    scratch_types: Sequence[Any],
) -> jax.Array:
  """Launches a SparseCore gather into a fresh or aliased `out` buffer."""
  n_rows, w = idx.shape[0], x.shape[1]
  nv = jnp.broadcast_to(jnp.asarray(n_valid, jnp.int32), (lanes,))
  if out is None:
    return pl.kernel(
        kernel,
        out_type=jax.ShapeDtypeStruct((n_rows, w), x.dtype),
        mesh=mesh,
        compiler_params=compiler_params,
        scratch_types=scratch_types,
        name="sparse_mla_sc_gather",
    )(nv, idx, x)
  _require(
      out.shape == (n_rows, w) and out.dtype == x.dtype,
      f"sc_gather: slot {out.shape} {out.dtype} != ({n_rows}, {w}) {x.dtype}.",
  )
  o_ref = jax.new_ref(out)
  pl.kernel(
      kernel,
      out_type=(),
      mesh=mesh,
      compiler_params=compiler_params,
      scratch_types=scratch_types,
      name="sparse_mla_sc_gather_slot",
  )(nv, idx, x, o_ref)
  return jax.freeze(o_ref)


def sc_gather(
    x: jax.Array,
    idx: jax.Array,
    n_valid: jax.Array | int,
    *,
    chunk: int = 2048,
    streams: int = 4,
    num_sc_cores: int | None = None,
    out: jax.Array | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Gathers `out[i] = x[idx[i]]` for `i < n_valid` on TPU SparseCore.

  Uses `streams` (`1..4`) independent indirect gathers in flight per pipeline
  step (more than 4 streams can hang on TPU7x). Chunks are dealt round-robin
  across all SparseCore subcores so dynamic `n_valid` stays load-balanced.

  Args:
    x: `[S, W_pad]` uint32 packed latent table (`W_pad` multiple of 128).
    idx: `[cap_rows]` int32 row indices (`cap_rows` multiple of `chunk`).
    n_valid: Scalar int32 count of active rows to gather.
    chunk: Rows gathered per subcore chunk.
    streams: Number of concurrent indirect gather streams (`1..4`).
    num_sc_cores: Optional cap on SparseCores used (`None` uses all cores).
    out: Optional `[cap_rows, W_pad]` buffer aliased in place.
    debug_checks: Enables Mosaic bounds checks when True.

  Returns:
    `[cap_rows, W_pad]` gathered rows (valid for `i < ceil(n_valid / chunk) *
    chunk`).
  """
  _require(
      1 <= streams <= 4,
      f"sc_gather: streams must be in 1..4 (more hang on TPU7x), got"
      f" {streams}.",
  )
  sc = pltpu.get_tpu_info().sparse_core
  if sc is None:
    raise NotImplementedError("sc_gather requires a TPU with SparseCore.")
  n_rows = idx.shape[0]
  w = x.shape[1]
  _require(
      w > 0 and w % LANES == 0,
      f"sc_gather: row width ({w}) must be a positive multiple of 128.",
  )
  lanes = sc.num_lanes
  if num_sc_cores is not None:
    _require(
        num_sc_cores > 0,
        f"sc_gather: num_sc_cores must be positive, got {num_sc_cores}.",
    )
    cores = min(sc.num_cores, num_sc_cores)
  else:
    cores = sc.num_cores
  nw = cores * sc.num_subcores
  step_rows = lanes * streams
  _require(
      n_rows > 0
      and chunk > 0
      and n_rows % chunk == 0
      and chunk % step_rows == 0,
      f"sc_gather: {n_rows} rows must be divisible by chunk ({chunk}), which"
      f" must be divisible by {lanes} lanes * {streams} streams.",
  )
  mesh = plsc.VectorSubcoreMesh(
      num_cores=cores,
      num_subcores=sc.num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )

  if streams == 1:

    def kernel_single(
        # Inputs.
        nv_hbm_ref,   # [lanes] i32           HBM scalar count broadcast
        idx_hbm_ref,  # [cap_rows] i32        HBM gather indices
        x_hbm_ref,    # [S, W_pad] u32        HBM packed latent table
        # Outputs.
        o_hbm_ref,    # [cap_rows, W_pad] u32 HBM staged rows
        # Scratch.
        nv_vmem_ref,  # [lanes] i32           VMEM
        idx_vmem_ref,  # [chunk] i32          VMEM
    ) -> None:
      wid = jax.lax.axis_index(("core", "subcore"))
      pltpu.sync_copy(nv_hbm_ref, nv_vmem_ref)
      nv = jnp.minimum(nv_vmem_ref[...][0], n_rows)
      my_chunks = pl.cdiv(jnp.maximum(pl.cdiv(nv, chunk) - wid, 0), nw)

      @pl.loop(0, my_chunks)
      def _(k):
        row0 = (k * nw + wid) * chunk
        pltpu.sync_copy(idx_hbm_ref.at[pl.ds(row0, chunk)], idx_vmem_ref)

        @functools.partial(
            pltpu.emit_pipeline,
            grid=(chunk // lanes,),
            in_specs=pl.BlockSpec(
                (pl.Indirect(lanes), w),
                lambda i: (idx_vmem_ref[pl.ds(i * lanes, lanes)], 0),
            ),
            out_specs=(),
            _explicit_indices=True,
        )
        def pipe(step, g_vmem_ref):
          (i,) = step.index
          pltpu.sync_copy(
              g_vmem_ref, o_hbm_ref.at[pl.ds(row0 + i * lanes, lanes), :]
          )

        pipe(x_hbm_ref)

    return _gather_call(
        kernel_single,
        x,
        idx,
        n_valid,
        out,
        lanes=lanes,
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=not debug_checks
        ),
        scratch_types=[
            pltpu.VMEM((lanes,), jnp.int32),
            pltpu.VMEM((chunk,), jnp.int32),
        ],
    )

  def kernel_multi(
      # Inputs.
      nv_hbm_ref,   # [lanes] i32           HBM scalar count broadcast
      idx_hbm_ref,  # [cap_rows] i32        HBM gather indices
      x_hbm_ref,    # [S, W_pad] u32        HBM packed latent table
      # Outputs.
      o_hbm_ref,    # [cap_rows, W_pad] u32 HBM staged rows
      # Scratch.
      nv_vmem_ref,  # [lanes] i32           VMEM
      idx_vmem_ref,  # [chunk] i32          VMEM
      dma_sem,      # [streams] DMA semaphores
  ) -> None:
    wid = jax.lax.axis_index(("core", "subcore"))
    pltpu.sync_copy(nv_hbm_ref, nv_vmem_ref)
    nv = jnp.minimum(nv_vmem_ref[...][0], n_rows)
    my_chunks = pl.cdiv(jnp.maximum(pl.cdiv(nv, chunk) - wid, 0), nw)

    @pl.loop(0, my_chunks)
    def _(k):
      row0 = (k * nw + wid) * chunk
      pltpu.sync_copy(idx_hbm_ref.at[pl.ds(row0, chunk)], idx_vmem_ref)

      def body(step, *g_vmem_refs):
        (r,) = step.index
        copies = []
        for s_i in range(streams):
          cp = pltpu.make_async_copy(
              g_vmem_refs[s_i],
              o_hbm_ref.at[pl.ds(row0 + r * step_rows + s_i * lanes, lanes), :],
              dma_sem.at[s_i],
          )
          cp.start()
          copies.append(cp)
        for cp in copies:
          cp.wait()

      specs = tuple(
          pl.BlockSpec(
              (pl.Indirect(lanes), w),
              lambda r, s_i=s_i: (
                  idx_vmem_ref[pl.ds(r * step_rows + s_i * lanes, lanes)],
                  0,
              ),
          )
          for s_i in range(streams)
      )
      pltpu.emit_pipeline(
          body,
          grid=(chunk // step_rows,),
          in_specs=specs,
          out_specs=(),
          _explicit_indices=True,
      )(*([x_hbm_ref] * streams))

  return _gather_call(
      kernel_multi,
      x,
      idx,
      n_valid,
      out,
      lanes=lanes,
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(
          disable_bounds_checks=not debug_checks
      ),
      scratch_types=[
          pltpu.VMEM((lanes,), jnp.int32),
          pltpu.VMEM((chunk,), jnp.int32),
          pltpu.SemaphoreType.DMA((streams,)),
      ],
  )


def stage_latent_rows(
    packed_lat: jax.Array,
    rows_idx: jax.Array,
    n_valid: jax.Array | int,
    *,
    gather_chunk: int = 2048,
    gather_streams: int = 4,
    num_sc_cores: int | None = None,
    out: jax.Array | None = None,
    use_sparse_core: bool | None = None,
    debug_checks: bool = False,
) -> jax.Array:
  """Stages packed latent rows via SparseCore when available, else XLA take.

  Args:
    packed_lat: `[S, W_pad]` uint32 packed latent table.
    rows_idx: `[cap_rows]` int32 row indices in segment order.
    n_valid: Scalar int32 count of active rows to gather.
    gather_chunk: Rows gathered per SparseCore subcore chunk.
    gather_streams: Number of concurrent indirect gather streams (`1..4`).
    num_sc_cores: Optional cap on SparseCores used (`None` uses all cores).
    out: Optional `[cap_rows, W_pad]` rotating slot buffer aliased in place.
    use_sparse_core: Optional override forcing SparseCore (`True`) or XLA
      (`False`); `None` auto-detects SparseCore availability.
    debug_checks: Enables Mosaic bounds checks when True.

  Returns:
    `[cap_rows, W_pad]` uint32 staged rows.
  """
  explicit_sc = bool(use_sparse_core)
  use_sc = has_sparse_core() if use_sparse_core is None else use_sparse_core
  if use_sc:
    sc = None
    if pltpu.is_tpu_device():
      try:
        sc = pltpu.get_tpu_info().sparse_core
      except ValueError:
        sc = None
    if sc is None:
      if explicit_sc:
        raise NotImplementedError(
            "stage_latent_rows: SparseCore is unavailable on this device."
        )
    else:
      n_rows = rows_idx.shape[0]
      step_rows = sc.num_lanes * gather_streams
      chunk = math.gcd(n_rows, gather_chunk)
      if chunk > 0 and chunk % step_rows == 0:
        return sc_gather(
            packed_lat,
            rows_idx,
            n_valid,
            chunk=chunk,
            streams=gather_streams,
            num_sc_cores=num_sc_cores,
            out=out,
            debug_checks=debug_checks,
        )
      raise ValueError(
          f"stage_latent_rows: gcd(n_rows={n_rows},"
          f" gather_chunk={gather_chunk})={chunk} must be a positive"
          f" multiple of {step_rows} ({sc.num_lanes} lanes *"
          f" {gather_streams} streams)."
      )
  if out is not None:
    rows_idx = after(rows_idx, out)
  return jnp.take(packed_lat, rows_idx, axis=0)


# -----------------------------------------------------------------------------
# TensorCore streaming forward kernel over staged latent rows.
# -----------------------------------------------------------------------------


def _init_ml(sink: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Initializes online-softmax `(m0, l0)` with `M_FLOOR` NaN safety."""
  m0 = jnp.maximum(sink, jnp.float32(M_FLOOR))
  sink_finite = jnp.isfinite(sink)
  l0 = jnp.where(
      sink_finite, jnp.exp(jnp.where(sink_finite, sink - m0, 0.0)), 0.0
  )
  return m0, l0


def _finish(
    acc: jax.Array, l: jax.Array, m: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Normalizes `(acc, l, m)` -> `(out_f32, lse_f32)`; `l == 0` -> `(0, m)`."""
  pos = l > 0.0
  l_safe = jnp.where(pos, l, 1.0)
  out = jnp.where(pos, acc / l_safe, 0.0)
  lse = jnp.where(pos, m + jnp.log(l_safe), m)
  return out, lse


def mask_bias(bits_row: jax.Array, qb: int, seg: int) -> jax.Array:
  """Converts `(1, SEG)` membership bitmasks into `(QB, SEG)` 0 / -inf bias."""
  r = jax.lax.broadcasted_iota(jnp.int32, (qb, seg), 0)
  shifted = jnp.right_shift(jnp.broadcast_to(bits_row, (qb, seg)), r)
  sel = jnp.bitwise_and(shifted, 1) == 1
  return jnp.where(sel, 0.0, NEG_INF).astype(jnp.float32)


def add_bias(z: jax.Array, bias: jax.Array, heads: int) -> jax.Array:
  """Adds `(QB, SEG)` per-query bias broadcast across `heads` to `(M, SEG)`."""
  m_rows, seg = z.shape
  qb = m_rows // heads
  return (z.reshape(qb, heads, seg) + bias[:, None, :]).reshape(m_rows, seg)


def unpack_latent_tile(
    rows_vmem: jax.Array, d_nope: int, d_rope: int = 0
) -> jax.Array:
  """Unpacks `(SEG, W_pad)` uint32 rows into `(SEG, D_nope + D_rope)` bf16."""
  half_nope = d_nope // 2
  half_rope = d_rope // 2
  w_used = half_nope + half_rope
  w = rows_vmem[:, :w_used]
  lo = jax.lax.bitcast_convert_type(
      jnp.left_shift(w, jnp.uint32(16)), jnp.float32
  ).astype(jnp.bfloat16)
  hi = jax.lax.bitcast_convert_type(
      jnp.bitwise_and(w, jnp.uint32(0xFFFF0000)), jnp.float32
  ).astype(jnp.bfloat16)
  if d_rope == 0:
    return jnp.concatenate([lo, hi], axis=1)
  c_lo = lo[:, :half_nope]
  c_hi = hi[:, :half_nope]
  k_pe = jnp.concatenate([lo[:, half_nope:], hi[:, half_nope:]], axis=1)
  return jnp.concatenate([c_lo, c_hi, k_pe], axis=1)


def q_tile(qc_ref: Any, qpe_ref: Any, qsplit: bool) -> jax.Array:
  """Returns `(M, D_tot)` bf16 query tile, joining split q in VMEM."""
  if qsplit:
    return jnp.concatenate([qc_ref[0], qpe_ref[0]], axis=1).astype(jnp.bfloat16)
  return qc_ref[0].astype(jnp.bfloat16)


def dot_nt(a: jax.Array, b: jax.Array) -> jax.Array:
  """Computes `a @ b.T` accumulating in float32."""
  return jax.lax.dot_general(
      a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
  )


def dot_nn(a: jax.Array, b: jax.Array) -> jax.Array:
  """Computes `a @ b` accumulating in float32."""
  return jax.lax.dot_general(
      a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
  )


def _l2_own_max(
    l2_ref,
    mx_prev: jax.Array,
    mx_new: jax.Array,
    m_new: jax.Array,
    psum: jax.Array,
    z: jax.Array,
) -> None:
  """Updates sink-free softmax sum `l2 = sum exp(z - mx)` without underflow."""
  fin = mx_new > NEG_INF
  mx_safe = jnp.where(fin, mx_new, 0.0)
  a2 = jnp.where(mx_prev > NEG_INF, jnp.exp(mx_prev - mx_safe), 0.0)
  gap = m_new - mx_safe
  big = fin & (gap > _OWN_MAX_GAP)
  rescale = jnp.where(fin & ~big, jnp.exp(jnp.minimum(gap, _OWN_MAX_GAP)), 0.0)
  l2_ref[...] = a2 * l2_ref[...] + psum * rescale

  @pl.when(jnp.any(big))
  def _():
    exact = jnp.sum(jnp.exp(z - mx_safe), axis=1, keepdims=True)
    l2_ref[...] += jnp.where(big, exact, 0.0)


def _fwd_staged_kernel(
    # Scalar-prefetched SMEM inputs.
    ns_smem_ref,    # [1] i32              SMEM active segment count
    grp_smem_ref,   # [cap] i32            SMEM segment -> block index
    # VMEM inputs.
    rows_vmem_ref,  # [SEG, W_pad] u32     VMEM staged latent tile
    mem_vmem_ref,   # [1, SEG] i32         VMEM membership bits
    qc_vmem_ref,    # [1, M, D_q] bf16/f32 VMEM unified q or split q_nope
    qpe_vmem_ref,   # [1, M, D_rope] or dummy [1, 8, 128] VMEM
    sink_vmem_ref,  # [M, 1] f32           VMEM per-row sink logits
    # VMEM outputs.
    o_vmem_ref,     # [1, M, D_nope] out   VMEM output block
    lse_vmem_ref,   # [1, M, NL] f32       VMEM [lse, max] or [lse, max, lse_ns]
    # Scratch.
    m_scratch,      # [M, 1] f32           VMEM running max (with sink)
    l_scratch,      # [M, 1] f32           VMEM running denominator
    acc_scratch,    # [M, D_nope] f32      VMEM running numerator
    mx_scratch,     # [M, 1] f32           VMEM running max (sink-free)
    *rest,          # Optional (l2,) [M, 1] f32 scratch when with_lse_ns
    seg: int,
    heads: int,
    d_nope: int,
    d_rope: int,
    cap: int,
    sm_scale: float,
    row_split: int,
    with_lse_ns: bool,
    qsplit: bool,
) -> None:
  """Streams staged union segments through TensorCore online softmax."""
  s_i = pl.program_id(0)
  ns = ns_smem_ref[0]
  block_id = grp_smem_ref[s_i]
  first = jnp.logical_or(
      s_i == 0, grp_smem_ref[jnp.maximum(s_i - 1, 0)] != block_id
  )
  last = jnp.logical_or(
      s_i == ns - 1, grp_smem_ref[jnp.minimum(s_i + 1, cap - 1)] != block_id
  )
  m_rows = qc_vmem_ref.shape[1]
  l2_scratch = rest[0] if with_lse_ns else None

  @pl.when(first)
  def _():
    m0, l0 = _init_ml(sink_vmem_ref[...])
    m_scratch[...] = m0
    l_scratch[...] = l0
    acc_scratch[...] = jnp.zeros_like(acc_scratch)
    mx_scratch[...] = jnp.full(mx_scratch.shape, NEG_INF, jnp.float32)
    if with_lse_ns:
      assert l2_scratch is not None
      l2_scratch[...] = jnp.zeros_like(l2_scratch)

  lat = unpack_latent_tile(rows_vmem_ref[...], d_nope, d_rope)
  q = q_tile(qc_vmem_ref, qpe_vmem_ref, qsplit)
  bits = mem_vmem_ref[...]
  full_bias = mask_bias(bits, m_rows // heads, seg)

  def update_rows(z: jax.Array, bias: jax.Array, sl: Any) -> None:
    if sm_scale != 1.0:
      z = z * jnp.float32(sm_scale)
    z = add_bias(z, bias, heads)
    m_prev = m_scratch[sl]
    zmax = jnp.max(z, axis=1, keepdims=True)
    mx_prev = mx_scratch[sl]
    mx_new = jnp.maximum(mx_prev, zmax)
    mx_scratch[sl] = mx_new
    m_new = jnp.maximum(m_prev, zmax)
    alpha = jnp.exp(m_prev - m_new)
    p = jnp.exp(z - m_new)
    psum = jnp.sum(p, axis=1, keepdims=True)
    l_scratch[sl] = alpha * l_scratch[sl] + psum
    if with_lse_ns:
      assert l2_scratch is not None
      l2_ref = l2_scratch if sl is ... else l2_scratch.at[sl]
      _l2_own_max(l2_ref, mx_prev, mx_new, m_new, psum, z)
    pv = dot_nn(p.astype(jnp.bfloat16), lat[:, :d_nope])
    acc_scratch[sl] = alpha * acc_scratch[sl] + pv
    m_scratch[sl] = m_new

  if row_split > 1:
    rg = m_rows // row_split
    qg = rg // heads
    zs = [dot_nt(q[i * rg : (i + 1) * rg], lat) for i in range(row_split)]
    for i in range(row_split):
      update_rows(
          zs[i],
          full_bias[i * qg : (i + 1) * qg],
          slice(i * rg, (i + 1) * rg),
      )
  else:
    update_rows(dot_nt(q, lat), full_bias, ...)

  @pl.when(last)
  def _():
    out_f32, lse = _finish(acc_scratch[...], l_scratch[...], m_scratch[...])
    o_vmem_ref[0] = out_f32.astype(o_vmem_ref.dtype)
    mx = mx_scratch[...]
    if with_lse_ns:
      assert l2_scratch is not None
      l2 = l2_scratch[...]
      lse_ns = jnp.where(
          l2 > 0.0, mx + jnp.log(jnp.where(l2 > 0.0, l2, 1.0)), NEG_INF
      )
      lse_vmem_ref[0] = jnp.concatenate([lse, mx, lse_ns], axis=1)
    else:
      lse_vmem_ref[0] = jnp.concatenate([lse, mx], axis=1)


def _with_extra_inputs(
    gs: pltpu.PrefetchScalarGridSpec, n_extra: int
) -> pltpu.PrefetchScalarGridSpec:
  """Appends `n_extra` untouched `pl.ANY` HBM inputs for in-place aliasing."""
  return pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=gs.num_scalar_prefetch,
      grid=gs.grid,
      in_specs=(
          list(gs.in_specs) + [pl.BlockSpec(memory_space=pl.ANY)] * n_extra
      ),
      out_specs=gs.out_specs,
      scratch_shapes=gs.scratch_shapes,
  )


@overload
def fwd_staged(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    *,
    d_nope: int,
    d_rope: int = ...,
    q_rope: jax.Array | None = ...,
    attention_sinks: jax.Array | None = ...,
    sm_scale: float = ...,
    row_split: int = ...,
    with_lse_ns: bool = ...,
    blocked: bool = ...,
    blk_off: int = ...,
    prev: tuple[jax.Array, jax.Array] | None = ...,
    pass_staged: Literal[False] = ...,
    vmem_limit_bytes: int | None = ...,
    cost_estimate: pl.CostEstimate | None = ...,
    debug_checks: bool = ...,
    interpret: bool = ...,
) -> tuple[jax.Array, jax.Array]:
  ...


@overload
def fwd_staged(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    *,
    d_nope: int,
    d_rope: int = ...,
    q_rope: jax.Array | None = ...,
    attention_sinks: jax.Array | None = ...,
    sm_scale: float = ...,
    row_split: int = ...,
    with_lse_ns: bool = ...,
    blocked: bool = ...,
    blk_off: int = ...,
    prev: tuple[jax.Array, jax.Array] | None = ...,
    pass_staged: Literal[True],
    vmem_limit_bytes: int | None = ...,
    cost_estimate: pl.CostEstimate | None = ...,
    debug_checks: bool = ...,
    interpret: bool = ...,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  ...


def fwd_staged(
    q: jax.Array,
    staged: jax.Array,
    meta: training_meta.UnionMeta,
    *,
    d_nope: int,
    d_rope: int = 0,
    q_rope: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    sm_scale: float = 1.0,
    row_split: int = 2,
    with_lse_ns: bool = False,
    blocked: bool = False,
    blk_off: int = 0,
    prev: tuple[jax.Array, jax.Array] | None = None,
    pass_staged: bool = False,
    vmem_limit_bytes: int | None = None,
    cost_estimate: pl.CostEstimate | None = None,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
  """Runs TensorCore streaming forward on staged `[cap * SEG, W_pad]` rows.

  Args:
    q: `[T, H, D_tot]` (unified) or `[T, H, D_nope]` (with `q_rope` or
      `d_rope=0`), or blocked `[NB, QB * H, ...]` when `blocked=True`.
    staged: `[cap * SEG, W_pad]` uint32 packed latent rows in segment order.
    meta: `UnionMeta` for this query chunk.
    d_nope: Latent KV / output head dimension.
    d_rope: RoPE key head dimension (`0` when `k_rope` is omitted).
    q_rope: Optional `[T, H, D_rope]` (or blocked `[NB, QB * H, D_rope]`) split
      RoPE query.
    attention_sinks: Optional `[H]` per-head sink logits (`None` -> `-inf`).
    sm_scale: Logit scale factor.
    row_split: Number of independent query-row groups (`1` or divisor of `qb`).
    with_lse_ns: If True, appends sink-free `lse_ns` as a 3rd stats lane
      (`[lse, max_logit, lse_ns]`) for KD; otherwise returns `[lse, max_logit]`.
    blocked: Inputs/outputs use block layout `[NB, QB * H, ...]`.
    blk_off: Block index offset inside `prev` when accumulating multiple chunks.
    prev: Optional `(o_buf, lse_buf)` aliased in place for multi-chunk loops.
    pass_staged: If True (`blocked=True`), aliases and returns `staged` as a
      third output to chain rotating gather slots.
    vmem_limit_bytes: Optional VMEM limit override.
    cost_estimate: Optional scheduling `CostEstimate` (defaults to `>= 3 ms`).
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs `pallas_call` in HLO interpret mode off-TPU.

  Returns:
    `(out, stats)` (or `(out, stats, staged)` when `pass_staged=True`).
  """
  qb, seg, cap = meta.qb, meta.seg, meta.num_seg_cap
  _, w_pad = packed_row_width(d_nope, d_rope)
  _require(
      staged.shape == (cap * seg, w_pad),
      f"Expected staged shape ({cap * seg}, {w_pad}), got {staged.shape}.",
  )
  _require(
      row_split >= 1 and qb % row_split == 0,
      f"row_split ({row_split}) must be positive and divide qb ({qb}).",
  )
  _require(
      d_rope > 0 or q_rope is None,
      "fwd_staged: q_rope requires d_rope > 0.",
  )
  split = q_rope is not None
  if blocked:
    nb, m_rows, _ = q.shape
    h = m_rows // qb
    t = nb * qb
    qa = q
    qb_in = q_rope if split else jnp.zeros((1, 8, LANES), q.dtype)
  else:
    t, h, _ = q.shape
    _require(t % qb == 0, f"T ({t}) must be divisible by qb ({qb}).")
    nb, m_rows = t // qb, qb * h
    qa = q.reshape(nb, m_rows, q.shape[-1])
    qb_in = (
        q_rope.reshape(nb, m_rows, d_rope)
        if split
        else jnp.zeros((1, 8, LANES), q.dtype)
    )
  _require(
      0 <= blk_off and blk_off + meta.nb <= nb,
      f"blk_off ({blk_off}) + meta.nb ({meta.nb}) out of bounds for nb ({nb}).",
  )
  _require(
      (m_rows // row_split) % 8 == 0,
      f"Rows per split ({m_rows // row_split}) must be a multiple of 8.",
  )
  if attention_sinks is None:
    sink_h = jnp.full((h,), NEG_INF, dtype=jnp.float32)
  else:
    sink_h = attention_sinks.astype(jnp.float32)
  sink_rows = jnp.tile(sink_h, qb).reshape(m_rows, 1)
  nl = 3 if with_lse_ns else 2
  blk = lambda s, ns, g: (g[s] + blk_off, 0, 0)
  stage_spec = pl.BlockSpec((seg, w_pad), lambda s, ns, g: (s, 0))
  q_width = d_nope if split else d_nope + d_rope
  qpe_spec = (
      pl.BlockSpec((1, m_rows, d_rope), blk)
      if split
      else pl.BlockSpec((1, 8, LANES), lambda *_: (0, 0, 0))
  )
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=_NUM_SCALAR_PREFETCH,
      grid=(meta.num_seg,),
      in_specs=[
          stage_spec,
          pl.BlockSpec((None, 1, seg), lambda s, ns, g: (s, 0, 0)),
          pl.BlockSpec((1, m_rows, q_width), blk),
          qpe_spec,
          pl.BlockSpec((m_rows, 1), lambda *_: (0, 0)),
      ],
      out_specs=[
          pl.BlockSpec((1, m_rows, d_nope), blk),
          pl.BlockSpec((1, m_rows, nl), blk),
      ],
      scratch_shapes=[
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
          pltpu.VMEM((m_rows, d_nope), jnp.float32),
          pltpu.VMEM((m_rows, 1), jnp.float32),
      ]
      + ([pltpu.VMEM((m_rows, 1), jnp.float32)] if with_lse_ns else []),
  )
  kern: Any = functools.partial(
      _fwd_staged_kernel,
      seg=seg,
      heads=h,
      d_nope=d_nope,
      d_rope=d_rope,
      cap=cap,
      sm_scale=sm_scale,
      row_split=row_split,
      with_lse_ns=with_lse_ns,
      qsplit=split,
  )
  extra: tuple[jax.Array, ...] = ()
  aliases: dict[int, int] = {}
  if prev is not None:
    grid_spec = _with_extra_inputs(grid_spec, 2)
    if blocked:
      extra = prev
    else:
      extra = (
          prev[0].reshape(nb, m_rows, d_nope),
          prev[1].reshape(nb, m_rows, nl),
      )
    n_in = _NUM_SCALAR_PREFETCH + 5
    aliases = {n_in: 0, n_in + 1: 1}
    kern0 = kern
    kern = lambda *refs: kern0(*refs[:n_in], *refs[n_in + 2 :])

  out_shape = [
      jax.ShapeDtypeStruct((nb, m_rows, d_nope), q.dtype),
      jax.ShapeDtypeStruct((nb, m_rows, nl), jnp.float32),
  ]
  if pass_staged:
    _require(blocked, "fwd_staged: pass_staged requires blocked=True.")
    n_ops = _NUM_SCALAR_PREFETCH + 5 + len(extra)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=grid_spec.num_scalar_prefetch,
        grid=grid_spec.grid,
        in_specs=grid_spec.in_specs,
        out_specs=list(grid_spec.out_specs)
        + [pl.BlockSpec(memory_space=pl.ANY)],
        scratch_shapes=grid_spec.scratch_shapes,
    )
    aliases = dict(aliases)
    aliases[_NUM_SCALAR_PREFETCH] = 2
    out_shape.append(jax.ShapeDtypeStruct(staged.shape, staged.dtype))
    kern1 = kern
    kern = lambda *refs: kern1(*refs[: n_ops + 2], *refs[n_ops + 3 :])

  vmem_limit = (
      default_vmem_limit_bytes()
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  eff_cost = (
      estimate_tc_cost(cap, us_per_seg=DEFAULT_FWD_US_PER_SEG)
      if cost_estimate is None
      else cost_estimate
  )
  outs = pl.pallas_call(
      kern,
      grid_spec=grid_spec,
      out_shape=out_shape,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=vmem_limit,
          disable_bounds_checks=not debug_checks,
      ),
      interpret=interpret,
      name="sparse_mla_fwd_staged",
      input_output_aliases=aliases,
      cost_estimate=eff_cost,
  )(
      meta.num_seg.reshape(1),
      meta.seg_group,
      staged,
      meta.x_mem,
      qa,
      qb_in,
      sink_rows,
      *extra,
  )
  o_out, lse_out = outs[0], outs[1]
  if pass_staged:
    return o_out, lse_out, outs[2]
  if blocked:
    return o_out, lse_out
  return o_out.reshape(t, h, d_nope), lse_out.reshape(t, h, nl)


def sparse_mla_fwd_single(
    q: jax.Array,
    k_nope: jax.Array,
    k_rope: jax.Array | None,
    topk_indices: jax.Array,
    *,
    q_rope: jax.Array | None = None,
    attention_sinks: jax.Array | None = None,
    sm_scale: float = 1.0,
    qb: int,
    seg: int,
    num_chunks: int = 1,
    cap: int | None = None,
    row_split: int = 2,
    gather_chunk: int = 2048,
    gather_streams: int = 4,
    inflight: int = 2,
    use_gather_slots: bool = True,
    use_bitonic_meta: bool = False,
    use_sparse_core: bool | None = None,
    vmem_limit_bytes: int | None = None,
    meta: TrainingMeta | None = None,
    check_overflow: bool = True,
    debug_checks: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  """Runs chunked SparseMLA forward for one unbatched sequence `[T, H, ...]`.

  Args:
    q: `[T, H, D_tot]` unified query or `[T, H, D_nope]` with split `q_rope`.
    k_nope: `[S, D_nope]` latent KV (also values).
    k_rope: Optional `[S, D_rope]` RoPE keys (`None` sets `D_rope = 0`).
    topk_indices: `[T, K]` int32 selected key indices.
    q_rope: Optional `[T, H, D_rope]` split RoPE query.
    attention_sinks: Optional `[H]` per-head sink logits.
    sm_scale: Logit scale factor.
    qb: Queries per block (`<= 32`).
    seg: Union slots per segment (multiple of 128).
    num_chunks: Number of query chunks dividing `T // qb`.
    cap: Optional static segment capacity per chunk (`None` uses worst-case).
    row_split: Number of query-row groups dividing `qb`.
    gather_chunk: Rows gathered per SparseCore subcore chunk.
    gather_streams: Number of concurrent indirect gather streams (`1..4`).
    inflight: Maximum in-flight gather buffers (`0` disables gating).
    use_gather_slots: Aliases rotating gather buffers when `num_chunks >
      inflight > 0`.
    use_bitonic_meta: Uses Pallas bitonic merge when eligible (requires
      pre-sorted ascending rows with invalid tail).
    use_sparse_core: Optional SparseCore gather override (`None` auto-detects).
    vmem_limit_bytes: Optional VMEM cap override.
    meta: Optional precomputed `TrainingMeta` (reuses union metadata and lets
      callers inspect `meta.overflow` / `meta.max_needed` without `checkify`).
    check_overflow: Emits `checkify.debug_check` when `meta.cap is not None`.
    debug_checks: Enables Mosaic bounds checks when True.
    interpret: Runs Pallas kernels in HLO interpret mode off-TPU.

  Returns:
    `(out [T, H, D_nope], (lse [T, H], max_logit [T, H]))`.
  """
  t, h, _ = q.shape
  s, d_nope = k_nope.shape
  d_rope = 0 if k_rope is None else k_rope.shape[1]
  _require(
      d_rope > 0 or q_rope is None,
      "sparse_mla_fwd_single: q_rope requires k_rope.",
  )
  if meta is None:
    meta = build_training_meta(
        topk_indices,
        s,
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        cap=cap,
        use_bitonic=use_bitonic_meta,
        interpret=interpret,
    )
  else:
    validate_training_meta(
        meta, t=t, num_keys=s, qb=qb, seg=seg, num_chunks=num_chunks, cap=cap
    )
  if check_overflow and meta.cap is not None:
    checkify.debug_check(
        ~jnp.any(meta.overflow),
        f"sparse_mla_fwd_single segment capacity overflow: cap={meta.cap},"
        " max_needed={}",
        meta.max_needed,
    )
  metas = meta.metas
  packed_lat = pack_latent_padded(k_nope, k_rope)
  nb = t // qb
  nb_c = nb // len(metas)
  m_rows = qb * h
  q_blk = q.reshape(nb, m_rows, q.shape[-1])
  q_rope_blk = (
      q_rope.reshape(nb, m_rows, d_rope) if q_rope is not None else None
  )

  use_slots = bool(use_gather_slots and inflight > 0 and len(metas) > inflight)
  free_stage: dict[int, jax.Array] = {}
  lse_hist: list[jax.Array] = []

  o_buf: jax.Array | None = None
  lse_buf: jax.Array | None = None
  for ci, chunk_meta in enumerate(metas):
    rows_idx = chunk_meta.x_rows
    if not use_slots and inflight > 0 and ci >= inflight:
      rows_idx = after(rows_idx, lse_hist[ci - inflight])
    slot = (
        free_stage.pop(ci - inflight)
        if use_slots and ci >= inflight
        else None
    )
    staged = stage_latent_rows(
        packed_lat,
        rows_idx,
        chunk_meta.num_seg * seg,
        gather_chunk=gather_chunk,
        gather_streams=gather_streams,
        out=slot,
        use_sparse_core=use_sparse_core,
        debug_checks=debug_checks,
    )
    prev = None if (o_buf is None or lse_buf is None) else (o_buf, lse_buf)
    fwd_out = fwd_staged(
        q_blk,
        staged,
        chunk_meta,
        d_nope=d_nope,
        d_rope=d_rope,
        q_rope=q_rope_blk,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        row_split=row_split,
        blocked=True,
        blk_off=ci * nb_c,
        prev=prev,
        pass_staged=use_slots,
        vmem_limit_bytes=vmem_limit_bytes,
        debug_checks=debug_checks,
        interpret=interpret,
    )
    o_buf, lse_buf, *passed = fwd_out
    if use_slots:
      free_stage[ci] = passed[0]
    if not use_slots and inflight > 0:
      blk0 = ci * nb_c
      lse_hist.append(lse_buf[blk0 : blk0 + 1, :1, :1])
  assert o_buf is not None and lse_buf is not None
  out = o_buf.reshape(t, h, d_nope)
  stats = lse_buf.reshape(t, h, 2)
  return out, (
      jax.lax.stop_gradient(stats[..., 0]),
      jax.lax.stop_gradient(stats[..., 1]),
  )
