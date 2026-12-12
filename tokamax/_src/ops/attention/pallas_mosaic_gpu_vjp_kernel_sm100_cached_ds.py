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
"""Two-pass SM100 Flash Attention VJP that caches dS in an HBM buffer.

Why two passes at head_dim = 256:
  The default 1-CTA schedule (`split_dq_dkv`) recomputes `S = K @ Q^T` and
  `dP = V @ dO^T` separately for dQ, dK, and dV (9 MMAs total) and is limited
  by shared memory to a single pipeline stage at `head_dim = 256`. Splitting
  backward at `dS` cuts the math to the 5-MMA minimum using 2-CTA collective
  `tcgen05` instructions:
    - Pass 1 (`_kernel_dkv_ds`, 4 MMAs): computes `dK` and `dV` while
      streaming `bf16`/`f16` `dS` to an HBM workspace buffer.
    - Pass 2 (`_kernel_dq_from_ds`, 1 MMA): reads the cached `dS` buffer and
      `K` with a multi-stage pipeline to compute `dQ = dS^T @ K`.

How `ds_buffer` bridges Pass 1 (128-row Q tiles) to Pass 2 (256-row Q tiles):
  `ds_buffer` has shape `[Hc, nq_c, nkv_ws, 2 * tkv, tq_dkv]` where each tile
  holds two adjacent 128-row Q halves stacked along the row axis. In Pass 1,
  each CTA owns 64 KV rows and writes its `dS` slice for Q tile `qi` at row
  offset `(qi % 2) * 128 + cluster_idx * 64`. In Pass 2, a 2-CTA cluster reads
  that `[256, 128]` slice with `PARTITIONED(0)` so CTA 0 loads the upper 128 Q
  rows and CTA 1 loads the lower 128 Q rows directly. Pass 1 rounds non-empty
  Q-tile ranges outward to even bounds so both 128-row halves of every pair
  read by Pass 2 are always populated.

Per-CTA hardware resource budget in Pass 1:
  - Shared memory (224 KiB): `K` and `V` (64 KiB, later reused via `RefUnion`
    for the `dK`/`dV` epilogue), `Q`/`dO` for `S` and `dP` (64 KiB), `Q`/`dO`
    for `dK` and `dV` (64 KiB), and single-buffered `P`/`dS` (32 KiB).
  - Tensor memory (512 columns, halved per CTA by 2-CTA collective MMAs):
    `dK` (128), `dV` (128), double-buffered `S` (128), and double-buffered
    `dP` (128).
  - The two softmax warpgroups alternate steps (WG1 on even steps, WG2 on odd
    steps) and serialize access to the single shared `p_smem`/`ds_smem` buffers
    by signaling each other's slot barrier.

Bounded O(1) workspace memory (`DEFAULT_MAX_WORKSPACE_BYTES = 2 GiB`):
  - Static sliding windows wrap the workspace KV dimension into a ring buffer
    just deep enough to cover one Pass 2 Q tile plus the window width.
  - Larger sequences or batches macro-tile across `(head, Q, KV)` sequentially
    via `choose_chunk_plan`, reusing the same bounded `dS` buffer and
    accumulating `dK`, `dV`, or `dQ` in `float32` whenever multiple chunks
    contribute to the same output tile.

Dimension symbols used in jaxtyping annotations below:
  T, t         query / KV sequence lengths
  H, h         query / KV heads (`H % h == 0`)
  D, d         QK / V head dimensions (padded to 256)
  Hc, hc       query / KV heads per workspace chunk
  tq_dkv       Pass 1 Q tile size (128); tq_dq = Pass 2 Q tile size (256)
  tkv          cluster KV tile size (128); tkv_cta = per-CTA KV half (64)
  nq, nkv      total Q / KV tile counts; nkv_ws = workspace KV ring depth
"""

# pylint: disable=invalid-name

from collections.abc import Callable
import functools
import math
from typing import Any, NamedTuple

import jax
from jax import lax
from jax.experimental import pallas as pl
import jax.experimental.pallas.mosaic_gpu as plgpu
from jax.extend import backend
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src import mosaic_gpu as mgpu_lib
from tokamax._src import shape as shape_lib
from tokamax._src.ops.attention import base
from tokamax._src.ops.attention import pallas_mosaic_gpu_common as common

_load_bcast = common.load_bcast
_tiled_smem = mgpu_lib.tiled_swizzled_smem

# 2 GiB O(1) workspace cap; larger sequences use (head, Q, KV) macro-tiling.
DEFAULT_MAX_WORKSPACE_BYTES = 2 * 1024**3
# Max intermediate elements per slab when transposing [h, nq] -> [h, nkv] bounds
# (~4 MiB of int32 per slab).
_BOUNDS_SLAB_MAX_ELEMENTS = 1024**2

_BLOCK_Q_DKV = 128
_BLOCK_Q_DQ = 256
_BLOCK_KV = 128
# Minimum macro-tile size per Q head: 256 x 128 x 2 bytes = 64 KiB.
_MIN_TILE_BYTES = _BLOCK_Q_DQ * _BLOCK_KV * 2
REQUIRED_BLOCKS = (_BLOCK_Q_DKV, _BLOCK_KV, _BLOCK_Q_DQ, _BLOCK_KV)


def _tcgen05_commit_stage(
    barrier: Any,
    si: Any,
    num_stages: int,
    *,
    pred: Any = True,
    collective_axis: str | None = None,
) -> None:  # pylint: disable=g-doc-args
  """Arrives on `barrier.at[si]` using static immediate SMEM offsets.

  `ptxas` on SM100 miscompiles `tcgen05.commit [%rd]` when LLVM strength-reduces
  a dynamic stage index `barrier.at[si]` into a 64-bit register operand; static
  per-stage indexing keeps immediate SMEM offsets.
  """
  if isinstance(pred, bool) and not pred:
    return
  if num_stages == 1:
    if isinstance(pred, bool):
      plgpu.tcgen05_commit_arrive(
          barrier.at[0], collective_axis=collective_axis
      )
    else:
      pl.when(pred)(
          lambda: plgpu.tcgen05_commit_arrive(
              barrier.at[0], collective_axis=collective_axis
          )
      )
    return
  for s_idx in range(num_stages):
    cond = (si == s_idx) if isinstance(pred, bool) else ((si == s_idx) & pred)
    pl.when(cond)(
        lambda s_=s_idx: plgpu.tcgen05_commit_arrive(
            barrier.at[s_], collective_axis=collective_axis
        )
    )


def _head_idx(ref: Any, hi_kv: Any, hi_q: Any, num_kv_heads: int) -> Any:
  """Resolves head index for a broadcastable range tensor."""
  if ref.shape[0] == 1:
    return 0
  if ref.shape[0] == num_kv_heads:
    return hi_kv
  return hi_q


def _copy_partitioned(gmem, dst_smem, barrier, axis: int) -> None:
  """Issues a 2-CTA partitioned TMA GMEM->SMEM load along `axis`."""
  plgpu.copy_gmem_to_smem(
      gmem,
      dst_smem,
      barrier,
      collective_axes="cluster",
      leader_tracked=plgpu.CopyPartition.PARTITIONED(axis),
  )


def _block_reduce_q_range(
    x: jax.Array | None,
    block_q: int,
    pad_q: int,
    pad_val: int,
    fn: Callable[..., jax.Array],
) -> jax.Array | None:
  """Reduces a per-query range tensor over `block_q`-sized tiles."""
  if x is None:
    return None
  x_2d = jax.lax.broadcast_to_rank(x.astype(jnp.int32), 2)
  if x_2d.shape[-1] == 1:
    return x_2d
  x_pad = shape_lib.pad_to_next_multiple_of(x_2d, pad_q, -1, pad_value=pad_val)
  return fn(
      x_pad.reshape((x_pad.shape[0], x_pad.shape[1] // block_q, block_q)),
      axis=-1,
  )


def _reduce_k_range_to_kv_heads(
    k_start: jax.Array | None,
    k_end: jax.Array | None,
    *,
    q_padded_len: int,
    kv_padded_len: int,
    block_q: int,
    num_q_heads: int,
    num_kv_heads: int,
    is_causal: bool,
) -> tuple[jax.Array, jax.Array]:
  """Reduces per-query `[k_start, k_end)` to per-Q-tile KV-head bounds."""
  num_q_tiles = q_padded_len // block_q
  ks_q = _block_reduce_q_range(
      k_start, block_q, q_padded_len, kv_padded_len, jnp.min
  )
  ke_q = _block_reduce_q_range(k_end, block_q, q_padded_len, 0, jnp.max)
  if ks_q is None:
    ks_q = jnp.zeros((1, num_q_tiles), dtype=jnp.int32)
  elif ks_q.shape[-1] == 1:
    ks_q = jnp.broadcast_to(ks_q, (ks_q.shape[0], num_q_tiles))
  if ke_q is None:
    ke_q = jnp.full((1, num_q_tiles), kv_padded_len, dtype=jnp.int32)
  elif ke_q.shape[-1] == 1:
    ke_q = jnp.broadcast_to(ke_q, (ke_q.shape[0], num_q_tiles))
  if is_causal:
    causal_ke = (jnp.arange(num_q_tiles, dtype=jnp.int32) + 1) * block_q
    ke_q = jnp.minimum(ke_q, causal_ke[None, :])
  ks_q = jnp.maximum(ks_q, 0)
  ke_q = jnp.minimum(ke_q, kv_padded_len)

  if num_q_heads > num_kv_heads:
    q_per_kv = num_q_heads // num_kv_heads
    if ks_q.shape[0] == num_q_heads:
      ks_q = jnp.min(
          ks_q.reshape((num_kv_heads, q_per_kv, num_q_tiles)), axis=1
      )
    if ke_q.shape[0] == num_q_heads:
      ke_q = jnp.max(
          ke_q.reshape((num_kv_heads, q_per_kv, num_q_tiles)), axis=1
      )
  h_common = max(ks_q.shape[0], ke_q.shape[0])
  if ks_q.shape[0] != h_common:
    ks_q = jnp.broadcast_to(ks_q, (h_common, num_q_tiles))
  if ke_q.shape[0] != h_common:
    ke_q = jnp.broadcast_to(ke_q, (h_common, num_q_tiles))
  return ks_q, ke_q


class _PreparedVjpInputs(NamedTuple):
  """Padded VJP inputs and precomputed per-row terms (`lse2`, `delta`)."""

  q: jax.Array
  k: jax.Array
  v: jax.Array
  dout: jax.Array
  # Base-2 log of the softmax normaliser; +inf on fully masked rows.
  lse2: jax.Array
  # sum(out * dout) over the head dimension.
  delta: jax.Array
  k_start: jax.Array | None
  k_end: jax.Array | None
  # Per-Q-tile max of `k_start` and min of `k_end`; interior tiles skip masks.
  k_start_max: jax.Array | None
  k_end_min: jax.Array | None
  orig_q_seq_len: int
  orig_kv_seq_len: int
  orig_head_dim: int
  orig_head_dim_out: int
  head_dim: int
  head_dim_out: int
  compiler_params: plgpu.CompilerParams


def _prepare_inputs(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    residuals: base.Residuals,
    out: jax.Array,
    dout: jax.Array,
    k_start: jax.Array | None,
    k_end: jax.Array | None,
) -> _PreparedVjpInputs:
  """Pads inputs to whole tiles and precomputes `lse2` and `delta`."""
  orig_q_seq_len, _, orig_head_dim = q.shape
  orig_kv_seq_len, _, orig_head_dim_out = v.shape

  q = shape_lib.pad_to_next_multiple_of(q, _BLOCK_Q_DQ, -3)
  out = shape_lib.pad_to_next_multiple_of(out, _BLOCK_Q_DQ, -3)
  dout = shape_lib.pad_to_next_multiple_of(dout, _BLOCK_Q_DQ, -3)
  k = shape_lib.pad_to_next_multiple_of(k, _BLOCK_KV, -3)
  v = shape_lib.pad_to_next_multiple_of(v, _BLOCK_KV, -3)

  if orig_kv_seq_len < k.shape[-3]:
    if k_end is None:
      k_end = jnp.full((1, 1), orig_kv_seq_len, dtype=jnp.int32)
    else:
      k_end = jnp.minimum(k_end, orig_kv_seq_len)

  s_kv = k.shape[-3]
  k_start_max = _block_reduce_q_range(
      k_start, _BLOCK_Q_DKV, _BLOCK_Q_DQ, s_kv, jnp.max
  )
  k_end_min = _block_reduce_q_range(
      k_end, _BLOCK_Q_DKV, _BLOCK_Q_DQ, 0, jnp.min
  )

  if k_start is not None:
    k_start = jax.lax.broadcast_to_rank(k_start.astype(jnp.int32), 2)
    if k_start.shape[-1] != 1:
      k_start = shape_lib.pad_to_next_multiple_of(
          k_start, _BLOCK_Q_DQ, -1, pad_value=s_kv
      )
  if k_end is not None:
    k_end = jax.lax.broadcast_to_rank(k_end.astype(jnp.int32), 2)
    if k_end.shape[-1] != 1:
      k_end = shape_lib.pad_to_next_multiple_of(
          k_end, _BLOCK_Q_DQ, -1, pad_value=0
      )

  pad_dim = lambda x: shape_lib.pad_to_next_multiple_of(x, 64, -1)
  q, k, v, out, dout = map(pad_dim, (q, k, v, out, dout))
  head_dim, head_dim_out = q.shape[-1], v.shape[-1]

  m, l = residuals
  invalid_row = (m == -jnp.inf) | (l == 0.0)
  safe_l = jnp.where(invalid_row, 1.0, l)
  lse2 = jnp.where(
      invalid_row,
      jnp.inf,
      m * math.log2(math.e) + jnp.log2(safe_l),
  ).astype(jnp.float32)
  lse2 = shape_lib.pad_to_next_multiple_of(
      lse2, _BLOCK_Q_DQ, -1, pad_value=jnp.inf
  )

  delta = jnp.einsum(
      "...qhd,...qhd->...hq",
      out.astype(jnp.float32),
      dout.astype(jnp.float32),
      precision=jax.lax.Precision.HIGHEST,
  )
  delta = shape_lib.pad_to_next_multiple_of(delta, _BLOCK_Q_DQ, -1)

  compiler_params = plgpu.CompilerParams(
      approx_math=True,
      unsafe_no_auto_barriers=True,
      reduction_scratch_bytes=0,
  )
  return _PreparedVjpInputs(
      q=q,
      k=k,
      v=v,
      dout=dout,
      lse2=lse2,
      delta=delta,
      k_start=k_start,
      k_end=k_end,
      k_start_max=k_start_max,
      k_end_min=k_end_min,
      orig_q_seq_len=orig_q_seq_len,
      orig_kv_seq_len=orig_kv_seq_len,
      orig_head_dim=orig_head_dim,
      orig_head_dim_out=orig_head_dim_out,
      head_dim=head_dim,
      head_dim_out=head_dim_out,
      compiler_params=compiler_params,
  )


class _DkvSmem(NamedTuple):
  """Shared-memory buffers for pass 1 (`_kernel_dkv_ds`)."""

  kv_epi_smems: Any
  q_s_smem: Any
  do_dp_smem: Any
  q_dk_smem: Any
  do_dv_smem: Any
  p_smem: Any
  ds_smem: Any


class _DkvTmem(NamedTuple):
  """Tensor-memory buffers for pass 1 (`_kernel_dkv_ds`)."""

  dk_tmem: Any
  dv_tmem: Any
  s_tmem: Any
  dp_tmem: Any


class _DkvBarriers(NamedTuple):
  """Mbarriers coordinating TMA, MMA, and softmax warpgroups in pass 1."""

  kv_produced: Any
  q_s_produced: Any
  do_dp_produced: Any
  q_dk_produced: Any
  do_dv_produced: Any
  q_s_consumed: Any
  do_dp_consumed: Any
  q_dk_consumed: Any
  do_dv_consumed: Any
  s_produced: Any
  s_consumed: Any
  dp_produced: Any
  dp_consumed: Any
  p_produced: Any
  p_consumed: Any
  ds_produced: Any
  ds_consumed: Any
  ds_tma_produced: Any
  ds_tma_done: Any
  kv_mma_finished: Any
  dk_epi_done: Any


class ChunkPlan(NamedTuple):
  """3D (head, Q-tile, KV-tile) macro-tiling plan within workspace budget."""

  q_heads_per_chunk: int
  kv_heads_per_chunk: int
  q_tiles_per_chunk: int
  kv_tiles_per_chunk: int
  workspace_kv_tiles: int


class _DkvOptions(NamedTuple):
  """Compile-time options for pass 1 (`_kernel_dkv_ds`)."""

  is_causal: bool
  logits_scale: float
  logits_soft_cap: float | None
  plan: ChunkPlan
  accumulate_dkv: bool


class _DqBarriers(NamedTuple):
  """Mbarriers coordinating TMA, MMA, and epilogue warpgroups in pass 2."""

  ds_produced: Any
  ds_consumed: Any
  k_produced: Any
  k_consumed: Any
  dq_mma_finished: Any


class _DqOptions(NamedTuple):
  """Compile-time options for pass 2 (`_kernel_dq_from_ds`)."""

  is_causal: bool
  logits_scale: float
  plan: ChunkPlan
  num_stages: int
  accumulate_dq: bool


def is_supported_shape(
    *,
    seq_q: int,
    seq_kv: int,
    head_dim: int,
    head_dim_out: int,
    q_dtype,
    k_dtype,
    v_dtype,
    dout_dtype,
    bias,
    mask,
    ds_dtype,
) -> bool:
  """Returns whether inputs satisfy the cached-dS schedule preconditions."""
  if bias is not None or mask is not None or ds_dtype is not None:
    return False
  if q_dtype not in (jnp.bfloat16, jnp.float16):
    return False
  if any(dt != q_dtype for dt in (k_dtype, v_dtype, dout_dtype)):
    return False
  if seq_q < 64 or seq_kv < 128:
    return False
  padded_d = pl.cdiv(head_dim, 64) * 64
  padded_dv = pl.cdiv(head_dim_out, 64) * 64
  return (padded_d, padded_dv) == (256, 256)


def _get_dkv_scratch_shapes(
    head_dim: int,
    head_dim_out: int,
    q_dtype,
    dout_dtype,
    k_dtype,
    v_dtype,
    *,
    accumulate_dkv: bool,
) -> dict[str, Any]:
  """Returns grouped SMEM, TMEM, and barrier scratch types for pass 1."""
  tile_kv = _BLOCK_KV // 2
  block_q = _BLOCK_Q_DKV
  tile_q = block_q // 2
  tile_d = head_dim // 2
  tile_dv = head_dim_out // 2
  cluster_barrier = functools.partial(
      plgpu.ClusterBarrier, collective_axes=("cluster",), leader_tracked=True
  )
  k_ref = _tiled_smem((tile_kv, head_dim), k_dtype)
  v_ref = _tiled_smem((tile_kv, head_dim_out), v_dtype)
  dk_epi_dtype = jnp.float32 if accumulate_dkv else k_dtype
  dv_epi_dtype = jnp.float32 if accumulate_dkv else v_dtype
  dk_epi_ref = _tiled_smem((tile_kv, head_dim), dk_epi_dtype)
  dv_epi_ref = _tiled_smem((tile_kv, head_dim_out), dv_epi_dtype)
  return dict(
      smem=_DkvSmem(
          # K/V are dead once the Q loop ends, so dK and dV epilogues alias them
          # sequentially (guarded by `dk_epi_done`) to fit SMEM capacity.
          kv_epi_smems=mgpu_lib.RefUnion(
              (k_ref, v_ref), dk_epi_ref, dv_epi_ref
          ),
          q_s_smem=_tiled_smem((tile_q, head_dim), q_dtype),
          do_dp_smem=_tiled_smem((tile_q, head_dim_out), dout_dtype),
          q_dk_smem=_tiled_smem((block_q, tile_d), q_dtype),
          do_dv_smem=_tiled_smem((block_q, tile_dv), dout_dtype),
          p_smem=_tiled_smem((tile_kv, block_q), dout_dtype),
          ds_smem=_tiled_smem((tile_kv, block_q), q_dtype),
      ),
      tmem=_DkvTmem(
          dk_tmem=plgpu.TMEM((tile_kv, head_dim), jnp.float32, collective=True),
          dv_tmem=plgpu.TMEM(
              (tile_kv, head_dim_out), jnp.float32, collective=True
          ),
          s_tmem=plgpu.TMEM(
              (2, tile_kv, block_q), jnp.float32, collective=True
          ),
          dp_tmem=plgpu.TMEM(
              (2, tile_kv, block_q), jnp.float32, collective=True
          ),
      ),
      barriers=_DkvBarriers(
          kv_produced=plgpu.Barrier(num_arrivals=2),
          q_s_produced=plgpu.Barrier(),
          do_dp_produced=plgpu.Barrier(),
          q_dk_produced=plgpu.Barrier(),
          do_dv_produced=plgpu.Barrier(),
          q_s_consumed=plgpu.Barrier(orders_tensor_core=True),
          do_dp_consumed=plgpu.Barrier(orders_tensor_core=True),
          q_dk_consumed=plgpu.Barrier(orders_tensor_core=True),
          do_dv_consumed=plgpu.Barrier(orders_tensor_core=True),
          s_produced=plgpu.Barrier(num_barriers=2, orders_tensor_core=True),
          s_consumed=cluster_barrier(num_barriers=2),
          dp_produced=plgpu.Barrier(num_barriers=2, orders_tensor_core=True),
          dp_consumed=cluster_barrier(num_barriers=2),
          p_produced=cluster_barrier(num_barriers=2),
          p_consumed=plgpu.Barrier(num_barriers=2, orders_tensor_core=True),
          ds_produced=cluster_barrier(num_barriers=2),
          ds_consumed=plgpu.Barrier(num_barriers=2, orders_tensor_core=True),
          ds_tma_produced=plgpu.Barrier(num_barriers=2),
          ds_tma_done=plgpu.Barrier(num_barriers=2),
          kv_mma_finished=plgpu.Barrier(orders_tensor_core=True),
          dk_epi_done=plgpu.Barrier(),
      ),
  )


def _kernel_dkv_ds(
    # Inputs.
    q_gmem,  # [T_pad, H, D] bf16/f16
    k_gmem,  # [t_pad, h, D] bf16/f16
    v_gmem,  # [t_pad, h, d] bf16/f16
    dout_gmem,  # [T_pad, H, d] bf16/f16
    lse2_gmem,  # [H, T_pad] f32
    delta_gmem,  # [H, T_pad] f32
    k_start_gmem,  # [#H, #T_pad] i32 | None
    k_end_gmem,  # [#H, #T_pad] i32 | None
    k_start_max_gmem,  # [#H, #nq_dkv] i32 | None
    k_end_min_gmem,  # [#H, #nq_dkv] i32 | None
    q_tile_lb_gmem,  # [#h, nkv] i32 | None
    q_tile_ub_gmem,  # [#h, nkv] i32 | None
    chunk_coords_gmem,  # [3] i32: [head_chunk, q_chunk, kv_chunk]
    # Outputs.
    dk_gmem,  # [t_pad, h, D] bf16/f16 or f32 (when accumulate_dkv)
    dv_gmem,  # [t_pad, h, d] bf16/f16 or f32 (when accumulate_dkv)
    ds_buffer_gmem,  # [Hc, nq_c, nkv_ws, 2 * tkv, tq_dkv] bf16/f16
    *,
    # Scratch.
    smem: _DkvSmem,
    tmem: _DkvTmem,
    barriers: _DkvBarriers,
    opts: _DkvOptions,
):  # pylint: disable=g-doc-args
  """Pass 1: computes dK, dV for one 128-row KV tile and writes dS to HBM.

  Runs on a 2-CTA cluster where each CTA owns 64 KV rows, with 3 specialized
  warpgroups per CTA:
    - WG0 (TMA and MMA coordinator, 56 registers/thread):
        * Warp 0 loads the stationary K and V tiles once, then loops over Q
          tiles to load `dO` (for `dV`) and `Q` (for `dK`).
        * Warp 1 loops over Q tiles to load `Q` (for `S`) and `dO` (for `dP`).
        * Warp 2 (CTA 0 leader) issues the 4 collective 2-CTA `tcgen05` MMAs
          per Q step: it primes `S(0)` and `dP(0)` first, then overlaps
          next-step `S(t+1)` and `dP(t+1)` with current-step `dV += P(t) @ dO`
          and `dK += dS(t) @ Q` using double-buffered `S`/`dP` TMEM slots.
        * Warp 3 TMA-stores each `ds_smem` tile into `ds_buffer_gmem`, packing
          consecutive 128-row Q halves together so Pass 2 can load 256-row Q
          tiles directly.
    - WG1 (even Q steps, slot 0) and WG2 (odd Q steps, slot 1; 224
      registers/thread):
        * Read `S` from TMEM, apply masking and optional soft-cap, compute
          `P = exp2(S - lse2)`, and write `P` to `p_smem`.
        * Read `dP` from TMEM, compute `dS = P * (dP - delta)`, and write `dS`
          to `ds_smem` (consumed by both the `dK` MMA and Warp 3's TMA store).
          Because `p_smem` and `ds_smem` are single-buffered, WG1 and WG2 hand
          off ownership strictly in step order via the opposite slot's barrier.
        * After the Q loop finishes, the epilogue reuses the dead K/V SMEM via
          `RefUnion`: WG1 scales and TMA-stores `dK`, then signals `dk_epi_done`
          so WG2 can safely reuse the same SMEM to TMA-store `dV`.
  """
  wg = lax.axis_index("wg")
  cluster_idx = lax.axis_index("cluster")
  ki_local = lax.axis_index("kv_tiles")
  hi_kv_local = lax.axis_index("heads")
  plan = opts.plan

  block_q = _BLOCK_Q_DKV
  block_kv_cluster = _BLOCK_KV
  tile_kv = block_kv_cluster // 2
  seq_q_pad, num_q_heads_total, _ = q_gmem.shape
  seq_kv_pad, num_kv_heads_total, _ = k_gmem.shape
  num_q_tiles_total = seq_q_pad // block_q
  num_q_tiles_256 = seq_q_pad // _BLOCK_Q_DQ
  num_kv_tiles = seq_kv_pad // block_kv_cluster

  q_per_kv_total = num_q_heads_total // num_kv_heads_total
  q_per_kv_chunk = plan.q_heads_per_chunk // plan.kv_heads_per_chunk

  if plan.q_heads_per_chunk < num_q_heads_total:
    head_chunk_idx = chunk_coords_gmem[0]
    q_head_offset = head_chunk_idx * plan.q_heads_per_chunk
    kv_head_offset = (
        head_chunk_idx * plan.kv_heads_per_chunk
        if plan.q_heads_per_chunk >= q_per_kv_total
        else mgpu_lib.udiv(q_head_offset, q_per_kv_total)
    )
  else:
    q_head_offset = 0
    kv_head_offset = 0

  if plan.q_tiles_per_chunk < num_q_tiles_256:
    q_chunk_start_256 = chunk_coords_gmem[1] * plan.q_tiles_per_chunk
    q_chunk_start_128 = q_chunk_start_256 * 2
    q_chunk_end_128 = lax.min(
        q_chunk_start_128 + plan.q_tiles_per_chunk * 2,
        jnp.int32(num_q_tiles_total),
    )
  else:
    q_chunk_start_256 = 0
    q_chunk_start_128 = jnp.int32(0)
    q_chunk_end_128 = jnp.int32(num_q_tiles_total)

  if plan.kv_tiles_per_chunk < num_kv_tiles:
    ki = chunk_coords_gmem[2] * plan.kv_tiles_per_chunk + ki_local
  else:
    ki = ki_local

  needs_kv_guard = num_kv_tiles % plan.kv_tiles_per_chunk != 0
  kv_valid = (ki < num_kv_tiles) if needs_kv_guard else True
  safe_ki = lax.min(ki, jnp.int32(num_kv_tiles - 1)) if needs_kv_guard else ki

  hi_kv = kv_head_offset + hi_kv_local
  q_head_base_local = hi_kv_local * q_per_kv_chunk

  kv_base_cluster = ki * block_kv_cluster
  ks_cluster = pl.ds(kv_base_cluster, block_kv_cluster)
  kv_base = kv_base_cluster + cluster_idx * tile_kv
  ks = pl.ds(kv_base, tile_kv)

  lb = (
      mgpu_lib.udiv(kv_base_cluster, block_q)
      if opts.is_causal
      else jnp.int32(0)
  )
  ub = jnp.int32(num_q_tiles_total)
  if q_tile_lb_gmem is not None and q_tile_ub_gmem is not None:
    b_hi = 0 if q_tile_lb_gmem.shape[0] == 1 else hi_kv
    lb = lax.max(lb, q_tile_lb_gmem[b_hi, safe_ki])
    ub = lax.min(ub, q_tile_ub_gmem[b_hi, safe_ki])
  if plan.q_tiles_per_chunk < num_q_tiles_256:
    lb = lax.max(lb, q_chunk_start_128)
    ub = lax.min(ub, q_chunk_end_128)
  # Pass 2 reads dS in pairs of 128-row Q tiles (tq_dq = 256), so round
  # non-empty [lb, ub) outward to even bounds so both halves are written.
  non_empty = lb < ub
  ub_even = lax.min(mgpu_lib.udiv(ub + 1, 2) * 2, q_chunk_end_128)
  lb = lax.select(non_empty, mgpu_lib.udiv(lb, 2) * 2, lb)
  ub = lax.select(non_empty, ub_even, ub)
  num_q_tiles = lax.max(ub - lb, 0)
  if needs_kv_guard:
    num_q_tiles = lax.select(kv_valid, num_q_tiles, jnp.int32(0))
  safe_num_q_tiles = lax.max(num_q_tiles, 1)
  total_steps = q_per_kv_chunk * num_q_tiles

  def step_to_hi_qi(step):
    if q_per_kv_chunk == 1:
      return q_head_base_local, lb + step
    qi_s = lb + mgpu_lib.urem(step, safe_num_q_tiles)
    hi_s = q_head_base_local + mgpu_lib.udiv(step, safe_num_q_tiles)
    return hi_s, qi_s

  (k_smem, v_smem), dk_epi_smem, dv_epi_smem = smem.kv_epi_smems

  @pl.when(wg == 0)
  def mma_tma_wg():
    # Donate registers from the TMA/MMA warpgroup to the two softmax warpgroups
    # so their 64x128 float32 tiles stay resident without local-memory spills.
    plgpu.set_max_registers(56, action="decrease")

    @pl.when(total_steps > 0)
    def run_mma_tma():

      @plgpu.warp_map
      def per_warp(warp_id):
        @pl.when(warp_id == 0)
        def tma_kv_dodv_qdk_warp():
          _copy_partitioned(
              k_gmem.at[ks_cluster, hi_kv], k_smem, barriers.kv_produced, 0
          )
          _copy_partitioned(
              v_gmem.at[ks_cluster, hi_kv], v_smem, barriers.kv_produced, 0
          )

          @pl.loop(0, total_steps)
          def q_loop_dodv_qdk(step):
            hi_local, qi_s = step_to_hi_qi(step)
            hi_global = q_head_offset + hi_local
            qs_s = pl.ds(qi_s * block_q, block_q)
            pl.when(step > 0)(
                lambda: plgpu.barrier_wait(barriers.do_dv_consumed)
            )
            _copy_partitioned(
                dout_gmem.at[qs_s, hi_global],
                smem.do_dv_smem,
                barriers.do_dv_produced,
                1,
            )
            pl.when(step > 0)(
                lambda: plgpu.barrier_wait(barriers.q_dk_consumed)
            )
            _copy_partitioned(
                q_gmem.at[qs_s, hi_global],
                smem.q_dk_smem,
                barriers.q_dk_produced,
                1,
            )

        @pl.when(warp_id == 1)
        def tma_qs_dodp_warp():
          @pl.loop(0, total_steps)
          def q_loop_qs_do(step):
            hi_local, qi_s = step_to_hi_qi(step)
            hi_global = q_head_offset + hi_local
            qs_s = pl.ds(qi_s * block_q, block_q)
            pl.when(step > 0)(lambda: plgpu.barrier_wait(barriers.q_s_consumed))
            _copy_partitioned(
                q_gmem.at[qs_s, hi_global],
                smem.q_s_smem,
                barriers.q_s_produced,
                0,
            )
            pl.when(step > 0)(
                lambda: plgpu.barrier_wait(barriers.do_dp_consumed)
            )
            _copy_partitioned(
                dout_gmem.at[qs_s, hi_global],
                smem.do_dp_smem,
                barriers.do_dp_produced,
                0,
            )

        @pl.when(warp_id == 3)
        def tma_ds_store_warp():
          workspace_kv_tiles = ds_buffer_gmem.shape[2]
          ki_slot = (
              ki_local
              if workspace_kv_tiles == plan.kv_tiles_per_chunk
              else mgpu_lib.urem(ki_local, workspace_kv_tiles)
          )

          @pl.loop(0, total_steps)
          def ds_store_loop(step):
            si = mgpu_lib.urem(step, 2)
            hi_local, qi_s = step_to_hi_qi(step)
            qi_256_local = mgpu_lib.udiv(qi_s, 2) - q_chunk_start_256
            q_half = mgpu_lib.urem(qi_s, 2)
            ds_rows = pl.ds(
                q_half * block_kv_cluster + cluster_idx * tile_kv, tile_kv
            )
            plgpu.barrier_wait(barriers.ds_tma_produced.at[si])
            plgpu.copy_smem_to_gmem(
                smem.ds_smem,
                ds_buffer_gmem.at[hi_local, qi_256_local, ki_slot, ds_rows, :],
            )
            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
            # Release the other softmax warpgroup's slot so both warpgroups
            # share the single `ds_smem` buffer in strict step order.
            pl.when(step + 1 < total_steps)(
                lambda: plgpu.barrier_arrive(barriers.ds_tma_done.at[1 - si])
            )

        @pl.when((warp_id == 2) & (cluster_idx == 0))
        def mma_warp():
          def _score_mma(
              step,
              out_tmem,
              lhs_smem,
              rhs_smem,
              rhs_produced,
              rhs_consumed,
              out_produced,
              out_consumed,
          ):
            si = mgpu_lib.urem(step, 2)
            plgpu.barrier_wait(rhs_produced)
            pl.when(step >= 2)(lambda: plgpu.barrier_wait(out_consumed.at[si]))
            mgpu_lib.tcgen05_fence_after_thread_sync()
            plgpu.tcgen05_mma(
                out_tmem.at[si],
                lhs_smem,
                rhs_smem.T,
                accumulate=False,
                collective_axis="cluster",
            )
            _tcgen05_commit_stage(
                out_produced, si, 2, collective_axis="cluster"
            )
            pl.when(step + 1 < total_steps)(
                lambda: plgpu.tcgen05_commit_arrive(
                    rhs_consumed, collective_axis="cluster"
                )
            )

          def _grad_mma(
              step,
              acc_tmem,
              lhs_smem,
              rhs_smem,
              lhs_produced,
              lhs_consumed,
              rhs_produced,
              rhs_consumed,
          ):
            si = mgpu_lib.urem(step, 2)
            plgpu.barrier_wait(lhs_produced.at[si])
            plgpu.barrier_wait(rhs_produced)
            mgpu_lib.tcgen05_fence_after_thread_sync()
            plgpu.tcgen05_mma(
                acc_tmem,
                lhs_smem,
                rhs_smem,
                accumulate=(step > 0),
                collective_axis="cluster",
            )
            # Signal `1 - si` so the alternating softmax warpgroups serialize
            # writes to the single shared `p_smem` / `ds_smem` buffer.
            _tcgen05_commit_stage(
                lhs_consumed,
                1 - si,
                2,
                pred=(step + 1 < total_steps),
                collective_axis="cluster",
            )
            pl.when(step + 1 < total_steps)(
                lambda: plgpu.tcgen05_commit_arrive(
                    rhs_consumed, collective_axis="cluster"
                )
            )

          k_q_mma = lambda step: _score_mma(
              step,
              tmem.s_tmem,
              k_smem,
              smem.q_s_smem,
              barriers.q_s_produced,
              barriers.q_s_consumed,
              barriers.s_produced,
              barriers.s_consumed,
          )
          v_do_mma = lambda step: _score_mma(
              step,
              tmem.dp_tmem,
              v_smem,
              smem.do_dp_smem,
              barriers.do_dp_produced,
              barriers.do_dp_consumed,
              barriers.dp_produced,
              barriers.dp_consumed,
          )
          p_do_mma = lambda step: _grad_mma(
              step,
              tmem.dv_tmem,
              smem.p_smem,
              smem.do_dv_smem,
              barriers.p_produced,
              barriers.p_consumed,
              barriers.do_dv_produced,
              barriers.do_dv_consumed,
          )
          ds_q_mma = lambda step: _grad_mma(
              step,
              tmem.dk_tmem,
              smem.ds_smem,
              smem.q_dk_smem,
              barriers.ds_produced,
              barriers.ds_consumed,
              barriers.q_dk_produced,
              barriers.q_dk_consumed,
          )

          plgpu.barrier_wait(barriers.kv_produced)
          # Prime S(0) and dP(0) so steady state overlaps next-step S/dP with
          # current-step dV/dK while softmax warpgroups alternate slots.
          k_q_mma(jnp.int32(0))
          v_do_mma(jnp.int32(0))

          @pl.loop(0, total_steps - 1)
          def q_loop_mma(step):
            k_q_mma(step + 1)
            p_do_mma(step)
            v_do_mma(step + 1)
            ds_q_mma(step)

          p_do_mma(total_steps - 1)
          ds_q_mma(total_steps - 1)
          plgpu.tcgen05_commit_arrive(
              barriers.kv_mma_finished, collective_axis="cluster"
          )

  def _run_softmax_dkv_wg(slot: int):
    plgpu.set_max_registers(224, action="increase")

    @pl.when(total_steps > 0)
    def compute_slot():
      layout = plgpu.Layout.TCGEN05_M64_COLLECTIVE(block_q)
      col_layout = layout.reduce(0)
      row_layout = layout.reduce(1)
      bcast_row = lambda x: lax.broadcast_in_dim(x, (tile_kv, block_q), [0])
      bcast = lambda x: lax.broadcast_in_dim(x, (tile_kv, block_q), [1])
      num_slot_iters = mgpu_lib.udiv(total_steps + (1 - slot), 2)

      @pl.loop(0, num_slot_iters)
      def q_loop(iter_idx):
        step = 2 * iter_idx + slot
        hi_local, qi_s = step_to_hi_qi(step)
        hi_s = q_head_offset + hi_local
        q_base = qi_s * block_q
        qs_s = pl.ds(q_base, block_q)

        plgpu.barrier_wait(barriers.s_produced.at[slot])
        s = plgpu.async_load_tmem(tmem.s_tmem.at[slot], layout=layout)
        plgpu.wait_load_tmem()
        mgpu_lib.tcgen05_fence_before_thread_sync()
        mgpu_lib.warpgroup_barrier()
        pl.when(step + 2 < total_steps)(
            lambda: plgpu.barrier_arrive(barriers.s_consumed.at[slot])
        )

        scale = opts.logits_scale
        if opts.logits_soft_cap is not None:
          s = jnp.tanh(s * (scale / opts.logits_soft_cap))
          scale = opts.logits_soft_cap
        logits = s
        # Pre-scale when scale <= 0 so -inf masks never turn into NaN or +inf.
        prescaled = scale <= 0.0
        if prescaled:
          s = s * (scale * math.log2(math.e))

        def load_kv_rows():
          return kv_base + plgpu.broadcasted_iota(
              jnp.int32, (tile_kv,), 0, layout=row_layout
          )

        def load_k_range(ref):
          r_hi = _head_idx(ref, hi_kv, hi_s, num_kv_heads_total)
          return _load_bcast(ref, (r_hi, qs_s), layout=col_layout)

        if opts.is_causal:

          def apply_causal_mask():
            q_cols = q_base + plgpu.broadcasted_iota(
                jnp.int32, (block_q,), 0, layout=col_layout
            )
            return jnp.where(
                bcast_row(load_kv_rows()) <= bcast(q_cols), s, -jnp.inf
            )

          s = lax.cond(kv_base + tile_kv > q_base, apply_causal_mask, lambda: s)

        # Skip per-element range masking on interior tiles using pre-reduced
        # per-Q-tile [k_start_max, k_end_min) envelopes.
        if k_start_gmem is not None:
          ks_hi = _head_idx(k_start_max_gmem, hi_kv, hi_s, num_kv_heads_total)
          ks_qi = 0 if k_start_max_gmem.shape[1] == 1 else qi_s
          s = lax.cond(
              k_start_max_gmem[ks_hi, ks_qi] > kv_base,
              lambda s_: jnp.where(
                  bcast_row(load_kv_rows())
                  >= bcast(load_k_range(k_start_gmem)),
                  s_,
                  -jnp.inf,
              ),
              lambda s_: s_,
              s,
          )

        if k_end_gmem is not None:
          ke_hi = _head_idx(k_end_min_gmem, hi_kv, hi_s, num_kv_heads_total)
          ke_qi = 0 if k_end_min_gmem.shape[1] == 1 else qi_s
          s = lax.cond(
              k_end_min_gmem[ke_hi, ke_qi] < kv_base + tile_kv,
              lambda s_: jnp.where(
                  bcast_row(load_kv_rows()) < bcast(load_k_range(k_end_gmem)),
                  s_,
                  -jnp.inf,
              ),
              lambda s_: s_,
              s,
          )

        lse2 = plgpu.load(
            lse2_gmem.at[hi_s, qs_s], layout=col_layout, optimized=False
        )
        p = jnp.exp2(
            (s if prescaled else s * (scale * math.log2(math.e))) - bcast(lse2)
        )

        # Slot 0 writes step 0 without waiting; slot 1 always waits for step 0's
        # MMA to finish consuming `p_smem`.
        if slot == 0:
          pl.when(iter_idx > 0)(
              lambda: plgpu.barrier_wait(barriers.p_consumed.at[0])
          )
        else:
          plgpu.barrier_wait(barriers.p_consumed.at[1])
        smem.p_smem[...] = p.astype(smem.p_smem.dtype)
        plgpu.commit_smem()
        plgpu.barrier_arrive(barriers.p_produced.at[slot])

        delta = plgpu.load(
            delta_gmem.at[hi_s, qs_s], layout=col_layout, optimized=False
        )
        plgpu.barrier_wait(barriers.dp_produced.at[slot])
        dp = plgpu.async_load_tmem(tmem.dp_tmem.at[slot], layout=layout)
        plgpu.wait_load_tmem()
        mgpu_lib.tcgen05_fence_before_thread_sync()
        mgpu_lib.warpgroup_barrier()
        pl.when(step + 2 < total_steps)(
            lambda: plgpu.barrier_arrive(barriers.dp_consumed.at[slot])
        )

        ds = p * (dp - bcast(delta))
        if opts.logits_soft_cap is not None:
          ds *= 1.0 - logits * logits

        # Both the dK MMA and the HBM TMA store read `ds_smem`, so wait on both
        # before overwriting it.
        if slot == 0:
          pl.when(iter_idx > 0)(
              lambda: plgpu.barrier_wait(barriers.ds_consumed.at[0])
          )
          pl.when(iter_idx > 0)(
              lambda: plgpu.barrier_wait(barriers.ds_tma_done.at[0])
          )
        else:
          plgpu.barrier_wait(barriers.ds_consumed.at[1])
          plgpu.barrier_wait(barriers.ds_tma_done.at[1])
        smem.ds_smem[...] = ds.astype(smem.ds_smem.dtype)
        plgpu.commit_smem()
        plgpu.barrier_arrive(barriers.ds_produced.at[slot])
        plgpu.barrier_arrive(barriers.ds_tma_produced.at[slot])

    # dK and dV reuse K/V SMEM (`RefUnion`), so slot 0 stores dK then signals
    # slot 1 to store dV. Accumulating chunks skip empty tiles; direct single-
    # chunk launches zero empty tiles so outputs need no pre-initialization.
    epi_tmem = tmem.dk_tmem if slot == 0 else tmem.dv_tmem
    epi_smem = dk_epi_smem if slot == 0 else dv_epi_smem
    epi_gmem = dk_gmem if slot == 0 else dv_gmem

    def load_tmem_to_epi():
      plgpu.barrier_wait(barriers.kv_mma_finished)
      epi_layout = plgpu.Layout.TCGEN05_M64_COLLECTIVE(epi_tmem.shape[1])
      val = plgpu.async_load_tmem(epi_tmem, layout=epi_layout)
      plgpu.wait_load_tmem()
      if slot == 0 and opts.logits_scale != 1.0:
        val = val * opts.logits_scale
      if slot == 1:
        plgpu.barrier_wait(barriers.dk_epi_done)
      epi_smem[...] = val.astype(epi_smem.dtype)

    def store_epi():
      if opts.accumulate_dkv:
        load_tmem_to_epi()
      else:
        pl.when(total_steps > 0)(load_tmem_to_epi)

        @pl.when(total_steps <= 0)
        def zero_epi():
          if slot == 1:
            plgpu.barrier_wait(barriers.dk_epi_done)
          epi_smem[...] = jnp.zeros_like(epi_smem)

      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(
          epi_smem,
          epi_gmem.at[ks, hi_kv],
          reduction_op="add" if opts.accumulate_dkv else None,
      )
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)
      if slot == 0:
        plgpu.barrier_arrive(barriers.dk_epi_done)

    if opts.accumulate_dkv:
      pl.when(total_steps > 0)(store_epi)
    elif needs_kv_guard:
      pl.when(kv_valid)(store_epi)
    else:
      store_epi()

  @pl.when(wg == 1)
  def softmax_wg_0():
    _run_softmax_dkv_wg(0)

  @pl.when(wg == 2)
  def softmax_wg_1():
    _run_softmax_dkv_wg(1)


def _get_dq_scratch_shapes(
    head_dim: int,
    q_dtype,
    k_dtype,
    *,
    num_stages: int,
    accumulate_dq: bool = False,
) -> dict[str, Any]:
  """Returns grouped SMEM, TMEM, and barrier scratch types for pass 2."""
  block_kv = _BLOCK_KV
  tile_q = _BLOCK_Q_DQ // 2
  tile_d = head_dim // 2
  ds_ref = _tiled_smem((num_stages, block_kv, tile_q), q_dtype)
  k_ref = _tiled_smem((num_stages, block_kv, tile_d), k_dtype)
  # (128, 256) f32 is 128 KiB, fitting inside the RefUnion over (ds_ref, k_ref)
  # (>= 128 KiB for num_stages >= 2) with zero extra SMEM.
  epi_dtype = jnp.float32 if accumulate_dq else q_dtype
  epi_ref = _tiled_smem((tile_q, head_dim), epi_dtype)
  return dict(
      pipe_epi_smems=mgpu_lib.RefUnion((ds_ref, k_ref), epi_ref),
      dq_tmem=plgpu.TMEM((tile_q, head_dim), jnp.float32, collective=True),
      barriers=_DqBarriers(
          ds_produced=plgpu.Barrier(num_barriers=num_stages),
          ds_consumed=plgpu.Barrier(
              num_barriers=num_stages, orders_tensor_core=True
          ),
          k_produced=plgpu.Barrier(num_barriers=num_stages),
          k_consumed=plgpu.Barrier(
              num_barriers=num_stages, orders_tensor_core=True
          ),
          dq_mma_finished=plgpu.Barrier(orders_tensor_core=True),
      ),
  )


def _kernel_dq_from_ds(
    # Inputs.
    ds_buffer_gmem,  # [Hc, nq_c, nkv_ws, 2 * tkv, tq_dkv] bf16/f16
    k_gmem,  # [t_pad, h, D] bf16/f16
    kv_tile_lb_gmem,  # [#h, nq] i32 | None
    kv_tile_ub_gmem,  # [#h, nq] i32 | None
    chunk_coords_gmem,  # [3] i32: [head_chunk, q_chunk, kv_chunk]
    # Outputs.
    dq_gmem,  # [T_pad, H, D] bf16/f16 or f32 (when accumulate_dq)
    *,
    # Scratch.
    pipe_epi_smems,  # RefUnion(([num_stages, tkv, tq_dq/2], ...), [tq_dq/2, D])
    dq_tmem,  # [tq_dq/2, D] f32
    barriers: _DqBarriers,
    opts: _DqOptions,
):  # pylint: disable=g-doc-args
  """Pass 2: computes dQ = dS^T @ K for one 256-row Q tile from cached dS.

  Runs on a 2-CTA cluster where each CTA owns 128 Q rows, with 2 specialized
  warpgroups per CTA:
    - WG0 (TMA and MMA coordinator, 64 registers/thread, `num_stages` ring
      pipeline):
        * Warp 0 TMA-loads the cached `dS` tile (indexed modulo `nkv_ws` for
          sliding-window ring wrapping) into `ds_smem[stage]`.
        * Warp 1 TMA-loads the corresponding `K` tile into `k_smem[stage]`.
        * Warp 2 (CTA 0 leader) accumulates `dq_tmem += ds_smem.T @ k_smem`
          with a 2-CTA collective `tcgen05` MMA.
    - WG1 (epilogue, 192 registers/thread):
        * Waits for all KV tiles to finish, then reuses the `ds`/`K` pipeline
          SMEM via `RefUnion` to read `dq_tmem` in two 128-column halves, apply
          `logits_scale`, and TMA-store (or TMA-add when KV-chunked) to
          `dq_gmem`.
  """
  num_stages = opts.num_stages
  plan = opts.plan
  block_q_cluster = _BLOCK_Q_DQ
  tile_q = block_q_cluster // 2
  block_kv = _BLOCK_KV

  wg = lax.axis_index("wg")
  cluster_idx = lax.axis_index("cluster")
  hi_q = lax.axis_index("heads")
  qi_raw = lax.axis_index("q_tiles")

  seq_q_pad, num_q_heads_total, _ = dq_gmem.shape
  seq_kv_pad, num_kv_heads, _ = k_gmem.shape
  num_q_tiles = seq_q_pad // block_q_cluster
  num_kv_tiles = seq_kv_pad // block_kv
  workspace_kv_tiles = ds_buffer_gmem.shape[2]
  # Reverse Q-tile launch order on causal so longest tiles start first (LPT).
  qi_local = (plan.q_tiles_per_chunk - 1 - qi_raw) if opts.is_causal else qi_raw
  if plan.q_tiles_per_chunk < num_q_tiles:
    qi = chunk_coords_gmem[1] * plan.q_tiles_per_chunk + qi_local
  else:
    qi = qi_local

  needs_q_guard = num_q_tiles % plan.q_tiles_per_chunk != 0
  q_valid = (qi < num_q_tiles) if needs_q_guard else True
  safe_qi = lax.min(qi, jnp.int32(num_q_tiles - 1)) if needs_q_guard else qi

  if plan.q_heads_per_chunk < num_q_heads_total:
    hi_q_global = chunk_coords_gmem[0] * plan.q_heads_per_chunk + hi_q
  else:
    hi_q_global = hi_q
  q_heads_per_kv = num_q_heads_total // num_kv_heads
  hi_kv = (
      hi_q_global
      if q_heads_per_kv == 1
      else mgpu_lib.udiv(hi_q_global, q_heads_per_kv)
  )

  if plan.kv_tiles_per_chunk < num_kv_tiles:
    kv_chunk_start = chunk_coords_gmem[2] * plan.kv_tiles_per_chunk
    kv_chunk_end = lax.min(
        kv_chunk_start + plan.kv_tiles_per_chunk, jnp.int32(num_kv_tiles)
    )
  else:
    kv_chunk_start = 0
    kv_chunk_end = jnp.int32(num_kv_tiles)

  q_base_cluster = qi * block_q_cluster
  qs_cta = pl.ds(q_base_cluster + cluster_idx * tile_q, tile_q)

  kv_per_q = block_q_cluster // block_kv
  lb = jnp.int32(0)
  ub = (
      lax.min(kv_per_q * (qi + 1), num_kv_tiles)
      if opts.is_causal
      else jnp.int32(num_kv_tiles)
  )
  if kv_tile_lb_gmem is not None and kv_tile_ub_gmem is not None:
    b_hi = _head_idx(kv_tile_lb_gmem, hi_kv, hi_q_global, num_kv_heads)
    lb = lax.max(lb, kv_tile_lb_gmem[b_hi, safe_qi])
    ub = lax.min(ub, kv_tile_ub_gmem[b_hi, safe_qi])
  if plan.kv_tiles_per_chunk < num_kv_tiles:
    lb = lax.max(lb, kv_chunk_start)
    ub = lax.min(ub, kv_chunk_end)
  total_steps = lax.max(ub - lb, 0)
  if needs_q_guard:
    total_steps = lax.select(q_valid, total_steps, jnp.int32(0))

  (ds_smem, k_smem), epi_smem = pipe_epi_smems

  @pl.when(wg == 0)
  def mma_tma_wg():
    plgpu.set_max_registers(64, action="decrease")

    @pl.when(total_steps > 0)
    def run_pipe():

      @plgpu.warp_map
      def per_warp(warp_id):
        @pl.when(warp_id == 0)
        def tma_ds_warp():
          @pl.loop(0, total_steps)
          def ds_loop(step):
            si = mgpu_lib.urem(step, num_stages)
            ki_local = (lb + step) - kv_chunk_start
            ki_slot = (
                ki_local
                if workspace_kv_tiles == plan.kv_tiles_per_chunk
                else mgpu_lib.urem(ki_local, workspace_kv_tiles)
            )
            pl.when(step >= num_stages)(
                lambda: plgpu.barrier_wait(barriers.ds_consumed.at[si])
            )
            _copy_partitioned(
                ds_buffer_gmem.at[hi_q, qi_local, ki_slot],
                ds_smem.at[si],
                barriers.ds_produced.at[si],
                0,
            )

        @pl.when(warp_id == 1)
        def tma_k_warp():
          @pl.loop(0, total_steps)
          def k_loop(step):
            si = mgpu_lib.urem(step, num_stages)
            ks_step = pl.ds((lb + step) * block_kv, block_kv)
            pl.when(step >= num_stages)(
                lambda: plgpu.barrier_wait(barriers.k_consumed.at[si])
            )
            _copy_partitioned(
                k_gmem.at[ks_step, hi_kv],
                k_smem.at[si],
                barriers.k_produced.at[si],
                1,
            )

        @pl.when((warp_id == 2) & (cluster_idx == 0))
        def mma_warp():
          @pl.loop(0, total_steps)
          def mma_loop(step):
            si = mgpu_lib.urem(step, num_stages)
            plgpu.barrier_wait(barriers.ds_produced.at[si])
            plgpu.barrier_wait(barriers.k_produced.at[si])
            mgpu_lib.tcgen05_fence_after_thread_sync()
            plgpu.tcgen05_mma(
                dq_tmem,
                ds_smem.at[si].T,
                k_smem.at[si],
                accumulate=(step > 0),
                collective_axis="cluster",
            )
            _tcgen05_commit_stage(
                barriers.ds_consumed,
                si,
                num_stages,
                pred=(step + num_stages < total_steps),
                collective_axis="cluster",
            )
            _tcgen05_commit_stage(
                barriers.k_consumed,
                si,
                num_stages,
                pred=(step + num_stages < total_steps),
                collective_axis="cluster",
            )

          plgpu.tcgen05_commit_arrive(
              barriers.dq_mma_finished, collective_axis="cluster"
          )

  @pl.when(wg == 1)
  def epi_wg():
    plgpu.set_max_registers(192, action="increase")

    def load_dq():
      plgpu.barrier_wait(barriers.dq_mma_finished)
      # Load 128 columns at a time so the float32 tile fits in registers.
      for col in range(0, dq_tmem.shape[1], 128):
        cols = pl.ds(col, 128)
        dq = plgpu.async_load_tmem(
            dq_tmem.at[:, cols], layout=plgpu.Layout.TCGEN05
        )
        plgpu.wait_load_tmem()
        if opts.logits_scale != 1.0:
          dq = dq * opts.logits_scale
        epi_smem.at[:, cols][...] = dq.astype(epi_smem.dtype)

    def store_dq():
      if opts.accumulate_dq:
        load_dq()
      else:
        pl.when(total_steps > 0)(load_dq)
        # Zero empty Q tiles so single-chunk launches need no output memset.
        pl.when(total_steps <= 0)(
            lambda: epi_smem.__setitem__(..., jnp.zeros_like(epi_smem))
        )
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(
          epi_smem,
          dq_gmem.at[qs_cta, hi_q_global],
          reduction_op="add" if opts.accumulate_dq else None,
      )
      plgpu.wait_smem_to_gmem(0, wait_read_only=True)

    if opts.accumulate_dq:
      pl.when(total_steps > 0)(store_dq)
    elif needs_q_guard:
      pl.when(q_valid)(store_dq)
    else:
      store_dq()


def _compute_dual_tile_bounds(
    k_start: jax.Array | None,
    k_end: jax.Array | None,
    *,
    q_padded_len: int,
    kv_padded_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    is_causal: bool,
) -> tuple[
    jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None
]:  # pylint: disable=g-doc-args
  """Returns `(q_tile_lb, q_tile_ub, kv_tile_lb, kv_tile_ub)` or `None`s.

  Pass 2 reads KV tiles `[kv_tile_lb, kv_tile_ub)` of each Q tile. Pass 1
  visits Q tiles `[q_tile_lb, q_tile_ub)` of each KV tile, derived as the
  transpose of pass 2's bounds so every dS tile read has been written.
  """
  if k_start is None and k_end is None:
    return None, None, None, None
  num_q_tiles = q_padded_len // _BLOCK_Q_DQ
  num_kv_tiles = kv_padded_len // _BLOCK_KV
  ks_q, ke_q = _reduce_k_range_to_kv_heads(
      k_start,
      k_end,
      q_padded_len=q_padded_len,
      kv_padded_len=kv_padded_len,
      block_q=_BLOCK_Q_DQ,
      num_q_heads=num_q_heads,
      num_kv_heads=num_kv_heads,
      is_causal=is_causal,
  )

  non_empty = ks_q < ke_q
  kv_tile_lb = jnp.where(non_empty, ks_q // _BLOCK_KV, 0)
  kv_tile_ub = jnp.where(non_empty, pl.cdiv(ke_q, _BLOCK_KV), 0)

  # Transpose [h, nq] KV bounds to [h, nkv] Q bounds in bounded-memory slabs so
  # peak HBM stays <= ~4 MiB and sliding-window ring wrapping never disables.
  h = kv_tile_lb.shape[0]
  qi_idx = jnp.arange(num_q_tiles, dtype=jnp.int32)[None, None, :]
  q_ratio = _BLOCK_Q_DQ // _BLOCK_Q_DKV

  def _reduce_kv_slab(ki_slab):
    dq_reads = (ki_slab[None, :, None] >= kv_tile_lb[:, None, :]) & (
        ki_slab[None, :, None] < kv_tile_ub[:, None, :]
    )
    lb_s = q_ratio * jnp.min(jnp.where(dq_reads, qi_idx, num_q_tiles), axis=-1)
    ub_s = q_ratio * jnp.max(jnp.where(dq_reads, qi_idx + 1, 0), axis=-1)
    return lb_s, ub_s

  if h * num_kv_tiles * num_q_tiles <= _BOUNDS_SLAB_MAX_ELEMENTS:
    q_tile_lb, q_tile_ub = _reduce_kv_slab(
        jnp.arange(num_kv_tiles, dtype=jnp.int32)
    )
  else:
    slab = max(1, _BOUNDS_SLAB_MAX_ELEMENTS // max(h * num_q_tiles, 1))
    num_slabs = pl.cdiv(num_kv_tiles, slab)
    ki_padded = jnp.arange(num_slabs * slab, dtype=jnp.int32).reshape(
        (num_slabs, slab)
    )
    _, (lbs, ubs) = lax.scan(
        lambda _, ki_s: (None, _reduce_kv_slab(ki_s)), None, ki_padded
    )
    q_tile_lb = jnp.swapaxes(lbs, 0, 1).reshape((h, -1))[:, :num_kv_tiles]
    q_tile_ub = jnp.swapaxes(ubs, 0, 1).reshape((h, -1))[:, :num_kv_tiles]
  return q_tile_lb, q_tile_ub, kv_tile_lb, kv_tile_ub


def _compute_workspace_kv_tiles(
    num_kv_tiles: int,
    max_kv_window: int | None,
) -> int:
  """Returns ring-indexed dS buffer KV depth for a static sliding window."""
  if max_kv_window is None:
    return num_kv_tiles
  return min(
      num_kv_tiles,
      pl.cdiv(_BLOCK_Q_DQ + max_kv_window + _BLOCK_KV - 2, _BLOCK_KV),
  )


def fits_workspace_budget(
    *,
    q_heads_per_chunk: int = 1,
    batch_size: int = 1,
    max_workspace_bytes: int = DEFAULT_MAX_WORKSPACE_BYTES,
) -> bool:
  """Returns whether at least one macro-tile fits in `max_workspace_bytes`."""
  return (
      max(batch_size, 1) * q_heads_per_chunk * _MIN_TILE_BYTES
      <= max_workspace_bytes
  )


def _valid_q_head_chunks(num_q_heads: int, num_kv_heads: int) -> list[int]:
  """Returns valid `q_heads_per_chunk` divisors (whole KV heads or sub-head)."""
  q_per_kv = num_q_heads // num_kv_heads
  return [
      h
      for h in range(1, num_q_heads + 1)
      if num_q_heads % h == 0 and (h % q_per_kv == 0 or q_per_kv % h == 0)
  ]


def _device_clusters() -> int:
  """Returns the number of 2-CTA clusters on the active device."""
  return max(1, backend.get_default_device().core_count // 2)


def _even_chunk_size(total_tiles: int, max_tiles: int) -> int:
  """Divides `total_tiles` evenly into chunks of size `<= max_tiles`."""
  num_chunks = pl.cdiv(total_tiles, max_tiles)
  return pl.cdiv(total_tiles, num_chunks)


def choose_chunk_plan(
    num_q_heads: int,
    num_kv_heads: int,
    *,
    seq_q: int,
    seq_kv: int,
    q_heads_per_chunk: int | None = None,
    q_tiles_per_chunk: int | None = None,
    kv_tiles_per_chunk: int | None = None,
    batch_size: int = 1,
    max_workspace_bytes: int = DEFAULT_MAX_WORKSPACE_BYTES,
    max_kv_window: int | None = None,
    num_clusters: int | None = None,
) -> ChunkPlan:
  """Selects a `(head, Q, KV)` macro-tiling plan within `max_workspace_bytes`.

  Each `(q_head, q_tile, kv_tile)` slot in the `dS` workspace is `256 x 128`
  bf16/f16 elements (64 KiB). When KV is unsplit, static sliding windows wrap
  KV depth to the ring-buffer size; otherwise KV uses `kv_tiles_per_chunk`.

  If the full sequence fits for at least one valid head chunk, this uses
  head-only chunking (no `f32` `dQ` accumulation across KV chunks). Otherwise
  it splits the sequence in two steps to keep both passes saturating the GPU's
  2-CTA clusters:
    1. Keep KV unsplit if it still leaves enough Q-tile parallelism for Pass 2;
       otherwise pick the largest balanced KV chunk size that lets Pass 2 (or
       Pass 1 and Pass 2 equally when tight) saturate the device.
    2. Split the remaining `(head, Q)` tile budget by picking the smallest
       valid head chunk that saturates Pass 1, then balancing Q tiles evenly.

  Args:
    num_q_heads: Total query heads.
    num_kv_heads: Total KV heads (`num_q_heads % num_kv_heads == 0`).
    seq_q: Query sequence length.
    seq_kv: KV sequence length.
    q_heads_per_chunk: Optional fixed query heads per workspace chunk.
    q_tiles_per_chunk: Optional fixed 256-row Q tiles per chunk (tests).
    kv_tiles_per_chunk: Optional fixed 128-row KV tiles per chunk (tests).
    batch_size: Leading batch elements sharing `max_workspace_bytes`.
    max_workspace_bytes: Maximum total `dS` workspace bytes across the batch.
    max_kv_window: Static sliding-window width if enforced by `k_start`.
    num_clusters: Optional 2-CTA cluster count override (defaults to device).

  Returns:
    A `ChunkPlan` fitting inside `max_workspace_bytes`.
  """
  nq = pl.cdiv(seq_q, _BLOCK_Q_DQ)
  nkv = pl.cdiv(seq_kv, _BLOCK_KV)
  ws_kv = _compute_workspace_kv_tiles(nkv, max_kv_window)
  q_per_kv = num_q_heads // num_kv_heads
  batch = max(batch_size, 1)
  max_slots = (max_workspace_bytes // batch) // _MIN_TILE_BYTES

  valid_hc = _valid_q_head_chunks(num_q_heads, num_kv_heads)
  if q_heads_per_chunk is not None:
    if q_heads_per_chunk not in valid_hc:
      raise NotImplementedError(
          f"Unsupported {q_heads_per_chunk=} for {num_q_heads=} and"
          f" {num_kv_heads=}."
      )
    hc_candidates = [q_heads_per_chunk]
  else:
    hc_candidates = valid_hc

  if q_tiles_per_chunk is not None or kv_tiles_per_chunk is not None:
    qt = nq if q_tiles_per_chunk is None else q_tiles_per_chunk
    kvt = nkv if kv_tiles_per_chunk is None else kv_tiles_per_chunk
    if not (1 <= qt <= nq) or not (1 <= kvt <= nkv):
      raise ValueError(
          f"Invalid chunk tiles ({qt=}, {kvt=}) for ({nq=}, {nkv=})."
      )
    ds_kv = ws_kv if kvt == nkv else kvt
    fitting_hc = [h for h in hc_candidates if h * qt * ds_kv <= max_slots]
    if not fitting_hc:
      raise NotImplementedError("`cached_ds` exceeds `max_workspace_bytes`.")
    hc_sel = max(fitting_hc)
    return ChunkPlan(
        q_heads_per_chunk=hc_sel,
        kv_heads_per_chunk=max(1, hc_sel // q_per_kv),
        q_tiles_per_chunk=qt,
        kv_tiles_per_chunk=kvt,
        workspace_kv_tiles=ds_kv,
    )

  if max_slots < min(hc_candidates):
    raise NotImplementedError("`cached_ds` exceeds `max_workspace_bytes`.")

  # Fast path: full sequence fits with at least one allowed head chunk.
  full_seq_hc = [h for h in hc_candidates if h * nq * ws_kv <= max_slots]
  if full_seq_hc:
    hc_sel = max(full_seq_hc)
    return ChunkPlan(
        q_heads_per_chunk=hc_sel,
        kv_heads_per_chunk=max(1, hc_sel // q_per_kv),
        q_tiles_per_chunk=nq,
        kv_tiles_per_chunk=nkv,
        workspace_kv_tiles=ws_kv,
    )

  clusters = (
      _device_clusters() if num_clusters is None else max(1, num_clusters)
  )

  # Step 1: choose the KV chunk size (`kvt`) and its workspace depth (`ds_kv`).
  # Keeping KV unsplit preserves sliding-window ring wrapping (`ws_kv`) and
  # avoids f32 dQ accumulation across KV chunks, so we prefer `kvt = nkv`
  # whenever the remaining budget still gives Pass 2 enough Q-tile parallelism
  # to saturate all 2-CTA clusters. Otherwise we split KV: pick the largest KV
  # chunk that still saturates Pass 2, or if the budget is too small to saturate
  # both passes, balance Pass 1 and Pass 2 cluster grids geometrically.
  hc_scale = q_heads_per_chunk or 1
  tile_budget = max_slots // hc_scale
  hc_max = (
      q_heads_per_chunk
      if q_heads_per_chunk is not None
      else max(h for h in hc_candidates if h <= max_slots)
  )
  max_hc_kv = max(1, hc_max // q_per_kv)
  if ws_kv <= tile_budget and (
      batch * hc_scale * (tile_budget // ws_kv) >= clusters
  ):
    kvt, ds_kv = nkv, ws_kv
  else:
    kvt_p2 = (batch * hc_scale * tile_budget) // clusters
    kvt_target = (
        kvt_p2
        if batch * max_hc_kv * kvt_p2 >= clusters
        else max(1, round(math.sqrt(hc_scale * tile_budget / max_hc_kv)))
    )
    kvt_target = max(1, min(nkv, tile_budget, kvt_target))
    kvt = _even_chunk_size(nkv, kvt_target)
    ds_kv = ws_kv if kvt >= ws_kv else kvt
    if kvt >= ws_kv:
      kvt = nkv

  # Step 2: distribute the remaining `(head * Q)` tile budget (`q_budget`)
  # between `q_heads_per_chunk` and `q_tiles_per_chunk`. Once `ds_kv` is fixed,
  # Pass 2's total grid (`batch * hc_q * qt`) stays roughly constant across the
  # split, while adding more KV heads only helps Pass 1 reach `clusters`. Pick
  # the smallest valid head chunk that saturates Pass 1 so Q tiles stay as large
  # as possible (fewer dK/dV accumulation passes), then divide `nq` evenly.
  q_budget = max_slots // ds_kv
  if q_heads_per_chunk is not None:
    hc_sel = q_heads_per_chunk
    qt = _even_chunk_size(nq, min(nq, q_budget // hc_sel))
  else:
    need_hc_kv = min(num_kv_heads, pl.cdiv(clusters, batch * kvt))
    need_hc_q = need_hc_kv * q_per_kv
    if nq <= q_budget and (nq * need_hc_q <= q_budget or kvt == nkv):
      qt = nq
      hc_sel = max(h for h in hc_candidates if h * qt <= q_budget)
    else:
      above = [h for h in hc_candidates if need_hc_q <= h <= q_budget]
      hc_sel = (
          min(above)
          if above
          else max(h for h in hc_candidates if h <= q_budget)
      )
      qt = _even_chunk_size(nq, min(nq, q_budget // hc_sel))

  return ChunkPlan(
      q_heads_per_chunk=hc_sel,
      kv_heads_per_chunk=max(1, hc_sel // q_per_kv),
      q_tiles_per_chunk=qt,
      kv_tiles_per_chunk=kvt,
      workspace_kv_tiles=ds_kv,
  )


def autotuning_q_head_chunks(
    num_q_heads: int,
    num_kv_heads: int,
    *,
    seq_q: int,
    seq_kv: int,
    batch_size: int = 1,
    max_workspace_bytes: int = DEFAULT_MAX_WORKSPACE_BYTES,
    max_kv_window: int | None = None,
    num_clusters: int | None = None,
) -> tuple[int, ...]:
  """Returns candidate `q_heads_per_chunk` values for autotuning.

  Starts with the planner's primary chunk size and, when the full sequence fits
  unsplit, adds up to two halved whole-KV-head divisors so autotuning can find
  an L2-resident dS chunk size on the target GPU without hardcoding cache size.

  Args:
    num_q_heads: Total query heads.
    num_kv_heads: Total KV heads.
    seq_q: Query sequence length.
    seq_kv: KV sequence length.
    batch_size: Leading batch elements sharing `max_workspace_bytes`.
    max_workspace_bytes: Maximum total `dS` workspace bytes across the batch.
    max_kv_window: Static sliding-window width if enforced by `k_start`.
    num_clusters: Optional 2-CTA cluster count override (defaults to device).

  Returns:
    Tuple of candidate `q_heads_per_chunk` values, primary first.
  """
  nq = pl.cdiv(seq_q, _BLOCK_Q_DQ)
  nkv = pl.cdiv(seq_kv, _BLOCK_KV)
  plan = choose_chunk_plan(
      num_q_heads,
      num_kv_heads,
      seq_q=seq_q,
      seq_kv=seq_kv,
      batch_size=batch_size,
      max_workspace_bytes=max_workspace_bytes,
      max_kv_window=max_kv_window,
      num_clusters=num_clusters,
  )
  primary = plan.q_heads_per_chunk
  if plan.q_tiles_per_chunk < nq or plan.kv_tiles_per_chunk < nkv:
    return (primary,)

  q_per_kv = num_q_heads // num_kv_heads
  valid_hc = set(_valid_q_head_chunks(num_q_heads, num_kv_heads))
  chunks = [primary]
  cand = primary // 2
  while len(chunks) < 3 and cand >= q_per_kv:
    if cand in valid_hc:
      chunks.append(cand)
    cand //= 2
  return tuple(chunks)


def _build_active_chunks(
    num_head_chunks: int,
    num_q_tiles: int,
    num_kv_tiles: int,
    q_tiles_per_chunk: int,
    kv_tiles_per_chunk: int,
    *,
    is_causal: bool,
) -> jax.Array:
  """Returns static `[num_active, 3]` `[head_chunk, q_chunk, kv_chunk]` table."""
  num_q_chunks = pl.cdiv(num_q_tiles, q_tiles_per_chunk)
  num_kv_chunks = pl.cdiv(num_kv_tiles, kv_tiles_per_chunk)
  seq_pairs: list[tuple[int, int]] = []
  for qc in range(num_q_chunks):
    q_end_row = min((qc + 1) * q_tiles_per_chunk, num_q_tiles) * _BLOCK_Q_DQ
    for kvc in range(num_kv_chunks):
      kv_start_row = kvc * kv_tiles_per_chunk * _BLOCK_KV
      if is_causal and kv_start_row >= q_end_row:
        continue
      seq_pairs.append((qc, kvc))
  coords: list[tuple[int, int, int]] = []
  for hc in range(num_head_chunks):
    for qc, kvc in seq_pairs:
      coords.append((hc, qc, kvc))
  return jnp.asarray(coords, dtype=jnp.int32)


def _shape_dtype_struct(x: jax.Array) -> jax.ShapeDtypeStruct:
  return jax.ShapeDtypeStruct(x.shape, x.dtype)


@jaxtyping.jaxtyped
def flash_attention_vjp_kernel(
    q: Float[Array, "T H D"],
    k: Float[Array, "t h D"],
    v: Float[Array, "t h d"],
    residuals: base.Residuals,
    out: Float[Array, "T H d"],
    dout: Float[Array, "T H d"],
    k_start: Int[Array, "#H #T"] | Int[Array, "#h #T"] | None,
    k_end: Int[Array, "#H #T"] | Int[Array, "#h #T"] | None,
    *,
    logits_scale: float,
    logits_soft_cap: float | None,
    is_causal: bool,
    num_stages: int = 3,
    q_heads_per_chunk: int | None = None,
    q_tiles_per_chunk: int | None = None,
    kv_tiles_per_chunk: int | None = None,
    batch_size: int = 1,
    max_workspace_bytes: int = DEFAULT_MAX_WORKSPACE_BYTES,
    max_kv_window: int | None = None,
) -> tuple[
    Float[Array, "T H D"],  # dq
    Float[Array, "t h D"],  # dk
    Float[Array, "t h d"],  # dv
    None,
]:
  """Two-pass Flash Attention VJP for head_dim 256 with a cached dS buffer."""
  prep = _prepare_inputs(q, k, v, residuals, out, dout, k_start, k_end)
  q, k, v, dout = prep.q, prep.k, prep.v, prep.dout
  seq_q_pad, num_q_heads, _ = q.shape
  seq_kv_pad, num_kv_heads, _ = k.shape
  q_per_kv = num_q_heads // num_kv_heads
  num_q_tiles = seq_q_pad // _BLOCK_Q_DQ
  num_kv_tiles = seq_kv_pad // _BLOCK_KV

  q_tile_lb, q_tile_ub, kv_tile_lb, kv_tile_ub = _compute_dual_tile_bounds(
      prep.k_start,
      prep.k_end,
      q_padded_len=seq_q_pad,
      kv_padded_len=seq_kv_pad,
      num_q_heads=num_q_heads,
      num_kv_heads=num_kv_heads,
      is_causal=is_causal,
  )
  effective_kv_window = None if q_tile_lb is None else max_kv_window
  plan = choose_chunk_plan(
      num_q_heads,
      num_kv_heads,
      seq_q=seq_q_pad,
      seq_kv=seq_kv_pad,
      q_heads_per_chunk=q_heads_per_chunk,
      q_tiles_per_chunk=q_tiles_per_chunk,
      kv_tiles_per_chunk=kv_tiles_per_chunk,
      batch_size=batch_size,
      max_workspace_bytes=max_workspace_bytes,
      max_kv_window=effective_kv_window,
  )
  hc_q = plan.q_heads_per_chunk
  hc_kv = plan.kv_heads_per_chunk
  qt = plan.q_tiles_per_chunk
  kvt = plan.kv_tiles_per_chunk

  # A KV tile visited by multiple head or Q chunks accumulates dK/dV in f32;
  # a Q tile visited by multiple KV chunks accumulates dQ in f32.
  accumulate_dkv = (hc_q < q_per_kv) or (qt < num_q_tiles)
  accumulate_dq = kvt < num_kv_tiles
  is_single_chunk = (
      hc_q == num_q_heads and qt == num_q_tiles and kvt == num_kv_tiles
  )

  dkv_opts = _DkvOptions(
      is_causal=is_causal,
      logits_scale=logits_scale,
      logits_soft_cap=logits_soft_cap,
      plan=plan,
      accumulate_dkv=accumulate_dkv,
  )
  dq_opts = _DqOptions(
      is_causal=is_causal,
      logits_scale=logits_scale,
      plan=plan,
      num_stages=num_stages,
      accumulate_dq=accumulate_dq,
  )
  kernel_opts = dict(
      cluster=(2,),
      cluster_names=("cluster",),
      thread_name="wg",
      compiler_params=prep.compiler_params,
  )
  launch_dkv = functools.partial(
      plgpu.kernel,
      functools.partial(_kernel_dkv_ds, opts=dkv_opts),
      kernel_name="sm100_vjp_cached_ds_dkv",
      grid=(kvt, hc_kv),
      grid_names=("kv_tiles", "heads"),
      num_threads=3,
      scratch_types=_get_dkv_scratch_shapes(
          head_dim=prep.head_dim,
          head_dim_out=prep.head_dim_out,
          q_dtype=q.dtype,
          dout_dtype=dout.dtype,
          k_dtype=k.dtype,
          v_dtype=v.dtype,
          accumulate_dkv=accumulate_dkv,
      ),
      **kernel_opts,
  )
  launch_dq = functools.partial(
      plgpu.kernel,
      functools.partial(_kernel_dq_from_ds, opts=dq_opts),
      kernel_name="sm100_vjp_cached_ds_dq",
      grid=(qt, hc_q),
      grid_names=("q_tiles", "heads"),
      num_threads=2,
      scratch_types=_get_dq_scratch_shapes(
          prep.head_dim,
          q.dtype,
          k.dtype,
          num_stages=num_stages,
          accumulate_dq=accumulate_dq,
      ),
      **kernel_opts,
  )
  dkv_inputs = (
      q,
      k,
      v,
      dout,
      prep.lse2,
      prep.delta,
      prep.k_start,
      prep.k_end,
      prep.k_start_max,
      prep.k_end_min,
      q_tile_lb,
      q_tile_ub,
  )
  # Each dS tile holds two 128-row Q tiles stacked as [KV row, Q column].
  ds_buffer_type = jax.ShapeDtypeStruct(
      (
          hc_q,
          qt,
          plan.workspace_kv_tiles,
          2 * _BLOCK_KV,
          _BLOCK_Q_DKV,
      ),
      q.dtype,
  )

  if is_single_chunk:
    chunk_coords = jnp.zeros((3,), jnp.int32)
    dk, dv, ds_buffer = launch_dkv(
        out_type=(
            _shape_dtype_struct(k),
            _shape_dtype_struct(v),
            ds_buffer_type,
        )
    )(*dkv_inputs, chunk_coords)
    dq = launch_dq(out_type=_shape_dtype_struct(q))(
        ds_buffer, k, kv_tile_lb, kv_tile_ub, chunk_coords
    )
  else:
    # Each active macro-tile reuses the O(1) dS buffer sequentially in
    # deterministic order, accumulating into shared output refs when needed.
    active_chunks = _build_active_chunks(
        num_q_heads // hc_q,
        num_q_tiles,
        num_kv_tiles,
        qt,
        kvt,
        is_causal=is_causal,
    )
    dq_ref = jax.new_ref(
        jnp.zeros_like(q, dtype=jnp.float32 if accumulate_dq else q.dtype)
    )
    dk_ref = jax.new_ref(
        jnp.zeros_like(k, dtype=jnp.float32 if accumulate_dkv else k.dtype)
    )
    dv_ref = jax.new_ref(
        jnp.zeros_like(v, dtype=jnp.float32 if accumulate_dkv else v.dtype)
    )

    def run_chunk(idx, _):
      chunk_coords = active_chunks[idx]
      ds_buffer = launch_dkv(out_type=ds_buffer_type)(
          *dkv_inputs, chunk_coords, dk_ref, dv_ref
      )
      launch_dq(out_type=())(
          ds_buffer, k, kv_tile_lb, kv_tile_ub, chunk_coords, dq_ref
      )

    lax.fori_loop(0, active_chunks.shape[0], run_chunk, None)
    dq = jax.freeze(dq_ref).astype(q.dtype)
    dk = jax.freeze(dk_ref).astype(k.dtype)
    dv = jax.freeze(dv_ref).astype(v.dtype)

  return (
      dq[: prep.orig_q_seq_len, :, : prep.orig_head_dim],
      dk[: prep.orig_kv_seq_len, :, : prep.orig_head_dim],
      dv[: prep.orig_kv_seq_len, :, : prep.orig_head_dim_out],
      None,
  )
