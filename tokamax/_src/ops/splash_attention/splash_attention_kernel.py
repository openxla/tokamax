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

"""Implementation of Sparse Flash Attention, a.k.a. "Splash" attention."""

from collections.abc import Callable
import dataclasses
import enum
import functools
import json
import math
from typing import Any, NamedTuple

import jax
from jax import ad_checkpoint
from jax import lax
from jax import tree_util
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.splash_attention import base
from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib
from tokamax._src.ops.splash_attention import splash_attention_mask_info as mask_info_lib

P = jax.P
MaskInfo = mask_info_lib.MaskInfo
QuantizationStrategy = base.QuantizationStrategy
partial = functools.partial
NUM_LANES = 128
NUM_SUBLANES = 8
# We predefine some useful dimension numbers for dot_general
NN_DIM_NUMBERS = (((1,), (0,)), ((), ()))  # standard matmul
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))  # RHS transposed

LOG2E = math.log2(math.e)


def _is_fp8(x) -> bool:
  return x.dtype in (jnp.float8_e4m3fn, jnp.float8_e5m2)


def _unquantized_dtype(x):
  """bf16 for fp8 inputs; otherwise the input dtype (pre-cl/978108475 behavior)."""
  return jnp.bfloat16 if _is_fp8(x) else x.dtype


def _downcast_unquantized(x: jax.Array, other: jax.Array) -> jax.Array:
  return x if _is_fp8(x) else x.astype(_unquantized_dtype(other))


LOG2E_INV = 1 / LOG2E

type _QuantizedSplashResidualsType = tuple[
    jax.Array,  # q
    jax.Array,  # k
    jax.Array,  # v
    base.SegmentIds | None,  # segment_ids
    jax.Array | None,  # sinks
    jax.Array,  # out
    jax.Array,  # logsumexp
    MaskInfo | None,  # dkv_mask_info
    jax.Array | None,  # prng_key
    jax.Array | None,  # q_scales
    jax.Array | None,  # k_scales
    jax.Array | None,  # v_scales
    jax.Array | None,  # q_dk
    jax.Array | None,  # q_dk_scales
    jax.Array | None,  # k_dq
    jax.Array | None,  # k_dq_scales
]

# mypy: ignore-errors


def _not(x: jax.Array | bool) -> jax.Array | bool:
  if isinstance(x, jax.Array):
    return jnp.logical_not(x)
  return not x


def _make_unvmap_primitive(
    name: str, reduce_fn: Callable[..., jax.Array]
) -> jax.extend.core.Primitive:
  """Primitive that reduces `vmap` batch dims so `MaskInfo` stays unbatched."""
  prim = jax.extend.core.Primitive(name)
  prim.def_impl(lambda x: x)
  prim.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
  jax.interpreters.batching.primitive_batchers[prim] = lambda xs, bdims: (
      prim.bind(xs[0] if bdims[0] is None else reduce_fn(xs[0], axis=bdims[0])),
      None,
  )
  jax.interpreters.mlir.register_lowering(
      prim, jax.interpreters.mlir.lower_fun(lambda x: x, multiple_results=False)
  )
  return prim


_unvmap_any_p = _make_unvmap_primitive("splash_unvmap_any", jnp.any)


class SegmentIds(NamedTuple):
  """SegmentIds for Q and KV sequences.

  SegmentIds are a mechanism to ensure that there is no cross-attention between
  segments (fraction of a sequence) that have been concatenated together into a
  sequence. Each array is a list of ids (integers). Only tokens with the same
  id are allowed to attend to each other.

  The static mask (e.g. causal) is "and-ed" with the segment id mask to form
  the actual attention mask. It is important that the latter does not have any
  all-zero rows (along dimension kv). Otherwise it would result in a invalid
  softmax (the denominator would be 0).
  This condition holds for causal self-attention because in this case segment
  ids form a block diagonal matrix so at least one element in each row is set.
  It is easy to break this condition with non-self-attention configurations.
  Attributes:
    q: segment ids along the Q sequence
    kv: segment ids along the KV sequence
  """

  q: jax.Array  # [q_seq_len]
  kv: jax.Array  # [kv_seq_len]


MaskFunctionType = Callable[..., jax.Array]


def get_kernel_name(
    is_mqa: bool, save_residuals: bool, is_segmented: bool, phase: str
) -> str:
  """Returns a unique name for all SplashAttention kernel variants."""
  assert phase in ["dq", "dkv", "fwd"]
  # Saving residuals is supported only for the fwd phase.
  assert not save_residuals or phase == "fwd"
  residuals = "_residuals" if save_residuals else "_no_residuals"
  attention_type = "mqa" if is_mqa else "mha"
  segments = "_segmented" if is_segmented else ""
  return f"splash_{attention_type}_{phase}{segments}{residuals}"


# Splash attention implementation


# We use an IntEnum to make it JSON serializable as regen metadata.
class QKVLayout(enum.IntEnum):
  HEAD_DIM_MINOR = enum.auto()  # [..., seq_len, head_dim]
  SEQ_MINOR = enum.auto()  # [..., head_dim, seq_len]


def from_head_minor(vals: tuple[Any, ...], layout: QKVLayout):
  if layout == QKVLayout.HEAD_DIM_MINOR:
    return vals
  return (*vals[:-2], vals[-1], vals[-2])


_SUPPORTED_QUANT_STRATEGIES = (
    QuantizationStrategy.UNQUANTIZED,
    QuantizationStrategy.CAST,
    QuantizationStrategy.PER_TENSOR,
    QuantizationStrategy.PER_AXIS,
)


def _check_quant_strategy(field_name: str, val: Any) -> None:
  """Validates that a SplashConfig quantization strategy field is supported."""
  if (
      not isinstance(val, QuantizationStrategy)
      or val not in _SUPPORTED_QUANT_STRATEGIES
  ):
    supported = [s.name for s in _SUPPORTED_QUANT_STRATEGIES]
    raise ValueError(
        f"Unsupported {field_name}={val!r}; expected one of {supported}."
    )


def _config_json_default(obj: Any) -> str:
  """Serializes non-JSON-native SplashConfig fields for XProf metadata."""
  if isinstance(obj, (np.dtype, jnp.dtype)):
    return obj.name
  if isinstance(obj, enum.Enum):
    return obj.name
  if isinstance(obj, pltpu.InterpretParams):
    return str(obj)
  raise TypeError(
      f"Object of type {type(obj).__name__} is not JSON serializable"
  )


def _generate_blockwise_dropout_mask(
    prng_key: jax.Ref | jax.Array,
    head_idx: jax.Array | int,
    q_block_idx: jax.Array | int,
    kv_block_idx: jax.Array | int,
    q_block_size: int,
    kv_block_size: int,
    dropout_rate: float,
    n_q_blocks: int | jax.Array,
    n_kv_blocks: int | jax.Array,
) -> jax.Array:
  """Generates the dropout mask of a single (head, q block, kv block) tile.

  The mask is a pure function of the key and the block coordinates, so the
  forward and backward kernels regenerate the identical mask without either
  materializing the full [heads, q, kv] mask in HBM or saving it as a residual.
  Returns float32 weights in {0.0, 1.0 / (1.0 - dropout_rate)}.

  The block coordinates are indices into the canonical dropout grid, which is
  independent of the kernel's block sizes; callers go through
  `_dropout_mask_tile` rather than calling this directly.
  """
  tile_id = (head_idx * n_q_blocks + q_block_idx) * n_kv_blocks + kv_block_idx
  sub_key = jax.random.fold_in(prng_key[...], tile_id)

  # Direct integer threshold mask generation in uint32 ALU, avoiding float32 round-trip.
  threshold = np.uint32(dropout_rate * (2**32))
  bits = jax.random.bits(
      sub_key, (q_block_size, kv_block_size), dtype=jnp.uint32
  )
  dropped = bits < threshold

  # Pre-scaled mask returns float multiplier directly.
  scale = jnp.float32(1.0 / (1.0 - dropout_rate))
  return jnp.where(dropped, 0.0, scale)


def _dropout_mask_tile(
    prng_key: jax.Ref | jax.Array,
    *,
    head_idx: jax.Array | int,
    q_block_idx: jax.Array | int,
    kv_block_idx: jax.Array | int,
    q_block_size: int,
    kv_block_size: int,
    canonical_q: int,
    canonical_kv: int,
    dropout_rate: float,
    n_q_blocks: int | jax.Array,
    n_kv_blocks: int | jax.Array,
) -> jax.Array:
  """Builds the [q_block_size, kv_block_size] dropout mask of one kernel tile.

  The randomness lives on a fixed `canonical_q x canonical_kv` grid laid over
  the whole attention matrix and is keyed by absolute canonical-block
  coordinates, not by the kernel's own tiling. A tile is assembled from the
  canonical blocks it covers, so an element's dropout bit is a function of its
  (head, query, key) position alone -- the same property a dense mask array
  indexed by absolute coordinates has, without materializing one. The forward
  and the backward may therefore tile the attention matrix differently and
  still agree on which weights were dropped.

  Tile sizes are whole multiples of the canonical sizes (validated in
  `SplashConfig.__post_init__`) and tile offsets are tile-aligned, so a
  canonical block is never split across two tiles. When a tile size equals the
  canonical size this collapses to a single draw keyed on the tile's own index,
  i.e. it is bit-identical to keying on the tile directly.
  """
  nq, rem = divmod(q_block_size, canonical_q)
  assert rem == 0, f"{q_block_size=} must be a multiple of {canonical_q=}"
  nkv, rem = divmod(kv_block_size, canonical_kv)
  assert rem == 0, f"{kv_block_size=} must be a multiple of {canonical_kv=}"

  # Fast-path: single canonical block tile (1:1), avoids loop,
  # list, and concat overhead.
  if nq == 1 and nkv == 1:
    return _generate_blockwise_dropout_mask(
        prng_key,
        head_idx=head_idx,
        q_block_idx=q_block_idx,
        kv_block_idx=kv_block_idx,
        q_block_size=canonical_q,
        kv_block_size=canonical_kv,
        dropout_rate=dropout_rate,
        n_q_blocks=n_q_blocks,
        n_kv_blocks=n_kv_blocks,
    )

  # Block indices, not element offsets: the canonical index of a tile's first
  # block is exact without a division on a traced value.
  q_base = q_block_idx * nq
  kv_base = kv_block_idx * nkv
  rows = []
  for a in range(nq):
    cols = [
        _generate_blockwise_dropout_mask(
            prng_key,
            head_idx=head_idx,
            q_block_idx=q_base + a,
            kv_block_idx=kv_base + b,
            q_block_size=canonical_q,
            kv_block_size=canonical_kv,
            dropout_rate=dropout_rate,
            n_q_blocks=n_q_blocks,
            n_kv_blocks=n_kv_blocks,
        )
        for b in range(nkv)
    ]
    rows.append(cols[0] if nkv == 1 else jnp.concatenate(cols, axis=1))
  return rows[0] if nq == 1 else jnp.concatenate(rows, axis=0)


def _check_dropout_args(
    config: "SplashConfig",
    prng_key: jax.Array | None,
) -> jax.Array | None:
  """Validates the dropout arguments and converts the key for Pallas."""

  if not config.dropout_rate:
    return None
  if prng_key is None:
    raise ValueError(
        "A prng_key is required when config.dropout_rate > 0; got None."
    )
  # A key passed as a regular operand fails to lower ("AssertionError:
  # key<pl>"), so it travels through scalar prefetch as a Pallas key instead.
  return pltpu.to_pallas_key(prng_key)


def _above_diag(q_band: int, q_size: int, kv_band: int, kv_size: int) -> bool:
  """Whether a diagonal-block sub-tile lies entirely in kv > q (masked)."""
  return kv_band * kv_size >= (q_band + 1) * q_size


def _below_diag(q_band: int, q_size: int, kv_band: int, kv_size: int) -> bool:
  """Whether a sub-tile lies entirely in kv < q (masked on a band edge tile)."""
  return (kv_band + 1) * kv_size <= q_band * q_size


def _diag_grid_pair(grid: int | tuple[int, int]) -> tuple[int, int]:
  """(q splits, kv splits) of a diagonal-skip grid."""
  return (grid, grid) if isinstance(grid, int) else grid


@dataclasses.dataclass(frozen=True, slots=True)
class SplashQuantConfig:
  """Dynamic quantization configuration for SplashAttention kernels."""

  p_fwd: QuantizationStrategy = QuantizationStrategy.UNQUANTIZED
  p_bwd: QuantizationStrategy = QuantizationStrategy.UNQUANTIZED
  do_dp: QuantizationStrategy = QuantizationStrategy.UNQUANTIZED
  do_dv: QuantizationStrategy = QuantizationStrategy.UNQUANTIZED
  ds_dq: QuantizationStrategy = QuantizationStrategy.UNQUANTIZED
  ds_dk: QuantizationStrategy = QuantizationStrategy.UNQUANTIZED

  def __post_init__(self):
    for field in dataclasses.fields(self):
      _check_quant_strategy(field.name, getattr(self, field.name))


@dataclasses.dataclass(frozen=True, slots=True)
class SplashConfig:
  """Tile sizes parameterizing SplashAttention kernels.

  Those parameters have negligible effect on numerics, but affect performance
  greatly.

  Note that changing the layouts only influences the physical layout that the
  kernel will enforce. The logical interface to splash attention always takes
  the head dimension as the minormost one.
  """

  block_q: int
  block_kv: int
  block_kv_compute: int | None = None

  block_q_dkv: int | None = None
  block_kv_dkv: int | None = None
  block_kv_dkv_compute: int | None = None

  # TODO: Remove these 3 params, they're only kept for backwards compatibility.
  block_q_dq: int | None = None
  block_kv_dq: int | None = None
  use_fused_bwd_kernel: bool = True
  num_stacked_q_heads: int = 1
  q_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR
  k_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR
  v_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR

  fwd_cost_estimate: pl.CostEstimate | None = None
  bwd_cost_estimate: pl.CostEstimate | None = None

  residual_checkpoint_name: str | None = None  # whether to checkpoint outputs
  attn_logits_soft_cap: float | None = None
  fuse_reciprocal: bool = True  # whether to compute o / lse inside the kernel
  use_base2_exp: bool = True
  max_logit_const: float | None = None
  interpret: bool | pltpu.InterpretParams = False
  # The fused bwd kernel accumulates dq at every grid step. To safely avoid
  # read/write conflicts we conservatively avoid *any* in-kernel reductions.
  # This parameter allows overriding this behavior: only 1, 3, or all kv steps
  # (None) are supported. When set to 1, dq uses a single q.shape HBM buffer
  # (coalescing consecutive same-q-block steps in fp32 VMEM and using
  # pl.Buffered(1) aliasing when revisits are < 3 steps apart, or double-
  # buffered aliasing when revisits are >= 3 steps apart). When set to 3, dq
  # uses the fewest double-buffered ring slots (1, 2, or 3) needed to separate
  # aliased revisits by at least 3 grid steps.
  dq_reduction_steps: int | None = None
  # Accumulate HBM dQ reduction buffers in float32 before the final cast to
  # `_unquantized_dtype(q)`.
  dq_accum_float32: bool = False
  # An experimental scheduler that sometimes produces better softmax overlap.
  use_experimental_scheduler: bool = False
  # Skip the wasted causal-diagonal work. Bit-exact: the output, dQ, dK and dV
  # are identical to qk_diag_skip=False.
  # Forward: requires block_q == block_kv (block_kv_compute may be smaller). On
  # a diagonal block, compute tile c covers kv [c * bkc, (c + 1) * bkc) of the
  # block (bkc = block_kv_compute). q rows [0, c * bkc) see no kv in it, so
  # their QK, softmax and SV are skipped (an exact no-op for the online
  # softmax). Rows [c * bkc, (c + 1) * bkc) form the causal triangle: the QK
  # matmul is split into a qk_diag_grid sub-grid and sub-tiles fully above the
  # diagonal are filled with mask_value instead of being computed, and the SV
  # matmul runs on the visible kv prefix of each row band. Rows below the
  # triangle are one dense matmul.
  # Backward (dkv): requires square tiles (block_q_dkv == block_kv_dkv ==
  # block_kv_dkv_compute); the QK^T sub-tiles of the qk_diag_grid_dkv sub-grid
  # fully above the diagonal are skipped the same way.
  # PRECONDITION (enforced): pure CausalMask with offset 0, and the block
  # conditions above. Any other config raises; it never silently corrupts.
  qk_diag_skip: bool = False
  # Sub-grid of the diagonal skip, as (q splits, kv splits) of the causal
  # triangle; an int g means (g, g). A finer grid skips more of the triangle
  # but issues smaller matmuls. Every entry must be a power of 2 (1 = no split
  # along that dimension). Used by the forward (also by sv_diag_skip) and, by
  # default, by the backward dkv kernel.
  qk_diag_grid: int | tuple[int, int] = 2
  # Sub-grid of the backward dkv diagonal skip (and of diag_band_skip), in the
  # same format. None (the default) uses qk_diag_grid. It is resolved where it
  # is used (`active_qk_diag_grid_dkv`) rather than in __post_init__, so it
  # keeps following qk_diag_grid through `dataclasses.replace`.
  qk_diag_grid_dkv: int | tuple[int, int] | None = None
  # Skip the wasted causal-diagonal SV matmul. On a partial-mask (diagonal)
  # block, split the SV matmul into the qk_diag_grid sub-grid and skip
  # sub-tiles fully above the diagonal during dot_general. Redundant with
  # qk_diag_skip, which already skips SV in the forward.
  sv_diag_skip: bool = False
  # With qk_diag_skip, run aligned square causal diagonal blocks as row-bands so
  # softmax and matmuls skip strictly-above-diagonal tiles:
  # - Forward (when block_q == block_kv == block_kv_compute): splits into
  #   qk_diag_grid query row-bands, each attending only to its visible kv
  #   prefix.
  # - Backward dkv: splits into qk_diag_grid_dkv kv row-bands, each over only
  #   the queries it attends to. Accumulates dq in VMEM scratch when present
  #   (dq_reduction_steps=1), or per query band in f32 registers otherwise.
  diag_band_skip: bool = False
  # Attention dropout probability, applied to the softmax weights. The mask is
  # generated inside the kernel per (head, q block, kv block) tile from a
  # `prng_key` passed at call time, so it costs no HBM traffic and is never
  # saved for the backward pass. Requires a `prng_key`; 0.0 disables it and
  # leaves the kernel bit-identical to the no-dropout version.
  dropout_rate: float = 0.0
  # Granularity of the grid the dropout mask is drawn on. Keying the mask on
  # absolute canonical coordinates (instead of kernel tiles) allows fwd and
  # bwd to use different block sizes. Every tile size must be a multiple of the
  # canonical size. Recommended to set to the smaller of the fwd/bwd block sizes (coarsest
  # common grid). Set smaller to decouple block sizes that aren't multiples.
  dropout_block_q: int | None = None
  dropout_block_kv: int | None = None
  # [experimental] In the fused dkv kernel, reuse the
  # LOG2E-scaled q for the dK matmul and undo the scale with dk /= LOG2E
  # (exact grad w.r.t. the rounded fp8 q; one fewer q tile live).
  # False = previous behavior.
  dkv_reuse_scaled_q: bool = False
  # [experimental] q arrives already multiplied by LOG2E (the caller folds it
  # into the softmax scale before the fp8 cast, so q is rounded to fp8 once).
  # The kernel skips its own q scaling and returns dq, dk w.r.t. the
  # pre-scaled input (both divided by LOG2E). Subsumes dkv_reuse_scaled_q.
  q_prescaled_log2e: bool = False
  # Optional logits scaling factor applied to logits.
  sm_scale: float = 1.0
  # Set by _make_splash_attention when the static dkv schedule visits every q
  # block in a single contiguous run, allowing dq_reduction_steps=1 to write dq
  # directly from VMEM without HBM read-modify-write aliasing.
  dkv_q_blocks_are_contiguous: bool = False
  quant_config: SplashQuantConfig = SplashQuantConfig()

  @property
  def active_dropout_block_q(self) -> int:
    assert self.dropout_block_q is not None
    return self.dropout_block_q

  @property
  def active_dropout_block_kv(self) -> int:
    assert self.dropout_block_kv is not None
    return self.dropout_block_kv

  def __post_init__(self):
    if not 0.0 <= self.dropout_rate < 1.0:
      raise ValueError(
          f"dropout_rate must be in [0, 1), got {self.dropout_rate}."
      )
    if self.block_kv_compute is None:
      object.__setattr__(self, "block_kv_compute", self.block_kv)
    if self.block_kv_dkv_compute is None:
      object.__setattr__(self, "block_kv_dkv_compute", self.block_kv_dkv)

    if self.dq_reduction_steps not in (None, 1, 3):
      raise ValueError(
          f"Invalid dq_reduction_steps: {self.dq_reduction_steps}, only 1, 3 or"
          " None are supported."
      )
    if not self.use_fused_bwd_kernel:
      raise ValueError("Only the fused bwd kernel is supported.")
    if self.q_prescaled_log2e and not self.use_base2_exp:
      raise ValueError("q_prescaled_log2e requires use_base2_exp=True.")
    if self.q_prescaled_log2e and self.sm_scale != 1.0:
      raise ValueError(
          "q_prescaled_log2e cannot be combined with sm_scale != 1.0."
      )

    if self.dropout_rate:
      # The backward regenerates the mask rather than reloading it, so the two
      # passes have to agree on which weights were dropped. They are keyed on a
      # canonical grid of absolute coordinates instead of on their own tiles,
      # which makes agreement independent of the tiling; all that is left to
      # check is that each tile covers a whole number of canonical blocks.
      if self.dropout_block_q is None or self.dropout_block_kv is None:
        raise ValueError(
            "dropout_block_q and dropout_block_kv must be set if dropout_rate"
            " > 0."
        )
      if self.dropout_block_q <= 0:
        raise ValueError(
            f"dropout_block_q must be positive, got {self.dropout_block_q}."
        )
      if self.dropout_block_kv <= 0:
        raise ValueError(
            f"dropout_block_kv must be positive, got {self.dropout_block_kv}."
        )

      if self.block_q % self.dropout_block_q != 0:
        raise ValueError(
            f"block_q={self.block_q} must be a multiple of"
            f" dropout_block_q={self.dropout_block_q}."
        )
      if (
          self.block_q_dkv is not None
          and self.block_q_dkv % self.dropout_block_q != 0
      ):
        raise ValueError(
            f"block_q_dkv={self.block_q_dkv} must be a multiple of"
            f" dropout_block_q={self.dropout_block_q}."
        )

      assert self.block_kv_compute is not None
      if self.block_kv_compute % self.dropout_block_kv != 0:
        raise ValueError(
            f"block_kv_compute={self.block_kv_compute} must be a multiple of"
            f" dropout_block_kv={self.dropout_block_kv}."
        )
      if (
          self.block_kv_dkv_compute is not None
          and self.block_kv_dkv_compute % self.dropout_block_kv != 0
      ):
        raise ValueError(
            f"block_kv_dkv_compute={self.block_kv_dkv_compute} must be a"
            f" multiple of dropout_block_kv={self.dropout_block_kv}."
        )

    fwd_grid = _diag_grid_pair(self.qk_diag_grid)
    dkv_grid = _diag_grid_pair(self.active_qk_diag_grid_dkv)
    dkv_grid_name = (
        "qk_diag_grid" if self.qk_diag_grid_dkv is None else "qk_diag_grid_dkv"
    )
    if self.qk_diag_skip or self.sv_diag_skip:
      for name, grid in (
          ("qk_diag_grid", fwd_grid),
          (dkv_grid_name, dkv_grid),
      ):
        # 1 is allowed: no split along that dimension.
        if any(g < 1 or g & (g - 1) for g in grid):
          raise ValueError(
              f"{name} entries must each be a power of 2; got {grid}."
          )
      assert self.block_kv_compute is not None
      if any(self.block_kv_compute % g for g in fwd_grid):
        raise ValueError(
            f"qk_diag_grid {fwd_grid} must divide"
            f" block_kv_compute={self.block_kv_compute}."
        )

    if self.qk_diag_skip:
      # The skip fills mask_value / skips work exactly where kv > q, so it needs
      # the diagonal blocks to be aligned (block_q == block_kv); causality and
      # offset 0 are checked in _make_splash_attention.
      assert self.block_kv_compute is not None
      if self.block_q != self.block_kv:
        raise ValueError(
            "qk_diag_skip requires block_q == block_kv in the forward; got"
            f" {self.block_q}/{self.block_kv}."
        )
      if self.block_kv % self.block_kv_compute:
        raise ValueError(
            f"qk_diag_skip requires block_kv_compute={self.block_kv_compute}"
            f" to divide block_kv={self.block_kv}."
        )
      if self.has_backward_blocks:
        assert self.block_q_dkv is not None
        assert self.block_kv_dkv_compute is not None
        if not (
            self.block_q_dkv == self.block_kv_dkv == self.block_kv_dkv_compute
        ):
          raise ValueError(
              "qk_diag_skip requires square backward blocks "
              "(block_q_dkv == block_kv_dkv == block_kv_dkv_compute); got "
              f"{self.block_q_dkv}/{self.block_kv_dkv}/"
              f"{self.block_kv_dkv_compute}."
          )
        if (
            self.block_q_dkv % dkv_grid[0]
            or self.block_kv_dkv_compute % dkv_grid[1]
        ):
          raise ValueError(
              f"{dkv_grid_name} {dkv_grid} must divide the dkv blocks"
              f" {self.block_q_dkv}/{self.block_kv_dkv_compute}."
          )

    if self.sv_diag_skip:
      # The skip assumes the kv > q region is masked. That holds only for aligned
      # SQUARE blocks (kv-band > q-band <=> fully above the causal line, single
      # compute tile per block) — enforce it or the skip silently corrupts.
      # Causality is checked in _make_splash_attention.
      if not (self.block_q == self.block_kv == self.block_kv_compute):
        raise ValueError(
            "sv_diag_skip requires square forward blocks "
            "(block_q == block_kv == block_kv_compute); got "
            f"{self.block_q}/{self.block_kv}/{self.block_kv_compute}."
        )

  @property
  def active_qk_diag_grid_dkv(self) -> int | tuple[int, int]:
    """The dkv diagonal-skip grid: qk_diag_grid_dkv, else qk_diag_grid."""
    if self.qk_diag_grid_dkv is None:
      return self.qk_diag_grid
    return self.qk_diag_grid_dkv

  @property
  def has_backward_blocks(self) -> bool:
    backward_blocks = (
        self.block_q_dkv,
        self.block_kv_dkv,
        self.block_kv_dkv_compute,
    )
    return all(b is not None for b in backward_blocks)

  @classmethod
  def get_default(cls):
    # TODO: Select better parameters based on a heuristic.
    return SplashConfig(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        block_q_dq=128,
        block_kv_dq=128,
        fuse_reciprocal=True,
    )


to_i32 = lambda x: x.astype(jnp.int32)


def _apply_mask_and_soft_cap(
    qk: jax.Array,
    mask_value: float,
    mask_ref,
    q_sequence_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    *,
    attn_logits_soft_cap: float | None,
    k_slice: pl.Slice,
    k_offset: int | jax.Array,
    bq: int,
    k_in_lanes=True,
    mask_function=None,
    has_partial_mask: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  assert mask_ref is None or q_sequence_ref is None
  assert (q_sequence_ref is None) == (mask_function is None)

  masks = []
  if has_partial_mask:
    if mask_ref is not None:
      mask = mask_ref[:, k_slice] if k_in_lanes else mask_ref[k_slice, :]
      masks.append(mask.astype(jnp.bool_))
    elif mask_function is not None:
      # Compute the mask using the given q_sequence indices.
      # KV indices are computed on the fly. This works because we only support Q
      # sequence sharding. If we wanted to compute Q indices too, then we would
      # need to keep into account the current shard along Q sequence.

      if k_in_lanes:
        assert q_sequence_ref.shape == (bq, NUM_LANES)  # pyrefly: ignore[missing-attribute]

        k_sequence = k_offset + jax.lax.broadcasted_iota(
            jnp.int32, (bq, k_slice.size), 1
        )

        repeats, rem = divmod(k_slice.size, NUM_LANES)
        assert rem == 0
        q_sequence = jnp.tile(
            q_sequence_ref[...], (1, repeats)  # pyrefly: ignore[unsupported-operation]
        )  # [bq, k_slice.size]
      else:
        assert q_sequence_ref.shape == (NUM_SUBLANES, bq)  # pyrefly: ignore[missing-attribute]

        k_sequence = k_offset + jax.lax.broadcasted_iota(
            jnp.int32, (k_slice.size, bq), 0
        )
        q_sequence = q_sequence_ref[:1, :]  # [1, bq]  # pyrefly: ignore[unsupported-operation]
        q_sequence = jnp.broadcast_to(q_sequence, (k_slice.size, bq))

      assert q_sequence.shape == k_sequence.shape
      computed_mask = mask_function(q_sequence, k_sequence)
      if computed_mask.dtype != jnp.dtype(jnp.bool_):
        raise ValueError(
            "Mask function must return a boolean-valued array, but got:"
            f" {computed_mask.dtype}"
        )
      masks.append(computed_mask)

  if q_segment_ids_ref is not None:
    if k_in_lanes:
      kv_ids = kv_segment_ids_ref[:1, k_slice]  # [1, k_slice]
      repeats, rem = divmod(kv_ids.shape[1], NUM_LANES)
      if rem:
        raise NotImplementedError(f"block_kv must be a multiple of {NUM_LANES}")
      q_ids = jnp.tile(q_segment_ids_ref[:], (1, repeats))  # [bq, bkv]
    else:
      assert bq == q_segment_ids_ref.shape[-1]
      repeats, rem = divmod(bq, NUM_LANES)
      if rem:
        raise NotImplementedError(f"block_q must be a multiple of {NUM_LANES}")
      kv_ids = jnp.tile(
          kv_segment_ids_ref[k_slice, :], (1, repeats)
      )  # [k_slice, bq]
      q_ids = q_segment_ids_ref[:1, :]  # [1, bq]
    masks.append(q_ids == kv_ids)

  def cap_logits(logits):
    if attn_logits_soft_cap is not None:
      logits = jnp.tanh(qk / attn_logits_soft_cap)
      return logits * attn_logits_soft_cap
    else:
      return logits

  if masks:
    masks = [m.astype(jnp.bool_) for m in masks]
    mask = functools.reduce(jnp.logical_and, masks)
    qk = cap_logits(qk)
    if mask.ndim == 2 and qk.ndim == 3:
      mask = jnp.expand_dims(mask, axis=0)

    qk = jnp.where(mask, qk, mask_value)
  else:
    qk = cap_logits(qk)
  return qk


def _store_residuals(
    residuals: list[tuple[Any, jax.Array]], sublane_residuals: bool
) -> None:
  """Stores the forward's per-row softmax residuals.

  Args:
    residuals: `(ref, value)` pairs. Each value is (heads, bq, NUM_LANES), one
      value per q row broadcast over the lanes.
    sublane_residuals: If true, each ref is (heads, NUM_SUBLANES, bq) and gets
      the value transposed into rows, so the wrapper reads a 16x smaller array.
      Otherwise each ref has the value's shape.
  """
  if not (sublane_residuals and residuals):
    for ref, x in residuals:
      assert ref.shape == x.shape
      ref[...] = x.astype(ref.dtype)
    return
  # Residual r takes lanes [8r, 8r + 8) of one packed array, so a single
  # transpose serves all.
  packed = residuals[0][1]
  num_heads, bq, num_lanes = packed.shape
  assert num_lanes == NUM_LANES and bq % NUM_LANES == 0
  assert len(residuals) * NUM_SUBLANES <= NUM_LANES
  lane_group = (
      lax.div(lax.broadcasted_iota(jnp.int32, packed.shape, packed.ndim - 1), NUM_SUBLANES)
  )
  for r, (_, x) in enumerate(residuals[1:], start=1):
    packed = jnp.where(lane_group == r, x, packed)
  for head in range(num_heads):
    rows = packed[head].T
    for r, (ref, _) in enumerate(residuals):
      assert ref.shape == (num_heads, NUM_SUBLANES, bq)
      ref[head] = rows[r * NUM_SUBLANES : (r + 1) * NUM_SUBLANES].astype(
          ref.dtype
      )


def flash_attention_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    prng_key_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    sinks_ref,
    mask_ref,
    q_sequence_ref,
    max_logit_value_ref,
    q_scales_ref,
    k_scales_ref,
    v_scales_ref,
    # Outputs
    o_ref,
    logsumexp_ref,
    l_linear_ref,
    max_logits_ref,
    # Scratch
    m_scratch_ref,
    l_scratch_ref,
    o_scratch_ref,
    *,
    mask_value: float,
    q_steps: int,
    kv_steps: int,
    bq: int,
    bkv: int,
    bkv_compute: int,
    head_dim_v: int,
    num_stacked_q_heads: int,
    mask_function: MaskFunctionType | None,
    fuse_reciprocal: bool,  # config.fuse_reciprocal or not save_residuals
    config: SplashConfig,
    sublane_residuals: bool = False,
    q_block_offset: int = 0,
    total_q_steps: int | None = None,
    local_band_skip: bool = False,
):
  del mask_next_ref
  float32 = jnp.float32
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  dropout_rate = config.dropout_rate
  sm_scale = config.sm_scale
  if config.use_base2_exp:
    logits_scale = sm_scale * LOG2E
  else:
    logits_scale = sm_scale
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  # If the head_dim_v is not a multiple of the number of lanes, it will be
  # padded to that multiple with zeros.
  head_dim_v_repeats = pl.cdiv(head_dim_v, NUM_LANES)

  grid_idx = pl.program_id(1)
  h = pl.program_id(0)

  if block_mask_ref is not None:
    should_not_mask = block_mask_ref[grid_idx].astype(jnp.int32) != 1
    should_run = block_mask_ref[grid_idx].astype(jnp.int32) != 0
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
    j = active_cols_ref[grid_idx].astype(jnp.int32)
    # Dropout and local_band_skip need the q block index too; it is only
    # tracked on the dynamic grid, where `grid_idx` is a position in the sparse
    # (i, j) work list.
    use_i = dropout_rate or (local_band_skip and active_rows_ref is not None)
    i = active_rows_ref[grid_idx].astype(jnp.int32) if use_i else 0
  else:
    should_not_mask = False
    should_run = True
    j = grid_idx % kv_steps
    should_initialize = j == 0
    should_write = j == kv_steps - 1
    i = grid_idx // kv_steps

  if local_band_skip:
    diag_grid = (_lane_aligned_split(_LOCAL_BAND_GRID, bkv_compute),) * 2
  else:
    diag_grid = _diag_grid_pair(config.qk_diag_grid)

  max_logit_estimate = config.max_logit_const  # potentially None
  if max_logit_value_ref is not None:  # already ensures max_logit_const is None
    assert num_stacked_q_heads == 1
    max_logit_estimate = max_logit_value_ref[0, h]

  if config.use_base2_exp and max_logit_estimate is not None:
    max_logit_estimate *= LOG2E

  @pl.when(should_initialize)
  def init():
    o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)

    sink = None
    if sinks_ref is not None:
      sink = sinks_ref[0, h].astype(m_scratch_ref.dtype)
      if config.use_base2_exp:
        sink *= LOG2E

    if sinks_ref is None and max_logit_estimate is None:
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, mask_value)
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif sinks_ref is None and max_logit_estimate is not None:
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, max_logit_estimate)
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif sinks_ref is not None and max_logit_estimate is None:
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, sink)  # pyrefly: ignore[bad-argument-type]
      l_scratch_ref[...] = jnp.ones_like(l_scratch_ref)
    else:  # sinks_ref is not None and max_logit_estimate is not None
      exp = jnp.exp2 if config.use_base2_exp else jnp.exp
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, max_logit_estimate)  # pyrefly: ignore[bad-argument-type]
      l_scratch_ref[...] = exp(
          sink - jnp.full_like(l_scratch_ref, max_logit_estimate)  # pyrefly: ignore[bad-argument-type, unsupported-operation]
      )

  def qk_matmul(q_flat, k, qk_dims, *, diag, edge=False):
    """Returns q_flat @ k.T in f32.

    On a diagonal tile (see `body`), rows [0, bkv_compute) of `q_flat` are the
    causal triangle: only the sub-tiles of the qk_diag_grid sub-grid on or
    below the diagonal are computed; the rest are filled with mask_value, which
    the mask would write there anyway. Rows below the triangle see the whole
    tile. On a band edge tile, the last bkv_compute rows are the mirrored
    triangle (sub-tiles below the diagonal are filled) and the rows above it
    see the whole tile.

    Args:
      q_flat: The (scaled) queries, (rows, head_dim_qk).
      k: The keys of the compute tile, in `config.k_layout`.
      qk_dims: Dimension numbers of the q @ k.T dot.
      diag: Whether this is a diagonal tile of `body`.
      edge: Whether this is a band edge tile of `body` (`q_end` set).
    """
    if not (diag or edge):
      return lax.dot_general(q_flat, k, qk_dims, preferred_element_type=float32)
    gq, gk = diag_grid
    sq, sk = bkv_compute // gq, bkv_compute // gk
    if config.k_layout == HEAD_DIM_MINOR:
      k_parts = [k[t * sk : (t + 1) * sk, :] for t in range(gk)]
    else:
      k_parts = [k[:, t * sk : (t + 1) * sk] for t in range(gk)]
    t0 = q_flat.shape[0] - bkv_compute if edge else 0  # First triangle row.
    qk_rows = []
    if t0:  # Rows above the edge triangle.
      qk_rows.append(
          lax.dot_general(
              q_flat[:t0, :], k, qk_dims, preferred_element_type=float32
          )
      )
    for qi in range(gq):
      q_part = q_flat[t0 + qi * sq : t0 + (qi + 1) * sq, :]
      cols = []
      for kj in range(gk):
        skip = _below_diag if edge else _above_diag
        if skip(qi, sq, kj, sk):
          cols.append(jnp.full((sq, sk), mask_value, dtype=float32))
        else:
          cols.append(
              lax.dot_general(
                  q_part, k_parts[kj], qk_dims, preferred_element_type=float32
              )
          )
      qk_rows.append(jnp.concatenate(cols, axis=1))
    if not edge and q_flat.shape[0] > bkv_compute:  # Rows below the triangle.
      qk_rows.append(
          lax.dot_general(
              q_flat[bkv_compute:, :],
              k,
              qk_dims,
              preferred_element_type=float32,
          )
      )
    return jnp.concatenate(qk_rows, axis=0)

  def sv_matmul(s_flat, v, sv_dims, *, has_partial_mask, diag, edge=False):
    """Returns s_flat @ v in f32, skipping the part of s that is exactly 0.

    Args:
      s_flat: The softmax numerators, (rows, bkv_compute).
      v: The values of the compute tile, in `config.v_layout`.
      sv_dims: Dimension numbers of the s @ v dot.
      has_partial_mask: Whether the block is partially masked.
      diag: Whether this is a diagonal tile of `body`.
      edge: Whether this is a band edge tile of `body` (`q_end` set).
    """
    gq, gk = diag_grid
    if diag or edge:
      # Each row band of the triangle only multiplies the kv prefix (diag) or
      # suffix (edge) it can see (the rest of its s is exactly 0). One dot per
      # band, not a sum of per-sub-tile dots, keeps the f32 accumulation
      # identical to the dense matmul. Bands are at least 256 rows: on TPU7x an
      # M=128 dot rounds differently from the dense one (o off by 1 bf16 ulp).
      sv_bands = 1  # Largest power of 2 <= gq that keeps bands >= 256 rows.
      while sv_bands * 2 <= gq and bkv_compute // (sv_bands * 2) >= 256:
        sv_bands *= 2
      band = bkv_compute // sv_bands
      t0 = s_flat.shape[0] - bkv_compute if edge else 0  # First triangle row.
      o_rows = []
      if t0:  # Rows above the edge triangle.
        o_rows.append(
            lax.dot_general(
                s_flat[:t0, :], v, sv_dims, preferred_element_type=float32
            )
        )
      for b in range(sv_bands):
        if edge:
          kv = slice(b * band, bkv_compute)
        else:
          kv = slice(0, (b + 1) * band)
        if config.v_layout == HEAD_DIM_MINOR:
          v_part = v[kv, :]
        else:
          v_part = v[:, kv]
        o_rows.append(
            lax.dot_general(
                s_flat[t0 + b * band : t0 + (b + 1) * band, kv],
                v_part,
                sv_dims,
                preferred_element_type=float32,
            )
        )
      if not edge and s_flat.shape[0] > bkv_compute:  # Below the triangle.
        o_rows.append(
            lax.dot_general(
                s_flat[bkv_compute:, :],
                v,
                sv_dims,
                preferred_element_type=float32,
            )
        )
      return jnp.concatenate(o_rows, axis=0)
    if (
        config.sv_diag_skip
        and has_partial_mask
        and num_stacked_q_heads == 1
        and config.v_layout == HEAD_DIM_MINOR
        and bq % gq == 0
        and bkv_compute % gk == 0
    ):
      # sv_diag_skip: skip the sub-tiles of the qk_diag_grid sub-grid that lie
      # entirely above the diagonal of the (square) diagonal block.
      sq = bq // gq
      sk = bkv_compute // gk
      v_parts = [v[t * sk : (t + 1) * sk, :] for t in range(gk)]
      o_rows = []
      for qi in range(gq):
        o_row = None
        for kj in range(gk):
          if _above_diag(qi, sq, kj, sk):
            continue
          part = lax.dot_general(
              s_flat[qi * sq : (qi + 1) * sq, kj * sk : (kj + 1) * sk],
              v_parts[kj],
              sv_dims,
              preferred_element_type=float32,
          )
          o_row = part if o_row is None else o_row + part
        o_rows.append(o_row)
      return jnp.concatenate(o_rows, axis=0)
    return lax.dot_general(s_flat, v, sv_dims, preferred_element_type=float32)

  def body(
      kv_compute_index,
      _,
      has_partial_mask=False,
      diag=False,
      band: tuple[int, int, int] | None = None,
      q_end: int | None = None,
  ):
    """Runs the online softmax update for one compute tile of the kv block.

    Args:
      kv_compute_index: Index of the compute tile within the kv block; a static
        int when `diag` or `band` is set.
      _: Unused loop carry.
      has_partial_mask: Whether the block is partially masked.
      diag: `qk_diag_skip` on an aligned causal diagonal block (bq == bkv,
        offset 0). The tile covers kv [r0, r0 + bkv_compute) of the block with
        r0 = kv_compute_index * bkv_compute, so q rows [0, r0) see none of it:
        their m and l stay unchanged and their o gets nothing added, exactly
        what the online softmax would do with an all-masked row (alpha = 1, s =
        0). Only rows [r0, bq) are processed, and `qk_matmul` and `sv_matmul`
        skip the sub-tiles above the diagonal.
      band: `(q0, q1, kv_end)` for `diag_band_skip` on an aligned square causal
        diagonal block (`bq == bkv == bkv_compute`), running q rows `[q0, q1)`
        against only the visible kv prefix `[0, kv_end)`.
      q_end: If set (a static int), only q rows [0, q_end) are processed; the
        rest see none of the tile (local_band_skip's edge block). Row r' of the
        last bkv_compute rows sees only tile columns >= r' + bq - left_window >=
        r', so `qk_matmul` and `sv_matmul` skip the sub-tiles below that
        triangle's diagonal.
    """
    if band is not None:
      r0, r1, nk = band
      k0 = 0
    else:
      r0 = kv_compute_index * bkv_compute if diag else 0
      r1 = bq if q_end is None else q_end
      k0 = kv_compute_index * bkv_compute
      nk = bkv_compute
    nq = r1 - r0
    sliced_q = diag or band is not None or q_end is not None
    # Index of the processed rows [r0, r1) in the (heads, bq, ...) refs.
    rows = (slice(None), slice(r0, r1), slice(None)) if sliced_q else ...
    row_view = (
        lambda ref: ref.at[r0:r1] if sliced_q and ref is not None else ref
    )
    slice_k = pl.ds(k0, nk)
    m_prev, l_prev = m_scratch_ref[rows], l_scratch_ref[rows]
    assert m_prev.shape == (num_stacked_q_heads, nq, NUM_LANES)
    assert l_prev.shape == (num_stacked_q_heads, nq, NUM_LANES)

    if config.q_layout == HEAD_DIM_MINOR:
      q = q_ref[rows]
    else:
      q = (
          q_ref[(slice(None), slice(None), slice(r0, r1)) if sliced_q else ...]
          .mT
      )
    if (
        config.use_base2_exp
        and not config.q_prescaled_log2e
        and q_scales_ref is None
        and not _is_fp8(q)
        and sm_scale == 1.0
    ):
      q *= LOG2E

    head_dim_qk = q.shape[-1]
    # Collapse the head and sequence dimensions for a larger matmul.
    q_flat = q.reshape((num_stacked_q_heads * nq, head_dim_qk))

    if config.k_layout == HEAD_DIM_MINOR:
      k = k_ref[slice_k, :]
      qk_dims = NT_DIM_NUMBERS
    else:
      k = k_ref[:, slice_k]
      qk_dims = NN_DIM_NUMBERS

    edge = q_end is not None
    qk_flat = qk_matmul(q_flat, k, qk_dims, diag=diag, edge=edge)
    qk = qk_flat.reshape((num_stacked_q_heads, nq, nk))
    if q_scales_ref is not None:
      qk *= jnp.tile(q_scales_ref[rows], (1, 1, nk // NUM_LANES))
    if k_scales_ref is not None:
      qk *= k_scales_ref[:1, slice_k]
    if sm_scale != 1.0:
      qk = qk * logits_scale

    qk = _apply_mask_and_soft_cap(
        qk,
        mask_value,
        row_view(mask_ref),
        row_view(q_sequence_ref),
        row_view(q_segment_ids_ref),
        kv_segment_ids_ref,
        attn_logits_soft_cap=attn_logits_soft_cap,
        k_slice=slice_k,
        k_offset=j * bkv + k0,
        bq=nq,
        mask_function=mask_function,
        has_partial_mask=has_partial_mask,
    )

    if max_logit_estimate is None:
      m_curr = qk.max(axis=-1)[..., None]  # pyrefly: ignore[missing-attribute]
      assert m_curr.shape == (num_stacked_q_heads, nq, 1)
      m_next = jnp.maximum(m_prev, m_curr)
      assert m_next.shape == (num_stacked_q_heads, nq, NUM_LANES)
    else:
      m_next = None

    bkv_repeats, rem = divmod(nk, NUM_LANES)
    if rem != 0:
      raise NotImplementedError(f"{nk=} should be a multiple of {NUM_LANES}")

    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    if max_logit_estimate is None:
      s_curr = exp(qk - jnp.tile(m_next, (1, 1, bkv_repeats)))  # pyrefly: ignore[bad-argument-type, unsupported-operation]
    else:
      s_curr = exp(qk - max_logit_estimate)  # pyrefly: ignore[unsupported-operation]
    assert s_curr.shape == (num_stacked_q_heads, nq, nk)

    l_curr = jax.lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0, 1))
    assert l_curr.shape == (num_stacked_q_heads, nq, NUM_LANES)

    if max_logit_estimate is None:
      alpha = exp(m_prev - m_next)
      l_next = l_curr + alpha * l_prev
      m_scratch_ref[rows], l_scratch_ref[rows] = m_next, l_next
    else:
      alpha = None
      l_scratch_ref[rows] = l_curr + l_prev

    # Dropout is applied *after* the running softmax denominator has been
    # accumulated from the undropped weights, so it does not renormalize over
    # the survivors: only the numerator (the s @ v product) sees the mask.
    if dropout_rate:
      global_kv_block_idx = j * (bkv // bkv_compute) + kv_compute_index
      canonical_q = config.active_dropout_block_q
      canonical_kv = config.active_dropout_block_kv
      n_q_blocks = (q_steps if total_q_steps is None else total_q_steps) * (
          bq // canonical_q
      )
      n_kv_blocks = kv_steps * (bkv // canonical_kv)
      # One mask per stacked head, assembled into the (heads, bq, bkv) tile:
      # writing them in with `.at[head].set` would lower to a scatter, which
      # Mosaic does not implement. Built with an explicit loop rather than a
      # comprehension: `i` is also a comprehension target above, and an inlined
      # comprehension (PEP 709) that reads it would bind the shadowed local.
      head_masks = []
      for head in range(num_stacked_q_heads):
        head_mask = _dropout_mask_tile(
            prng_key_ref,
            head_idx=h * num_stacked_q_heads + head,
            q_block_idx=q_block_offset + i,
            kv_block_idx=global_kv_block_idx,
            q_block_size=bq,
            kv_block_size=bkv_compute,
            canonical_q=canonical_q,
            canonical_kv=canonical_kv,
            dropout_rate=dropout_rate,
            n_q_blocks=n_q_blocks,
            n_kv_blocks=n_kv_blocks,
        )
        head_masks.append(head_mask[r0:r1, :nk] if sliced_q else head_mask)
      dropout_scale = jnp.stack(head_masks, axis=0)
      s_curr = s_curr * dropout_scale

    s_curr_flat = s_curr.reshape((num_stacked_q_heads * nq, nk))

    if config.v_layout == HEAD_DIM_MINOR:
      v = v_ref[slice_k, :]
      sv_dims = NN_DIM_NUMBERS
    else:
      v = v_ref[:, slice_k]
      sv_dims = NT_DIM_NUMBERS

    p_flat, p_scales = base.apply_quantization(
        s_curr_flat,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=config.quant_config.p_fwd,
        contract_axis=-1,
    )
    o_curr_flat = sv_matmul(
        p_flat,
        v,
        sv_dims,
        has_partial_mask=has_partial_mask and band is None,
        diag=diag,
        edge=edge,
    )
    if p_scales is not None:
      o_curr_flat *= p_scales
    o_curr = o_curr_flat.reshape((num_stacked_q_heads, nq, head_dim_v))
    if v_scales_ref is not None:
      o_curr *= v_scales_ref[:1, :]

    if max_logit_estimate is None:
      alpha_o = jnp.tile(alpha, (1, 1, head_dim_v_repeats))  # pyrefly: ignore[bad-argument-type]
      alpha_o = alpha_o[..., : o_scratch_ref.shape[-1]]
      o_scratch_ref[rows] = alpha_o * o_scratch_ref[rows] + o_curr
    else:
      o_scratch_ref[rows] = o_scratch_ref[rows] + o_curr

  assert bkv % bkv_compute == 0
  num_iters = (
      k_ref.shape[0 if config.k_layout == HEAD_DIM_MINOR else 1] // bkv_compute
  )
  # The diagonal path may only run on diagonal blocks, so the partial blocks
  # must be known: that needs the block mask (without it every block is
  # "partial").
  use_diag = (
      config.qk_diag_skip
      and block_mask_ref is not None
      and num_stacked_q_heads == 1
      and bq == bkv
  )
  gq, gk = _diag_grid_pair(config.qk_diag_grid)
  use_diag_band = (
      use_diag
      and config.diag_band_skip
      and not dropout_rate
      and bq == bkv_compute
      and gq == gk
      and bq % gq == 0
      and (bq // gq) % NUM_LANES == 0
  )
  # The partial blocks of an aligned causal sliding window are the diagonal
  # block (i == j), which is exactly causal, and the block before it, whose
  # compute tile c is seen only by q rows [0, (c + 1) * bkv_compute).
  use_band = (
      local_band_skip
      and active_rows_ref is not None
      and block_mask_ref is not None
      and num_stacked_q_heads == 1
      and bq == bkv
      and not dropout_rate
  )

  @pl.when(jnp.logical_and(should_not_mask, should_run))
  def _():
    lax.fori_loop(0, num_iters, body, None, unroll=True)

  @pl.when(jnp.logical_and(jnp.logical_not(should_not_mask), should_run))
  def _():
    if use_diag_band:
      sq = bq // gq
      for qi in range(gq):
        body(
            0,
            None,
            has_partial_mask=True,
            band=(qi * sq, (qi + 1) * sq, (qi + 1) * sq),
        )
    elif use_diag:
      for c in range(num_iters):  # Static c: the diagonal path slices by it.
        body(c, None, has_partial_mask=True, diag=True)
    elif use_band:
      q_i = i + q_block_offset if q_block_offset else i

      @pl.when(q_i == j)
      def _():
        for c in range(num_iters):
          body(c, None, has_partial_mask=True, diag=True)

      @pl.when(q_i != j)
      def _():
        for c in range(num_iters):
          q_end = (c + 1) * bkv_compute
          body(c, None, has_partial_mask=True, q_end=q_end)

    else:
      lax.fori_loop(
          0, num_iters, partial(body, has_partial_mask=True), None, unroll=True
      )

  @pl.when(should_write)
  def end():
    l = l_scratch_ref[...]
    m = m_scratch_ref[...]
    if fuse_reciprocal:  # allows fusing reciprocal out of the kernel
      l_inv = jnp.tile(
          jnp.where(l == 0.0, 0.0, 1.0 / l), (1, 1, head_dim_v_repeats)
      )
      l_inv = l_inv[..., : o_scratch_ref.shape[-1]]
      o_ref[...] = (o_scratch_ref[...] * l_inv).astype(o_ref.dtype)
    else:
      o_ref[...] = o_scratch_ref[...].astype(o_ref.dtype)
    residuals = []
    if logsumexp_ref is not None:
      log = jnp.log2 if config.use_base2_exp else jnp.log
      residuals.append((logsumexp_ref, m + log(l)))
    if l_linear_ref is not None:
      residuals.append((l_linear_ref, l))
    if max_logits_ref is not None:
      residuals.append((max_logits_ref, m))
    _store_residuals(residuals, sublane_residuals)


def _div(dividend: int, divisor: int):
  if divisor == 1:
    return dividend

  return lax.div(dividend, divisor)


def _bytes(x: jax.Array | jax.ShapeDtypeStruct | None) -> int:
  if x is None:
    return 0

  if jnp.issubdtype(x.dtype, jnp.floating):
    info = jnp.finfo
  elif jnp.issubdtype(x.dtype, jnp.integer):
    info = jnp.iinfo
  else:
    raise ValueError(f"Unsupported dtype: {x.dtype}")
  return math.ceil(math.prod(x.shape) * info(x.dtype).bits / 8)


_SEGMENT_BITMASK_WORDS = 8
_SEGMENT_BITMASK_BUCKETS = _SEGMENT_BITMASK_WORDS * 32
# Fits within XLA's callee share (~0.6) of 1 MiB TPU SMEM with headroom for
# auxiliary SMEM operands (e.g., sinks) and compiler scratch.
_MAX_SCALAR_PREFETCH_BYTES = 576 * 1024


def _segment_block_bitmask(
    segs: jax.Array, valid: jax.Array | None = None
) -> jax.Array:
  """Returns a `[..., num_blocks, 8]` uint32 modulo-256 bitmask per block."""
  buckets = segs.astype(jnp.int32) & (_SEGMENT_BITMASK_BUCKETS - 1)
  words = buckets >> 5
  bits = jnp.left_shift(jnp.uint32(1), (buckets & 31).astype(jnp.uint32))
  word_eq = words[..., None] == jnp.arange(
      _SEGMENT_BITMASK_WORDS, dtype=jnp.int32
  )
  if valid is not None:
    word_eq = word_eq & valid[..., None]
  return jnp.bitwise_or.reduce(
      jnp.where(word_eq, bits[..., None], jnp.uint32(0)), axis=-2
  )


def _segment_class_stats(
    segs: jax.Array, valid: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns `(min, max, bitmask)` per block restricted to `valid` entries."""
  info = jnp.iinfo(segs.dtype)
  hi_fill = jnp.asarray(info.max, dtype=segs.dtype)
  lo_fill = jnp.asarray(info.min, dtype=segs.dtype)
  lo = jnp.min(jnp.where(valid, segs, hi_fill), axis=-1)
  hi = jnp.max(jnp.where(valid, segs, lo_fill), axis=-1)
  return lo, hi, _segment_block_bitmask(segs, valid)


def _onehot_lookup_words(table: jax.Array, idx: jax.Array) -> jax.Array:
  """Indexes `table` along axis `-2` via bitwise-OR to avoid XLA gathers."""
  onehot = idx[..., None] == jnp.arange(table.shape[-2], dtype=idx.dtype)
  return jnp.bitwise_or.reduce(
      jnp.where(onehot[..., None], table, jnp.uint32(0)), axis=-2
  )


def _onehot_lookup_bool(table: jax.Array, idx: jax.Array) -> jax.Array:
  """Indexes a boolean `table` along axis `-1` without an XLA gather."""
  onehot = idx[..., None] == jnp.arange(table.shape[-1], dtype=idx.dtype)
  return jnp.any(onehot & table, axis=-1)


def _segment_block_overlap(
    segment_ids: base.SegmentIds,
    q_idx: jax.Array | None = None,
    kv_idx: jax.Array | None = None,
    *,
    q_blocks: int,
    kv_blocks: int,
    bq: int,
    bkv: int,
) -> jax.Array:
  """Returns whether each `(q_idx, kv_idx)` tile can share any segment id.

  Conservative: partitions ids into positive (`> 0`), zero (`== 0`), and
  negative (`< 0`) classes, intersecting each non-zero class's `[min, max]`
  interval and modulo-256 bitmask without assuming sorted ids. Separating sign
  classes prevents dense unique negative padding (e.g. `-(pos + 1)`) from
  saturating the positive-id bitmask on unaligned boundary blocks. Reduction
  over any `vmap` batch dimension keeps `MaskInfo` unbatched so `pallas_call`
  batch fusion stays intact.

  Args:
    segment_ids: Unbatched q / kv segment ids.
    q_idx: Optional integer array of q block indices. When both `q_idx` and
      `kv_idx` are None, returns the dense `[q_blocks, kv_blocks]` overlap grid.
    kv_idx: Optional integer array of kv block indices, broadcastable against
      `q_idx`.
    q_blocks: Number of q blocks, `q_seq_len // bq`.
    kv_blocks: Number of kv blocks, `kv_seq_len // bkv`.
    bq: q block size.
    bkv: kv block size.

  Returns:
    A boolean array of shape `(q_blocks, kv_blocks)` when `q_idx` and `kv_idx`
    are None, or the broadcast shape of `q_idx` and `kv_idx`.
  """
  q_segs = segment_ids.q.reshape(q_blocks, bq)  # pyrefly: ignore[missing-attribute]
  kv_segs = segment_ids.kv.reshape(kv_blocks, bkv)  # pyrefly: ignore[missing-attribute]

  def _class_overlap(
      q_stats: tuple[jax.Array, jax.Array, jax.Array],
      kv_stats: tuple[jax.Array, jax.Array, jax.Array],
  ) -> jax.Array:
    q_lo, q_hi, q_masks = q_stats
    kv_lo, kv_hi, kv_masks = kv_stats
    if q_idx is None and kv_idx is None:
      interval_overlap = (q_hi[:, None] >= kv_lo[None, :]) & (
          kv_hi[None, :] >= q_lo[:, None]
      )
      bitmask_overlap = jnp.any(
          (q_masks[:, None, :] & kv_masks[None, :, :]) != 0, axis=-1
      )
    else:
      assert q_idx is not None and kv_idx is not None
      q_lo = _onehot_lookup(q_lo, q_idx)
      q_hi = _onehot_lookup(q_hi, q_idx)
      kv_lo = _onehot_lookup(kv_lo, kv_idx)
      kv_hi = _onehot_lookup(kv_hi, kv_idx)
      q_masks = _onehot_lookup_words(q_masks, q_idx)
      kv_masks = _onehot_lookup_words(kv_masks, kv_idx)
      interval_overlap = (q_hi >= kv_lo) & (kv_hi >= q_lo)
      bitmask_overlap = jnp.any((q_masks & kv_masks) != 0, axis=-1)
    return interval_overlap & bitmask_overlap

  pos_overlap = _class_overlap(
      _segment_class_stats(q_segs, q_segs > 0),
      _segment_class_stats(kv_segs, kv_segs > 0),
  )
  neg_overlap = _class_overlap(
      _segment_class_stats(q_segs, q_segs < 0),
      _segment_class_stats(kv_segs, kv_segs < 0),
  )
  q_has_zero = jnp.any(q_segs == 0, axis=-1)
  kv_has_zero = jnp.any(kv_segs == 0, axis=-1)
  if q_idx is None and kv_idx is None:
    zero_overlap = q_has_zero[:, None] & kv_has_zero[None, :]
  else:
    assert q_idx is not None and kv_idx is not None
    zero_overlap = _onehot_lookup_bool(
        q_has_zero, q_idx
    ) & _onehot_lookup_bool(kv_has_zero, kv_idx)
  return _unvmap_any_p.bind(pos_overlap | zero_overlap | neg_overlap)


def _onehot_lookup(table: jax.Array, idx: jax.Array) -> jax.Array:
  """Returns `table[idx]` for in-range `idx` without emitting an XLA gather.

  On TPU7x, XLA offloads large gathers to SparseCore, whose lowering fails for
  the schedule-sized index arrays used here (T >= 16K). A one-hot select-reduce
  over the last axis is the same `O(len(idx) * len(table))` shape as `row_eq`
  below and fuses into a single elementwise-plus-reduce.

  Args:
    table: `[n]` array (may carry a leading `vmap` batch dim).
    idx: Integer array with values in `[0, n)`.

  Returns:
    An array of `idx.shape` with `table`'s dtype.
  """
  onehot = idx[..., None] == jnp.arange(table.shape[-1], dtype=idx.dtype)
  return jnp.sum(jnp.where(onehot, table, jnp.zeros_like(table)), axis=-1)


def _refine_mask_info_with_segments(
    mask_info: MaskInfo,
    segment_ids: base.SegmentIds,
    *,
    q_blocks: int,
    kv_blocks: int,
    bq: int,
    bkv: int,
    is_dkv: bool,
    keep_empty_rows: bool = False,
) -> tuple[
    MaskInfo,
    jax.Array | np.ndarray | None,
    jax.Array | np.ndarray | None,
]:
  """Prunes `mask_info` tiles whose q and kv `segment_ids` are disjoint."""
  num_rows, num_cols = (
      (kv_blocks, q_blocks) if is_dkv else (q_blocks, kv_blocks)
  )
  if mask_info.active_rows is None:
    m_size = num_rows * num_cols
    idx = jnp.arange(m_size, dtype=jnp.int32)
    rows_c, cols_c = jnp.unravel_index(idx, (num_rows, num_cols))
    block_mask = (
        jnp.full((m_size,), 2, dtype=jnp.int8)
        if mask_info.block_mask is None
        else jnp.asarray(mask_info.block_mask).reshape(m_size)
    )
    valid_static = block_mask > 0
    seg_grid = _segment_block_overlap(
        segment_ids,
        q_blocks=q_blocks,
        kv_blocks=kv_blocks,
        bq=bq,
        bkv=bkv,
    )
    seg_any = (seg_grid.T if is_dkv else seg_grid).reshape(m_size)
    active = valid_static & seg_any
    row_has_active = jnp.any(active.reshape(num_rows, num_cols), axis=1)
    row_has_active_per_tile = jnp.broadcast_to(
        row_has_active[:, None], (num_rows, num_cols)
    ).reshape(m_size)
    row_eq = None
    is_first_in_row = (idx % num_cols) == 0
    keep_empty = jnp.asarray(keep_empty_rows)
  else:
    rows = jnp.asarray(mask_info.active_rows, dtype=jnp.int32)
    cols = jnp.asarray(mask_info.active_cols, dtype=jnp.int32)
    m_size = rows.size
    if m_size == 0:
      empty_bounds = jnp.zeros((0,), dtype=jnp.int32)
      return (
          mask_info._replace(
              num_active_blocks=jnp.zeros((1,), dtype=jnp.int32)
          ),
          empty_bounds,
          empty_bounds,
      )
    num_active = jnp.asarray(mask_info.num_active_blocks, dtype=jnp.int32)
    block_mask = (
        jnp.full((m_size,), 2, dtype=jnp.int8)
        if mask_info.block_mask is None
        else jnp.asarray(mask_info.block_mask).reshape(m_size)
    )
    idx = jnp.arange(m_size, dtype=jnp.int32)
    in_schedule = idx < num_active[0]
    valid_static = (block_mask > 0) & in_schedule
    rows_c = jnp.clip(rows, 0, num_rows - 1)
    cols_c = jnp.clip(cols, 0, num_cols - 1)
    seg_any = _segment_block_overlap(
        segment_ids,
        cols_c if is_dkv else rows_c,
        rows_c if is_dkv else cols_c,
        q_blocks=q_blocks,
        kv_blocks=kv_blocks,
        bq=bq,
        bkv=bkv,
    )
    active = valid_static & seg_any
    # Per-tile row lookups use `row_eq` and compaction uses `lax.sort` so no XLA
    # gather is emitted (see `_onehot_lookup`).
    row_eq = in_schedule[:, None] & (
        rows_c[:, None] == jnp.arange(num_rows, dtype=jnp.int32)[None, :]
    )
    row_has_active = jnp.any(row_eq & active[:, None], axis=0)
    first_in_row = jnp.argmax(row_eq, axis=0).astype(jnp.int32)
    row_has_active_per_tile = jnp.any(row_eq & row_has_active[None, :], axis=1)
    is_first_in_row = in_schedule & (
        idx == jnp.sum(jnp.where(row_eq, first_in_row[None, :], 0), axis=1)
    )
    keep_empty = jnp.asarray(keep_empty_rows) & jnp.all(jnp.any(row_eq, axis=0))

  # Forward keeps >= 1 step per output row so `bounds_start`/`bounds_end`
  # zero-initialize and write every row (plus `keep_empty` when `sinks` or
  # `save_residuals` are set). dKV omits empty KV rows and pads non-empty
  # schedules with `num_rows >= 3` to >= 3 distinct KV rows for `alias_dkv`'s
  # 2-deep DMA pipeline. Lookups avoid XLA gather.
  if is_dkv:
    if num_rows >= 3:
      row_present = (
          jnp.ones((num_rows,), dtype=bool)
          if row_eq is None
          else jnp.any(row_eq, axis=0)
      )
      num_active_rows = jnp.sum(row_has_active)
      need_pad = jnp.maximum(0, 3 - num_active_rows)
      pad_candidate = row_present & (~row_has_active)
      empty_rank = jnp.cumsum(pad_candidate) - 1
      row_needs_pad = (
          pad_candidate & (num_active_rows > 0) & (empty_rank < need_pad)
      )
      if row_eq is None:
        row_needs_pad_per_tile = jnp.broadcast_to(
            row_needs_pad[:, None], (num_rows, num_cols)
        ).reshape(m_size)
      else:
        row_needs_pad_per_tile = jnp.any(
            row_eq & row_needs_pad[None, :], axis=1
        )
      keep = active | (row_needs_pad_per_tile & is_first_in_row)
    else:
      keep = active
  else:
    keep = active | (
        (keep_empty | jnp.any(active))
        & ~row_has_active_per_tile
        & is_first_in_row
    )

  block_mask = jnp.where(active, block_mask, 0).astype(block_mask.dtype)
  mask_next = (
      None
      if mask_info.mask_next is None
      else jnp.asarray(mask_info.mask_next).reshape(m_size)
  )

  # A stable sort on `~keep` moves kept tiles to the front in schedule order.
  new_num_active = jnp.sum(keep.astype(jnp.int32), keepdims=True)
  payload = (rows_c, cols_c, block_mask) + (
      () if mask_next is None else (mask_next,)
  )
  _, *payload = lax.sort(
      ((~keep).astype(jnp.int32), *payload), num_keys=1, is_stable=True
  )
  is_active_slot = idx < new_num_active[0]
  rows_s, cols_s, block_mask, *mask_next_s = [
      jnp.where(is_active_slot, x, 0).astype(x.dtype) for x in payload
  ]
  bounds_start, bounds_end = mask_info_lib.find_bounds(
      jnp.where(is_active_slot, payload[0], -1)
  )
  row_dtype = (
      (jnp.int16 if num_rows <= np.iinfo(np.int16).max else jnp.int32)
      if mask_info.active_rows is None
      else mask_info.active_rows.dtype
  )
  col_dtype = (
      (jnp.int16 if num_cols <= np.iinfo(np.int16).max else jnp.int32)
      if mask_info.active_cols is None
      else mask_info.active_cols.dtype
  )
  return (
      mask_info._replace(
          active_rows=rows_s.astype(row_dtype),
          active_cols=cols_s.astype(col_dtype),
          block_mask=block_mask,
          mask_next=mask_next_s[0] if mask_next_s else None,
          num_active_blocks=new_num_active,
      ),
      bounds_start,
      bounds_end,
  )


def _refined_entry_bytes(
    mask_info: MaskInfo, num_rows: int, num_cols: int
) -> int:
  """Returns scalar-prefetch bytes per schedule entry after refinement."""
  row_bytes = 2 if num_rows <= np.iinfo(np.int16).max else 4
  col_bytes = 2 if num_cols <= np.iinfo(np.int16).max else 4
  next_bytes = (
      0 if mask_info.mask_next is None else mask_info.mask_next.dtype.itemsize
  )
  block_mask_bytes = (
      1 if mask_info.block_mask is None else mask_info.block_mask.dtype.itemsize
  )
  bounds_bytes = 4 + 4  # bounds_start + bounds_end (int32)
  return row_bytes + col_bytes + next_bytes + bounds_bytes + block_mask_bytes


def _q_blocks_per_chunk(
    mask_info: MaskInfo,
    q_blocks: int,
    kv_blocks: int,
    *,
    is_dkv: bool,
    max_bytes: int | None = None,
) -> int:
  """Returns max q blocks per call whose refined schedule fits in SMEM."""
  if max_bytes is None:
    max_bytes = _MAX_SCALAR_PREFETCH_BYTES
  if mask_info.active_rows is not None or q_blocks <= 1 or kv_blocks <= 0:
    return q_blocks
  num_rows, num_cols = (
      (kv_blocks, q_blocks) if is_dkv else (q_blocks, kv_blocks)
  )
  entry_bytes = _refined_entry_bytes(mask_info, num_rows, num_cols)
  return max(1, min(q_blocks, max_bytes // (kv_blocks * entry_bytes)))


def _slice_dense_mask_info_q(
    mask_info: MaskInfo,
    qb0: int,
    qb1: int,
    q_blocks: int,
    kv_blocks: int,
    bq: int,
    *,
    is_dkv: bool,
) -> MaskInfo:
  """Slices dense `mask_info` arrays to q block range `[qb0, qb1)`."""
  assert mask_info.active_rows is None

  def _slice_grid(
      arr: jax.Array | np.ndarray | None,
  ) -> jax.Array | np.ndarray | None:
    if arr is None:
      return None
    if is_dkv:
      return arr.reshape(kv_blocks, q_blocks)[:, qb0:qb1].reshape(-1)
    return arr.reshape(q_blocks, kv_blocks)[qb0:qb1, :].reshape(-1)

  q_seq = (
      None
      if mask_info.q_sequence is None
      else mask_info.q_sequence[qb0 * bq : qb1 * bq]
  )
  return mask_info._replace(
      block_mask=_slice_grid(mask_info.block_mask),
      mask_next=_slice_grid(mask_info.mask_next),
      q_sequence=q_seq,
  )


def _splash_attention_forward(
    mask_info: MaskInfo,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    save_residuals: bool,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    max_logit_value: jax.Array | None = None,
    prng_key: jax.Array | None = None,
    q_scales: jax.Array | None = None,
    k_scales: jax.Array | None = None,
    v_scales: jax.Array | None = None,
    local_band_skip: bool = False,
) -> base.SplashCustomReturnType:
  num_q_heads, q_seq_len, head_dim_qk = q.shape
  bq, bkv = config.block_q, config.block_kv
  bkv_compute = config.block_kv_compute
  num_stacked_q_heads = config.num_stacked_q_heads
  prng_key = _check_dropout_args(config, prng_key)
  if (
      (_is_fp8(q) or q_scales is not None)
      and config.use_base2_exp
      and not config.q_prescaled_log2e
  ):
    raise ValueError(
        "FP8 `q` (or `q_scales`) with use_base2_exp=True requires"
        " q_prescaled_log2e=True (apply_log2e_scaling=True in"
        " apply_quantization)."
    )

  if num_stacked_q_heads > 1 and (
      sinks is not None or max_logit_value is not None
  ):
    raise ValueError(
        "Stacked heads are not supported with sinks or max_logit_value."
    )

  if is_mqa:
    expected_kv_rank = 2
    num_kv_heads = 1
  else:
    expected_kv_rank = 3
    num_kv_heads = k.shape[0]

  if len(k.shape) != expected_kv_rank:
    raise ValueError(
        f"Expected {expected_kv_rank}-dim 'key' tensor for MQA. Instead got a"
        f" {len(k.shape)}-dim one."
    )

  if k.shape[-1] != head_dim_qk:
    raise ValueError(
        f"Expected 'key' head dimension to be: {head_dim_qk}. Instead got:"
        f" {k.shape[-1]}."
    )

  if not is_mqa and num_q_heads % num_kv_heads != 0:
    raise ValueError(
        f"In MHA, expected number of 'key' heads ({num_kv_heads}) to be a"
        f" multiple of the number of 'query' heads ({num_q_heads})"
    )

  if num_q_heads % num_stacked_q_heads != 0:
    raise ValueError(
        f"{num_q_heads=} must be a multiple of {num_stacked_q_heads=}"
    )

  q_heads_per_kv_head = num_q_heads // num_kv_heads
  if q_heads_per_kv_head % num_stacked_q_heads != 0:
    raise ValueError(
        f"{q_heads_per_kv_head=} must be a multiple of {num_stacked_q_heads=}"
    )

  if k.shape[:-1] != v.shape[:-1]:
    raise ValueError(
        f"Expected 'key' {k.shape} and 'value' {v.shape} to have the same "
        "leading dimensions."
    )

  if bkv % bkv_compute:  # pyrefly: ignore[unsupported-operation]
    raise ValueError(f"{bkv=} must be a multiple of {bkv_compute=}.")
  if bkv_compute % NUM_LANES:  # pyrefly: ignore[unsupported-operation]
    raise ValueError(f"{bkv_compute=} must be a multiple of {NUM_LANES}.")

  kv_seq_len = k.shape[-2]
  kv_steps = kv_seq_len // bkv

  if segment_ids is not None:
    assert isinstance(segment_ids.q, jax.Array)  # for pytype
    assert isinstance(segment_ids.kv, jax.Array)  # for pytype
    if segment_ids.q.shape != (q_seq_len,):
      raise ValueError(
          "Invalid shape for q segment_ids: "
          f"{segment_ids.q.shape}. Expected: {(q_seq_len,)}"
      )
    if segment_ids.kv.shape != (kv_seq_len,):
      raise ValueError(
          "Invalid shape for kv segment_ids: "
          f"{segment_ids.kv.shape}. Expected: {(kv_seq_len,)}"
      )

  if config.max_logit_const is not None and max_logit_value is not None:
    raise ValueError(
        f"Only one of {config.max_logit_const=} and"
        f" {max_logit_value=} can be set."
    )
  if max_logit_value is not None:
    if max_logit_value.shape not in ((), (1,), (num_q_heads,)):
      raise ValueError(
          "max_logit_value should be a 0,1-dim jax.Array of shape (), (1,) or"
          f" ({num_q_heads=},) but got {jax.typeof(max_logit_value)}"
      )
    max_logit_value = jnp.broadcast_to(
        jnp.atleast_1d(max_logit_value), (num_q_heads,)
    )

  q_steps = q_seq_len // bq
  if segment_ids is not None and q_seq_len % bq == 0:
    chunk_q_steps = _q_blocks_per_chunk(
        mask_info, q_steps, kv_steps, is_dkv=False
    )
    if chunk_q_steps < q_steps:
      outs, lses, max_logits_list = [], [], []
      for qb0 in range(0, q_steps, chunk_q_steps):
        qb1 = min(qb0 + chunk_q_steps, q_steps)
        q0, q1 = qb0 * bq, qb1 * bq
        chunk_q_scales = (
            q_scales[:, q0:q1, :]
            if q_scales is not None
            and q_scales.shape == (num_q_heads, q_seq_len, 1)
            else q_scales
        )
        chunk_ret = _splash_attention_forward_single(
            _slice_dense_mask_info_q(
                mask_info, qb0, qb1, q_steps, kv_steps, bq, is_dkv=False
            ),
            q[:, q0:q1, :],
            k,
            v,
            base.SegmentIds(segment_ids.q[q0:q1], segment_ids.kv),
            sinks,
            mask_value=mask_value,
            is_mqa=is_mqa,
            config=config,
            save_residuals=save_residuals,
            mask_function=mask_function,
            fwd_mask_sparsity=fwd_mask_sparsity,
            max_logit_value=max_logit_value,
            pallas_prng_key=prng_key,
            q_block_offset=qb0,
            total_q_steps=q_steps,
            apply_checkpoint=False,
            q_scales=chunk_q_scales,
            k_scales=k_scales,
            v_scales=v_scales,
            local_band_skip=local_band_skip,
        )
        if save_residuals:
          chunk_out, chunk_stats = chunk_ret
          outs.append(chunk_out)
          lses.append(chunk_stats["logsumexp"])
          max_logits_list.append(chunk_stats["max_logits"])
        else:
          outs.append(chunk_ret)
      out = jnp.concatenate(outs, axis=1)
      logsumexp = jnp.concatenate(lses, axis=1) if save_residuals else None
      max_logits = (
          jnp.concatenate(max_logits_list, axis=1) if save_residuals else None
      )
      if config.residual_checkpoint_name is not None:
        out = ad_checkpoint.checkpoint_name(
            out, name=config.residual_checkpoint_name
        )
        if logsumexp is not None:
          logsumexp = ad_checkpoint.checkpoint_name(
              logsumexp, name=config.residual_checkpoint_name
          )
      if save_residuals:
        stats = {"logsumexp": logsumexp, "max_logits": max_logits}
        return out, jax.tree.map(jax.lax.stop_gradient, stats)
      return out

  return _splash_attention_forward_single(
      mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      config=config,
      save_residuals=save_residuals,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      max_logit_value=max_logit_value,
      pallas_prng_key=prng_key,
      apply_checkpoint=True,
      q_scales=q_scales,
      k_scales=k_scales,
      v_scales=v_scales,
      local_band_skip=local_band_skip,
  )


def _splash_attention_forward_single(
    mask_info: MaskInfo,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    *,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    save_residuals: bool,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    max_logit_value: jax.Array | None,
    pallas_prng_key: jax.Array | None,
    q_block_offset: int = 0,
    total_q_steps: int | None = None,
    apply_checkpoint: bool = True,
    q_scales: jax.Array | None = None,
    k_scales: jax.Array | None = None,
    v_scales: jax.Array | None = None,
    local_band_skip: bool = False,
) -> base.SplashCustomReturnType:
  """Runs a single forward `pallas_call` for `q` (or one q chunk)."""
  num_q_heads, q_seq_len, head_dim_qk = q.shape
  head_dim_v = v.shape[-1]
  bq, bkv = config.block_q, config.block_kv
  bkv_compute = config.block_kv_compute
  fuse_reciprocal = config.fuse_reciprocal or not save_residuals
  num_stacked_q_heads = config.num_stacked_q_heads
  num_kv_heads = 1 if is_mqa else k.shape[0]
  q_heads_per_kv_head = num_q_heads // num_kv_heads
  kv_seq_len = k.shape[-2]
  kv_steps = kv_seq_len // bkv

  if segment_ids is not None:
    mask_info, bounds_start, bounds_end = _refine_mask_info_with_segments(
        mask_info,
        segment_ids,
        q_blocks=q_seq_len // bq,
        kv_blocks=kv_steps,
        bq=bq,
        bkv=bkv,
        is_dkv=False,
        keep_empty_rows=sinks is not None or save_residuals,
    )
  else:
    bounds_start, bounds_end = mask_info_lib.find_bounds(mask_info.active_rows)  # pyrefly: ignore[bad-argument-type]
  dynamic_grid = mask_info.active_rows is not None

  q_layout = config.q_layout
  k_layout = config.k_layout
  v_layout = config.v_layout

  def unravel(f):
    def index_map(h_block, grid_idx, rows_ref, cols_ref, *_):
      if dynamic_grid:
        i = to_i32(rows_ref[grid_idx])
        j = to_i32(cols_ref[grid_idx])
      else:
        i = grid_idx // kv_steps
        j = grid_idx % kv_steps
      return f(h_block, i, j)

    return index_map

  def create_kv_index_map(layout):
    def index_map(h_block, i, j):
      del i  # Unused.
      first_h_in_block = h_block * num_stacked_q_heads
      prefix = () if is_mqa else (_div(first_h_in_block, q_heads_per_kv_head),)
      return from_head_minor((*prefix, j, 0), layout)

    return index_map

  q_index_map = unravel(
      lambda h_block, i, j: from_head_minor((h_block, i, 0), q_layout)
  )
  out_index_map = unravel(lambda h_block, i, j: (h_block, i, 0))
  k_index_map = unravel(create_kv_index_map(k_layout))
  v_index_map = unravel(create_kv_index_map(v_layout))

  def mask_index_map(
      h_block, grid_idx, rows_ref, cols_ref, mask_next_ref=None, *_
  ):
    del h_block, rows_ref, cols_ref  # Unused.
    next_m = to_i32(mask_next_ref[grid_idx])  # pyrefly: ignore[unsupported-operation]
    return next_m, 0, 0

  q_segment_ids_index_map = unravel(lambda h_block, i, j: (i, 0))
  kv_segment_ids_index_map = unravel(lambda h_block, i, j: (0, j))

  # Convert the logical shape from head-minor to sequence-minor.
  in_specs = [
      pl.BlockSpec(
          from_head_minor((num_stacked_q_heads, bq, head_dim_qk), q_layout),
          q_index_map,
      ),
      pl.BlockSpec(
          from_head_minor(
              (bkv, head_dim_qk) if is_mqa else (None, bkv, head_dim_qk),
              k_layout,
          ),
          k_index_map,
      ),
      pl.BlockSpec(
          from_head_minor(
              (bkv, head_dim_v) if is_mqa else (None, bkv, head_dim_v), v_layout
          ),
          v_index_map,
      ),
  ]
  if segment_ids is not None:
    in_specs += [
        pl.BlockSpec((bq, NUM_LANES), q_segment_ids_index_map),
        pl.BlockSpec((NUM_SUBLANES, bkv), kv_segment_ids_index_map),
    ]
    q_segment_ids = jax.lax.broadcast_in_dim(
        segment_ids.q, (q_seq_len, NUM_LANES), (0,)  # pyrefly: ignore[bad-argument-type]
    )
    kv_segment_ids = jax.lax.broadcast_in_dim(
        segment_ids.kv, (NUM_SUBLANES, kv_seq_len), (1,)  # pyrefly: ignore[bad-argument-type]
    )
  else:
    in_specs += [None, None]
    q_segment_ids = kv_segment_ids = None

  if sinks is not None:
    assert sinks.shape == (num_q_heads,), f"{sinks.shape=} != {num_q_heads=}"
    # align sinks to sublanes to allow vmap and shard_map over the kernel
    in_specs += [
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda h, i, j, *_: (0, 0),
            memory_space=pltpu.SMEM,
        )
    ]
    sinks = jnp.broadcast_to(
        sinks.astype(jnp.float32)[None, :], (NUM_SUBLANES, num_q_heads)
    )
  else:
    in_specs += [None]

  if mask_info.partial_mask_blocks is not None:
    in_specs.append(pl.BlockSpec((None, bq, bkv), mask_index_map))
  else:
    in_specs.append(None)  # pyrefly: ignore[bad-argument-type]

  assert mask_info.partial_mask_blocks is None or mask_info.q_sequence is None

  if mask_info.q_sequence is not None:
    q_sequence = jax.lax.broadcast_in_dim(
        mask_info.q_sequence, (q_seq_len, NUM_LANES), (0,)
    )
    in_specs.append(pl.BlockSpec((bq, NUM_LANES), q_segment_ids_index_map))
  else:
    q_sequence = None
    in_specs.append(None)  # pyrefly: ignore[bad-argument-type]

  if max_logit_value is not None:
    # reshape to allow sublane selection for vmap-ping and shard_map-ping
    max_logit_value = jnp.broadcast_to(
        max_logit_value.astype(jnp.float32)[None, :],
        (NUM_SUBLANES, num_q_heads),
    )
    in_specs += [
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda *_: (0, 0),
            memory_space=pltpu.SMEM,
        )
    ]
  else:
    in_specs.append(None)  # pyrefly: ignore[bad-argument-type]

  if q_scales is not None:
    q_scales_valid_shapes = [(num_q_heads, 1, 1), (num_q_heads, q_seq_len, 1)]
    assert q_scales.shape in q_scales_valid_shapes, (
        "Only per-tensor or per-axis quantization is valid for Q. Got scales"
        f" of shape: {q_scales.shape}"
    )

    if q_scales.shape == (num_q_heads, 1, 1):
      q_scales = jnp.broadcast_to(q_scales, shape=(num_q_heads, q_seq_len, 1))

    q_scales = q_scales.astype(jnp.float32)
    q_scales = jnp.broadcast_to(q_scales, (num_q_heads, q_seq_len, NUM_LANES))
    q_scales_block_shape = (num_stacked_q_heads, bq, NUM_LANES)
    q_scales_index_map = unravel(lambda h_block, i, j: (h_block, i, 0))
    in_specs += [
        pl.BlockSpec(
            block_shape=q_scales_block_shape,
            index_map=q_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)  # pyrefly: ignore[bad-argument-type]

  if k_scales is not None:
    k_scales_per_axis_shape = (
        (kv_seq_len, 1) if is_mqa else (num_kv_heads, kv_seq_len, 1)
    )
    k_scales_per_tensor_shape = (1, 1) if is_mqa else (num_kv_heads, 1, 1)
    if k_scales.shape == k_scales_per_tensor_shape:
      k_scales = jnp.broadcast_to(k_scales, shape=k_scales_per_axis_shape)
    assert k_scales.shape == k_scales_per_axis_shape, (
        "Invalid shapes for k_scales, only per-axis"
        f" ({k_scales_per_axis_shape}) or per-tensor"
        f" ({k_scales_per_tensor_shape}) scales are supported. Got scales of"
        f" shape {k_scales.shape}"
    )

    def create_kv_scales_index_map():
      def index_map(h_block, i, j):
        del i  # Unused.
        first_h_in_block = h_block * num_stacked_q_heads
        prefix = (
            () if is_mqa else (_div(first_h_in_block, q_heads_per_kv_head),)
        )
        return (*prefix, 0, j)

      return index_map

    k_scales = jnp.swapaxes(k_scales.astype(jnp.float32), -1, -2)
    k_scales = jnp.broadcast_to(
        k_scales, (*k_scales.shape[:-2], NUM_SUBLANES, kv_seq_len)
    )
    k_scales_block_shape = (
        (NUM_SUBLANES, bkv) if is_mqa else (None, NUM_SUBLANES, bkv)
    )
    k_scales_index_map = unravel(create_kv_scales_index_map())
    in_specs += [
        pl.BlockSpec(
            block_shape=k_scales_block_shape,
            index_map=k_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)  # pyrefly: ignore[bad-argument-type]

  if v_scales is not None:
    v_scales_per_axis_shape = (
        (1, head_dim_v) if is_mqa else (num_kv_heads, 1, head_dim_v)
    )
    v_scales_per_tensor_shape = (1, 1) if is_mqa else (num_kv_heads, 1, 1)
    if v_scales.shape == v_scales_per_tensor_shape:
      v_scales = jnp.broadcast_to(v_scales, shape=v_scales_per_axis_shape)
    assert v_scales.shape == v_scales_per_axis_shape, (
        f"Invalid shape for v_scales, only per-axis ({v_scales_per_axis_shape})"
        f" or per-tensor ({v_scales_per_tensor_shape}) scales are supported."
        f" Got scales with shape: {v_scales.shape}"
    )

    def create_v_scales_index_map():
      def index_map(h_block, i, j):
        del i, j  # Unused.
        first_h_in_block = h_block * num_stacked_q_heads
        prefix = (
            () if is_mqa else (_div(first_h_in_block, q_heads_per_kv_head),)
        )
        return (*prefix, 0, 0)

      return index_map

    v_scales = jnp.broadcast_to(
        v_scales.astype(jnp.float32),
        (*v_scales.shape[:-2], NUM_SUBLANES, head_dim_v),
    )
    v_scales_block_shape = (
        (NUM_SUBLANES, head_dim_v)
        if is_mqa
        else (None, NUM_SUBLANES, head_dim_v)
    )
    v_scales_index_map = unravel(create_v_scales_index_map())
    in_specs += [
        pl.BlockSpec(
            block_shape=v_scales_block_shape,
            index_map=v_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)  # pyrefly: ignore[bad-argument-type]

  out_shapes = [
      jax.ShapeDtypeStruct(
          (num_q_heads, q_seq_len, head_dim_v), _unquantized_dtype(q)
      ),
  ]
  out_specs = [
      pl.BlockSpec((num_stacked_q_heads, bq, head_dim_v), out_index_map),
  ]
  # Per-row residuals are written as (heads, NUM_SUBLANES, q_seq_len) rows
  # rather than lane-broadcast (heads, q_seq_len, NUM_LANES) columns when the q
  # block fills whole lane tiles: the slice below then reads 8 values per q row
  # instead of 128. The values are the same.
  sublane_residuals = save_residuals and bq % NUM_LANES == 0
  if save_residuals:
    if sublane_residuals:
      residual_shape = (num_q_heads, NUM_SUBLANES, q_seq_len)
      residual_block = (num_stacked_q_heads, NUM_SUBLANES, bq)
      residual_index_map = unravel(lambda h_block, i, j: (h_block, 0, i))
    else:
      residual_shape = (num_q_heads, q_seq_len, NUM_LANES)
      residual_block = (num_stacked_q_heads, bq, NUM_LANES)
      residual_index_map = unravel(lambda h_block, i, j: (h_block, i, 0))
    residual_out = jax.ShapeDtypeStruct(residual_shape, jnp.float32)
    residual_spec = pl.BlockSpec(residual_block, residual_index_map)

    out_shapes += [
        residual_out if fuse_reciprocal else None,  # logsumexp
        residual_out if not fuse_reciprocal else None,  # l_linear
        residual_out,  # max_logits
    ]
    out_specs += [
        residual_spec if fuse_reciprocal else None,
        residual_spec if not fuse_reciprocal else None,
        residual_spec,
    ]
  else:
    out_shapes += [None, None, None]
    out_specs += [None, None, None]

  kernel_name = get_kernel_name(
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      is_segmented=segment_ids is not None,
      phase="fwd",
  )
  metadata = {
      "xprof_metadata": json.dumps(
          dataclasses.asdict(config), default=_config_json_default
      )
  }

  def _fwd_cost_estimate(
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      q_segment_ids: jax.Array | None,
      kv_segment_ids: jax.Array | None,
      partial_mask_blocks: jax.Array | None,
      out_shapes: list[jax.ShapeDtypeStruct],
      mask_sparsity: float,
  ) -> pl.CostEstimate:
    num_q_heads, q_seq_len, head_dim_qk = q.shape
    kv_seq_len, head_dim_v = v.shape[-2:]

    matmul_flops = (
        2 * q_seq_len * kv_seq_len * head_dim_qk
        + 2 * q_seq_len * kv_seq_len * head_dim_v
    )

    # This is an upper bound because `mask_sparsity` is actually the mean
    # sparsity of the non-fully masked **blocks**.
    total_flops = num_q_heads * matmul_flops * mask_sparsity

    # Count expensive exp() calls
    transcendentals = num_q_heads * q_seq_len * kv_seq_len * mask_sparsity

    inputs_ = [q, k, v, q_segment_ids, kv_segment_ids, partial_mask_blocks]
    input_bytes = sum(map(_bytes, inputs_))
    output_bytes = sum(map(_bytes, out_shapes))
    return pl.CostEstimate(
        flops=int(total_flops),
        transcendentals=int(transcendentals),
        bytes_accessed=int(input_bytes + output_bytes),
    )

  vmem_inputs = [
      q,
      k,
      v,
      q_segment_ids,
      kv_segment_ids,
      mask_info.partial_mask_blocks,
  ]
  cost_estimate = config.fwd_cost_estimate or _fwd_cost_estimate(
      *vmem_inputs, out_shapes, fwd_mask_sparsity  # pyrefly: ignore[bad-argument-count, bad-argument-type]
  )

  grid_size_h = num_q_heads // num_stacked_q_heads
  if dynamic_grid:
    num_active_blocks = mask_info.num_active_blocks[0]  # pyrefly: ignore[unsupported-operation]
    grid = (grid_size_h, num_active_blocks)
    is_empty_attention_block = num_active_blocks == 0
  else:
    grid = (grid_size_h, kv_steps * (q_seq_len // bq))
    is_empty_attention_block = False

  with jax.named_scope(kernel_name):
    all_out = pl.pallas_call(
        partial(
            flash_attention_kernel,
            mask_value=mask_value,
            q_steps=q_seq_len // bq,
            kv_steps=kv_steps,
            bq=bq,
            bkv=bkv,
            bkv_compute=bkv_compute,  # pyrefly: ignore[bad-argument-type]
            head_dim_v=head_dim_v,
            num_stacked_q_heads=num_stacked_q_heads,
            # note: fuse_reciprocal can only be False if save_residuals is True
            # fuse_reciprocal = (config.fuse_reciprocal or not save_residuals)
            fuse_reciprocal=fuse_reciprocal,
            config=config,
            mask_function=mask_function,
            sublane_residuals=sublane_residuals,
            q_block_offset=q_block_offset,
            total_q_steps=total_q_steps,
            local_band_skip=local_band_skip,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=[
                pltpu.VMEM(
                    (num_stacked_q_heads, bq, NUM_LANES), jnp.float32
                ),  # m_scratch
                pltpu.VMEM(
                    (num_stacked_q_heads, bq, NUM_LANES), jnp.float32
                ),  # l_scratch
                pltpu.VMEM(
                    (num_stacked_q_heads, bq, head_dim_v), jnp.float32
                ),  # o_scratch
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            flags={
                "XLA_TPU_FORCE_LP_LLO_SCHEDULER": (
                    config.use_experimental_scheduler
                )
            },
        ),
        out_shape=out_shapes,
        name=kernel_name,
        cost_estimate=cost_estimate,
        interpret=config.interpret,
        metadata=metadata,
    )(
        mask_info.active_rows,
        mask_info.active_cols,
        mask_info.mask_next,
        bounds_start,
        bounds_end,
        mask_info.block_mask,
        pallas_prng_key,
        q if q_layout == QKVLayout.HEAD_DIM_MINOR else q.mT,
        k if k_layout == QKVLayout.HEAD_DIM_MINOR else k.mT,
        v if v_layout == QKVLayout.HEAD_DIM_MINOR else v.mT,
        q_segment_ids,
        kv_segment_ids,
        sinks,
        mask_info.partial_mask_blocks,
        q_sequence,
        max_logit_value,
        q_scales,
        k_scales,
        v_scales,
    )
  out, logsumexp, l_linear, max_logits = all_out

  # If there is no compute to do within an attention block, then we want to
  # initialize the output and residuals to default values. Otherwise, we will
  # read uninitialized memory. This is a common case in ring attention.
  def init_if_empty(x: jax.Array, value: float) -> jax.Array:
    if not dynamic_grid:
      return x

    return jnp.where(is_empty_attention_block, value, x)

  out = init_if_empty(out, 0.0)

  def residual_rows(x: jax.Array) -> jax.Array:
    return x[..., 0, :] if sublane_residuals else x[..., 0]

  if save_residuals:
    assert max_logits is not None
    max_logits = init_if_empty(residual_rows(max_logits), mask_value)

    if fuse_reciprocal:
      assert logsumexp is not None
      logsumexp = init_if_empty(residual_rows(logsumexp), mask_value)
    else:
      assert l_linear is not None
      log = jnp.log2 if config.use_base2_exp else jnp.log

      l = init_if_empty(residual_rows(l_linear), 1.0)
      l_safe = jnp.where(l == 0.0, 1.0, l)
      logsumexp = jnp.where(l == 0.0, -jnp.inf, max_logits + log(l_safe))
      out = jnp.where(l[..., None] == 0.0, 0.0, out / l_safe[..., None]).astype(
          out.dtype
      )
  else:
    # If we're not saving residuals, then we can't fuse the reciprocal
    # out of the kernel.
    assert fuse_reciprocal

  if apply_checkpoint and config.residual_checkpoint_name is not None:
    out = ad_checkpoint.checkpoint_name(
        out, name=config.residual_checkpoint_name
    )
    if logsumexp is not None:
      logsumexp = ad_checkpoint.checkpoint_name(
          logsumexp, name=config.residual_checkpoint_name
      )
  if save_residuals:
    stats = {"logsumexp": logsumexp, "max_logits": max_logits}
    if apply_checkpoint:
      stats = jax.tree.map(jax.lax.stop_gradient, stats)
    return out, stats
  return out


@partial(
    jax.custom_vjp,
    nondiff_argnames=(
        "save_residuals",
        "mask_value",
        "is_mqa",
        "config",
        "mask_function",
        "fwd_mask_sparsity",
        "dkv_mask_sparsity",
        "local_band_skip",
        "dkv_has_unvisited_kv_rows",
    ),
)
def _splash_attention_custom(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    local_band_skip: bool = False,
    dkv_has_unvisited_kv_rows: bool = True,
    max_logit_value: jax.Array | None = None,
    prng_key: jax.Array | None = None,
    q_scales: jax.Array | None = None,
    k_scales: jax.Array | None = None,
    v_scales: jax.Array | None = None,
    q_dk: jax.Array | None = None,
    q_dk_scales: jax.Array | None = None,
    k_dq: jax.Array | None = None,
    k_dq_scales: jax.Array | None = None,
    v_dp: jax.Array | None = None,
    v_dp_scales: jax.Array | None = None,
) -> base.SplashCustomReturnType:
  # The forward function does not use the dq and dkv MaskInfos, it just forwards
  # them to the backward function as residuals. This is a way to communicate
  # arbitrary Arrays to the backward function. Since the three MaskInfos are
  # constants there is no overhead in passing them to the backward function as
  # residuals. When sharding computation MaskInfos are partitioned so both the
  # forward and the backward kernels need to work on the relevant slice. If we
  # recomputed the backward MaskInfos in the backward function from the numpy
  # mask then we would not work with the MaskInfo slice relevant to the current
  # device.
  del dkv_mask_info, dkv_has_unvisited_kv_rows
  del q_dk, q_dk_scales, k_dq, k_dq_scales, v_dp, v_dp_scales

  ret = _splash_attention_forward(
      fwd_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      config=config,
      save_residuals=save_residuals,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      max_logit_value=max_logit_value,
      prng_key=prng_key,
      q_scales=q_scales,
      k_scales=k_scales,
      v_scales=v_scales,
      local_band_skip=local_band_skip,
  )
  if save_residuals:
    out, stats = ret
    if config.use_base2_exp:  # for user, output values in natural base
      stats["logsumexp"] = stats["logsumexp"] / LOG2E
      stats["max_logits"] = stats["max_logits"] / LOG2E
    return out, stats  # pyrefly: ignore[bad-return]
  else:
    return ret


def _splash_attention_fwd(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    local_band_skip: bool = False,
    dkv_has_unvisited_kv_rows: bool = True,
    max_logit_value: jax.Array | None = None,
    prng_key: jax.Array | None = None,
    q_scales: jax.Array | None = None,
    k_scales: jax.Array | None = None,
    v_scales: jax.Array | None = None,
    q_dk: jax.Array | None = None,
    q_dk_scales: jax.Array | None = None,
    k_dq: jax.Array | None = None,
    k_dq_scales: jax.Array | None = None,
    v_dp: jax.Array | None = None,
    v_dp_scales: jax.Array | None = None,
) -> tuple[base.SplashCustomReturnType, _QuantizedSplashResidualsType]:
  del dkv_has_unvisited_kv_rows

  # TODO: add some higher order AD check that isn't save_residuals based.
  # if save_residuals:
  #   raise NotImplementedError("Higher-order AD not supported.")

  out, stats = _splash_attention_forward(
      fwd_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      config=config,
      save_residuals=True,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      max_logit_value=max_logit_value,
      prng_key=prng_key,
      q_scales=q_scales,
      k_scales=k_scales,
      v_scales=v_scales,
      local_band_skip=local_band_skip,
  )
  logsumexp = stats["logsumexp"]  # save in the config base for the bwd pass
  if config.use_base2_exp:  # for user, output values in natural base
    stats["logsumexp"] = stats["logsumexp"] / LOG2E
    stats["max_logits"] = stats["max_logits"] / LOG2E
  # `prng_key` is a residual so the backward regenerates the identical dropout
  # mask; it is the key itself, not the mask, so this costs nothing in HBM.
  residuals = (
      q,
      k,
      v if v_dp is None else v_dp,
      segment_ids,
      sinks,
      out,
      logsumexp,
      dkv_mask_info,
      prng_key,
      q_scales,
      k_scales,
      v_scales if v_dp is None else v_dp_scales,
      q_dk,
      q_dk_scales,
      k_dq,
      k_dq_scales,
  )
  if save_residuals:
    return (out, stats), residuals  # pyrefly: ignore[bad-return]
  else:
    return out, residuals  # pyrefly: ignore[bad-return]


def _flash_attention_dq_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    logsumexp_ref,
    do_ref,
    di_ref,
    mask_ref,
    q_sequence_ref,
    # Outputs
    dq_scratch_ref,
    dq_ref,
    *,
    mask_value: float,
    kv_steps: int,
    bq: int,
    bkv: int,
    mask_function: MaskFunctionType | None,
    config: SplashConfig,
):
  del mask_next_ref, active_rows_ref
  float32 = jnp.float32
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  sm_scale = config.sm_scale
  if config.use_base2_exp:
    logits_scale = sm_scale * LOG2E
  else:
    logits_scale = sm_scale
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  grid_idx = pl.program_id(1)
  if block_mask_ref is not None:
    kv_index = active_cols_ref[grid_idx].astype(jnp.int32)
    should_not_mask = block_mask_ref[grid_idx].astype(jnp.int32) != 1
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
  else:
    kv_index = grid_idx % kv_steps
    should_not_mask = False
    should_initialize = kv_index == 0
    should_write = kv_index == kv_steps - 1

  @pl.when(should_initialize)
  def init():
    dq_scratch_ref[...] = jnp.zeros_like(dq_scratch_ref)

  def body(has_partial_mask: bool = False):
    q = q_ref[...] if config.q_layout == HEAD_DIM_MINOR else q_ref[...].mT
    if (
        config.use_base2_exp
        and not config.q_prescaled_log2e
        and not _is_fp8(q)
        and sm_scale == 1.0
    ):
      q *= LOG2E
    # We keep k and v possibly transposed, since they are RHS of dots.
    k = k_ref[...]
    v = v_ref[...]
    logsumexp = jnp.expand_dims(logsumexp_ref[0], -1)
    do = do_ref[...]
    di = jnp.expand_dims(di_ref[0], -1)

    qk_dims = (
        NT_DIM_NUMBERS if config.k_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    qk_uncapped = lax.dot_general(q, k, qk_dims, preferred_element_type=float32)
    if sm_scale != 1.0:
      qk_uncapped = qk_uncapped * logits_scale

    qk = _apply_mask_and_soft_cap(
        qk_uncapped,
        mask_value,
        mask_ref,
        q_sequence_ref,
        q_segment_ids_ref,
        kv_segment_ids_ref,
        attn_logits_soft_cap=attn_logits_soft_cap,
        k_slice=pl.ds(0, bkv),
        k_offset=kv_index * bkv,
        bq=bq,
        mask_function=mask_function,
        has_partial_mask=has_partial_mask,
    )
    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    p = exp(qk - logsumexp)  # pyrefly: ignore[unsupported-operation]
    dp_dims = (
        NT_DIM_NUMBERS if config.v_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    dp = lax.dot_general(
        do if _is_fp8(v) else do.astype(v.dtype),
        v,
        dp_dims,
        preferred_element_type=jnp.float32,
    )
    ds = (dp - di) * p
    if attn_logits_soft_cap is not None:
      normalized = qk_uncapped / attn_logits_soft_cap
      d = jnp.tanh(normalized)
      ds = ds * (1 - d * d)

    dq_dims = (
        NN_DIM_NUMBERS if config.k_layout == HEAD_DIM_MINOR else NT_DIM_NUMBERS
    )
    dq_scratch_ref[...] += lax.dot_general(
        ds if _is_fp8(k) else ds.astype(k.dtype),
        k,
        dq_dims,
        preferred_element_type=jnp.float32,
    )

  @pl.when(should_not_mask)
  def _():
    body()

  @pl.when(jnp.logical_not(should_not_mask))
  def _():
    body(has_partial_mask=True)

  @pl.when(should_write)
  def end():
    dq_ref[...] = (dq_scratch_ref[...] * sm_scale).astype(dq_ref.dtype)


def _use_transposed_dq_matmul(
    k_rows: int, q_cols: int, head_dim: int, k_dtype: jax.typing.DTypeLike
) -> bool:
  """Whether `(k.T @ rhs).T` moves fewer transpose bytes than `rhs.T @ k`."""
  k_bytes = jnp.dtype(k_dtype).itemsize
  if k_bytes < 2 or head_dim % NUM_SUBLANES != 0:
    return False
  out_bytes = jnp.dtype(jnp.float32).itemsize
  direct_bytes = k_bytes * k_rows * q_cols
  transposed_bytes = (
      k_bytes * k_rows * head_dim + out_bytes * head_dim * q_cols
  )
  return transposed_bytes < direct_bytes


def _dq_matmul(ds: jax.Array, ds_lo: jax.Array, k: jax.Array) -> jax.Array:
  """Computes `ds.T @ k` in f32, reusing `ds_lo` when dtypes match.

  Uses `(k.T @ rhs).T` when transposing `k` and the f32 result moves fewer bytes
  than transposing `rhs`, and `rhs.T @ k` otherwise. Sub-16-bit keys stay on the
  direct `ds.T` path to avoid 8-bit XLU transposes on pre-v7 TPUs.

  Args:
    ds: Uncast `ds` tile of shape `[k_rows, q_cols]` in f32.
    ds_lo: `ds` already cast to `do.dtype` for the `dk` matmul.
    k: Key tile of shape `[k_rows, head_dim]`.

  Returns:
    `ds.T @ k` of shape `[q_cols, head_dim]` in f32.
  """
  if k.dtype.itemsize < 2:
    lhs = ds.T if _is_fp8(k) else ds.T.astype(k.dtype)
    return lax.dot_general(
        lhs, k, NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
  rhs = ds_lo if ds_lo.dtype == k.dtype else ds.astype(k.dtype)
  k_rows, q_cols = ds.shape
  head_dim = k.shape[-1]
  if _use_transposed_dq_matmul(k_rows, q_cols, head_dim, k.dtype):
    return lax.dot_general(
        k.T, rhs, NN_DIM_NUMBERS, preferred_element_type=jnp.float32
    ).T
  return lax.dot_general(
      rhs.T, k, NN_DIM_NUMBERS, preferred_element_type=jnp.float32
  )


# Mosaic's double-buffered DMA pipeline completes step t's output writeback at
# the end of loop iteration t + 2, before initiating step t + 3's input read.
# Consecutive visits to the same aliased dq HBM slot must be at least this many
# grid steps apart.
_MIN_DOUBLE_BUFFERED_ALIAS_STEP_GAP = 3


def _dq_ring_slots(revisit_stride: int) -> int:
  """Returns the minimum dq ring slots for a given revisit stride.

  Args:
    revisit_stride: Minimum grid steps between consecutive visits to the same
      `(q_head, q_block)` slice.

  Returns:
    The smallest ring size `k` with `k * revisit_stride >= 3` so aliased
    double-buffered `dq` reads never race with prior output writebacks.
  """
  if revisit_stride < 1:
    raise ValueError(f"Expected positive revisit_stride, got {revisit_stride}.")
  return (
      _MIN_DOUBLE_BUFFERED_ALIAS_STEP_GAP + revisit_stride - 1
  ) // revisit_stride


def _flash_attention_dkv_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    prng_key_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_dk_ref,
    k_dq_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    logsumexp_ref,
    do_dp_ref,
    do_dv_ref,
    di_ref,
    mask_ref,
    q_sequence_ref,
    q_scales_ref,
    k_scales_ref,
    v_scales_ref,
    q_dk_scales_ref,
    k_dq_scales_ref,
    do_dp_scales_ref,
    do_dv_scales_ref,
    # aliases
    dq_alias,
    dk_alias,
    dv_alias,
    # Outputs
    dq_ref,
    dk_ref,
    dv_ref,
    # Scratch
    dq_scratch_ref,
    dk_scratch_ref,
    dv_scratch_ref,
    *,
    mask_value: float,
    q_steps: int,
    kv_steps: int,
    bq: int,
    bkv_compute: int,
    bkv: int,
    mask_function: MaskFunctionType | None,
    q_heads_per_kv_head: int,
    config: SplashConfig,
    use_vmem_dq_reduction: bool = False,
    group_dkv_by_kv_head: bool = False,
    q_block_offset: int = 0,
    total_q_steps: int | None = None,
):
  del mask_next_ref
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  dropout_rate = config.dropout_rate
  sm_scale = config.sm_scale
  if config.use_base2_exp:
    logits_scale = sm_scale * LOG2E
  else:
    logits_scale = sm_scale
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  should_initialize_dq = should_write_dq = True
  if active_rows_ref is not None:
    assert bounds_start_ref is not None
    assert bounds_end_ref is not None
    grid_idx = pl.program_id(1)
    kv_index = active_rows_ref[grid_idx].astype(jnp.int32)
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
    if group_dkv_by_kv_head:
      qh_local = pl.program_id(2)
      should_initialize = jnp.logical_and(should_initialize, qh_local == 0)
      should_write = jnp.logical_and(
          should_write, qh_local == q_heads_per_kv_head - 1
      )
    if use_vmem_dq_reduction:
      # Coalesce consecutive steps for the same q block in VMEM; non-contiguous
      # revisits accumulate via dq_alias in HBM.
      col = lambda g: active_cols_ref[g].astype(jnp.int32)
      last = pl.num_programs(1) - 1
      should_initialize_dq = jnp.logical_or(
          grid_idx == 0, col(jnp.maximum(grid_idx - 1, 0)) != col(grid_idx)
      )
      should_write_dq = jnp.logical_or(
          grid_idx == last,
          col(jnp.minimum(grid_idx + 1, last)) != col(grid_idx),
      )
    if dropout_rate:
      # Mirrors the fwd indices: rows are kv blocks and cols are q blocks here.
      q_head = (
          pl.program_id(0) * q_heads_per_kv_head + pl.program_id(2)
          if group_dkv_by_kv_head
          else pl.program_id(0)
      )
      q_index = active_cols_ref[grid_idx].astype(jnp.int32)
    else:
      q_head = 0
      q_index = 0
  else:
    kv_index, q_head, q_index = (
        pl.program_id(0),
        pl.program_id(1),
        pl.program_id(2),
    )
    grid_idx = (kv_index * q_steps) + q_index
    should_initialize = q_index == 0
    should_write = True if q_steps <= 2 else q_index == q_steps - 1
    if use_vmem_dq_reduction:
      should_initialize_dq = kv_index == 0
      should_write_dq = kv_index == kv_steps - 1
    if q_heads_per_kv_head > 1:
      q_head_index_per_kv_head = lax.rem(q_head, q_heads_per_kv_head)
      should_initialize = jnp.logical_and(
          should_initialize, q_head_index_per_kv_head == 0
      )
      should_write = jnp.logical_and(
          should_write, q_head_index_per_kv_head == q_heads_per_kv_head - 1
      )

  if block_mask_ref is not None:
    should_not_mask = block_mask_ref[grid_idx].astype(jnp.int32) != 1
    should_run = block_mask_ref[grid_idx].astype(jnp.int32) != 0
  else:
    should_not_mask = False
    should_run = True

  # TODO: Update docstring explaining the accumulation logic

  # Consider this situation:
  # Q_heads:   0, 1, 2, 3, 4, 5, 6, 7
  # KV_heads:  0,    1,    2,    3
  # The gradient scratch buffers should be initialized for Q_heads 0, 2, 4, 6
  # (first Q_heads to 'see' a new KV_head).
  # The gradient output buffers should be written for Q_heads 1, 3, 5, 7 (last
  # Q_heads to 'see' the current KV_head).

  @pl.when(should_initialize)
  def init():
    dk_scratch_ref[...] = jnp.zeros_like(dk_scratch_ref)
    dv_scratch_ref[...] = jnp.zeros_like(dv_scratch_ref)

  def body(i, _, has_partial_mask=False):
    dropout_mask = None
    slice_k = pl.ds(i * bkv_compute, bkv_compute)
    q = q_ref[...]  # We keep q potentially transposed, since it's always RHS
    if (
        config.use_base2_exp
        and not config.q_prescaled_log2e
        and q_scales_ref is None
        and not _is_fp8(q)
        and sm_scale == 1.0
    ):
      scaled_q = q * LOG2E
    else:
      scaled_q = q
    if q_dk_ref is not None:
      q_dk = q_dk_ref[...]
    elif config.dkv_reuse_scaled_q:
      q_dk = scaled_q
    else:
      q_dk = q

    def _load_kv(ref, layout):
      if layout == HEAD_DIM_MINOR:
        return ref[slice_k, :]
      return ref[:, slice_k].T

    k = _load_kv(k_ref, config.k_layout)
    k_dq = k if k_dq_ref is None else _load_kv(k_dq_ref, config.k_layout)
    v = _load_kv(v_ref, config.v_layout)
    logsumexp = logsumexp_ref[:1, :]
    do_dp = do_dp_ref[...]
    do_dv = do_dp if do_dv_ref is None else do_dv_ref[...]
    di = di_ref[:1, :]

    qk_dims = (
        NT_DIM_NUMBERS if config.q_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    gq, gk = _diag_grid_pair(config.active_qk_diag_grid_dkv)
    sk, sq = bkv_compute // gk, bq // gq
    if (
        config.qk_diag_skip
        and config.diag_band_skip
        and gq == gk
        and has_partial_mask
        and not dropout_rate
        and (
            dq_scratch_ref is not None
            or dq_ref is None
            or (bq == bkv == bkv_compute and block_mask_ref is not None)
        )
        and bkv_compute % gk == 0
        and bq % gq == 0
        and sk % NUM_LANES == 0
        and sq % NUM_LANES == 0
    ):
      # Row-band diagonal skip: on an aligned causal diagonal block, kv band ki
      # only attends to queries [ki * sq, bq), so run the backward for each band
      # on that contiguous query suffix instead of the full tile.
      exp = jnp.exp2 if config.use_base2_exp else jnp.exp
      dk_dims = (
          NN_DIM_NUMBERS
          if config.q_layout == HEAD_DIM_MINOR
          else NT_DIM_NUMBERS
      )
      q_view = lambda ref, s: None if ref is None else ref.at[:, s]
      dq_acc: dict[int, jax.Array] = {}
      for ki in range(gk):
        q0, k0 = ki * sq, ki * sk
        qs = pl.ds(q0, bq - q0)
        kv_rows = pl.ds(i * bkv_compute + k0, sk)
        if config.q_layout == HEAD_DIM_MINOR:
          scaled_q_b, q_dk_b = scaled_q[q0:, :], q_dk[q0:, :]
        else:
          scaled_q_b, q_dk_b = scaled_q[:, q0:], q_dk[:, q0:]
        k_b, k_dq_b, v_b, do_dp_b, do_dv_b = (
            k[k0 : k0 + sk, :],
            k_dq[k0 : k0 + sk, :],
            v[k0 : k0 + sk, :],
            do_dp[q0:, :],
            do_dv[q0:, :],
        )
        qk_b = lax.dot_general(
            k_b, scaled_q_b, qk_dims, preferred_element_type=jnp.float32
        )
        if q_scales_ref is not None:
          qk_b *= q_scales_ref[:1, q0:]
        if k_scales_ref is not None:
          qk_b *= jnp.tile(
              k_scales_ref[kv_rows, :], (1, (bq - q0) // NUM_LANES)
          )
        if sm_scale != 1.0:
          qk_b = qk_b * logits_scale
        p_b = exp(
            _apply_mask_and_soft_cap(
                qk_b,
                mask_value,
                q_view(mask_ref, qs),
                q_view(q_sequence_ref, qs),
                q_view(q_segment_ids_ref, qs),
                kv_segment_ids_ref,
                attn_logits_soft_cap=attn_logits_soft_cap,
                k_slice=kv_rows,
                k_offset=kv_index * bkv + i * bkv_compute + k0,
                bq=bq - q0,
                k_in_lanes=False,
                mask_function=mask_function,
                has_partial_mask=True,
            )
            - logsumexp[:, q0:]
        )
        dp_b = lax.dot_general(
            v_b, do_dp_b, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
        )
        if v_scales_ref is not None:
          dp_b *= jnp.tile(
              v_scales_ref[kv_rows, :], (1, (bq - q0) // NUM_LANES)
          )
        if do_dp_scales_ref is not None:
          dp_b *= do_dp_scales_ref[:1, q0:]
        ds_b = (dp_b - di[:, q0:]) * p_b
        if attn_logits_soft_cap is not None:
          d = jnp.tanh(qk_b / attn_logits_soft_cap)
          ds_b = ds_b * (1 - d * d)
        p_b_quant, p_b_scales = base.apply_quantization(
            p_b,
            quant_dtype=jnp.float8_e4m3fn,
            strategy=config.quant_config.p_bwd,
            contract_axis=-1,
        )
        dv_b = lax.dot(
            _downcast_unquantized(p_b_quant, do_dv_b),
            do_dv_b,
            preferred_element_type=jnp.float32,
        )
        if p_b_scales is not None:
          dv_b *= p_b_scales
        if do_dv_scales_ref is not None:
          dv_b *= do_dv_scales_ref[:1, :]
        dv_scratch_ref[kv_rows, :] += dv_b.astype(dv_scratch_ref.dtype)
        ds_dq_b, ds_dq_b_scales = base.apply_quantization(
            ds_b,
            quant_dtype=jnp.float8_e4m3fn,
            strategy=config.quant_config.ds_dq,
            contract_axis=-2,
        )
        ds_dk_b, ds_dk_b_scales = base.apply_quantization(
            ds_b,
            quant_dtype=jnp.float8_e4m3fn,
            strategy=config.quant_config.ds_dk,
            contract_axis=-1,
        )
        ds_dk_b_arg = _downcast_unquantized(ds_dk_b, q_dk_b)
        dk_b = lax.dot_general(
            ds_dk_b_arg,
            q_dk_b,
            dk_dims,
            preferred_element_type=jnp.float32,
        )
        if q_dk_scales_ref is not None:
          dk_b *= q_dk_scales_ref[:1, :]
        if ds_dk_b_scales is not None:
          dk_b *= ds_dk_b_scales
        if (
            sm_scale == 1.0
            and config.use_base2_exp
            and q_dk_ref is None
            and (config.q_prescaled_log2e or config.dkv_reuse_scaled_q)
        ):
          dk_b = dk_b / LOG2E
        dk_scratch_ref[kv_rows, :] += dk_b.astype(dk_scratch_ref.dtype)
        if dq_scratch_ref is not None or dq_ref is not None:
          if _is_fp8(ds_dq_b):
            dq_b = lax.dot_general(
                ds_dq_b.T,
                k_dq_b,
                NN_DIM_NUMBERS,
                preferred_element_type=jnp.float32,
            )
          else:
            dq_b = _dq_matmul(ds_dq_b, ds_dk_b_arg, k_dq_b)
          if k_dq_scales_ref is not None:
            dq_b *= k_dq_scales_ref[:1, :]
          if ds_dq_b_scales is not None:
            dq_b *= ds_dq_b_scales.T
          if config.q_prescaled_log2e:
            dq_b = dq_b / LOG2E
          if dq_scratch_ref is not None:
            dq_scratch_ref[q0:, :] += dq_b
          elif dq_ref is not None:
            # Square dkv tiles imply num_iters == 1 (i == 0), and query band ki
            # only attends to kv bands 0..ki, so dq_acc.pop(ki) is this block's
            # complete dq contribution for q_band once iteration ki finishes.
            for qb in range(ki, gk):
              part = dq_b[(qb - ki) * sq : (qb - ki + 1) * sq]
              prev = dq_acc.get(qb)
              dq_acc[qb] = part if prev is None else prev + part
            dq_band = dq_acc.pop(ki) * sm_scale
            q_band = pl.ds(q0, sq)
            if dq_alias is not None:
              dq_ref[q_band, :] = (
                  dq_alias[q_band, :].astype(jnp.float32) + dq_band
              ).astype(dq_ref.dtype)
            else:
              dq_ref[q_band, :] = dq_band.astype(dq_ref.dtype)
      return

    if (
        config.qk_diag_skip
        and has_partial_mask
        and bkv_compute % gk == 0
        and bq % gq == 0
    ):
      # Diagonal skip (backward dkv): qk tile is [kv, q]. On an aligned square
      # diagonal block, a sub-tile (kv-band ki, q-band qj) that lies entirely in
      # kv > q is overwritten to mask_value anyway -> skip its matmul; assemble
      # the full tile for the single exp/ds/dv/dk.
      sk = bkv_compute // gk
      sq = bq // gq
      k_parts = [k[t * sk : (t + 1) * sk, :] for t in range(gk)]
      # `scaled_q` is kept in its original layout here (it is always the RHS of
      # the qk matmul), so the q sequence axis is the minor one under
      # SEQ_MINOR and the major one under HEAD_DIM_MINOR.
      if config.q_layout == HEAD_DIM_MINOR:
        q_parts = [scaled_q[t * sq : (t + 1) * sq, :] for t in range(gq)]
      else:
        q_parts = [scaled_q[:, t * sq : (t + 1) * sq] for t in range(gq)]
      _mm = lambda kk, qq: lax.dot_general(
          kk, qq, qk_dims, preferred_element_type=jnp.float32
      )
      rows = []
      for ki in range(gk):  # kv row-band
        cols = []
        for qj in range(gq):  # q col-band
          if _above_diag(qj, sq, ki, sk):  # fully masked -> skip matmul
            cols.append(jnp.full((sk, sq), mask_value, dtype=jnp.float32))
          else:
            cols.append(_mm(k_parts[ki], q_parts[qj]))
        rows.append(jnp.concatenate(cols, axis=1))
      qk_uncapped = jnp.concatenate(rows, axis=0)
    else:
      qk_uncapped = lax.dot_general(
          k, scaled_q, qk_dims, preferred_element_type=jnp.float32
      )
    if q_scales_ref is not None:
      qk_uncapped *= q_scales_ref[:1, :]
    if k_scales_ref is not None:
      qk_uncapped *= jnp.tile(k_scales_ref[slice_k, :], (1, bq // NUM_LANES))

    if sm_scale != 1.0:
      qk_uncapped = qk_uncapped * logits_scale

    qk = _apply_mask_and_soft_cap(
        qk_uncapped,
        mask_value,
        mask_ref,
        q_sequence_ref,
        q_segment_ids_ref,
        kv_segment_ids_ref,
        attn_logits_soft_cap=attn_logits_soft_cap,
        k_slice=slice_k,
        k_offset=kv_index * bkv + i * bkv_compute,
        bq=bq,
        k_in_lanes=False,
        mask_function=mask_function,
        has_partial_mask=has_partial_mask,
    )
    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    p = exp(qk - logsumexp)

    dropout_scale: jax.Array | None = None
    if dropout_rate:
      # Regenerated, not saved: the canonical blocks this tile covers are the
      # same ones the forward covered over the same (query, key) range, so the
      # bits match even though the backward tiles the matrix differently. Here
      # the tile is [kv, q] rather than [q, kv], hence the transpose (only
      # float32 transposes lower).
      global_kv_block_idx = kv_index * (bkv // bkv_compute) + i
      canonical_q = config.active_dropout_block_q
      canonical_kv = config.active_dropout_block_kv
      n_q_blocks = (q_steps if total_q_steps is None else total_q_steps) * (
          bq // canonical_q
      )
      n_kv_blocks = kv_steps * (bkv // canonical_kv)
      dropout_scale = _dropout_mask_tile(
          prng_key_ref,
          head_idx=q_head,
          q_block_idx=q_block_offset + q_index,
          kv_block_idx=global_kv_block_idx,
          q_block_size=bq,
          kv_block_size=bkv_compute,
          canonical_q=canonical_q,
          canonical_kv=canonical_kv,
          dropout_rate=dropout_rate,
          n_q_blocks=n_q_blocks,
          n_kv_blocks=n_kv_blocks,
      )
      dropout_scale = dropout_scale.T
      # dv sees the dropped weights, matching the forward's numerator.
      pr = p * dropout_scale
    else:
      pr = p

    p_quant, p_scales = base.apply_quantization(
        pr,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=config.quant_config.p_bwd,
        contract_axis=-1,
    )
    dv = lax.dot(
        _downcast_unquantized(p_quant, do_dv),
        do_dv,
        preferred_element_type=jnp.float32,
    )
    if p_scales is not None:
      dv *= p_scales
    if do_dv_scales_ref is not None:
      dv *= do_dv_scales_ref[:1, :]
    dv = dv.astype(dv_scratch_ref.dtype) + dv_scratch_ref[slice_k, :]
    dv_scratch_ref[slice_k, :] = dv

    dp = lax.dot_general(
        v,
        do_dp,
        NT_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    if v_scales_ref is not None:
      dp *= jnp.tile(v_scales_ref[slice_k, :], (1, bq // NUM_LANES))
    if do_dp_scales_ref is not None:
      dp *= do_dp_scales_ref[:1, :]
    if dropout_rate:
      assert dropout_scale is not None
      dp = dp * dropout_scale
    # `p` here is deliberately the *undropped* softmax weight: `di` is
    # rowsum(do * o), which already equals rowsum(dp_dropped * p).
    ds = (dp - di) * p
    if attn_logits_soft_cap is not None:
      normalized = qk_uncapped / attn_logits_soft_cap
      d = jnp.tanh(normalized)
      ds = ds * (1 - d * d)

    ds_dq, ds_dq_scales = base.apply_quantization(
        ds,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=config.quant_config.ds_dq,
        contract_axis=-2,
    )
    ds_dk, ds_dk_scales = base.apply_quantization(
        ds,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=config.quant_config.ds_dk,
        contract_axis=-1,
    )
    dk_dims = (
        NN_DIM_NUMBERS if config.q_layout == HEAD_DIM_MINOR else NT_DIM_NUMBERS
    )
    ds_dk_arg = _downcast_unquantized(ds_dk, q_dk)
    dk = lax.dot_general(
        ds_dk_arg,
        q_dk,
        dk_dims,
        preferred_element_type=jnp.float32,
    )
    if q_dk_scales_ref is not None:
      dk *= q_dk_scales_ref[:1, :]
    if ds_dk_scales is not None:
      dk *= ds_dk_scales
    # Post-dK correction to undo the LOG2E scaling.
    if (
        sm_scale == 1.0
        and config.use_base2_exp
        and q_dk_ref is None
        and (config.q_prescaled_log2e or config.dkv_reuse_scaled_q)
    ):
      dk = dk / LOG2E
    dk = dk.astype(dk_scratch_ref.dtype) + dk_scratch_ref[slice_k, :]
    dk_scratch_ref[slice_k, :] = dk
    if dq_scratch_ref is not None or dq_ref is not None:
      if _is_fp8(ds_dq):
        dq = lax.dot_general(
            ds_dq.T,
            k_dq,
            NN_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )
      else:
        dq = _dq_matmul(ds_dq, ds_dk_arg, k_dq)
      if k_dq_scales_ref is not None:
        dq *= k_dq_scales_ref[:1, :]
      if ds_dq_scales is not None:
        dq *= ds_dq_scales.T
      if config.q_prescaled_log2e:
        dq = dq / LOG2E
      if dq_scratch_ref is not None:
        # Compute block size != memory block size
        dq_scratch_ref[...] += dq
      else:
        # Compute block size == memory block size
        dq_out = dq * sm_scale
        if dq_alias is not None:
          dq_ref[...] = (dq_alias[...].astype(jnp.float32) + dq_out).astype(
              dq_ref.dtype
          )
        else:
          dq_ref[...] = dq_out.astype(dq_ref.dtype)

  if dq_scratch_ref is not None:

    @pl.when(should_initialize_dq)
    def _init_dq_scratch():
      dq_scratch_ref[...] = jnp.zeros_like(dq_scratch_ref)

  elif dq_alias is not None:
    dq_ref[...] = dq_alias[...]
  else:
    dq_ref[...] = jnp.zeros_like(dq_ref)

  num_iters = (
      k_ref.shape[0 if config.k_layout is HEAD_DIM_MINOR else 1] // bkv_compute
  )

  @pl.when(jnp.logical_and(should_not_mask, should_run))
  def _():
    lax.fori_loop(0, num_iters, body, None, unroll=True)

  @pl.when(jnp.logical_and(_not(should_not_mask), should_run))
  def _():
    lax.fori_loop(
        0, num_iters, partial(body, has_partial_mask=True), None, unroll=True
    )

  if dq_scratch_ref is not None:

    @pl.when(should_write_dq)
    def _write_dq_scratch():
      dq_out = dq_scratch_ref[...] * sm_scale
      if dq_alias is not None:
        dq_ref[...] = (
            dq_alias[...].astype(jnp.float32) + dq_out
        ).astype(dq_ref.dtype)
      else:
        dq_ref[...] = dq_out.astype(dq_ref.dtype)

  if dk_alias is None:
    assert dv_alias is None

    @pl.when(should_write)
    def _():
      dk_ref[...] = (dk_scratch_ref[...] * sm_scale).astype(dk_ref.dtype)
      dv_ref[...] = dv_scratch_ref[...].astype(dv_ref.dtype)

  else:
    q_head = pl.program_id(0)
    first_q_head_in_kv_group = lax.rem(q_head, q_heads_per_kv_head) == 0

    @pl.when(jnp.logical_and(should_write, first_q_head_in_kv_group))
    def _():
      dk_ref[...] = (dk_scratch_ref[...] * sm_scale).astype(dk_ref.dtype)
      dv_ref[...] = dv_scratch_ref[...].astype(dv_ref.dtype)

    @pl.when(jnp.logical_and(should_write, _not(first_q_head_in_kv_group)))
    def _():
      dk_out = (dk_scratch_ref[...] * sm_scale).astype(dk_ref.dtype)
      dk_ref[...] = dk_alias[...] + dk_out
      dv_ref[...] = dv_alias[...] + dv_scratch_ref[...].astype(dv_ref.dtype)


def _splash_attention_bwd_dkv(
    q,
    k,
    v,
    segment_ids,
    logsumexp,
    do_dp,
    do_dv,
    di,
    *,
    bq: int,
    bkv: int,
    bkv_compute: int,
    is_mqa: bool,
    mask_info: MaskInfo,
    mask_value: float,
    mask_function: MaskFunctionType | None,
    config: SplashConfig,
    dkv_mask_sparsity: float,
    dkv_has_unvisited_kv_rows: bool = True,
    prng_key: jax.Array | None = None,
    q_dk: jax.Array | None = None,
    k_dq: jax.Array | None = None,
    q_scales: jax.Array | None = None,
    k_scales: jax.Array | None = None,
    v_scales: jax.Array | None = None,
    q_dk_scales: jax.Array | None = None,
    k_dq_scales: jax.Array | None = None,
    do_dp_scales: jax.Array | None = None,
    do_dv_scales: jax.Array | None = None,
):
  num_q_heads, q_seq_len, _ = q.shape
  kv_seq_len = v.shape[-2]
  num_kv_heads = 1 if is_mqa else k.shape[0]
  prng_key = _check_dropout_args(config, prng_key)
  kv_steps = kv_seq_len // bkv
  q_steps = q_seq_len // bq

  if bq > q_seq_len:
    raise ValueError(f"{bq=} should not be greater than {q_seq_len=}")
  if bkv > kv_seq_len:
    raise ValueError(f"{bkv=} should not be greater than {kv_seq_len=}")
  if bkv_compute > bkv:
    raise ValueError(f"{bkv_compute=} should not be greater than {bkv=}")
  if bkv % bkv_compute:
    raise ValueError(f"{bkv=} should be a multiple of {bkv_compute=}")

  if not is_mqa and num_q_heads % num_kv_heads != 0:
    raise ValueError(
        f"In MHA, expected number of 'key' heads ({num_kv_heads}) to be a"
        f" multiple of the number of 'query' heads ({num_q_heads})"
    )

  if k.shape[:-1] != v.shape[:-1]:
    raise ValueError(
        f"Expected 'key' {k.shape} and 'value' {v.shape} to have the same "
        "leading dimensions."
    )

  if segment_ids is not None and q_seq_len % bq == 0:
    chunk_q_steps = _q_blocks_per_chunk(
        mask_info, q_steps, kv_steps, is_dkv=True
    )
    if chunk_q_steps < q_steps:
      dqs = []
      dk_acc = dv_acc = None
      for qb0 in range(0, q_steps, chunk_q_steps):
        qb1 = min(qb0 + chunk_q_steps, q_steps)
        q0, q1 = qb0 * bq, qb1 * bq
        chunk_q_scales = (
            q_scales[:, q0:q1, :]
            if q_scales is not None
            and q_scales.shape == (num_q_heads, q_seq_len, 1)
            else q_scales
        )
        if (
            do_dp_scales is not None
            and do_dp_scales.shape == (num_q_heads, q_seq_len, 1)
        ):
          chunk_do_dp_scales = do_dp_scales[:, q0:q1, :]
        else:
          chunk_do_dp_scales = do_dp_scales
        dq_chunk, dk_chunk, dv_chunk = _splash_attention_bwd_dkv_single(
            q[:, q0:q1, :],
            k,
            v,
            base.SegmentIds(segment_ids.q[q0:q1], segment_ids.kv),
            logsumexp[:, q0:q1],
            do_dp[:, q0:q1, :],
            None if do_dv is None else do_dv[:, q0:q1, :],
            di[:, q0:q1],
            bq=bq,
            bkv=bkv,
            bkv_compute=bkv_compute,
            is_mqa=is_mqa,
            mask_info=_slice_dense_mask_info_q(
                mask_info, qb0, qb1, q_steps, kv_steps, bq, is_dkv=True
            ),
            mask_value=mask_value,
            mask_function=mask_function,
            config=config,
            dkv_mask_sparsity=dkv_mask_sparsity,
            dkv_has_unvisited_kv_rows=dkv_has_unvisited_kv_rows,
            pallas_prng_key=prng_key,
            q_block_offset=qb0,
            total_q_steps=q_steps,
            keep_dkv_fp32=True,
            q_dk=q_dk[:, q0:q1, :] if q_dk is not None else None,
            k_dq=k_dq,
            q_scales=chunk_q_scales,
            k_scales=k_scales,
            v_scales=v_scales,
            q_dk_scales=q_dk_scales,
            k_dq_scales=k_dq_scales,
            do_dp_scales=chunk_do_dp_scales,
            do_dv_scales=do_dv_scales,
        )
        dqs.append(dq_chunk)
        dk_acc = dk_chunk if dk_acc is None else dk_acc + dk_chunk
        dv_acc = dv_chunk if dv_acc is None else dv_acc + dv_chunk
      assert dk_acc is not None and dv_acc is not None
      return (
          jnp.concatenate(dqs, axis=1),
          dk_acc.astype(_unquantized_dtype(k)),
          dv_acc.astype(_unquantized_dtype(v)),
      )

  return _splash_attention_bwd_dkv_single(
      q,
      k,
      v,
      segment_ids,
      logsumexp,
      do_dp,
      do_dv,
      di,
      bq=bq,
      bkv=bkv,
      bkv_compute=bkv_compute,
      is_mqa=is_mqa,
      mask_info=mask_info,
      mask_value=mask_value,
      mask_function=mask_function,
      config=config,
      dkv_mask_sparsity=dkv_mask_sparsity,
      dkv_has_unvisited_kv_rows=dkv_has_unvisited_kv_rows,
      pallas_prng_key=prng_key,
      q_dk=q_dk,
      k_dq=k_dq,
      q_scales=q_scales,
      k_scales=k_scales,
      v_scales=v_scales,
      q_dk_scales=q_dk_scales,
      k_dq_scales=k_dq_scales,
      do_dp_scales=do_dp_scales,
      do_dv_scales=do_dv_scales,
  )


def _splash_attention_bwd_dkv_single(
    q,
    k,
    v,
    segment_ids,
    logsumexp,
    do_dp,
    do_dv,
    di,
    *,
    bq: int,
    bkv: int,
    bkv_compute: int,
    is_mqa: bool,
    mask_info: MaskInfo,
    mask_value: float,
    mask_function: MaskFunctionType | None,
    config: SplashConfig,
    dkv_mask_sparsity: float,
    dkv_has_unvisited_kv_rows: bool = True,
    pallas_prng_key: jax.Array | None = None,
    q_block_offset: int = 0,
    total_q_steps: int | None = None,
    keep_dkv_fp32: bool = False,
    q_dk: jax.Array | None = None,
    k_dq: jax.Array | None = None,
    q_scales: jax.Array | None = None,
    k_scales: jax.Array | None = None,
    v_scales: jax.Array | None = None,
    q_dk_scales: jax.Array | None = None,
    k_dq_scales: jax.Array | None = None,
    do_dp_scales: jax.Array | None = None,
    do_dv_scales: jax.Array | None = None,
):
  """Runs a single backward dKV `pallas_call` for `q` (or one q chunk)."""
  num_q_heads, q_seq_len, head_dim_qk = q.shape
  kv_seq_len, head_dim_v = v.shape[-2:]
  num_kv_heads = 1 if is_mqa else k.shape[0]
  kv_steps = kv_seq_len // bkv
  q_steps = q_seq_len // bq
  q_heads_per_kv_head = num_q_heads // num_kv_heads

  if segment_ids is not None:
    mask_info, bounds_start, bounds_end = _refine_mask_info_with_segments(
        mask_info,
        segment_ids,
        q_blocks=q_steps,
        kv_blocks=kv_steps,
        bq=bq,
        bkv=bkv,
        is_dkv=True,
    )
  else:
    bounds_start, bounds_end = mask_info_lib.find_bounds(mask_info.active_rows)  # pyrefly: ignore[bad-argument-type]
  dynamic_grid = mask_info.active_rows is not None

  use_vmem_dq_reduction = (
      (
          dynamic_grid
          and q_heads_per_kv_head < _MIN_DOUBLE_BUFFERED_ALIAS_STEP_GAP
      )
      or (num_q_heads == 1 and q_steps == 1)
  ) and config.dq_reduction_steps == 1
  # Group query heads under each KV head so dK/dV accumulate in VMEM without
  # HBM input/output aliasing. `use_vmem_dq_reduction` needs consecutive
  # `grid_idx` steps to stay on the same query head, so it keeps the 2D grid.
  # TODO: The 2D grid still aliases `dk`/`dv` in HBM for GQA.
  group_dkv_by_kv_head = (
      dynamic_grid and q_heads_per_kv_head != 1 and not use_vmem_dq_reduction
  )

  if group_dkv_by_kv_head:

    def unravel(f):
      def index_map(kv_h, grid_idx, qh_local, rows_ref, cols_ref, *_):
        h = kv_h * q_heads_per_kv_head + qh_local
        j = to_i32(rows_ref[grid_idx])
        i = to_i32(cols_ref[grid_idx])
        return f(h, i, j)

      return index_map

    grid_size = mask_info.num_active_blocks[0]  # pyrefly: ignore[unsupported-operation]
    grid = (num_kv_heads, grid_size, q_heads_per_kv_head)

    def mask_index_map(
        kv_h, grid_idx, qh_local, rows_ref, cols_ref, mask_next_ref=None, *_
    ):
      del kv_h, qh_local, rows_ref, cols_ref  # Unused.
      next_m = to_i32(mask_next_ref[grid_idx])  # pyrefly: ignore[unsupported-operation]
      return next_m, 0, 0

  elif dynamic_grid:

    def unravel(f):
      def index_map(h, grid_idx, rows_ref, cols_ref, *_):
        j = to_i32(rows_ref[grid_idx])
        i = to_i32(cols_ref[grid_idx])
        return f(h, i, j)

      return index_map

    grid_size = mask_info.num_active_blocks[0]  # pyrefly: ignore[unsupported-operation]
    grid = (num_q_heads, grid_size)

    def mask_index_map(h, grid_idx, rows_ref, cols_ref, mask_next_ref=None, *_):
      del h, rows_ref, cols_ref  # Unused.
      next_m = to_i32(mask_next_ref[grid_idx])  # pyrefly: ignore[unsupported-operation]
      return next_m, 0, 0

  else:
    unravel = lambda f: lambda j, h, i, *_: f(h, i, j)
    grid = (kv_steps, num_q_heads, q_steps)

    def mask_index_map(j, h, i, rows_ref, cols_ref, mask_next_ref=None, *_):
      del h, rows_ref, cols_ref  # Unused.
      grid_idx = j * q_steps + i
      next_m = to_i32(mask_next_ref[grid_idx])  # pyrefly: ignore[unsupported-operation]
      return next_m, 0, 0

  q_index_map = unravel(
      lambda h, i, j: from_head_minor((h, i, 0), config.q_layout)
  )
  o_index_map = unravel(lambda h, i, j: (h, i, 0))

  if group_dkv_by_kv_head:
    unravel_kv = lambda f: lambda kv_h, grid_idx, qh_local, rows_ref, *_: f(
        () if is_mqa else (kv_h,), to_i32(rows_ref[grid_idx])
    )
  else:
    unravel_kv = lambda f: unravel(
        lambda h, i, j: f(() if is_mqa else (_div(h, q_heads_per_kv_head),), j)
    )

  k_index_map = unravel_kv(
      lambda prefix, j: from_head_minor((*prefix, j, 0), config.k_layout)
  )
  v_index_map = unravel_kv(
      lambda prefix, j: from_head_minor((*prefix, j, 0), config.v_layout)
  )

  q_spec = pl.BlockSpec(
      from_head_minor((None, bq, head_dim_qk), config.q_layout), q_index_map
  )

  o_spec = pl.BlockSpec((None, bq, head_dim_v), o_index_map)
  k_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_qk) if is_mqa else (None, bkv, head_dim_qk),
          config.k_layout,
      ),
      k_index_map,
  )

  v_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_v) if is_mqa else (None, bkv, head_dim_v),
          config.v_layout,
      ),
      v_index_map,
  )

  # On the 2D dynamic grid (`grid = (num_q_heads, grid_size)`), GQA/MQA
  # accumulates `dk`/`dv` across query heads in a KV group via HBM aliasing,
  # except when `kv_steps <= 2` where the 2-deep DMA pipeline would prefetch
  # stale aliases across heads and must reduce per-`q_head` outputs afterward.
  reduce_dkv_over_q_heads = (
      dynamic_grid
      and not group_dkv_by_kv_head
      and q_heads_per_kv_head != 1
      and kv_steps <= 2
  )
  alias_dkv = (
      dynamic_grid
      and not group_dkv_by_kv_head
      and q_heads_per_kv_head != 1
      and not reduce_dkv_over_q_heads
  )

  dkv_index_map = (
      unravel(lambda h, i, j: (h, j, 0))
      if reduce_dkv_over_q_heads
      else unravel_kv(lambda prefix, j: (*prefix, j, 0))
  )

  dk_spec = pl.BlockSpec(
      (bkv, head_dim_qk)
      if (is_mqa and not reduce_dkv_over_q_heads)
      else (None, bkv, head_dim_qk),
      dkv_index_map,
  )

  dv_spec = pl.BlockSpec(
      (bkv, head_dim_v)
      if (is_mqa and not reduce_dkv_over_q_heads)
      else (None, bkv, head_dim_v),
      dkv_index_map,
  )
  mask_spec = pl.BlockSpec((None, bkv, bq), mask_index_map)

  q_segment_ids_index_map = unravel(lambda h, i, j: (0, i))
  if segment_ids is not None:
    kv_segment_ids_index_map = unravel(lambda h, i, j: (j, 0))

    q_segment_spec = pl.BlockSpec((NUM_SUBLANES, bq), q_segment_ids_index_map)
    kv_segment_spec = pl.BlockSpec((bkv, NUM_LANES), kv_segment_ids_index_map)
    q_segment_ids = jax.lax.broadcast_in_dim(
        segment_ids.q, (NUM_SUBLANES, q_seq_len), (1,)
    )
    kv_segment_ids = jax.lax.broadcast_in_dim(
        segment_ids.kv, (kv_seq_len, NUM_LANES), (0,)
    )
  else:
    q_segment_spec = kv_segment_spec = None
    q_segment_ids = kv_segment_ids = None

  do_dp_spec = o_spec
  do_dv_spec = None if do_dv is None else o_spec
  q_dk_spec = q_spec if q_dk is not None else None
  k_dq_spec = k_spec if k_dq is not None else None

  logsumexp_index_map = unravel(lambda h, i, j: (h, 0, i))

  assert logsumexp.shape == di.shape == (num_q_heads, q_seq_len)
  # TODO: Remove the sublane expansion once Mosaic has all retilings
  logsumexp_shape = (num_q_heads, NUM_SUBLANES, q_seq_len)
  logsumexp = jnp.broadcast_to(jnp.expand_dims(logsumexp, -2), logsumexp_shape)
  logsumexp_spec = pl.BlockSpec((None, NUM_SUBLANES, bq), logsumexp_index_map)
  assert logsumexp.ndim == len(logsumexp_spec.block_shape)  # pyrefly: ignore[bad-argument-type]

  # TODO: Remove the sublane expansion once Mosaic has all retilings
  di = jnp.broadcast_to(jnp.expand_dims(di, -2), logsumexp_shape)
  di_spec = pl.BlockSpec((None, NUM_SUBLANES, bq), logsumexp_index_map)
  assert di.ndim == len(di_spec.block_shape)  # pyrefly: ignore[bad-argument-type]

  in_specs = [
      q_spec,
      k_spec,
      v_spec,
      q_dk_spec,
      k_dq_spec,
      q_segment_spec,
      kv_segment_spec,
      logsumexp_spec,
      do_dp_spec,
      do_dv_spec,
      di_spec,
  ]
  if mask_info.partial_mask_blocks is not None:
    in_specs.append(mask_spec)
  else:
    in_specs.append(None)

  if mask_info.q_sequence is not None:
    in_specs.append(pl.BlockSpec((NUM_SUBLANES, bq), q_segment_ids_index_map))
    q_sequence = jax.lax.broadcast_in_dim(
        mask_info.q_sequence, (NUM_SUBLANES, q_seq_len), (1,)
    )
  else:
    q_sequence = None
    in_specs.append(None)

  if q_dk is None and q_scales is not None:
    if q_scales.shape != (num_q_heads, 1, 1):
      raise ValueError(
          "When q_dk is None, forward q is reused for dK so q_scales must be"
          f" per-tensor {(num_q_heads, 1, 1)}, got {q_scales.shape}."
      )
    if q_dk_scales is None:
      q_dk_scales = q_scales
  if k_dq is None and k_scales is not None:
    k_scales_per_tensor_shape = (1, 1) if is_mqa else (num_kv_heads, 1, 1)
    if k_scales.shape != k_scales_per_tensor_shape:
      raise ValueError(
          "When k_dq is None, forward k is reused for dQ so k_scales must be"
          f" per-tensor {k_scales_per_tensor_shape}, got {k_scales.shape}."
      )
    if k_dq_scales is None:
      k_dq_scales = k_scales

  if q_scales is not None:
    q_scales_per_axis_shape = (num_q_heads, q_seq_len, 1)
    q_scales_per_tensor_shape = (num_q_heads, 1, 1)
    if q_scales.shape == q_scales_per_tensor_shape:
      q_scales = jnp.broadcast_to(q_scales, shape=q_scales_per_axis_shape)
    elif q_scales.shape != q_scales_per_axis_shape:
      raise ValueError(
          "Invalid shape for q_scales, only per-axis"
          f" ({q_scales_per_axis_shape}) or per-tensor"
          f" ({q_scales_per_tensor_shape}) scales are supported. Got scales"
          f" with shape: {q_scales.shape}"
      )

    q_scales = q_scales.astype(jnp.float32)
    if config.use_base2_exp and not config.q_prescaled_log2e:
      raise ValueError(
          "q_scales with use_base2_exp=True requires q_prescaled_log2e=True"
          " (apply_log2e_scaling=True in apply_quantization)."
      )
    q_scales = jnp.swapaxes(q_scales, -1, -2)
    q_scales = jnp.broadcast_to(
        q_scales, (num_q_heads, NUM_SUBLANES, q_seq_len)
    )
    q_scales_block_shape = (None, NUM_SUBLANES, bq)
    q_scales_index_map = unravel(lambda h, i, j: (h, 0, i))
    in_specs += [
        pl.BlockSpec(
            block_shape=q_scales_block_shape,
            index_map=q_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)

  def create_kv_scales_index_map():
    def index_map(h, i, j, *_):
      del i  # Unused.
      prefix = () if is_mqa else (_div(h, q_heads_per_kv_head),)
      return (*prefix, j, 0)

    return index_map

  if k_scales is not None:
    k_scales_per_axis_shape = (
        (kv_seq_len, 1) if is_mqa else (num_kv_heads, kv_seq_len, 1)
    )
    k_scales_per_tensor_shape = (1, 1) if is_mqa else (num_kv_heads, 1, 1)
    if k_scales.shape == k_scales_per_tensor_shape:
      k_scales = jnp.broadcast_to(k_scales, shape=k_scales_per_axis_shape)
    elif k_scales.shape != k_scales_per_axis_shape:
      raise ValueError(
          "Invalid shape for k_scales, only per-axis"
          f" ({k_scales_per_axis_shape}) or per-tensor"
          f" ({k_scales_per_tensor_shape}) scales are supported. Got scales"
          f" with shape: {k_scales.shape}"
      )

    k_scales = jnp.broadcast_to(
        k_scales.astype(jnp.float32),
        (*k_scales.shape[:-1], NUM_LANES),
    )
    k_scales_block_shape = (
        (bkv, NUM_LANES) if is_mqa else (None, bkv, NUM_LANES)
    )
    k_scales_index_map = unravel(create_kv_scales_index_map())
    in_specs += [
        pl.BlockSpec(
            block_shape=k_scales_block_shape,
            index_map=k_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)

  if v_scales is not None:
    v_scales_per_axis_shape = (
        (kv_seq_len, 1) if is_mqa else (num_kv_heads, kv_seq_len, 1)
    )
    v_scales_per_tensor_shape = (1, 1) if is_mqa else (num_kv_heads, 1, 1)
    if v_scales.shape == v_scales_per_tensor_shape:
      v_scales = jnp.broadcast_to(v_scales, shape=v_scales_per_axis_shape)
    elif v_scales.shape != v_scales_per_axis_shape:
      raise ValueError(
          "Invalid shape for v_scales, only per-axis"
          f" ({v_scales_per_axis_shape}) or per-tensor"
          f" ({v_scales_per_tensor_shape}) scales are supported. Got scales"
          f" with shape: {v_scales.shape}"
      )

    v_scales = jnp.broadcast_to(
        v_scales.astype(jnp.float32),
        (*v_scales.shape[:-1], NUM_LANES),
    )
    v_scales_block_shape = (
        (bkv, NUM_LANES) if is_mqa else (None, bkv, NUM_LANES)
    )
    v_scales_index_map = unravel(create_kv_scales_index_map())
    in_specs += [
        pl.BlockSpec(
            block_shape=v_scales_block_shape,
            index_map=v_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)

  if q_dk_scales is not None:
    q_dk_scales_per_axis_shape = (num_q_heads, 1, head_dim_qk)
    q_dk_scales_per_tensor_shape = (num_q_heads, 1, 1)
    if q_dk_scales.shape == q_dk_scales_per_tensor_shape:
      q_dk_scales = jnp.broadcast_to(
          q_dk_scales, shape=q_dk_scales_per_axis_shape
      )
    elif q_dk_scales.shape != q_dk_scales_per_axis_shape:
      raise ValueError(
          "Invalid shape for q_dk_scales, only per-axis"
          f" ({q_dk_scales_per_axis_shape}) or per-tensor"
          f" ({q_dk_scales_per_tensor_shape}) scales are supported. Got scales"
          f" with shape: {q_dk_scales.shape}"
      )

    q_dk_scales = jnp.broadcast_to(
        q_dk_scales.astype(jnp.float32),
        (num_q_heads, NUM_SUBLANES, head_dim_qk),
    )
    q_dk_scales_block_shape = (None, NUM_SUBLANES, head_dim_qk)
    q_dk_scales_index_map = unravel(lambda h, i, j: (h, 0, 0))
    in_specs += [
        pl.BlockSpec(
            block_shape=q_dk_scales_block_shape,
            index_map=q_dk_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)

  if k_dq_scales is not None:
    k_dq_scales_per_axis_shape = (
        (1, head_dim_qk) if is_mqa else (num_kv_heads, 1, head_dim_qk)
    )
    k_dq_scales_per_tensor_shape = (1, 1) if is_mqa else (num_kv_heads, 1, 1)
    if k_dq_scales.shape == k_dq_scales_per_tensor_shape:
      k_dq_scales = jnp.broadcast_to(
          k_dq_scales, shape=k_dq_scales_per_axis_shape
      )
    elif k_dq_scales.shape != k_dq_scales_per_axis_shape:
      raise ValueError(
          "Invalid shape for k_dq_scales, only per-axis"
          f" ({k_dq_scales_per_axis_shape}) or per-tensor"
          f" ({k_dq_scales_per_tensor_shape}) scales are supported. Got scales"
          f" with shape: {k_dq_scales.shape}"
      )

    def create_k_dq_scales_index_map():
      def index_map(h, i, j, *_):
        del i, j  # Unused.
        prefix = () if is_mqa else (_div(h, q_heads_per_kv_head),)
        return (*prefix, 0, 0)

      return index_map

    k_dq_scales = jnp.broadcast_to(
        k_dq_scales.astype(jnp.float32),
        (*k_dq_scales.shape[:-2], NUM_SUBLANES, head_dim_qk),
    )
    k_dq_scales_block_shape = (
        (NUM_SUBLANES, head_dim_qk)
        if is_mqa
        else (None, NUM_SUBLANES, head_dim_qk)
    )
    k_dq_scales_index_map = unravel(create_k_dq_scales_index_map())
    in_specs += [
        pl.BlockSpec(
            block_shape=k_dq_scales_block_shape,
            index_map=k_dq_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)

  if do_dp_scales is not None:
    do_dp_scales_per_axis_shape = (num_q_heads, q_seq_len, 1)
    do_dp_scales_per_tensor_shape = (num_q_heads, 1, 1)
    if do_dp_scales.shape == do_dp_scales_per_tensor_shape:
      do_dp_scales = jnp.broadcast_to(
          do_dp_scales, shape=do_dp_scales_per_axis_shape
      )
    elif do_dp_scales.shape != do_dp_scales_per_axis_shape:
      raise ValueError(
          "Invalid shape for do_dp_scales, only per-axis"
          f" ({do_dp_scales_per_axis_shape}) or per-tensor"
          f" ({do_dp_scales_per_tensor_shape}) scales are supported. Got scales"
          f" with shape: {do_dp_scales.shape}"
      )

    do_dp_scales = jnp.swapaxes(do_dp_scales.astype(jnp.float32), -1, -2)
    do_dp_scales = jnp.broadcast_to(
        do_dp_scales, (num_q_heads, NUM_SUBLANES, q_seq_len)
    )
    do_dp_scales_block_shape = (None, NUM_SUBLANES, bq)
    do_dp_scales_index_map = unravel(lambda h, i, j: (h, 0, i))
    in_specs += [
        pl.BlockSpec(
            block_shape=do_dp_scales_block_shape,
            index_map=do_dp_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)

  if do_dv_scales is not None:
    do_dv_scales_per_axis_shape = (num_q_heads, 1, head_dim_v)
    do_dv_scales_per_tensor_shape = (num_q_heads, 1, 1)
    if do_dv_scales.shape == do_dv_scales_per_tensor_shape:
      do_dv_scales = jnp.broadcast_to(
          do_dv_scales, shape=do_dv_scales_per_axis_shape
      )
    elif do_dv_scales.shape != do_dv_scales_per_axis_shape:
      raise ValueError(
          "Invalid shape for do_dv_scales, only per-axis"
          f" ({do_dv_scales_per_axis_shape}) or per-tensor"
          f" ({do_dv_scales_per_tensor_shape}) scales are supported. Got scales"
          f" with shape: {do_dv_scales.shape}"
      )

    do_dv_scales = jnp.broadcast_to(
        do_dv_scales.astype(jnp.float32),
        (num_q_heads, NUM_SUBLANES, head_dim_v),
    )
    do_dv_scales_block_shape = (None, NUM_SUBLANES, head_dim_v)
    do_dv_scales_index_map = unravel(lambda h, i, j: (h, 0, 0))
    in_specs += [
        pl.BlockSpec(
            block_shape=do_dv_scales_block_shape,
            index_map=do_dv_scales_index_map,
        )
    ]
  else:
    in_specs.append(None)

  q_blocks_are_contiguous = segment_ids is None and (
      config.dkv_q_blocks_are_contiguous
      or (
          dynamic_grid
          and not isinstance(mask_info.active_cols, jax.core.Tracer)
          and not isinstance(mask_info.num_active_blocks, jax.core.Tracer)
          and mask_info_lib.dkv_q_blocks_are_contiguous(mask_info, q_steps)
      )
  )
  dq_in_vmem_only = use_vmem_dq_reduction and (
      not dynamic_grid or q_blocks_are_contiguous
  )
  dq_reduction_steps = config.dq_reduction_steps
  if dq_reduction_steps is None and dynamic_grid:
    dq_reduction_steps = 3
  if not dynamic_grid and kv_steps <= 3 and dq_reduction_steps == 3:
    dq_reduction_steps = None
  # Minimum grid steps between consecutive visits to the same (q_head, q_block).
  if group_dkv_by_kv_head:
    dq_revisit_stride = q_heads_per_kv_head
  elif dynamic_grid:
    dq_revisit_stride = 1
  else:
    dq_revisit_stride = num_q_heads * q_steps

  dq = dq_alias_spec = None
  if dq_in_vmem_only:
    dq_spec = pl.BlockSpec((None, bq, head_dim_qk), o_index_map)
    dq_shape = jax.ShapeDtypeStruct(q.shape, _unquantized_dtype(q))
  elif dq_reduction_steps in (1, 3):
    # `dq_reduction_steps=1` enforces a single `q.shape` HBM buffer: use
    # double-buffered aliasing when the revisit stride clears the 2-deep DMA
    # pipeline, and synchronous single-buffering otherwise.
    # `dq_reduction_steps=3` keeps double-buffered aliasing with the fewest
    # ring slots that clear the 2-deep pipeline.
    if dq_reduction_steps == 1:
      dq_slots = 1
      dq_pipeline_mode = (
          pl.Buffered(2)
          if dq_revisit_stride >= _MIN_DOUBLE_BUFFERED_ALIAS_STEP_GAP
          else pl.Buffered(1)
      )
    else:
      dq_slots = _dq_ring_slots(dq_revisit_stride)
      dq_pipeline_mode = pl.Buffered(2)

    dq_dtype = jnp.float32 if config.dq_accum_float32 else _unquantized_dtype(q)
    if dq_slots == 1:
      dq_spec = pl.BlockSpec(
          (None, bq, head_dim_qk), o_index_map, pipeline_mode=dq_pipeline_mode
      )
      dq_shape = jax.ShapeDtypeStruct(q.shape, dq_dtype)
    else:
      if group_dkv_by_kv_head:
        dq_index_map = lambda kv_h, g, qh_local, r, c, *_: (
            g % dq_slots,
            kv_h * q_heads_per_kv_head + qh_local,
            to_i32(c[g]),
            0,
        )
      elif dynamic_grid:
        dq_index_map = lambda h, g, r, c, *_: (
            g % dq_slots,
            h,
            to_i32(c[g]),
            0,
        )
      else:
        dq_index_map = unravel(lambda h, i, j: (j % dq_slots, h, i, 0))
      dq_spec = pl.BlockSpec(
          (None, None, bq, head_dim_qk),
          dq_index_map,
          pipeline_mode=dq_pipeline_mode,
      )
      dq_shape = jax.ShapeDtypeStruct((dq_slots, *q.shape), dq_dtype)
    dq_alias_spec = dq_spec
    dq = jnp.zeros_like(dq_shape)
  else:
    dq_index_map = unravel(lambda h, i, j: (j, h, i, 0))
    dq_spec = pl.BlockSpec((None, None, bq, head_dim_qk), dq_index_map)
    # Use float32 when requested or for non-FP8 inputs with more than 4 KV
    # steps.
    if config.dq_accum_float32:
      q_dtype = jnp.float32
    elif _is_fp8(q):
      q_dtype = jnp.bfloat16
    else:
      q_dtype = q.dtype if kv_steps <= 4 else jnp.float32
    dq_shape = jax.ShapeDtypeStruct((kv_steps, *q.shape), q_dtype)

  in_specs += [dq_alias_spec]

  # `use_vmem_dq_reduction` also provides `dq_scratch` for `diag_band_skip`
  # when `bkv == bkv_compute`.
  if bkv == bkv_compute and not use_vmem_dq_reduction:
    dq_scratch = None
  else:
    dq_scratch = pltpu.VMEM((bq, head_dim_qk), jnp.float32)

  has_unvisited_kv_rows = dynamic_grid and (
      segment_ids is not None
      or (
          dkv_has_unvisited_kv_rows
          and (
              isinstance(mask_info.active_rows, jax.core.Tracer)
              or isinstance(mask_info.num_active_blocks, jax.core.Tracer)
              or mask_info_lib.dkv_has_unvisited_kv_rows(mask_info, kv_steps)
          )
      )
  )
  if alias_dkv:
    # in/out aliasing to accumulate within kv groups; zero-initialize when empty
    # KV rows are omitted from the dynamic grid.
    in_specs += [dk_spec, dv_spec]
    alloc = jnp.zeros if has_unvisited_kv_rows else lax.empty
    dk = alloc(k.shape, dtype=jnp.float32)
    dv = alloc(v.shape, dtype=jnp.float32)
    # Keep gradients in fp32 when accumulating over head groups.
    dk_type = dv_type = jnp.float32
  else:
    in_specs += [None, None]
    dk, dv = None, None
    dk_type = (
        jnp.float32
        if (reduce_dkv_over_q_heads or keep_dkv_fp32)
        else _unquantized_dtype(k)
    )
    dv_type = (
        jnp.float32
        if (reduce_dkv_over_q_heads or keep_dkv_fp32)
        else _unquantized_dtype(v)
    )

  dk_shape = (
      (num_q_heads, kv_seq_len, head_dim_qk)
      if reduce_dkv_over_q_heads
      else k.shape
  )
  dv_shape = (
      (num_q_heads, kv_seq_len, head_dim_v)
      if reduce_dkv_over_q_heads
      else v.shape
  )
  out_shapes = [
      dq_shape,
      jax.ShapeDtypeStruct(dk_shape, dk_type),
      jax.ShapeDtypeStruct(dv_shape, dv_type),
  ]
  out_specs = [dq_spec, dk_spec, dv_spec]

  kernel = functools.partial(
      _flash_attention_dkv_kernel,
      mask_value=mask_value,
      q_steps=q_steps,
      kv_steps=kv_steps,
      bq=bq,
      bkv_compute=bkv_compute,
      config=config,
      bkv=bkv,
      mask_function=mask_function,
      q_heads_per_kv_head=q_heads_per_kv_head,
      use_vmem_dq_reduction=use_vmem_dq_reduction,
      group_dkv_by_kv_head=group_dkv_by_kv_head,
      q_block_offset=q_block_offset,
      total_q_steps=total_q_steps,
  )

  kernel_name = get_kernel_name(
      is_mqa=is_mqa,
      save_residuals=False,
      is_segmented=segment_ids is not None,
      phase="dkv",
  )
  metadata = {
      "xprof_metadata": json.dumps(
          dict(
              block_q_dkv=bq,
              block_kv_dkv=bkv,
              block_kv_dkv_compute=bkv_compute,
              q_layout=config.q_layout,
              k_layout=config.k_layout,
              v_layout=config.v_layout,
              use_experimental_scheduler=config.use_experimental_scheduler,
          ),
          default=_config_json_default,
      )
  }
  args = [
      # scalar prefetch
      mask_info.active_rows,
      mask_info.active_cols,
      mask_info.mask_next,
      bounds_start,
      bounds_end,
      mask_info.block_mask,
      pallas_prng_key,
      # inputs
      q if config.q_layout == QKVLayout.HEAD_DIM_MINOR else q.mT,
      k if config.k_layout == QKVLayout.HEAD_DIM_MINOR else k.mT,
      v if config.v_layout == QKVLayout.HEAD_DIM_MINOR else v.mT,
      q_dk
      if (q_dk is None or config.q_layout == QKVLayout.HEAD_DIM_MINOR)
      else q_dk.mT,
      k_dq
      if (k_dq is None or config.k_layout == QKVLayout.HEAD_DIM_MINOR)
      else k_dq.mT,
      q_segment_ids,
      kv_segment_ids,
      logsumexp,
      do_dp,
      do_dv,
      di,
      mask_info.partial_mask_blocks,
      q_sequence,
      q_scales,
      k_scales,
      v_scales,
      q_dk_scales,
      k_dq_scales,
      do_dp_scales,
      do_dv_scales,
  ]
  num_args = sum(1 for x in args if x is not None)
  input_output_aliases = {}
  if dq_alias_spec is not None:
    if alias_dkv:
      input_output_aliases = {num_args: 0, num_args + 1: 1, num_args + 2: 2}
    else:
      input_output_aliases = {num_args: 0}
  elif alias_dkv:
    input_output_aliases = {num_args: 1, num_args + 1: 2}

  scratch_shapes = [
      dq_scratch,
      pltpu.VMEM((bkv, head_dim_qk), jnp.float32),
      pltpu.VMEM((bkv, head_dim_v), jnp.float32),
  ]

  def _bwd_cost_estimate(
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      q_segment_ids: jax.Array | None,
      kv_segment_ids: jax.Array | None,
      logsumexp: jax.Array,
      do: jax.Array,
      di: jax.Array,
      partial_mask_blocks: jax.Array | None,
      q_sequence: jax.Array | None,
      out_shapes: list[jax.ShapeDtypeStruct],
      mask_sparsity_factor: float,
  ) -> pl.CostEstimate:
    num_q_heads, q_seq_len, head_dim_qk = q.shape
    kv_seq_len, head_dim_v = v.shape[-2:]

    total_matmul_flops_per_head = (
        2 * q_seq_len * kv_seq_len * head_dim_qk  # qk
        + 2 * q_seq_len * kv_seq_len * head_dim_v  # dv
        + 2 * q_seq_len * kv_seq_len * head_dim_v  # dp
        + 2 * q_seq_len * kv_seq_len * head_dim_qk  # dq
        + 2 * q_seq_len * kv_seq_len * head_dim_qk  # dk
    )

    estimated_flops = int(
        total_matmul_flops_per_head * num_q_heads * mask_sparsity_factor
    )

    exp_flops = num_q_heads * q_seq_len * kv_seq_len * mask_sparsity_factor
    if config.attn_logits_soft_cap is None:
      tanh_flops = 0
    else:
      tanh_flops = (
          2 * num_q_heads * q_seq_len * kv_seq_len * mask_sparsity_factor
      )
    estimated_transcendentals = int(exp_flops + tanh_flops)

    inputs_ = [
        q,
        k,
        v,
        q_segment_ids,
        kv_segment_ids,
        logsumexp,
        do,
        di,
        partial_mask_blocks,
        q_sequence,
    ]
    input_bytes = sum(map(_bytes, inputs_))
    output_bytes = sum(map(_bytes, out_shapes))

    estimated_bytes = input_bytes + output_bytes

    return pl.CostEstimate(
        flops=estimated_flops,
        transcendentals=estimated_transcendentals,
        bytes_accessed=estimated_bytes,
    )

  cost_estimate = config.bwd_cost_estimate or _bwd_cost_estimate(
      q,
      k,
      v,
      q_segment_ids,
      kv_segment_ids,
      logsumexp,
      do_dp,
      di,
      mask_info.partial_mask_blocks,  # pyrefly: ignore[bad-argument-type]
      q_sequence,
      out_shapes,
      dkv_mask_sparsity,
  )

  with jax.named_scope(kernel_name):
    dq_unreduced, dk, dv = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shapes,
        input_output_aliases=input_output_aliases,
        # We set all dimensions to arbitrary because:
        # 1) for heads, we are reducing over heads
        # 2) for kv_seq_len, the splash attention prefetch schedule assumes no
        #     megacore
        # 3) for q_seq_len, we are reducing over it to compute dkv
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",) * len(grid),
            vmem_limit_bytes=(
                64 * 1024 * 1024 if (bq >= 2048 or bkv >= 2048) else None
            ),
        ),
        name=kernel_name,
        cost_estimate=cost_estimate,
        interpret=config.interpret,
        metadata=metadata,
    )(*args, dq, dk, dv)
  dq = (
      dq_unreduced
      if dq_unreduced.ndim == q.ndim
      else dq_unreduced.sum(axis=0)
  )
  if reduce_dkv_over_q_heads:
    dk = dk.reshape(
        num_kv_heads, q_heads_per_kv_head, kv_seq_len, head_dim_qk
    ).sum(axis=1)
    dv = dv.reshape(
        num_kv_heads, q_heads_per_kv_head, kv_seq_len, head_dim_v
    ).sum(axis=1)
    if is_mqa:
      dk = jnp.squeeze(dk, axis=0)
      dv = jnp.squeeze(dv, axis=0)
  if has_unvisited_kv_rows and not alias_dkv:
    dk, dv = mask_info_lib.zero_unvisited_dkv_rows(
        mask_info, kv_steps, bkv, dk, dv
    )
  dq = dq.astype(_unquantized_dtype(q))
  if not keep_dkv_fp32:
    dk = dk.astype(_unquantized_dtype(k))
    dv = dv.astype(_unquantized_dtype(v))
  return dq, dk, dv


def _splash_attention_bwd(
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    res: base.SplashResidualsType | _QuantizedSplashResidualsType,
    grads: jax.Array | tuple[jax.Array, dict[str, jax.Array]],
    *,
    dkv_has_unvisited_kv_rows: bool = True,
) -> tuple[
    MaskInfo | None,  # fwd_mask_info
    MaskInfo | None,  # dvk_mask_info
    jax.Array,  # q
    jax.Array,  # k
    jax.Array,  # v
    base.SegmentIds | None,  # segment_ids
    jax.Array | None,  # segment_ids
    jax.Array | None,  # max_logit_estimate
    jax.Array | None,  # prng_key
    jax.Array | None,  # q_scales
    jax.Array | None,  # k_scales
    jax.Array | None,  # v_scales
    jax.Array | None,  # q_dk
    jax.Array | None,  # q_dk_scales
    jax.Array | None,  # k_dq
    jax.Array | None,  # k_dq_scales
    jax.Array | None,  # v_dp
    jax.Array | None,  # v_dp_scales
]:
  # If `save_residuals` is True, `_splash_attention_fwd` returns `(out, stats)`,
  # so we unpack the gradients, otherwise it returns `out` and `grads` is just
  # `do`.
  if save_residuals:
    assert isinstance(grads, tuple)
    do, _ = grads
  else:
    assert isinstance(grads, jax.Array)
    do = grads
  del save_residuals, fwd_mask_sparsity
  if not config.has_backward_blocks:
    raise ValueError("Need to specify backward blocks.")
  bq_dkv, bkv_dkv_memory, bkv_dkv_compute = (
      config.block_q_dkv,
      config.block_kv_dkv,
      config.block_kv_dkv_compute,
  )
  if len(res) == 9:
    (
        q,
        k,
        v,
        segment_ids,
        sinks,
        o,
        logsumexp,
        dkv_mask_info,
        prng_key,
    ) = res
    q_scales = k_scales = v_scales = q_dk = q_dk_scales = k_dq = k_dq_scales = (
        None
    )
  else:
    (
        q,
        k,
        v,
        segment_ids,
        sinks,
        o,
        logsumexp,
        dkv_mask_info,
        prng_key,
        q_scales,
        k_scales,
        v_scales,
        q_dk,
        q_dk_scales,
        k_dq,
        k_dq_scales,
    ) = res
  logsumexp = jnp.where(jnp.isneginf(logsumexp), 1e30, logsumexp)

  do_dp, do_dp_scales = base.apply_quantization(
      do,
      quant_dtype=jnp.float8_e4m3fn,
      strategy=config.quant_config.do_dp,
      contract_axis=-1,
  )
  if config.quant_config.do_dv == config.quant_config.do_dp and (
      config.quant_config.do_dv
      in (
          QuantizationStrategy.UNQUANTIZED,
          QuantizationStrategy.CAST,
          QuantizationStrategy.PER_TENSOR,
      )
  ):
    do_dv, do_dv_scales = None, do_dp_scales
  else:
    do_dv, do_dv_scales = base.apply_quantization(
        do,
        quant_dtype=jnp.float8_e4m3fn,
        strategy=config.quant_config.do_dv,
        contract_axis=-2,
    )

  # di: [num_heads, q_seq_len]
  do_dequant = do_dp.astype(jnp.float32) * (
      1.0 if do_dp_scales is None else do_dp_scales.astype(jnp.float32)
  )
  di = jnp.einsum("hsd,hsd->hs", o.astype(jnp.float32), do_dequant)  # pyrefly: ignore[missing-attribute]
  dq, dk, dv = _splash_attention_bwd_dkv(
      q,
      k,
      v,
      segment_ids,
      logsumexp,
      do_dp,
      do_dv,
      di,
      bq=bq_dkv,  # pyrefly: ignore[bad-argument-type]
      bkv=bkv_dkv_memory,  # pyrefly: ignore[bad-argument-type]
      bkv_compute=bkv_dkv_compute,  # pyrefly: ignore[bad-argument-type]
      is_mqa=is_mqa,
      mask_info=dkv_mask_info,  # pyrefly: ignore[bad-argument-type]
      mask_value=mask_value,
      mask_function=mask_function,
      config=config,
      dkv_mask_sparsity=dkv_mask_sparsity,
      dkv_has_unvisited_kv_rows=dkv_has_unvisited_kv_rows,
      prng_key=prng_key,
      q_dk=q_dk,
      k_dq=k_dq,
      q_scales=q_scales,
      k_scales=k_scales,
      v_scales=v_scales,
      q_dk_scales=q_dk_scales,
      k_dq_scales=k_dq_scales,
      do_dp_scales=do_dp_scales,
      do_dv_scales=do_dv_scales,
  )
  dsinks = None
  if sinks is not None:
    logsumexp_ = (logsumexp / LOG2E) if config.use_base2_exp else logsumexp
    sinks_exp = -jnp.exp(
        sinks[..., None, None].astype(jnp.float32)
        - logsumexp_[..., None].astype(jnp.float32)
    )
    dsinks = jnp.sum(  # pyrefly: ignore[bad-argument-type]
        sinks_exp * o.astype(jnp.float32) * do.astype(jnp.float32),
        axis=(-1, -2),
    ).astype(sinks.dtype)
  # Match the signature of the fwd function.
  assert dq is not None
  return (
      None,  # fwd_mask_info
      None,  # dvk_mak_info
      dq,  # q
      dk,  # k
      dv,  # v
      None,  # segment_ids
      dsinks,  # sinks
      None,  # max_logit_estimate
      None,  # prng_key
      None,  # q_scales
      None,  # k_scales
      None,  # v_scales
      None,  # q_dk
      None,  # q_dk_scales
      None,  # k_dq
      None,  # k_dq_scales
      None,  # v_dp
      None,  # v_dp_scales
  )


def _splash_attention_custom_bwd(
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    local_band_skip: bool,
    dkv_has_unvisited_kv_rows: bool,
    res: base.SplashResidualsType | _QuantizedSplashResidualsType,
    grads: jax.Array | tuple[jax.Array, dict[str, jax.Array]],
):
  del local_band_skip
  return _splash_attention_bwd(
      save_residuals,
      mask_value,
      is_mqa,
      config,
      mask_function,
      fwd_mask_sparsity,
      dkv_mask_sparsity,
      res,
      grads,
      dkv_has_unvisited_kv_rows=dkv_has_unvisited_kv_rows,
  )


_splash_attention_custom.defvjp(
    _splash_attention_fwd, _splash_attention_custom_bwd
)


@partial(
    jax.jit,
    static_argnames=[
        "is_mqa",
        "config",
        "save_residuals",
        "mask_value",
        "mask_function",
        "fwd_mask_sparsity",
        "dkv_mask_sparsity",
        "local_band_skip",
        "dkv_has_unvisited_kv_rows",
    ],
)
def _splash_attention(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None = None,
    sinks: jax.Array | None = None,
    *,
    is_mqa: bool,
    config: SplashConfig | None,
    save_residuals: bool,
    mask_value: float,
    max_logit_value: jax.Array | None = None,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    local_band_skip: bool = False,
    dkv_has_unvisited_kv_rows: bool = True,
    prng_key: jax.Array | None = None,
    q_scales: jax.Array | None = None,
    k_scales: jax.Array | None = None,
    v_scales: jax.Array | None = None,
    q_dk: jax.Array | None = None,
    q_dk_scales: jax.Array | None = None,
    k_dq: jax.Array | None = None,
    k_dq_scales: jax.Array | None = None,
    v_dp: jax.Array | None = None,
    v_dp_scales: jax.Array | None = None,
) -> base.SplashCustomReturnType:
  return _splash_attention_custom(
      fwd_mask_info,
      dkv_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      config=config,
      max_logit_value=max_logit_value,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      dkv_mask_sparsity=dkv_mask_sparsity,
      local_band_skip=local_band_skip,
      dkv_has_unvisited_kv_rows=dkv_has_unvisited_kv_rows,
      prng_key=prng_key,
      q_scales=q_scales,
      k_scales=k_scales,
      v_scales=v_scales,
      q_dk=q_dk,
      q_dk_scales=q_dk_scales,
      k_dq=k_dq,
      k_dq_scales=k_dq_scales,
      v_dp=v_dp,
      v_dp_scales=v_dp_scales,
  )


@jax.tree_util.register_pytree_node_class
class SplashAttentionKernel:

  def __init__(
      self,
      fwd_mask_info: MaskInfo,
      dkv_mask_info: MaskInfo | None,
      **kwargs,
  ):
    self.kwargs = kwargs
    self.fwd_mask_info = fwd_mask_info
    self.dkv_mask_info = dkv_mask_info

  def __call__(self, *args, **kwargs) -> base.SplashCustomReturnType:
    return _splash_attention(
        self.fwd_mask_info,
        self.dkv_mask_info,
        *args,
        **dict(self.kwargs, **kwargs),
    )

  def manual_sharding_spec(self, sharding: jax.sharding.NamedSharding):
    """Returns a value that can be used as a shard_map partition spec for the kernel."""
    if self.fwd_mask_info.block_mask is not None:
      block_mask_shape = self.fwd_mask_info.block_mask.shape
      try:
        sharding.shard_shape(block_mask_shape)
      except ValueError as exc:
        raise ValueError(
            "The sharding must divide the mask blocks evenly between devices"
        ) from exc

    if len(sharding.spec) != 1:
      raise ValueError("Only q sequence sharding is supported.")

    _resolve_spec = lambda x: sharding.spec if x is not None else None
    mask_info_specs = MaskInfo(
        mask_next=_resolve_spec(self.fwd_mask_info.mask_next),  # pyrefly: ignore[bad-argument-type]
        active_rows=_resolve_spec(self.fwd_mask_info.active_rows),  # pyrefly: ignore[bad-argument-type]
        active_cols=_resolve_spec(self.fwd_mask_info.active_cols),  # pyrefly: ignore[bad-argument-type]
        num_active_blocks=_resolve_spec(self.fwd_mask_info.num_active_blocks),  # pyrefly: ignore[bad-argument-type]
        block_mask=_resolve_spec(self.fwd_mask_info.block_mask),  # pyrefly: ignore[bad-argument-type]
        partial_mask_blocks=jax.sharding.PartitionSpec()  # replicated  # pyrefly: ignore[bad-argument-type]
        if self.fwd_mask_info.partial_mask_blocks is not None
        else None,
        q_sequence=_resolve_spec(self.fwd_mask_info.q_sequence),  # pyrefly: ignore[bad-argument-type]
    )
    return SplashAttentionKernel(
        mask_info_specs,
        mask_info_specs if self.dkv_mask_info is not None else None,
        **self.kwargs,
    )

  def tree_flatten(self):
    return ((self.fwd_mask_info, self.dkv_mask_info), self.kwargs)

  @classmethod
  def tree_unflatten(cls, kwargs, values):
    fwd_mask_info, dkv_mask_info = values
    # NamedTuples are not preserved during pytree serialization.
    dkv_mask_info = (
        MaskInfo(*dkv_mask_info) if dkv_mask_info is not None else None
    )
    return SplashAttentionKernel(
        MaskInfo(*fwd_mask_info), dkv_mask_info, **kwargs
    )


# Sub-grid of local_band_skip's triangles, halved until the sub-tiles are a
# multiple of 128 wide.
_LOCAL_BAND_GRID = 4


def _lane_aligned_split(g: int, size: int) -> int:
  """Largest g / 2**n >= 1 that splits `size` into multiples of 128."""
  while g > 1 and size % (g * NUM_LANES):
    g //= 2
  return max(g, 1)


def _is_aligned_local_band(mask: mask_lib.Mask, config: SplashConfig) -> bool:
  """Whether the forward's local band skip is exact and skips work for `mask`."""
  if isinstance(mask, mask_lib.LocalMask):
    right = mask.window_size[1]
    if right is None or right > 0:
      return False
    local, masks = mask, (mask,)
  elif isinstance(mask, mask_lib.LogicalAnd):
    sides = (mask.left, mask.right)
    causals = [m for m in sides if isinstance(m, mask_lib.CausalMask)]
    locals_ = [m for m in sides if isinstance(m, mask_lib.LocalMask)]
    if len(causals) != 1 or len(locals_) != 1:
      return False
    local, masks = locals_[0], (causals[0], locals_[0])
  else:
    return False
  arange = np.arange(mask.shape[0])
  left = local.window_size[0]
  bkc = config.block_kv_compute
  if left is None or bkc is None:
    return False
  return (
      mask.shape[0] == mask.shape[1]
      and all(
          m.offset == 0 and np.array_equal(m.q_sequence, arange) for m in masks
      )
      and 0 <= left <= config.block_q == config.block_kv
      and config.block_q >= 2 * NUM_LANES
      and config.block_kv % bkc == 0
      and bkc % NUM_LANES == 0
      and config.num_stacked_q_heads == 1
      and not config.dropout_rate
  )


def _make_splash_attention(
    mask: np.ndarray | mask_lib.Mask,
    *,
    config: SplashConfig | None = None,
    is_mqa: bool,
    save_residuals: bool = False,
    mask_value: float = base.DEFAULT_MASK_VALUE,
    downcast_smem_data: bool = True,
    partial_mask_blocks_dtype: jax.typing.DTypeLike = np.int8,
    q_seq_shards: int,
):
  if len(mask.shape) != 2:
    raise ValueError(f"Unexpected mask shape: {mask.shape}")

  if isinstance(mask, np.ndarray):
    mask = mask_lib.NumpyMask(mask)

  if config is None:
    config = SplashConfig.get_default()

  if (config.qk_diag_skip or config.sv_diag_skip) and not (
      isinstance(mask, mask_lib.CausalMask) and mask.offset == 0
  ):
    # The skip assumes kv > q is ALWAYS masked and kv <= q never is — a property
    # of the pure causal mask with offset 0. Any mask that admits a valid kv > q
    # entry (bidirectional, local/sliding window, positive offset, custom) would
    # be silently corrupted, so fail loud. (Block-shape preconditions are
    # enforced in SplashConfig.__post_init__.)
    param_name = "sv_diag_skip" if config.sv_diag_skip else "qk_diag_skip"
    # The mask classes define no useful repr, so describe the mask by hand.
    mask_desc = type(mask).__name__
    if isinstance(mask, mask_lib.CausalMask):
      mask_desc += f" with offset {mask.offset}"
    raise ValueError(
        f"{param_name}=True requires a pure CausalMask with offset 0 (the skip"
        f" assumes the kv > q region is masked); got {mask_desc}. Disable"
        f" {param_name} for non-causal masks."
    )

  local_band_skip = q_seq_shards == 1 and _is_aligned_local_band(mask, config)

  process_fn = partial(
      mask_info_lib.process_mask,
      downcast_smem_data=downcast_smem_data,
      partial_mask_blocks_dtype=partial_mask_blocks_dtype,
      q_seq_shards=q_seq_shards,
  )

  fwd_mask_info, mask_function_fwd = process_fn(
      mask,
      (config.block_q, config.block_kv),
  )
  if fwd_mask_info.block_mask is None:
    fwd_mask_sparsity = 1.0
  elif fwd_mask_info.block_mask.size == 0:
    fwd_mask_sparsity = 0.0
  else:
    fwd_mask_sparsity = float(np.mean(fwd_mask_info.block_mask > 0))
  fwd_mask_info = tree_util.tree_map(jnp.array, fwd_mask_info)

  dkv_mask_info = None
  dkv_has_unvisited_kv_rows = True
  if config.has_backward_blocks:
    bq_dkv, bkv_dkv = config.block_q_dkv, config.block_kv_dkv
    dkv_mask_info, mask_function_dkv = process_fn(
        mask,
        (bq_dkv, bkv_dkv),
        is_dkv=True,
        return_dynamic_grid=config.dq_reduction_steps in (1, 3),
        omit_empty_dkv_rows=True,
    )
    assert bq_dkv is not None and bkv_dkv is not None
    q_blocks_per_shard = mask.shape[0] // q_seq_shards // bq_dkv
    kv_blocks_per_shard = mask.shape[1] // bkv_dkv
    config = dataclasses.replace(
        config,
        dkv_q_blocks_are_contiguous=mask_info_lib.dkv_q_blocks_are_contiguous(
            dkv_mask_info, q_blocks_per_shard
        ),
    )
    dkv_has_unvisited_kv_rows = mask_info_lib.dkv_has_unvisited_kv_rows(
        dkv_mask_info, kv_blocks_per_shard
    )
    assert (mask_function_fwd is None) == (mask_function_dkv is None)

    if dkv_mask_info.block_mask is None:
      dkv_mask_sparsity = 1.0
    elif dkv_mask_info.block_mask.size == 0:
      dkv_mask_sparsity = 0.0
    else:
      dkv_mask_sparsity = float(np.mean(dkv_mask_info.block_mask > 0))
    dkv_mask_info = tree_util.tree_map(jnp.array, dkv_mask_info)
  else:
    dkv_mask_sparsity = 1.0

  return SplashAttentionKernel(
      fwd_mask_info,
      dkv_mask_info,
      config=config,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      mask_value=mask_value,
      mask_function=mask_function_fwd,
      fwd_mask_sparsity=fwd_mask_sparsity,
      dkv_mask_sparsity=dkv_mask_sparsity,
      local_band_skip=local_band_skip,
      dkv_has_unvisited_kv_rows=dkv_has_unvisited_kv_rows,
  )


def _make_dynamic_splash_attention(
    mask: jax.Array,
    *,
    mesh: jax.sharding.Mesh | None = None,
    mask_spec: jax.sharding.PartitionSpec | None = None,
    config: SplashConfig | None = None,
    is_mqa: bool,
    save_residuals: bool = False,
    mask_value: float = base.DEFAULT_MASK_VALUE,
    downcast_smem_data: bool = True,
    partial_mask_blocks_dtype: jax.typing.DTypeLike = np.int8,
):
  if (mesh is not None) != (mask_spec is not None):
    raise ValueError(
        "Either both or neither of mesh and mask_spec must be specified."
    )

  if mask_spec is not None and len(mask_spec) != 1:
    raise ValueError("Only shard over the query sequence dimension.")

  if len(mask.shape) != 2:
    raise ValueError(f"Unexpected mask shape: {mask.shape}")

  if config is None:
    config = SplashConfig.get_default()

  if config.qk_diag_skip or config.sv_diag_skip:
    # The skip treats every partial block as an aligned causal diagonal block,
    # which only a static pure CausalMask guarantees; a dynamic mask can have
    # off-diagonal or non-causal partial blocks, which would be corrupted.
    param_name = "sv_diag_skip" if config.sv_diag_skip else "qk_diag_skip"
    raise ValueError(
        f"{param_name}=True is not supported with dynamic masks (the skip"
        " assumes a static pure CausalMask with offset 0)."
    )

  config = dataclasses.replace(
      config,
      dq_reduction_steps=(
          3 if config.dq_reduction_steps is None else config.dq_reduction_steps
      ),
      dkv_q_blocks_are_contiguous=False,
  )

  def process_mask_shard(mask):
    process_mask_fn = functools.partial(
        mask_info_lib._process_dynamic_mask,
        downcast_smem_data=downcast_smem_data,
        partial_mask_blocks_dtype=partial_mask_blocks_dtype,
    )

    fwd_mask_info = process_mask_fn(
        mask, (config.block_q, config.block_kv), is_dkv=False
    )

    dkv_mask_info = None
    if config.has_backward_blocks:
      dkv_mask_info = process_mask_fn(
          mask,
          (config.block_q_dkv, config.block_kv_dkv),  # pyrefly: ignore[bad-argument-type]
          is_dkv=True,
          omit_empty_dkv_rows=True,
      )

    return fwd_mask_info, dkv_mask_info

  kwargs = dict(
      config=config,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      mask_value=mask_value,
      mask_function=None,
      fwd_mask_sparsity=1.0,
      dkv_mask_sparsity=1.0,
      dkv_has_unvisited_kv_rows=True,
  )

  # If the input mask is replicated we don't need to call shard_map.
  if mask_spec is None:
    fwd_mask_info, dkv_mask_info = process_mask_shard(mask)
    kernel = SplashAttentionKernel(fwd_mask_info, dkv_mask_info, **kwargs)
    return kernel

  mask_info_specs = MaskInfo(
      mask_next=mask_spec,  # pyrefly: ignore[bad-argument-type]
      active_rows=None,
      active_cols=None,
      num_active_blocks=None,
      block_mask=mask_spec,  # pyrefly: ignore[bad-argument-type]
      partial_mask_blocks=mask_spec,  # pyrefly: ignore[bad-argument-type]
      q_sequence=None,
  )
  out_specs = (
      mask_info_specs,
      mask_info_specs if config.has_backward_blocks else None,
  )

  @partial(
      jax.shard_map,
      mesh=mesh,
      in_specs=mask_spec,
      out_specs=out_specs,
      check_vma=False,
  )
  def process_all_shards(mask):
    return process_mask_shard(mask)

  fwd_mask_info, dkv_mask_info = process_all_shards(mask)
  kernel = SplashAttentionKernel(fwd_mask_info, dkv_mask_info, **kwargs)
  kernel_spec = SplashAttentionKernel(*out_specs, **kwargs)

  return (kernel, kernel_spec)


make_splash_mha = partial(_make_splash_attention, is_mqa=False)
make_splash_mqa = partial(_make_splash_attention, is_mqa=True)

make_splash_mha_single_device = partial(make_splash_mha, q_seq_shards=1)

make_splash_mqa_single_device = partial(make_splash_mqa, q_seq_shards=1)

make_dynamic_splash_mqa = partial(_make_dynamic_splash_attention, is_mqa=True)
make_dynamic_splash_mha = partial(_make_dynamic_splash_attention, is_mqa=False)
