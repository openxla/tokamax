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
"""Pallas Mosaic TPU op for unpaged training SparseMLA."""

import dataclasses
from typing import Annotated, ClassVar, override

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import config as config_lib
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.sparse_mla import training_base
from tokamax._src.ops.sparse_mla import training_meta
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_kernel as kernel_lib
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_vjp

_QB_CANDIDATES = (32, 16, 8, 4, 2, 1)
_SEG_CANDIDATES = (512, 256, 128)
_TARGET_BLOCK_ROWS = 1024


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Tuning parameters for the TPU training SparseMLA forward kernel.

  By default (`cap_frac=None`), per-chunk segment capacity uses the exact
  worst-case bound so no segments are dropped. Setting `cap_frac` sizes capacity
  from `training_meta.segment_capacity` and truncates tail segments on overflow,
  raising only when executed under `jax.experimental.checkify.checkify`.
  """

  qb: Annotated[int, pydantic.Field(gt=0, le=32)] = 8
  seg: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 512
  num_chunks: Annotated[int, pydantic.Field(gt=0)] = 1
  row_split: Annotated[int, pydantic.Field(gt=0)] = 2
  gather_streams: Annotated[int, pydantic.Field(ge=1, le=4)] = 4
  gather_chunk: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 2048
  cap_frac: Annotated[float, pydantic.Field(gt=0.0)] | None = None
  inflight: Annotated[int, pydantic.Field(ge=0)] = 2
  use_gather_slots: bool = False
  vmem_limit_bytes: Annotated[int, pydantic.Field(gt=0)] | None = None

  def __post_init__(self) -> None:
    if self.row_split > self.qb or self.qb % self.row_split != 0:
      raise ValueError(
          f"row_split ({self.row_split}) must divide qb ({self.qb})."
      )


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuSparseMlaTraining(
    training_base.SparseMlaTraining[Config]
):
  """Pallas Mosaic TPU implementation of unpaged training SparseMLA.

  Preconditions:
    - Each query's valid keys in `topk_indices` must be distinct (duplicate
      valid keys within one query can create union runs longer than `qb`).
    - `q`, `k_nope`, `k_rope` (and optional `q_rope`) must be `bfloat16` with
      `d_nope % 256 == 0` and `d_rope % 64 == 0`; `float32` falls back to `xla`.
    - When `topk_is_sorted=True`, each query's `topk_indices` row must be
      pre-sorted ascending with invalid entries at the tail (enables the Pallas
      bitonic union kernel when `qb * K >= 1024` and `qb`, `K` are powers of 2).
  """

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  def __post_init__(self) -> None:
    if self.vjp is None:
      object.__setattr__(
          self,
          "vjp",
          training_pallas_mosaic_tpu_vjp.PallasMosaicTpuSparseMlaTrainingVjp(
              bypass_device_check=self.bypass_device_check
          ),
      )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      q: Float[Array, "B T H D_q"],
      k_nope: Float[Array, "B S D_nope"],
      topk_indices: Int[Array, "B T K"],
      *,
      q_rope: Float[Array, "B T H D_rope"] | None = None,
      k_rope: Float[Array, "B S D_rope"] | None = None,
      attention_sinks: Float[Array, "H"] | None = None,
      sm_scale: float = 1.0,
      topk_is_sorted: bool = False,
      q_chunk_size: int | None = None,
      return_residuals: bool = False,
      config: Config,
  ) -> tuple[jax.Array, training_base.TrainingResiduals]:
    del q_chunk_size, return_residuals
    if k_rope is None:
      raise NotImplementedError("k_rope=None (d_rope=0) is not yet supported.")
    b, t, h, _ = q.shape
    _, s, d_nope = k_nope.shape
    _, _, d_rope = k_rope.shape
    k = topk_indices.shape[2]
    if (
        q.dtype != jnp.bfloat16
        or k_nope.dtype != jnp.bfloat16
        or k_rope.dtype != jnp.bfloat16
        or (q_rope is not None and q_rope.dtype != jnp.bfloat16)
    ):
      raise NotImplementedError(
          f"Mosaic TPU SparseMLA requires bfloat16 inputs, got {q.dtype}."
      )
    if d_nope % 256 != 0 or d_rope % 64 != 0:
      raise NotImplementedError(
          f"Mosaic TPU SparseMLA requires d_nope % 256 == 0 and d_rope % 64"
          f" == 0, got (d_nope={d_nope}, d_rope={d_rope})."
      )
    if t % (config.qb * config.num_chunks) != 0:
      raise NotImplementedError(
          f"T ({t}) must be divisible by qb * num_chunks"
          f" ({config.qb * config.num_chunks})."
      )
    if (config.qb * h // config.row_split) % 8 != 0:
      raise NotImplementedError(
          f"(qb * H) // row_split ({config.qb * h // config.row_split}) must"
          " be a multiple of 8."
      )
    if (s + 1) << max(1, (config.qb - 1).bit_length()) >= 2**31:
      raise NotImplementedError(
          f"S={s} with qb={config.qb} overflows 31-bit key/query packing."
      )
    nb_c = (t // config.qb) // config.num_chunks
    if config.cap_frac is not None:
      _, w_pad = kernel_lib.packed_row_width(d_nope, d_rope)
      cap = training_meta.segment_capacity(
          t,
          qb=config.qb,
          seg=config.seg,
          topk=k,
          num_chunks=config.num_chunks,
          cap_frac=config.cap_frac,
          partial_row_bytes=w_pad * 4,
      )
      effective_cap = cap
    else:
      cap = None
      worst_cap = (
          nb_c * kernel_lib.align_up(config.qb * k, config.seg) // config.seg
      )
      effective_cap = max(8, kernel_lib.align_up(worst_cap, 8))
    max_cap = kernel_lib.MAX_SCALAR_PREFETCH_BYTES // 16
    if effective_cap < nb_c or effective_cap > max_cap:
      raise NotImplementedError(
          f"Segment capacity {effective_cap} out of supported range"
          f" [{nb_c}, {max_cap}] for T={t}, qb={config.qb}, seg={config.seg},"
          f" num_chunks={config.num_chunks}."
      )
    interpret = (
        not pltpu.is_tpu_device() and not config_lib.cross_compile.value
    )

    def run_seq(q_i, kn_i, kr_i, idx_i, qr_i):
      return kernel_lib.sparse_mla_fwd_single(
          q_i,
          kn_i,
          kr_i,
          idx_i,
          q_rope=qr_i,
          attention_sinks=attention_sinks,
          sm_scale=sm_scale,
          qb=config.qb,
          seg=config.seg,
          num_chunks=config.num_chunks,
          cap=cap,
          row_split=config.row_split,
          gather_chunk=config.gather_chunk,
          gather_streams=config.gather_streams,
          inflight=config.inflight,
          use_gather_slots=config.use_gather_slots,
          use_bitonic_meta=topk_is_sorted and (
              interpret or pltpu.is_tpu_device()
          ),
          vmem_limit_bytes=config.vmem_limit_bytes,
          interpret=interpret,
      )

    if b == 1:
      out_0, (lse_0, mx_0) = run_seq(
          q[0],
          k_nope[0],
          k_rope[0],
          topk_indices[0],
          None if q_rope is None else q_rope[0],
      )
      return out_0[None], (lse_0[None], mx_0[None])

    xs = (
        (q, k_nope, k_rope, topk_indices)
        if q_rope is None
        else (q, k_nope, k_rope, topk_indices, q_rope)
    )

    def _scan_body(_, item):
      if q_rope is None:
        q_i, kn_i, kr_i, idx_i = item
        qr_i = None
      else:
        q_i, kn_i, kr_i, idx_i, qr_i = item
      return None, run_seq(q_i, kn_i, kr_i, idx_i, qr_i)

    _, (outs, (lses, mxs)) = jax.lax.scan(_scan_body, None, xs)
    return outs, (lses, mxs)

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    q = ba.arguments["q"]
    k_nope = ba.arguments["k_nope"]
    k_rope = ba.arguments["k_rope"]
    if k_rope is None:
      raise NotImplementedError("k_rope=None (d_rope=0) is not yet supported.")
    topk_indices = ba.arguments["topk_indices"]
    _, t, h, _ = q.shape
    d_nope = k_nope.shape[2]
    d_rope = k_rope.shape[2]
    k = topk_indices.shape[2]
    # Pick the largest valid qb <= 32 dividing t with qb * h <= 1024 and a
    # multiple of 8 (falling back to any qb dividing t with (qb * h) % 8 == 0).
    qb = next(
        (
            c
            for c in _QB_CANDIDATES
            if t % c == 0 and (c * h) % 8 == 0 and c * h <= _TARGET_BLOCK_ROWS
        ),
        None,
    )
    if qb is None:
      qb = next(
          (c for c in _QB_CANDIDATES if t % c == 0 and (c * h) % 8 == 0),
          None,
      )
    if qb is None:
      raise NotImplementedError(
          f"No valid query block size qb <= 32 divides T={t} with (qb * H) % 8"
          f" == 0 for H={h}."
      )
    row_split = 2 if qb >= 2 and (qb * h // 2) % 8 == 0 else 1
    seg = next((c for c in _SEG_CANDIDATES if c <= max(128, qb * k)), 128)
    # Choose num_chunks so scalar-prefetched tables fit SMEM and staged rows
    # stay within the per-chunk HBM staging budget.
    nb = t // qb
    partial_row_bytes = (
        kernel_lib.packed_row_width(d_nope, d_rope)[1] * 4
        if d_nope > 0 and d_nope % 2 == 0 and d_rope > 0 and d_rope % 2 == 0
        else None
    )
    num_chunks = kernel_lib.min_num_chunks(
        nb, qb, k, seg, partial_row_bytes=partial_row_bytes
    )
    if (
        isinstance(
            self.vjp,
            training_pallas_mosaic_tpu_vjp.PallasMosaicTpuSparseMlaTrainingVjp,
        )
        and self.vjp.config is None
        and d_nope > 0
        and d_rope > 0
    ):
      bwd_row_bytes = (
          kernel_lib.align_up(d_nope + d_rope, kernel_lib.LANES) * 4
      )
      if (
          kernel_lib.min_num_chunks(
              nb, qb, k, seg, partial_row_bytes=bwd_row_bytes
          )
          is None
      ):
        num_chunks = None
    if num_chunks is None:
      raise NotImplementedError(
          f"No valid num_chunks dividing nb={nb} fits SMEM/HBM staging budget"
          f" for qb={qb}, K={k}, seg={seg}, d_nope={d_nope}, d_rope={d_rope}."
      )
    return Config(
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        row_split=row_split,
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    q = ba.arguments["q"]
    k_nope = ba.arguments["k_nope"]
    k_rope = ba.arguments["k_rope"]
    if k_rope is None:
      raise NotImplementedError("k_rope=None (d_rope=0) is not yet supported.")
    topk_indices = ba.arguments["topk_indices"]
    _, t, h, _ = q.shape
    d_nope = k_nope.shape[2]
    d_rope = k_rope.shape[2]
    k = topk_indices.shape[2]
    heur = self._get_heuristics_config(ba)
    configs = {heur}
    partial_row_bytes = (
        kernel_lib.packed_row_width(d_nope, d_rope)[1] * 4
        if d_nope > 0 and d_nope % 2 == 0 and d_rope > 0 and d_rope % 2 == 0
        else None
    )
    for qb in _QB_CANDIDATES:
      if t % qb != 0 or (qb * h) % 8 != 0 or qb * h > _TARGET_BLOCK_ROWS:
        continue
      nb = t // qb
      for seg in _SEG_CANDIDATES:
        if seg > max(128, qb * k):
          continue
        num_chunks = kernel_lib.min_num_chunks(
            nb, qb, k, seg, partial_row_bytes=partial_row_bytes
        )
        if num_chunks is None:
          continue
        for row_split in (1, 2):
          if row_split > qb or qb % row_split != 0:
            continue
          if (qb * h // row_split) % 8 != 0:
            continue
          configs.add(
              Config(
                  qb=qb,
                  seg=seg,
                  num_chunks=num_chunks,
                  row_split=row_split,
              )
          )
    return configs

  @override
  def supported_on(self, device: jax.Device) -> bool:
    if device.platform != "tpu":
      return False
    tpu_info = pltpu.get_tpu_info()
    return tpu_info.generation == 7 and tpu_info.sparse_core is not None
