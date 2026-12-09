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
"""Pallas Mosaic TPU VJP op for unpaged training SparseMLA."""

import dataclasses
from typing import Annotated, ClassVar, Literal, override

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
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_kernel as fwd_kernel
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_vjp_kernel as vjp_kernel

_QB_CANDIDATES = (32, 16, 8, 4, 2, 1)
_SEG_CANDIDATES = (512, 256, 128)
_TARGET_BLOCK_ROWS = 1024


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Tuning parameters for the TPU training SparseMLA backward VJP kernel.

  By default (`cap_frac=None`), per-chunk segment capacity uses the exact
  worst-case bound so no segments are dropped. Setting `cap_frac` sizes capacity
  from `training_meta.segment_capacity` and truncates tail segments on overflow,
  raising only when executed under `jax.experimental.checkify.checkify`.
  """

  qb: Annotated[int, pydantic.Field(gt=0, le=32)] = 8
  seg: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 512
  num_chunks: Annotated[int, pydantic.Field(gt=0)] = 1
  subt_bwd: Annotated[int, pydantic.Field(gt=0)] = 2
  gather_streams: Annotated[int, pydantic.Field(ge=1, le=4)] = 4
  gather_chunk: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 2048
  cap_frac: Annotated[float, pydantic.Field(gt=0.0)] | None = None
  scatter_mode: Literal["fence", "vec"] = "fence"
  scatter_key_tile: Annotated[int, pydantic.Field(gt=0, multiple_of=128)] = 2048
  scatter_rows_per_desc: Annotated[
      int, pydantic.Field(gt=0, multiple_of=16)
  ] = 16
  inflight: Annotated[int, pydantic.Field(ge=0)] = 2
  use_gather_slots: bool = False
  vmem_limit_bytes: Annotated[int, pydantic.Field(gt=0)] | None = None


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuSparseMlaTrainingVjp(
    training_base.SparseMlaTrainingVjp[Config]
):
  """Pallas Mosaic TPU VJP implementation of unpaged training SparseMLA.

  Preconditions:
    - Each query's valid keys in `topk_indices` must be distinct.
    - `q`, `k_nope`, `k_rope`, `dout` (and optional `q_rope`) must be `bfloat16`
      with `d_nope % 256 == 0` and `d_rope % 64 == 0`; `float32` falls back to
      `xla`.
    - When `topk_is_sorted=True`, each query's `topk_indices` row must be
      pre-sorted ascending with invalid entries at the tail (enables the Pallas
      bitonic union kernel when `qb * K >= 1024` and `qb`, `K` are powers of 2).
  """

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      residuals: training_base.TrainingResiduals,
      out: Float[Array, "B T H D_nope"],
      dout: Float[Array, "B T H D_nope"],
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
  ) -> tuple[training_base.SparseMlaTrainingGrads, None]:
    del q_chunk_size
    if return_residuals:
      raise NotImplementedError("`return_residuals` not supported in VJP.")
    if k_rope is None:
      raise NotImplementedError("k_rope=None (d_rope=0) is not yet supported.")
    lse, _ = residuals
    b, t, h, _ = q.shape
    _, s, d_nope = k_nope.shape
    _, _, d_rope = k_rope.shape
    k = topk_indices.shape[2]
    if (
        q.dtype != jnp.bfloat16
        or k_nope.dtype != jnp.bfloat16
        or k_rope.dtype != jnp.bfloat16
        or dout.dtype != jnp.bfloat16
        or (q_rope is not None and q_rope.dtype != jnp.bfloat16)
    ):
      raise NotImplementedError(
          f"Mosaic TPU SparseMLA VJP requires bfloat16 inputs, got"
          f" q={q.dtype}, dout={dout.dtype}."
      )
    if d_nope % 256 != 0 or d_rope % 64 != 0:
      raise NotImplementedError(
          f"Mosaic TPU SparseMLA VJP requires d_nope % 256 == 0 and d_rope % 64"
          f" == 0, got (d_nope={d_nope}, d_rope={d_rope})."
      )
    if t % (config.qb * config.num_chunks) != 0:
      raise NotImplementedError(
          f"T ({t}) must be divisible by qb * num_chunks"
          f" ({config.qb * config.num_chunks})."
      )
    if (config.qb * h) % 8 != 0:
      raise NotImplementedError(
          f"qb * H ({config.qb * h}) must be a multiple of 8."
      )
    if (s + 1) << max(1, (config.qb - 1).bit_length()) >= 2**31:
      raise NotImplementedError(
          f"S={s} with qb={config.qb} overflows 31-bit key/query packing."
      )
    nb_c = (t // config.qb) // config.num_chunks
    if config.cap_frac is not None:
      cap = training_meta.segment_capacity(
          t,
          qb=config.qb,
          seg=config.seg,
          topk=k,
          num_chunks=config.num_chunks,
          cap_frac=config.cap_frac,
          partial_row_bytes=vjp_kernel.dl_row_width(d_nope, d_rope) * 4,
      )
      effective_cap = cap
    else:
      cap = None
      worst_cap = (
          nb_c * fwd_kernel.align_up(config.qb * k, config.seg) // config.seg
      )
      effective_cap = max(8, fwd_kernel.align_up(worst_cap, 8))
    max_cap = fwd_kernel.MAX_SCALAR_PREFETCH_BYTES // 16
    if effective_cap < nb_c or effective_cap > max_cap:
      raise NotImplementedError(
          f"Segment capacity {effective_cap} out of supported range"
          f" [{nb_c}, {max_cap}] for T={t}, qb={config.qb}, seg={config.seg},"
          f" num_chunks={config.num_chunks}."
      )
    interpret = (
        not pltpu.is_tpu_device() and not config_lib.cross_compile.value
    )

    def run_seq(q_i, kn_i, kr_i, idx_i, out_i, lse_i, do_i, qr_i):
      return vjp_kernel.sparse_mla_bwd_single(
          q_i,
          kn_i,
          kr_i,
          idx_i,
          out_i,
          lse_i,
          do_i,
          q_rope=qr_i,
          attention_sinks=attention_sinks,
          sm_scale=sm_scale,
          qb=config.qb,
          seg=config.seg,
          num_chunks=config.num_chunks,
          cap=cap,
          subt_bwd=config.subt_bwd,
          gather_chunk=config.gather_chunk,
          gather_streams=config.gather_streams,
          scatter_mode=config.scatter_mode,
          scatter_key_tile=config.scatter_key_tile,
          scatter_rows_per_desc=config.scatter_rows_per_desc,
          inflight=config.inflight,
          use_gather_slots=config.use_gather_slots,
          use_bitonic_meta=topk_is_sorted and (
              interpret or pltpu.is_tpu_device()
          ),
          vmem_limit_bytes=config.vmem_limit_bytes,
          interpret=interpret,
      )

    if b == 1:
      dq_0, dqr_0, dkn_0, dkr_0, ds_0 = run_seq(
          q[0],
          k_nope[0],
          k_rope[0],
          topk_indices[0],
          out[0],
          lse[0],
          dout[0],
          None if q_rope is None else q_rope[0],
      )
      dq = dq_0[None]
      dqr = None if dqr_0 is None else dqr_0[None]
      dkn = dkn_0[None]
      dkr = dkr_0[None]
      dsinks = (
          ds_0.astype(attention_sinks.dtype)
          if (ds_0 is not None and attention_sinks is not None)
          else None
      )
    else:
      xs = (
          (q, k_nope, k_rope, topk_indices, out, lse, dout)
          if q_rope is None
          else (q, k_nope, k_rope, topk_indices, out, lse, dout, q_rope)
      )

      def _scan_body(_, item):
        if q_rope is None:
          q_i, kn_i, kr_i, idx_i, out_i, lse_i, do_i = item
          qr_i = None
        else:
          q_i, kn_i, kr_i, idx_i, out_i, lse_i, do_i, qr_i = item
        return None, run_seq(q_i, kn_i, kr_i, idx_i, out_i, lse_i, do_i, qr_i)

      _, (dq, dqr, dkn, dkr, dsinks_all) = jax.lax.scan(_scan_body, None, xs)
      dsinks = (
          jnp.sum(dsinks_all, axis=0).astype(attention_sinks.dtype)
          if (dsinks_all is not None and attention_sinks is not None)
          else None
      )

    grads: training_base.SparseMlaTrainingGrads = {
        "q": dq,
        "k_nope": dkn,
        "k_rope": dkr,
        "topk_indices": jnp.zeros(topk_indices.shape, jax.dtypes.float0),
    }
    if q_rope is not None:
      grads["q_rope"] = dqr
    if attention_sinks is not None:
      grads["attention_sinks"] = dsinks
    return grads, None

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
    seg = next((c for c in _SEG_CANDIDATES if c <= max(128, qb * k)), 128)
    subt_bwd = 2 if seg >= 256 else 1
    nb = t // qb
    num_chunks = fwd_kernel.min_num_chunks(
        nb,
        qb,
        k,
        seg,
        partial_row_bytes=vjp_kernel.dl_row_width(d_nope, d_rope) * 4,
    )
    if num_chunks is None:
      raise NotImplementedError(
          f"No valid num_chunks dividing nb={nb} fits SMEM/HBM partial-dL"
          f" budget for qb={qb}, K={k}, seg={seg}, d_nope={d_nope},"
          f" d_rope={d_rope}."
      )
    return Config(
        qb=qb,
        seg=seg,
        num_chunks=num_chunks,
        subt_bwd=subt_bwd,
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
    partial_row_bytes = vjp_kernel.dl_row_width(d_nope, d_rope) * 4
    for qb in _QB_CANDIDATES:
      if t % qb != 0 or (qb * h) % 8 != 0 or qb * h > _TARGET_BLOCK_ROWS:
        continue
      nb = t // qb
      for seg in _SEG_CANDIDATES:
        if seg > max(128, qb * k):
          continue
        num_chunks = fwd_kernel.min_num_chunks(
            nb, qb, k, seg, partial_row_bytes=partial_row_bytes
        )
        if num_chunks is None:
          continue
        subt_choices = (1, 2) if seg >= 256 else (1,)
        for subt_bwd in subt_choices:
          configs.add(
              Config(
                  qb=qb,
                  seg=seg,
                  num_chunks=num_chunks,
                  subt_bwd=subt_bwd,
              )
          )
    return configs

  @override
  def supported_on(self, device: jax.Device) -> bool:
    if device.platform != "tpu":
      return False
    tpu_info = pltpu.get_tpu_info()
    return tpu_info.generation == 7 and tpu_info.sparse_core is not None
