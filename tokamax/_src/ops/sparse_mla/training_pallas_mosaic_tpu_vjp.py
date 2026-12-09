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
from jax.extend import backend
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import config as config_lib
from tokamax._src import jaxtyping
from tokamax._src import shape
from tokamax._src.ops import op
from tokamax._src.ops.sparse_mla import training_base
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_kernel as fwd_kernel
from tokamax._src.ops.sparse_mla import training_pallas_mosaic_tpu_vjp_kernel as vjp_kernel


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Tuning parameters for the TPU training SparseMLA backward VJP kernel.

  By default (`cap_frac=None`), per-chunk segment capacity uses the exact
  worst-case bound so no segments are dropped. Setting `cap_frac` sizes capacity
  from `training_meta.segment_capacity` and truncates tail segments on overflow,
  raising only when executed under `jax.experimental.checkify.checkify`.

  Attributes:
    qb: Queries grouped per block (`1 <= qb <= 32`).
    seg: Union slots per segment (positive multiple of 128).
    num_chunks: Query chunks dividing `T // qb`.
    subt_bwd: Backward sub-tiles per segment (`1` or divisor of `seg // 128`).
    gather_streams: Concurrent SparseCore gather streams (`1..4`).
    gather_chunk: Rows per SparseCore gather subcore chunk (multiple of 128).
    cap_frac: Optional capacity-prior fraction; `None` uses worst-case capacity.
    scatter_mode: Deterministic SparseCore scatter kernel (`"fence"` or
      `"vec"`).
    scatter_key_tile: Keys per SparseCore scatter tile (multiple of 128).
    scatter_rows_per_desc: Partial rows per scatter DMA descriptor.
    scatter_load_slots: Partial-row load slots for `"fence"` scatter (`>= 2`).
    inflight: Maximum concurrent in-flight gather buffers (`0` disables gating).
    use_gather_slots: Enables rotating aliased gather slots across chunks.
    vmem_limit_bytes: Optional VMEM limit override (`None` uses device info).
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
  scatter_load_slots: Annotated[int, pydantic.Field(ge=2)] = 4
  inflight: Annotated[int, pydantic.Field(ge=0)] = 2
  use_gather_slots: bool = True
  vmem_limit_bytes: Annotated[int, pydantic.Field(gt=0)] | None = None


@dataclasses.dataclass(frozen=True)
class PallasMosaicTpuSparseMlaTrainingVjp(
    training_base.SparseMlaTrainingVjp[Config]
):
  """Pallas Mosaic TPU VJP implementation of unpaged training SparseMLA.

  Preconditions:
    - Each query's valid keys in `topk_indices` must be distinct.
    - `q`, `k_nope`, `dout`, and optional `k_rope` / `q_rope` must be `bfloat16`
      with `d_nope % 256 == 0` and `d_rope % 64 == 0` (`k_rope=None` uses
      `d_rope=0`); `float32` falls back to `xla`.
    - When `topk_is_sorted=True`, each query's `topk_indices` row must be
      pre-sorted ascending with invalid entries at the tail (enables the Pallas
      bitonic union kernel when `qb * K >= 1024` and `qb`, `K` are powers of 2).
  """

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

  def _run_vjp(
      self,
      lse: jax.Array,
      out: jax.Array,
      dout: jax.Array,
      q: jax.Array,
      k_nope: jax.Array,
      topk_indices: jax.Array,
      *,
      dlse: jax.Array | None = None,
      q_rope: jax.Array | None = None,
      k_rope: jax.Array | None = None,
      attention_sinks: jax.Array | None = None,
      sm_scale: float = 1.0,
      topk_is_sorted: bool = False,
      config: Config,
  ) -> training_base.SparseMlaTrainingGrads:
    """Runs the Mosaic TPU VJP kernel with optional `dlse` cotangent."""
    b, t, h, _ = q.shape
    _, s, d_nope = k_nope.shape
    d_rope = 0 if k_rope is None else k_rope.shape[2]
    k = topk_indices.shape[2]
    if (
        q.dtype != jnp.bfloat16
        or k_nope.dtype != jnp.bfloat16
        or (k_rope is not None and k_rope.dtype != jnp.bfloat16)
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
    cap = fwd_kernel.resolve_segment_capacity(
        t,
        qb=config.qb,
        seg=config.seg,
        topk=k,
        num_chunks=config.num_chunks,
        cap_frac=config.cap_frac,
        partial_row_bytes=vjp_kernel.dl_row_width(d_nope, d_rope) * 4,
    )
    interpret = (
        not pltpu.is_tpu_device() and not config_lib.cross_compile.value
    )

    def run_seq(q_i, kn_i, kr_i, idx_i, out_i, lse_i, do_i, dlse_i, qr_i):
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
          dlse=dlse_i,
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
          scatter_load_slots=config.scatter_load_slots,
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
          None if k_rope is None else k_rope[0],
          topk_indices[0],
          out[0],
          lse[0],
          dout[0],
          None if dlse is None else dlse[0],
          None if q_rope is None else q_rope[0],
      )
      dq = dq_0[None]
      dqr = None if dqr_0 is None else dqr_0[None]
      dkn = dkn_0[None]
      dkr = None if dkr_0 is None else dkr_0[None]
      if ds_0 is not None and attention_sinks is not None:
        dsinks = ds_0.astype(attention_sinks.dtype)
      else:
        dsinks = None
    else:

      def _scan_body(_, item):
        return None, run_seq(*item)

      _, (dq, dqr, dkn, dkr, dsinks_all) = jax.lax.scan(
          _scan_body,
          None,
          (q, k_nope, k_rope, topk_indices, out, lse, dout, dlse, q_rope),
      )
      if dsinks_all is not None and attention_sinks is not None:
        dsinks = jnp.sum(dsinks_all, axis=0).astype(attention_sinks.dtype)
      else:
        dsinks = None

    grads: training_base.SparseMlaTrainingGrads = {
        "q": dq,
        "k_nope": dkn,
        "topk_indices": jnp.zeros(topk_indices.shape, jax.dtypes.float0),
    }
    if k_rope is not None:
      grads["k_rope"] = dkr
    if q_rope is not None:
      grads["q_rope"] = dqr
    if attention_sinks is not None:
      grads["attention_sinks"] = dsinks
    return grads

  def run_with_dlse(
      self,
      lse: jax.Array,
      out: jax.Array,
      dout: jax.Array,
      dlse: jax.Array | None,
      q: jax.Array,
      k_nope: jax.Array,
      topk_indices: jax.Array,
      *,
      q_rope: jax.Array | None = None,
      k_rope: jax.Array | None = None,
      attention_sinks: jax.Array | None = None,
      sm_scale: float = 1.0,
      topk_is_sorted: bool = False,
      q_chunk_size: int | None = None,
  ) -> training_base.SparseMlaTrainingGrads:
    """Runs Mosaic TPU VJP propagating both `dout` and optional `dlse`."""
    if not self.supports_symbolic_shapes and shape.contains_symbolic_shape((
        lse,
        out,
        dout,
        dlse,
        q,
        k_nope,
        topk_indices,
        q_rope,
        k_rope,
        attention_sinks,
    )):
      raise NotImplementedError("This op does not support symbolic shapes.")
    # max_logit is unused by VJP; reuse lse to match bind's TrainingResiduals.
    ba = self.bind(
        (lse, lse),
        out,
        dout,
        q,
        k_nope,
        topk_indices,
        q_rope=q_rope,
        k_rope=k_rope,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        topk_is_sorted=topk_is_sorted,
        q_chunk_size=q_chunk_size,
    )
    if dlse is not None and dlse.shape != q.shape[:3]:
      raise ValueError(
          f"Expected dlse shape {q.shape[:3]}, got {dlse.shape}."
      )
    bypass = (
        self.bypass_device_check
        or op.is_bypass_device_check_enabled()
        or config_lib.cross_compile.value
    )
    if not bypass:
      for device in op.infer_devices(ba) or {backend.get_default_device()}:
        if not self.supported_on(device):
          raise NotImplementedError(f"Not supported on {device.device_kind}.")
    config = ba.default_config
    with ba._tokamax_metadata(config):  # pylint: disable=protected-access
      return self._run_vjp(
          lse,
          out,
          dout,
          q,
          k_nope,
          topk_indices,
          dlse=dlse,
          q_rope=q_rope,
          k_rope=k_rope,
          attention_sinks=attention_sinks,
          sm_scale=sm_scale,
          topk_is_sorted=topk_is_sorted,
          config=config,
      )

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
    grads = self._run_vjp(
        residuals[0],
        out,
        dout,
        q,
        k_nope,
        topk_indices,
        dlse=None,
        q_rope=q_rope,
        k_rope=k_rope,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        topk_is_sorted=topk_is_sorted,
        config=config,
    )
    return grads, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    q = ba.arguments["q"]
    k_nope = ba.arguments["k_nope"]
    k_rope = ba.arguments["k_rope"]
    topk_indices = ba.arguments["topk_indices"]
    _, t, h, _ = q.shape
    d_nope = k_nope.shape[2]
    d_rope = 0 if k_rope is None else k_rope.shape[2]
    k = topk_indices.shape[2]
    qb, seg = fwd_kernel.select_heuristic_qb_seg(t, h, k)
    subt_bwd = 2 if seg >= 256 else 1
    nb = t // qb
    dlw = vjp_kernel.dl_row_width(d_nope, d_rope)
    num_chunks = fwd_kernel.min_num_chunks(
        nb,
        qb,
        k,
        seg,
        partial_row_bytes=dlw * 4,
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
        scatter_load_slots=vjp_kernel.default_scatter_load_slots(dlw),
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    q = ba.arguments["q"]
    k_nope = ba.arguments["k_nope"]
    k_rope = ba.arguments["k_rope"]
    topk_indices = ba.arguments["topk_indices"]
    _, t, h, _ = q.shape
    d_nope = k_nope.shape[2]
    d_rope = 0 if k_rope is None else k_rope.shape[2]
    k = topk_indices.shape[2]
    heuristic_config = self._get_heuristics_config(ba)
    configs = {heuristic_config}
    dlw = vjp_kernel.dl_row_width(d_nope, d_rope)
    partial_row_bytes = dlw * 4
    scatter_load_slots = vjp_kernel.default_scatter_load_slots(dlw)
    for qb, seg, num_chunks, use_gather_slots in (
        fwd_kernel.iter_autotuning_candidates(
            t, h, k, partial_row_bytes=partial_row_bytes
        )
    ):
      subt_choices = (1, 2) if seg >= 256 else (1,)
      for subt_bwd in subt_choices:
        configs.add(
            Config(
                qb=qb,
                seg=seg,
                num_chunks=num_chunks,
                subt_bwd=subt_bwd,
                scatter_load_slots=scatter_load_slots,
                use_gather_slots=use_gather_slots,
            )
        )
    return configs

  @override
  def supported_on(self, device: jax.Device) -> bool:
    if device.platform != "tpu":
      return False
    tpu_info = pltpu.get_tpu_info()
    return tpu_info.generation == 7 and tpu_info.sparse_core is not None
