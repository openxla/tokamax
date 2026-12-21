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
"""Ragged dot Pallas-Mosaic-TPU implementation."""

from collections.abc import Callable, Sequence
import dataclasses
import functools
import itertools
from typing import ClassVar, override

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax.sharding import ManualAxisType
import pydantic
from tokamax._src import block_scaled
from tokamax._src import quantization
from tokamax._src.ops import fuser_adapter
from tokamax._src.ops import op
from tokamax._src.ops.gmm_v2 import gmm_fuser
from tokamax._src.ops.gmm_v2 import gmm_v2 as gmm_backend
from tokamax._src.ops.gmm_v2 import tgmm_v2 as tgmm_backend
from tokamax._src.ops.ragged_dot import base

QArray = base.QArray
AsQArray = base.AsQArray
OctaQuantArray = block_scaled.OctaQuantArray
Residuals = None
type FusibleOperand = (
    jax.Array | QArray | AsQArray | OctaQuantArray | fuser_adapter.InputFusion
)


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Pallas Mosaic TPU Ragged Dot config holding the kernel tuning parameters.

  `tile_m`/`tile_k`/`tile_n` are the kernel tile sizes. Leave them `None` (the
  default) to let the kernel choose a VMEM-aware tiling via its `calculate_*`
  heuristic; set all three to force an explicit `TileSizes`.
  """

  tile_m: pydantic.PositiveInt | None = None
  tile_k: pydantic.PositiveInt | None = None
  tile_n: pydantic.PositiveInt | None = None
  bucket_base: pydantic.PositiveInt | None = None
  lhs_buffer_count: pydantic.PositiveInt | None = None


DEFAULT_RAGGED_DOT_DIM_NUMS = base.DEFAULT_RAGGED_DOT_DIM_NUMS
DLHS_RAGGED_DOT_DIM_NUMS = base.TRANS_RHS_RAGGED_DOT_DIM_NUMS
DRHS_RAGGED_DOT_DIM_NUMS = base.RAGGED_CONTRACTING_DOT_DIM_NUMS

UNSUPPORTED_DIMENSIONS_MSG = (
    "Specified ragged_dot_dimension_numbers `{}` not supported. Supported"
    f" dimensions include: {DEFAULT_RAGGED_DOT_DIM_NUMS},"
    f" {DLHS_RAGGED_DOT_DIM_NUMS}, {DRHS_RAGGED_DOT_DIM_NUMS}"
)


def _has_manual_axes(manual_axis_type) -> bool:
  """Returns whether `manual_axis_type` names any manual axes.

  The base VJP always forwards a `manual_axis_type` to its sub-calls, derived
  from the input's type. For unsharded arrays this is a *trivial* value (all
  axis sets empty), which is semantically equivalent to `None`. Only a value
  that actually names axes implies shard_map, which v2 does not support yet.
  """
  if manual_axis_type is None:
    return False
  return bool(
      getattr(manual_axis_type, "varying", None)
      or getattr(manual_axis_type, "unreduced", None)
      or getattr(manual_axis_type, "reduced", None)
  )


@dataclasses.dataclass(frozen=True)
class _DefaultVjp:
  """Default VJP callable for `PallasMosaicTpuV2RaggedDot`."""

  qdtype: str | None
  dlhs_config: Config | None
  drhs_config: Config | None
  rotation: str | None

  def __call__(self, residuals, out, dout, lhs, rhs, **kwargs):
    if self.rotation is not None:
      raise NotImplementedError(
          "rotation is not supported on the ragged_dot backward path."
      )
    if isinstance(rhs, OctaQuantArray):
      raise NotImplementedError(
          "OctaQuant is not supported on the ragged_dot backward path."
      )

    # Build a fresh sub-op for the backward sub-calls. `num_actual_groups`
    # only matters for the drhs (tgmm) path; leave it `None` otherwise.
    def make_fn(num_actual_groups=None, config=None):
      return lambda *args, **kw: PallasMosaicTpuV2RaggedDot(  # pylint: disable=unnecessary-lambda
          qdtype=self.qdtype,
          num_actual_groups=num_actual_groups,
          config=config,
      )(
          *args, **kw
      )

    # Under expert parallelism `group_sizes` is global, but the original
    # local weights `rhs` (available here on the backward path) carry the
    # actual local group count. Capture it and thread it into the tgmm
    # sub-op, since the drhs `_fwd` only sees `lhs`/`dout`, not the weights.
    num_actual_groups = rhs.shape[0]
    return base.vjp(
        residuals,
        out,
        dout,
        lhs,
        rhs,
        dlhs_ragged_dot=make_fn(config=self.dlhs_config),
        drhs_ragged_dot=make_fn(
            num_actual_groups=num_actual_groups, config=self.drhs_config
        ),
        **kwargs,
    )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class PallasMosaicTpuV2RaggedDot(base.RaggedDot[Config, None]):
  """Pallas-Mosaic-TPU ragged dot implementation v2.

  TPU Implementation of the Megablocks Paper https://arxiv.org/abs/2211.15841.
  GMM v2 kernel is functionally equivalent to v1, but offers improved
  performance. For example, v2 uses dynamic dma to reduce redundant compute as
  much as possible, offers heuristic based tile searching, and supports lots of
  fusion options.
  """

  config_cls: ClassVar[type[Config]] = Config
  fusible_argnames: ClassVar[tuple[str, ...]] = ("lhs", "rhs")
  qdtype: jax.typing.DTypeLike | None = None
  # Local weight group count for the drhs (tgmm) path. Under expert
  # parallelism this differs from `group_sizes.shape[0]` (which is global).
  # Set by the custom vjp (see `__post_init__`); `None` for the forward and
  # for direct (non-autodiff) drhs calls.
  num_actual_groups: int | None = None
  dlhs_config: Config | None = None
  drhs_config: Config | None = None
  rotation: str | None = None

  def _default_vjp(self) -> _DefaultVjp:
    qdtype: str | None = (
        self.qdtype if self.qdtype is None else jnp.dtype(self.qdtype).name
    )
    # The dlhs pass is a transposed-rhs gmm whose output dimension is the
    # forward `k`, so the forward tiling does not carry over to it. For
    # example, swapping a forward `tile_n` that splits `n` across MegaCore
    # TensorCores into the dlhs `tile_k` leaves a single dlhs output tile
    # that runs on one core. Without an explicit `dlhs_config`, the dlhs
    # sub-op picks its own tiling (autotuning cache or heuristic).
    drhs_config = (
        self.drhs_config if self.drhs_config is not None else self.config
    )
    return _DefaultVjp(
        qdtype=qdtype,
        dlhs_config=self.dlhs_config,
        drhs_config=drhs_config,
        rotation=self.rotation,
    )

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(self, "vjp", self._default_vjp())

  @override
  def replace(self, **kwargs):
    if "vjp" not in kwargs and isinstance(self.vjp, _DefaultVjp):
      return dataclasses.replace(self, **kwargs, vjp=None)
    return base.RaggedDot.replace(self, **kwargs)

  @property
  @override
  def _use_on_disk_autotuning_cache(self) -> bool:
    return self.rotation is None

  @override
  def bind(
      self,
      lhs: jax.Array | QArray | AsQArray | base.AbstractArray,
      rhs: jax.Array | QArray | AsQArray | OctaQuantArray | base.AbstractArray,
      *,
      group_sizes: (
          jax.Array | base.GroupSizes | Sequence[int] | base.AbstractArray
      ),
      ragged_dot_dimension_numbers: (
          jax.lax.RaggedDotDimensionNumbers | None
      ) = None,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      return_residuals: bool = False,
      group_offset: jax.Array | base.AbstractArray | None = None,
      activation: base.ActivationFunction | None = None,
      manual_axis_type: ManualAxisType | None = None,
      zero_initialize: bool = False,
      fuse_gateup_activation: str | None = None,
  ) -> op.BoundArguments:
    return base.RaggedDot.bind(
        self,
        lhs,
        rhs,  # pyrefly: ignore[bad-argument-type]
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=ragged_dot_dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        return_residuals=return_residuals,
        group_offset=group_offset,
        activation=activation,
        manual_axis_type=manual_axis_type,
        zero_initialize=zero_initialize,
        fuse_gateup_activation=fuse_gateup_activation,
    )

  @override
  def _fwd(
      self,
      lhs: jax.Array | QArray | AsQArray,
      rhs: jax.Array | QArray | AsQArray | OctaQuantArray,
      *,
      group_sizes: jax.Array | base.GroupSizes,
      ragged_dot_dimension_numbers: jax.lax.RaggedDotDimensionNumbers,
      precision: base.CanonicalPrecision,
      preferred_element_type: jax.typing.DTypeLike | None,
      return_residuals: bool = False,
      config: Config,
      group_offset: jax.Array | None = None,
      activation: base.ActivationFunction | None = None,
      manual_axis_type: ManualAxisType | None = None,
      zero_initialize: bool = False,
      fuse_gateup_activation: str | None = None,
  ) -> tuple[jax.Array, base.Residuals]:
    return self._run_fwd(
        lhs,
        rhs,
        group_sizes=group_sizes,
        ragged_dot_dimension_numbers=ragged_dot_dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        return_residuals=return_residuals,
        config=config,
        group_offset=group_offset,
        activation=activation,
        manual_axis_type=manual_axis_type,
        zero_initialize=zero_initialize,
        fuse_gateup_activation=fuse_gateup_activation,
    )

  @override
  def _fusible_fwd(
      self,
      lhs: FusibleOperand,
      rhs: FusibleOperand,
      *,
      out_fusions: fuser_adapter.OutputFusion | None = None,
      config: Config,
      **kwargs,
  ) -> jax.Array:
    if self.rotation is not None:
      raise NotImplementedError("rotation is not supported with kernel fusion.")
    if isinstance(rhs, OctaQuantArray):
      raise NotImplementedError(
          "OctaQuant is not supported with kernel fusion."
      )
    if isinstance(lhs, QArray):
      lhs = fuser_adapter.materialize(lhs)
    if isinstance(rhs, (QArray, AsQArray)):
      rhs = fuser_adapter.materialize(rhs)
    out, _ = self._run_fwd(
        lhs,
        rhs,
        return_residuals=False,
        config=config,
        gmm_fn=functools.partial(
            gmm_fuser.gmm_v2_fusible, out_fusions=out_fusions
        ),
        tgmm_fn=functools.partial(
            gmm_fuser.tgmm_v2_fusible, out_fusions=out_fusions
        ),
        **kwargs,
    )
    return out

  def _run_fwd(
      self,
      lhs: FusibleOperand,
      rhs: FusibleOperand,
      *,
      group_sizes: jax.Array | base.GroupSizes,
      ragged_dot_dimension_numbers: jax.lax.RaggedDotDimensionNumbers,
      precision: base.CanonicalPrecision,
      preferred_element_type: jax.typing.DTypeLike | None,
      return_residuals: bool = False,
      config: Config,
      group_offset: jax.Array | None = None,
      activation: base.ActivationFunction | None = None,
      manual_axis_type: ManualAxisType | None = None,
      zero_initialize: bool = False,
      fuse_gateup_activation: str | None = None,
      gmm_fn: Callable[..., jax.Array] | None = None,
      tgmm_fn: Callable[..., jax.Array] | None = None,
  ) -> tuple[jax.Array, base.Residuals]:
    """Dispatches forward or VJP ragged dot shapes to `gmm_fn` or `tgmm_fn`."""
    if gmm_fn is None:
      gmm_fn = gmm_backend.gmm_v2
    if tgmm_fn is None:
      tgmm_fn = tgmm_backend.tgmm_v2
    if _has_manual_axes(manual_axis_type):
      raise NotImplementedError(
          "v2 does not support manual_axis_type yet. But got"
          f" manual_axis_type={manual_axis_type}"
      )
    if activation is not None:
      raise NotImplementedError("v2 does not support activation.")

    if isinstance(group_sizes, base.GroupSizes):
      group_sizes = jnp.array(group_sizes)
    # The v2 kernel's metadata code does `pl.cdiv(group_size, tile_m)` with an
    # int32 `tile_m`, and `lax.div` rejects mixed signedness. Callers may pass
    # `uint32` group sizes (e.g. `jax.lax.ragged_dot`'s default), so normalize
    # to the int32 contract the kernel documents.
    group_sizes = group_sizes.astype(jnp.int32)

    vmem_limit_bytes = None
    acc_dtype = None
    # An explicit `config` tiling overrides the kernel's VMEM-aware heuristic;
    # `None` tiles (the default) fall back to the per-path `calculate_*`
    # heuristic below.
    explicit_tiles = (
        None
        if (
            config.tile_m is None
            or config.tile_k is None
            or config.tile_n is None
        )
        else gmm_backend.TileSizes(
            tile_m=config.tile_m,
            tile_k=config.tile_k,
            tile_n=config.tile_n,
            bucket_base=config.bucket_base
            if config.bucket_base is not None
            else config.tile_m,
            lhs_buffer_count=config.lhs_buffer_count
            if config.lhs_buffer_count is not None
            else gmm_backend.TileSizes.lhs_buffer_count,
        )
    )
    if ragged_dot_dimension_numbers == DEFAULT_RAGGED_DOT_DIM_NUMS:  # gmm fwd
      rhs_is_block_scaled = False
      octaquant_kwargs: dict[str, object] = {}
      if isinstance(rhs, OctaQuantArray):
        if self.rotation is not None and self.rotation != rhs.rotation:
          raise ValueError(
              f"Op rotation ({self.rotation!r}) conflicts with OctaQuantArray"
              f" rotation ({rhs.rotation!r})."
          )
        if rhs.k != lhs.shape[1]:
          raise ValueError(
              f"OctaQuantArray k ({rhs.k}) does not match lhs contracting"
              f" dimension ({lhs.shape[1]})."
          )
        rhs_val = rhs.qvalue
        rhs_scale = rhs.scale
        if rhs_scale.ndim == 4 and rhs_scale.shape[2] == 1:
          rhs_scale = rhs_scale[:, :, 0, :]
        rhs_quant_dtype = jnp.dtype(rhs.qvalue.dtype)
        rhs_is_block_scaled = True
        octaquant_kwargs = {
            "octaquant_inv_col_scale": rhs.inv_col_scale,
            "octaquant_k_fp8": rhs.k_fp8,
            "octaquant_hadamard_on_fp8_subchannels": (
                rhs.hadamard_on_fp8_subchannels
            ),
            "octaquant_fp8_residual_k": rhs.fp8_residual_k,
            "rotation": rhs.rotation,
        }
      else:
        if isinstance(rhs, AsQArray):
          rhs = rhs.as_qarray()
        if isinstance(rhs, QArray):
          if rhs.zero_point is not None:
            raise NotImplementedError(
                "Zero point quantization is not supported."
            )
          rhs_val = rhs.qvalue
          rhs_scale = rhs.scale
          rhs_quant_dtype = (
              jnp.dtype(rhs.qtype)
              if rhs.qtype is not None
              else rhs.qvalue.dtype
          )
          if gmm_backend.is_block_scaled_scale(rhs_scale):
            rhs_is_block_scaled = True
            if rhs_scale.ndim == 4 and rhs_scale.shape[2] == 1:
              rhs_scale = rhs_scale[:, :, 0, :]
          else:
            if rhs_scale.ndim == 3:
              rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
            elif rhs_scale.ndim == 2:
              rhs_scale = rhs_scale[:, None, None, :]
            packing_factor = gmm_backend.get_packing_factor(
                rhs_val.dtype, rhs_quant_dtype
            )
            size_group, size_k, size_n = rhs_val.shape
            size_k *= packing_factor
            if (
                rhs_scale.ndim != 4
                or rhs_scale.shape != (
                    size_group,
                    rhs_scale.shape[1],
                    1,
                    size_n,
                )
                or size_k % rhs_scale.shape[1] != 0
            ):
              raise NotImplementedError(
                  f"Unsupported rhs_scale shape {rhs.scale.shape} for rhs shape"
                  f" {rhs.shape}."
              )
        else:
          rhs_val = rhs
          rhs_scale = None
          rhs_quant_dtype = None

      if isinstance(lhs, AsQArray):
        if rhs_is_block_scaled and lhs.tiled_axes is not None:
          raise NotImplementedError(
              "Block-scaled rhs uses fixed hardware block scaling and does not"
              f" support custom lhs.tiled_axes={lhs.tiled_axes}."
          )
        if lhs.channelwise_axes or (
            lhs.tiled_axes is not None
            and dict(lhs.tiled_axes) != {0: 1, 1: 512}
        ):
          raise NotImplementedError(
              "v2 only supports default AsQArray tiling (block size 512 along"
              f" axis 1) for lhs, got {lhs.channelwise_axes=},"
              f" {lhs.tiled_axes=}."
          )
        lhs_val = lhs.value
        maybe_quantize_lhs = True
        lhs_qtype = jnp.dtype(lhs.qtype) if lhs.qtype is not None else None
        lhs_quant_dtype = (
            lhs_qtype
            if lhs_qtype not in (jnp.float32, jnp.bfloat16, jnp.float16)
            else None
        )
        if lhs_quant_dtype is not None and not rhs_is_block_scaled:
          tpu_info = pltpu.get_tpu_info()
          if not tpu_info.is_matmul_supported(
              lhs_quant_dtype, rhs_val.dtype
          ) and not gmm_backend.is_manually_cast_matmul_dtype_combo(
              lhs_quant_dtype, rhs_val.dtype
          ):
            raise NotImplementedError(
                f"lhs_quant_dtype ({lhs_quant_dtype}) and rhs dtype"
                f" ({rhs_val.dtype}) are not a supported combination."
            )
        if lhs.calibration_method.lower().startswith("fixed"):
          _, *args = lhs.calibration_method.lower().split(",")
          float_args = [float(a) for a in args]
          bound = abs(float_args[-1])
          target_dtype = lhs_quant_dtype or (
              rhs_quant_dtype
              if rhs_quant_dtype is not None
              else jnp.float8_e4m3fn
          )
          dtype_max = float(jnp.finfo(target_dtype).max)
          lhs_scale = jnp.full((1, 1), bound / dtype_max, dtype=jnp.float32)
        else:
          lhs_scale = None
      elif isinstance(lhs, QArray):
        if rhs_is_block_scaled:
          raise NotImplementedError(
              "Block-scaled rhs does not support QArray lhs."
          )
        if lhs.zero_point is not None:
          raise NotImplementedError("Zero point quantization is not supported.")
        if lhs.scale is not None and lhs.scale.size != 1:
          raise NotImplementedError(
              "Only per-tensor lhs_scale of size 1 is supported for QArray lhs,"
              f" got {lhs.scale.shape}."
          )
        lhs_val = quantization.as_array(lhs)
        maybe_quantize_lhs = True
        lhs_scale = lhs.scale
        if lhs_scale is not None and lhs_scale.ndim != 2:
          lhs_scale = lhs_scale.reshape(1, 1)
        lhs_qtype = jnp.dtype(lhs.qtype) if lhs.qtype is not None else None
        lhs_quant_dtype = (
            lhs_qtype
            if lhs_qtype not in (jnp.float32, jnp.bfloat16, jnp.float16)
            else None
        )
        if lhs_quant_dtype is not None:
          tpu_info = pltpu.get_tpu_info()
          if not tpu_info.is_matmul_supported(
              lhs_quant_dtype, rhs_val.dtype
          ) and not gmm_backend.is_manually_cast_matmul_dtype_combo(
              lhs_quant_dtype, rhs_val.dtype
          ):
            raise NotImplementedError(
                f"lhs_quant_dtype ({lhs_quant_dtype}) and rhs dtype"
                f" ({rhs_val.dtype}) are not a supported combination."
            )
      else:
        lhs_val = lhs
        maybe_quantize_lhs = rhs_is_block_scaled
        lhs_scale = None
        lhs_quant_dtype = None

      if rhs_is_block_scaled:
        if lhs_scale is not None:
          raise NotImplementedError(
              "Block-scaled rhs does not support fixed lhs_scale."
          )
        if lhs_val.dtype != jnp.bfloat16:
          raise NotImplementedError(
              f"Block-scaled rhs requires bfloat16 lhs, got {lhs_val.dtype}."
          )

      if octaquant_kwargs:
        extra_kwargs = octaquant_kwargs
      elif self.rotation is not None:
        extra_kwargs = {"rotation": self.rotation}
      else:
        extra_kwargs = {}
      out = gmm_fn(
          lhs_val,
          rhs_val,
          group_sizes,
          rhs_scale,
          None,  # rhs_bias
          group_offset,
          lhs_scale,
          tile_info=explicit_tiles
          if explicit_tiles is not None
          else gmm_backend.calculate_tiling_from_request,
          vmem_limit_bytes=vmem_limit_bytes,
          precision=precision,
          preferred_element_type=preferred_element_type,
          acc_dtype=acc_dtype,
          maybe_quantize_lhs=maybe_quantize_lhs,
          zero_initialize=zero_initialize,
          fuse_act=fuse_gateup_activation,
          lhs_quant_dtype=lhs_quant_dtype,
          rhs_quant_dtype=rhs_quant_dtype,
          **extra_kwargs,
      )
    elif ragged_dot_dimension_numbers == DLHS_RAGGED_DOT_DIM_NUMS:  # dlhs
      if self.rotation is not None:
        raise NotImplementedError(
            "rotation is only supported for forward ragged_dot."
        )
      if isinstance(rhs, OctaQuantArray):
        raise NotImplementedError(
            "OctaQuant is only supported for forward ragged_dot."
        )
      if isinstance(lhs, AsQArray):
        lhs_val = lhs.value
        maybe_quantize_lhs = True
        lhs_scale = None
        lhs_quant_dtype = lhs.qtype
      elif isinstance(lhs, QArray):
        lhs_val = lhs.qvalue
        maybe_quantize_lhs = True
        lhs_scale = lhs.scale
        if lhs_scale is not None and lhs_scale.ndim != 2:
          lhs_scale = lhs_scale.reshape(1, 1)
        lhs_quant_dtype = lhs.qtype
      else:
        lhs_val = lhs
        maybe_quantize_lhs = False
        lhs_scale = None
        lhs_quant_dtype = None

      if isinstance(rhs, QArray) and gmm_backend.is_block_scaled_scale(
          rhs.scale
      ):
        raise NotImplementedError(
            "Block-scaled rhs is only supported for forward ragged_dot."
        )
      rhs_val = (
          quantization.as_array(rhs)
          if isinstance(rhs, (QArray, AsQArray))
          else rhs
      )

      out = gmm_fn(
          lhs_val,  # [m, n]
          rhs_val,  # [num_groups, k, n]
          group_sizes,
          None,  # rhs_scale
          None,  # rhs_bias
          group_offset,
          lhs_scale,
          tile_info=explicit_tiles
          if explicit_tiles is not None
          else gmm_backend.calculate_tiling_from_request,
          vmem_limit_bytes=vmem_limit_bytes,
          precision=precision,
          preferred_element_type=preferred_element_type
          if preferred_element_type is not None
          else lhs_val.dtype,
          acc_dtype=acc_dtype,
          maybe_quantize_lhs=maybe_quantize_lhs,
          zero_initialize=zero_initialize,
          fuse_act=None,
          transpose_rhs=True,
          lhs_quant_dtype=lhs_quant_dtype,
      )
    elif ragged_dot_dimension_numbers == DRHS_RAGGED_DOT_DIM_NUMS:  # drhs
      if self.rotation is not None:
        raise NotImplementedError(
            "rotation is only supported for forward ragged_dot."
        )
      if isinstance(rhs, OctaQuantArray):
        raise NotImplementedError(
            "OctaQuant is only supported for forward ragged_dot."
        )
      # Captured from the original local weights in the custom vjp. Under
      # expert parallelism this is the local group count, which `group_sizes`
      # (global) cannot provide. A direct (non-autodiff) drhs call has no
      # weight context, so it is unsupported.
      if self.num_actual_groups is None:
        raise NotImplementedError(
            "Direct drhs (tgmm) calls are not supported; `num_actual_groups`"
            " is only available on the autodiff backward path."
        )
      num_actual_groups = self.num_actual_groups

      lhs_val = (
          quantization.as_array(lhs)
          if isinstance(lhs, (QArray, AsQArray))
          else lhs
      )

      if isinstance(rhs, AsQArray):
        rhs = rhs.as_qarray()
      if isinstance(rhs, QArray):
        rhs_val = rhs.qvalue
        rhs_scale = rhs.scale
        if rhs_scale is not None:
          _, size_n = rhs_val.shape
          if rhs_scale.shape in ((1, 1, size_n), (1, size_n), (size_n,)):
            rhs_scale = rhs_scale.reshape(1, 1, size_n)
          elif rhs_scale.shape != (num_actual_groups, 1, size_n):
            raise NotImplementedError(
                f"Unsupported rhs_scale shape {rhs.scale.shape} for rhs shape"
                f" {rhs.shape} and num_actual_groups={num_actual_groups}."
            )
      else:
        rhs_val = rhs
        rhs_scale = None

      out = tgmm_fn(
          lhs_val,  # [m, k]
          rhs_val,  # [m, n]
          group_sizes,
          num_actual_groups,
          rhs_scale=rhs_scale,
          group_offset=group_offset,
          tile_info=explicit_tiles
          if explicit_tiles is not None
          else tgmm_backend.calculate_tgmm_tiling_from_request,
          vmem_limit_bytes=vmem_limit_bytes,
          precision=precision,
          preferred_element_type=preferred_element_type
          if preferred_element_type is not None
          else lhs_val.dtype,
          acc_dtype=acc_dtype,
      )
    else:
      raise NotImplementedError(
          UNSUPPORTED_DIMENSIONS_MSG.format(ragged_dot_dimension_numbers)
      )

    # return_residuals is set when:
    # No autodiff: JAX runs the primal rule f, which calls fwd(fwd_res=False)
    # and sets return_residuals=False:
    # https://github.com/openxla/tokamax/blob/3e40ec1e3a1f736441a85a05d6b7dbc0bf8e18df/tokamax/_src/ops/op.py#L291
    # and
    # https://github.com/openxla/tokamax/blob/3e40ec1e3a1f736441a85a05d6b7dbc0bf8e18df/tokamax/_src/ops/op.py#L249-L250.
    # Under autodiff: JAX runs the registered forward rule `fwd`` with its
    # default fwd_res=True:
    # https://github.com/openxla/tokamax/blob/3e40ec1e3a1f736441a85a05d6b7dbc0bf8e18df/tokamax/_src/ops/op.py#L292
    residuals = out
    return out, residuals if return_residuals else None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    # The v2 kernel can compute its own VMEM-aware tiling internally, so there
    # is nothing to search here. Return the default `Config` (all-`None` tiles),
    # which makes `_fwd` fall back to the kernel's `calculate_*` heuristic. A
    # caller that wants fixed tiles can pass an explicit `Config` to the op.
    del ba
    return Config()

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    lhs, rhs = ba.args[:2]
    dims = ba.arguments.get(
        "ragged_dot_dimension_numbers", DEFAULT_RAGGED_DOT_DIM_NUMS
    )
    if dims == DEFAULT_RAGGED_DOT_DIM_NUMS:
      (m, k), (_, _, n) = lhs.shape, rhs.shape
      if ba.arguments.get("fuse_gateup_activation") is not None:
        n //= 2
    elif dims == DLHS_RAGGED_DOT_DIM_NUMS:
      (m, k), (_, n, _) = lhs.shape, rhs.shape
    elif dims == DRHS_RAGGED_DOT_DIM_NUMS:
      (m, k), (_, n) = lhs.shape, rhs.shape
    else:
      raise NotImplementedError(UNSUPPORTED_DIMENSIONS_MSG.format(dims))

    def _tile_candidates(dim: int) -> set[int]:
      aligned = ((dim + 128 - 1) // 128) * 128
      num_lanes = aligned // 128
      return (
          {128 * (2**i) for i in range(8) if 128 * (2**i) <= aligned}
          | {((num_lanes + (2**i) - 1) // (2**i)) * 128 for i in range(6)}
          | {aligned}
      )

    try:
      tpu_gen = getattr(pltpu.get_tpu_info(), "generation", 0)
    except ValueError:
      tpu_gen = 0
    max_tile_m = 2048 if tpu_gen >= 8 else 1024
    tile_m_range = [
        128 * (2**i)
        for i in range(8)
        if 128 * (2**i) <= m and 128 * (2**i) <= max_tile_m
    ]
    tile_k_range = (
        {k} if isinstance(rhs, OctaQuantArray) else _tile_candidates(k)
    )
    tile_n_range = _tile_candidates(n)
    lhs_buffer_count_range = (
        [None]
        if dims == DRHS_RAGGED_DOT_DIM_NUMS
        else ([2, 3, 4] if tpu_gen >= 8 else [2, 3])
    )
    buckets_range = (1, 2, 4, 8) if tpu_gen >= 8 else (1, 2, 4)
    return {
        Config(
            tile_m=tile_m,
            tile_k=tile_k,
            tile_n=tile_n,
            bucket_base=tile_m // num_buckets,
            lhs_buffer_count=lhs_buffer_count,
        )
        for tile_m, tile_k, tile_n, num_buckets, lhs_buffer_count in (
            itertools.product(
                tile_m_range,
                tile_k_range,
                tile_n_range,
                buckets_range,
                lhs_buffer_count_range,
            )
        )
        if tile_m // num_buckets >= 64
    }

  @override
  def supported_on(self, device: jax.Device) -> bool:
    if device.platform != "tpu":
      return False
    with jax.default_device(device):
      return pltpu.get_tpu_info().generation >= 5
