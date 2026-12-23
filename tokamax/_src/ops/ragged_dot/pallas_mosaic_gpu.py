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
"""Ragged dot Pallas-Mosaic-GPU implementation."""

from collections.abc import Sequence
import contextvars
import dataclasses
from functools import partial  # pylint: disable=g-importing-member
from typing import Any, cast, ClassVar, override

import jax
import jax.numpy as jnp
from tokamax._src import gpu_utils
from tokamax._src import precision as precision_lib
from tokamax._src import quantization
from tokamax._src.ops import op
from tokamax._src.ops.ragged_dot import base
import tokamax._src.ops.ragged_dot.pallas_mosaic_gpu_common as common
import tokamax._src.ops.ragged_dot.pallas_mosaic_gpu_kernel_sm100 as sm100
import tokamax._src.ops.ragged_dot.pallas_mosaic_gpu_kernel_sm100_quant as sm100_quant
import tokamax._src.ops.ragged_dot.pallas_mosaic_gpu_kernel_sm100_quant_x8 as sm100_quant_x8
import tokamax._src.ops.ragged_dot.pallas_mosaic_gpu_kernel_sm80 as sm80
import tokamax._src.ops.ragged_dot.pallas_mosaic_gpu_kernel_sm90 as sm90
import tokamax._src.ops.ragged_dot.pallas_mosaic_gpu_kernel_sm90_quant as sm90_quant


Config = common.Config
QArray = base.QArray
AsQArray = base.AsQArray
GroupSizes = base.GroupSizes

_SKIP_PDL_PREFETCH_BLOCKS_CHECK: contextvars.ContextVar[bool] = (
    contextvars.ContextVar(
        "pallas_mosaic_gpu_skip_pdl_prefetch_blocks_check", default=False
    )
)


# Read quant metadata from a QArray, a lazy AsQArray, or a model-side
# PreQuantizedInputFusionGPU uniformly. Heuristics run on abstract values, so an
# AsQArray cannot be materialized to a QArray here.
def _is_quantized_input(x) -> bool:
  return (
      isinstance(x, (QArray, AsQArray))
      or x.__class__.__name__ == "PreQuantizedInputFusionGPU"
  )


def _input_qtype(x):
  if isinstance(x, (QArray, AsQArray)):
    return x.qtype
  if x.__class__.__name__ == "PreQuantizedInputFusionGPU":
    return x.buffer.dtype
  if isinstance(x, jax.Array):
    return x.dtype
  return None


def _input_quant_bits(x) -> int:
  assert (qtype := _input_qtype(x)) is not None
  try:
    return jnp.iinfo(qtype).bits
  except ValueError:
    return jnp.finfo(qtype).bits


def _input_subchannel(x, contracting_dim: int = 1) -> int | None:
  """Scale tile size of `x` along `contracting_dim`, or None if unquantized."""
  if isinstance(x, AsQArray):
    x_flat, x_tree = jax.tree.flatten(x)
    x = jax.eval_shape(lambda xs: x_tree.unflatten(xs).as_qarray(), x_flat)
  if isinstance(x, QArray):
    return x.scale_tile_shape[contracting_dim]
  if x.__class__.__name__ == "PreQuantizedInputFusionGPU":
    return x.subchannel_size
  return None


def _rhs_contracting_dim(ba: op.BoundArguments) -> int:
  """Contracting axis of the bound rhs (before `_fwd` normalises TRANS_RHS)."""
  dims = ba.kwargs["ragged_dot_dimension_numbers"]
  (_, rhs_contract), _ = dims.dot_dimension_numbers
  return int(rhs_contract[0])


def _avg_rows_per_group(ba: op.BoundArguments) -> float | None:
  """Returns average active rows per group, or None for symbolic shapes."""
  lhs, rhs = ba.args
  if len(rhs.shape) != 3:
    return None
  num_groups = rhs.shape[0]
  if not isinstance(num_groups, int) or num_groups <= 0:
    return None
  group_sizes = ba.arguments.get("group_sizes")
  if isinstance(group_sizes, GroupSizes):
    repr_val = group_sizes.repr_value_or_total_size
    active_rows = repr_val if isinstance(repr_val, int) else sum(repr_val)
  else:
    active_rows = lhs.shape[0]
    if not isinstance(active_rows, int):
      return None
  return active_rows / num_groups


def _sm100_fp8_block_k(
    lhs, rhs_subchannel: int | None, lhs_subchannel: int | None
) -> int:
  """Returns the heuristic block_k for SM100 fp8 x int4 ragged dot."""
  if not isinstance(rhs_subchannel, int) or rhs_subchannel <= 0:
    return 128
  subchannel = rhs_subchannel
  # Packed `[scale | x_sum]` float32 scales double the scale count along K,
  # while the activation subchannel still matches `rhs_subchannel`.
  is_packed_f32_scale = (
      isinstance(lhs, QArray)
      and lhs.scale.dtype == jnp.float32
      and isinstance(lhs.shape[1], int)
      and lhs.scale.shape[1] == 2 * (lhs.shape[1] // rhs_subchannel)
  )
  if (
      not is_packed_f32_scale
      and isinstance(lhs_subchannel, int)
      and lhs_subchannel > 0
  ):
    subchannel = min(subchannel, lhs_subchannel)
  for bk in (512, 256, 128):
    if subchannel % bk == 0:
      return bk
  return 128


# On sm90, bf16 x int8 ragged dots with at least this many lhs rows use the
# large-M configs in `_get_heuristics_config`; smaller M keeps the default.
_SM90_INT8_LARGE_M_MIN_ROWS = 16384


# TODO: Natively support mk,ekn->mn.
@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class PallasMosaicGpuRaggedDot(base.RaggedDot[Config, None]):
  """Pallas-Mosaic-GPU ragged dot implementation.

  The kernel is optimized for physical layout `mk,enk->mn`.
  """

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False
  enable_fused_epilogue_quant: bool = False
  # If True, int4 `rhs.qvalue` was permuted offline along K with
  # `mosaic_gpu.apply_int4_to_fp8_offline_permute`. Only supported by the SM100
  # fp8 x int4 kernel.
  int4_to_fp8_offline_permute: bool = False
  # See the SM100 x8 quantized kernel, the only one that supports these.
  pdl_weight_prefetch: bool = False
  pdl_launch_dependents: bool = False

  def __post_init__(self):
    if self.vjp is None:
      # Avoid infinite recursion.
      fn = lambda *a, **kw: PallasMosaicGpuRaggedDot()(*a, **kw)  # pylint: disable=unnecessary-lambda
      vjp = partial(base.vjp, dlhs_ragged_dot=fn, drhs_ragged_dot=fn)
      object.__setattr__(self, "vjp", vjp)

  @override
  def bind(
      self,
      lhs: jax.Array | QArray | AsQArray | base.AbstractArray,
      rhs: jax.Array | QArray | AsQArray | base.AbstractArray,
      *,
      group_sizes: jax.Array | GroupSizes | Sequence[int] | base.AbstractArray,
      ragged_dot_dimension_numbers: (
          jax.lax.RaggedDotDimensionNumbers | None
      ) = None,
      precision: jax.lax.PrecisionLike = None,
      preferred_element_type: jax.typing.DTypeLike | None = None,
      return_residuals: bool = False,
      group_offset: jax.Array | base.AbstractArray | None = None,
      activation: base.ActivationFunction | None = None,
      manual_axis_type: jax.sharding.ManualAxisType | None = None,
      zero_initialize: bool = False,
      fuse_gateup_activation: str | None = None,
  ) -> op.BoundArguments:
    # Explicit super() avoids CPython gh-90562 with slots=True on Python 3.12.
    ba = super(PallasMosaicGpuRaggedDot, self).bind(
        lhs,
        rhs,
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
    bound_gs = ba.arguments["group_sizes"]
    if (
        ba.arguments["ragged_dot_dimension_numbers"]
        in (
            base.DEFAULT_RAGGED_DOT_DIM_NUMS,
            base.TRANS_RHS_RAGGED_DOT_DIM_NUMS,
        )
        and isinstance(bound_gs, GroupSizes)
        and not (
            isinstance(bound_gs, common.PallasMosaicGpuGroupSizes)
            and bound_gs.precomputed_group_info
        )
        and isinstance(bound_gs.value, jax.Array)
    ):
      precomputed = common.GroupInfo.get_precomputed(bound_gs.value)
      if precomputed:
        new_args = dict(ba.arguments)
        new_args["group_sizes"] = common.PallasMosaicGpuGroupSizes(
            bound_gs.value,
            bound_gs.repr_value_or_total_size,
            precomputed_group_info=precomputed,
        )
        ba = dataclasses.replace(ba, arguments=new_args)
    return ba

  @override
  def _abstract_eval(self, ba: op.BoundArguments) -> Any:
    bound_gs = ba.arguments.get("group_sizes")
    if (
        self.config is None
        and isinstance(bound_gs, common.PallasMosaicGpuGroupSizes)
        and bound_gs.precomputed_group_info
    ):
      new_args = dict(ba.arguments)
      new_args["group_sizes"] = GroupSizes(
          bound_gs.value, bound_gs.repr_value_or_total_size
      )
      ba = dataclasses.replace(ba, arguments=new_args)
      has_precomputed_blocks = any(
          (blocks := e.group_info.cached_num_non_empty_blocks) is not None
          and blocks.shape in ((), (1,))
          for e in bound_gs.precomputed_group_info
      )
      # Explicit super() avoids CPython gh-90562 (slots=True, Python 3.12).
      if self.pdl_weight_prefetch and has_precomputed_blocks:
        token = _SKIP_PDL_PREFETCH_BLOCKS_CHECK.set(True)
        try:
          return super(PallasMosaicGpuRaggedDot, self)._abstract_eval(ba)
        finally:
          _SKIP_PDL_PREFETCH_BLOCKS_CHECK.reset(token)
    return super(PallasMosaicGpuRaggedDot, self)._abstract_eval(ba)

  @override
  def _fwd(
      self,
      lhs: jax.Array | QArray | AsQArray,
      rhs: jax.Array | QArray | AsQArray,
      *,
      group_sizes: jax.Array | GroupSizes,
      ragged_dot_dimension_numbers: jax.lax.RaggedDotDimensionNumbers,
      precision: base.CanonicalPrecision,
      preferred_element_type: jnp.dtype | None,
      return_residuals: bool,
      config: Config,
      activation: base.ActivationFunction | None = None,
      manual_axis_type: jax.sharding.ManualAxisType | None = None,
      group_offset: jax.Array | None = None,
      zero_initialize: bool = False,
      fuse_gateup_activation: str | None = None,
  ) -> tuple[jax.Array, base.Residuals]:
    # TODO: Support returning residuals from mosaic GPU kernel.

    if (
        group_offset is not None
        or zero_initialize
        or fuse_gateup_activation is not None
    ):
      raise NotImplementedError(
          "The Pallas-Mosaic-GPU implementation does not support group_offset,"
          " zero_initialize, or fuse_gateup_activation."
      )

    # None of the kernels support zero point yet.
    lhs = quantization.as_array_or_qarray_without_zero_point(lhs)
    rhs = quantization.as_array_or_qarray_without_zero_point(rhs)

    if ragged_dot_dimension_numbers == base.TRANS_RHS_RAGGED_DOT_DIM_NUMS:
      rhs = rhs.mT  # TODO: Fuse transpose into kernel.
      ragged_dot_dimension_numbers = base.DEFAULT_RAGGED_DOT_DIM_NUMS

    fn = None

    if gpu_utils.is_sm90():
      # sm90 doesn't support lhs to be QArray.
      if isinstance(lhs, QArray):
        lhs = quantization.as_array(lhs)

      if ragged_dot_dimension_numbers == base.DEFAULT_RAGGED_DOT_DIM_NUMS:
        if isinstance(rhs, QArray):
          if not precision_lib.is_default(lhs.dtype, rhs.dtype, precision):
            raise NotImplementedError(f"{precision=} not supported.")

          fn = sm90_quant.ragged_dot_quantized_kernel
        else:
          if precision == jax.lax.DotAlgorithmPreset.BF16_BF16_F32:
            lhs = lhs.astype(jnp.bfloat16)
            rhs = rhs.astype(jnp.bfloat16)
          elif not precision_lib.is_default(lhs.dtype, rhs.dtype, precision):
            raise NotImplementedError(f"{precision=} not supported.")

          fn = sm90.ragged_dot_kernel
      elif ragged_dot_dimension_numbers == base.RAGGED_CONTRACTING_DOT_DIM_NUMS:
        rhs = quantization.as_array(rhs)

        if precision == jax.lax.DotAlgorithmPreset.BF16_BF16_F32:
          lhs = lhs.astype(jnp.bfloat16)
          rhs = rhs.astype(jnp.bfloat16)
        elif not precision_lib.is_default(lhs.dtype, rhs.dtype, precision):
          raise NotImplementedError(f"{precision=} not supported.")

        fn = sm90.ragged_contracting_dim_dot_kernel
      else:
        raise NotImplementedError("Unsupported ragged dot dimension numbers.")
    elif gpu_utils.is_sm100():
      if not precision_lib.is_default(lhs.dtype, rhs.dtype, precision):
        raise NotImplementedError(f"{precision=} not supported.")

      if ragged_dot_dimension_numbers != base.DEFAULT_RAGGED_DOT_DIM_NUMS:
        raise NotImplementedError(
            "Only default `ragged_dot_dimension_numbers` supported."
        )
      if isinstance(rhs, QArray):
        if isinstance(lhs, QArray):
          if lhs.qtype == jnp.int8:
            if not gpu_utils.has_tcgen05_int8_support():
              raise NotImplementedError(
                  "int8 x int4 MMA (.kind::i8) is not supported on sm103+."
              )
            fn = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
          elif lhs.qtype == jnp.float8_e4m3fn:
            fn = sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
            # make sure output is bfloat16 since we may want to store lhs.scale
            # as float32 to avoid in-kernel conversion.
            if (
                preferred_element_type is None
                or preferred_element_type == jnp.float8_e4m3fn
            ):
              preferred_element_type = rhs.dtype
          else:
            # dequantize lhs to fallback to non-lhs-quantized kernel
            lhs = quantization.as_array(lhs)
        if isinstance(lhs, jax.Array):
          fn = sm100_quant.ragged_dot_gpu_quant_blackwell_kernel
      else:
        fn = sm100.ragged_dot_gpu_non_quant_blackwell_kernel
    elif gpu_utils.is_sm80():
      lhs = quantization.as_array(lhs)
      rhs = quantization.as_array(rhs)

      if not precision_lib.is_default(lhs.dtype, rhs.dtype, precision):
        if precision == jax.lax.DotAlgorithmPreset.BF16_BF16_F32:
          lhs = lhs.astype(jnp.bfloat16)
          rhs = rhs.astype(jnp.bfloat16)
        else:
          raise NotImplementedError(f"{precision=} not supported.")

      if ragged_dot_dimension_numbers == base.DEFAULT_RAGGED_DOT_DIM_NUMS:
        fn = sm80.ragged_dot_kernel
      else:
        raise NotImplementedError(
            "Only default `ragged_dot_dimension_numbers` supported on SM80."
        )
    else:
      raise NotImplementedError("Unsupported GPU architecture.")

    if fn is None:
      raise NotImplementedError(
          f"Unsupported config: {config=} {ragged_dot_dimension_numbers=}"
          f" {lhs.dtype=} {rhs.dtype=} {preferred_element_type=} {precision=}"
      )

    precomputed_group_info = (
        group_sizes.precomputed_group_info
        if isinstance(group_sizes, common.PallasMosaicGpuGroupSizes)
        else ()
    )
    if isinstance(group_sizes, GroupSizes):
      group_sizes = jnp.array(group_sizes)

    if preferred_element_type is None:
      preferred_element_type = jnp.result_type(lhs, rhs)

    if self.int4_to_fp8_offline_permute:
      if (
          fn is not sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
          or not isinstance(lhs, QArray)
          or lhs.qtype != jnp.float8_e4m3fn
          or not isinstance(rhs, QArray)
          or rhs.qtype != jnp.int4
      ):
        raise NotImplementedError(
            "`int4_to_fp8_offline_permute` is only supported by the SM100 fp8"
            " x int4 kernel."
        )
      fn = partial(fn, int4_to_fp8_offline_permute=True)

    if self.pdl_weight_prefetch or self.pdl_launch_dependents:
      if (
          getattr(fn, "func", fn)
          is not sm100_quant_x8.ragged_dot_gpu_quant_x8_blackwell_kernel
      ):
        raise NotImplementedError(
            "`pdl_weight_prefetch` and `pdl_launch_dependents` are only"
            " supported by the SM100 x8 quantized kernel."
        )
      fn = partial(
          fn,
          pdl_weight_prefetch=(
              self.pdl_weight_prefetch
              and not _SKIP_PDL_PREFETCH_BLOCKS_CHECK.get()
          ),
          pdl_launch_dependents=self.pdl_launch_dependents,
      )

    if (
        precomputed_group_info
        and ragged_dot_dimension_numbers == base.DEFAULT_RAGGED_DOT_DIM_NUMS
    ):
      fn = partial(fn, precomputed_group_info=precomputed_group_info)

    dot_out = fn(
        lhs,  # pyrefly: ignore[bad-argument-type]
        rhs,  # pyrefly: ignore[bad-argument-type]
        group_sizes,
        preferred_element_type,
        config,
        activation=activation if not return_residuals else None,
    )
    dot_out = cast(jax.Array, dot_out)  # FIXME
    residuals = dot_out
    if activation is not None and return_residuals:
      dot_out = activation(dot_out)

    return dot_out, residuals if return_residuals else None

  # Because fp8 ragged dot kernel has special optimization to:
  # 1. offload subchannel rowsum (used in debiasing) to preceding quant kernel;
  # 2. pack rowsum to scale (to not break tokamax + qwix API);
  # 3. pre-convert scale to f32 (since fp8 ragged dot is generally ALU bound).
  # it will break autotuning cache lookup key because the special quant kernel
  # is not exposed to Tokamax, which solely rely on qwix to perform quantization
  # and dequantization. For example, autotuning will set the lookup key with
  # "scale:bf16(4096,8)" but when fp8 ragged dot kernel is used with special
  # quant kernel, the lookup key expects to be "scale:f32(4096,16)". This hack
  # fixes the cache lookup.
  @override
  def _get_autotuning_cache_key(self, ba: op.BoundArguments) -> Any:
    lhs = ba.arguments.get("lhs")
    if isinstance(lhs, QArray) and lhs.qtype == jnp.float8_e4m3fn:
      if lhs.scale.dtype == jnp.bfloat16:
        new_scale = jax.ShapeDtypeStruct(
            lhs.scale.shape[:-1] + (lhs.scale.shape[-1] * 2,), jnp.float32
        )
        new_lhs = QArray(
            qvalue=lhs.qvalue,
            scale=new_scale,  # pyrefly: ignore[bad-argument-type]
            zero_point=lhs.zero_point,
            qtype=lhs.qtype,
        )
        new_arguments = dict(ba.arguments)
        new_arguments["lhs"] = new_lhs
        ba = dataclasses.replace(ba, arguments=new_arguments)
    return base.RaggedDot._get_autotuning_cache_key(self, ba)  # pylint: disable=protected-access

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    if gpu_utils.is_sm80():
      return sm80.get_heuristics_config(ba)
    rhs_cdim = _rhs_contracting_dim(ba)
    rhs_subchannel = _input_subchannel(ba.args[1], rhs_cdim)
    if gpu_utils.is_sm90():
      # avoid OOMs by having too large block_k
      block_k = (
          min(rhs_subchannel, 256) if isinstance(rhs_subchannel, int) else 128
      )
      return self._get_sm90_heuristics_config(ba, rhs_cdim, block_k)
    if gpu_utils.is_sm100():
      return self._get_sm100_heuristics_config(ba, rhs_cdim, rhs_subchannel)
    raise NotImplementedError("Unsupported GPU architecture.")

  def _get_sm90_heuristics_config(
      self, ba: op.BoundArguments, rhs_cdim: int, block_k: int
  ) -> Config:
    lhs, rhs = ba.args
    # For large-M bf16 x int8 ragged dots, autotuning found `block_m=128`
    # faster than the default below, with the best remaining parameters
    # depending on whether the rhs is wide (K < N) or tall (K >= N). Other
    # cases (quantized lhs, non-int8 rhs, small or symbolic M) keep the
    # default.
    m = lhs.shape[0]
    if (
        isinstance(rhs, (QArray, AsQArray))
        and _input_qtype(rhs) == jnp.int8
        and not _is_quantized_input(lhs)
        and isinstance(m, int)
        and m >= _SM90_INT8_LARGE_M_MIN_ROWS
    ):
      k, n = rhs.shape[rhs_cdim], rhs.shape[3 - rhs_cdim]
      if k < n:
        return Config(
            block_m=128,
            block_n=64,
            block_k=min(block_k, 128),
            num_stages=4,
            split_k=1,
            persistent=True,
            grid_minor_dim=common.MatmulDimension.M,
            grid_tile_width=1,
        )
      return Config(
          block_m=128,
          block_n=64,
          block_k=block_k,
          num_stages=2,
          split_k=1,
          persistent=False,
          grid_minor_dim=common.MatmulDimension.M,
          grid_tile_width=1,
      )
    return Config(
        block_m=64,
        block_n=64,
        block_k=block_k,
        num_stages=2,
        split_k=1,
        persistent=_is_quantized_input(rhs),
        grid_minor_dim=common.MatmulDimension.M,
        grid_tile_width=1,
    )

  def _get_sm100_heuristics_config(
      self,
      ba: op.BoundArguments,
      rhs_cdim: int,
      rhs_subchannel: int | None,
  ) -> Config:
    lhs, rhs = ba.args
    if not _is_quantized_input(rhs):
      return Config(
          block_m=64,
          block_n=128,
          block_k=256,
          num_stages=2,
          split_k=1,
          persistent=False,
          collective=True,
          grid_minor_dim=common.MatmulDimension.M,
          grid_tile_width=4,
      )
    lhs_subchannel = _input_subchannel(lhs)
    lhs_qtype = _input_qtype(lhs)
    if lhs_qtype == jnp.float8_e4m3fn:
      return self._sm100_fp8_heuristics_config(
          ba, rhs_cdim, rhs_subchannel, lhs_subchannel
      )
    # avoid OOMs by having too large block_k, and clamp to the activation
    # subchannel so a finer lhs keeps `tile_xk % block_k == 0`.
    block_k = (
        min(rhs_subchannel, 256) if isinstance(rhs_subchannel, int) else 128
    )
    if isinstance(lhs_subchannel, int):
      block_k = min(block_k, lhs_subchannel)
    if lhs_qtype == jnp.int8:
      return Config(
          block_m=16,
          block_n=128,
          block_k=block_k,
          num_stages=2,
          split_k=1,
      )
    return Config(
        block_m=64,
        block_n=128,
        block_k=block_k,
        num_stages=2,
        split_k=1,
    )

  def _sm100_fp8_heuristics_config(
      self,
      ba: op.BoundArguments,
      rhs_cdim: int,
      rhs_subchannel: int | None,
      lhs_subchannel: int | None,
  ) -> Config:
    lhs, rhs = ba.args
    n = (
        rhs.shape[3 - rhs_cdim]
        if len(rhs.shape) == 3 and rhs_cdim in (1, 2)
        else None
    )
    block_k = _sm100_fp8_block_k(lhs, rhs_subchannel, lhs_subchannel)
    avg_rows = _avg_rows_per_group(ba)
    if avg_rows is not None and avg_rows >= 24:
      block_m = 32
      collective = isinstance(n, int) and n >= 256 and n % 256 == 0
    elif avg_rows is not None and avg_rows >= 16:
      block_m = 32
      collective = False
    else:
      block_m = 16
      collective = False
    preferred_element_type = ba.arguments.get("preferred_element_type")
    epilogue_quant_qtype = None
    epilogue_quant_subchannel_size = None
    if (
        self.enable_fused_epilogue_quant
        and preferred_element_type == jnp.float8_e4m3fn
    ):
      epilogue_quant_qtype = jnp.float8_e4m3fn
      epilogue_quant_subchannel_size = 128
    return Config(
        block_m=block_m,
        block_n=128,
        block_k=block_k,
        collective=collective,
        num_stages=2,
        split_k=1,
        epilogue_quant_qtype=epilogue_quant_qtype,
        epilogue_quant_subchannel_size=epilogue_quant_subchannel_size,
    )

  @override
  def _get_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    if gpu_utils.is_sm100():
      return self._get_sm100_autotuning_configs(ba)
    if gpu_utils.is_sm80():
      return sm80.get_autotuning_configs(ba)
    return self._get_sm90_autotuning_configs(ba)

  def _get_sm90_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    # Adjusted block_k for float16/bfloat16
    lhs, rhs = ba.args[:2]
    lhs_dtype_bits = jnp.finfo(lhs.dtype).bits
    if _is_quantized_input(rhs):
      rhs_dtype_bits = _input_quant_bits(rhs)
      scale_tile_shape = _input_subchannel(rhs, _rhs_contracting_dim(ba)) or 0
    else:
      rhs_dtype_bits = jnp.finfo(rhs.dtype).bits
      scale_tile_shape = 0
    out_dtype = ba.kwargs["preferred_element_type"]
    if out_dtype is None:
      out_dtype = jnp.promote_types(lhs.dtype, rhs.dtype)
    out_dtype_bits = jnp.finfo(out_dtype).bits
    out_swizzle_elems = (128 * 8) // out_dtype_bits

    configs = set()
    for persistent in [True, False]:
      for block_k in [128, 256, 512]:
        if (block_k * rhs_dtype_bits) % (128 * 8) or (
            block_k * lhs_dtype_bits
        ) % (128 * 8):
          continue
        if scale_tile_shape != 0 and scale_tile_shape % block_k != 0:
          continue
        for block_m in [128, 64, 32, 16]:
          for num_stages in [4, 2]:
            for grid_minor_dim in [
                common.MatmulDimension.M,
                common.MatmulDimension.N,
            ]:
              for grid_tile_width in [1, 2, 4, 8]:
                configs.add(
                    Config(
                        block_m=block_m,
                        block_n=out_swizzle_elems,
                        block_k=block_k,
                        num_stages=num_stages,
                        persistent=persistent,
                        split_k=1,
                        grid_minor_dim=grid_minor_dim,
                        grid_tile_width=grid_tile_width,
                    )
                )
    return configs

  def _get_sm100_autotuning_configs(self, ba: op.BoundArguments) -> set[Config]:
    lhs, rhs = ba.args[:2]
    lhs_dtype_bits = jnp.finfo(lhs.dtype).bits
    if _is_quantized_input(rhs):
      rhs_dtype_bits = _input_quant_bits(rhs)
      scale_tile_shape = _input_subchannel(rhs, _rhs_contracting_dim(ba)) or 0
    else:
      rhs_dtype_bits = jnp.finfo(rhs.dtype).bits
      scale_tile_shape = 0

    block_k_choices = []
    for block_k in [128, 256, 512]:
      if (block_k * rhs_dtype_bits) % (128 * 8) or (
          block_k * lhs_dtype_bits
      ) % (128 * 8):
        continue
      if scale_tile_shape != 0 and scale_tile_shape % block_k != 0:
        continue
      block_k_choices.append(block_k)
    grid_minor_dim_choices = [
        common.MatmulDimension.M,
        common.MatmulDimension.N,
    ]
    grid_tile_width_choices = [1, 2, 4, 8]

    configs = set()

    def _generate_configs(
        configs,
        block_m_choices: list[int],
        block_k_choices: list[int],
        num_stages_choices: list[int],
        grid_minor_dim_choices: list[common.MatmulDimension],
        grid_tile_width_choices: list[int],
        split_m_choices: list[int],
        collective_choices: list[bool],
        post_scale_choices: list[bool],
    ):
      epilogue_quant_qtype = None
      epilogue_quant_subchannel_size = None

      preferred_element_type = ba.arguments.get("preferred_element_type")
      if self.enable_fused_epilogue_quant and preferred_element_type == jnp.float8_e4m3fn:
        epilogue_quant_qtype = jnp.float8_e4m3fn
        epilogue_quant_subchannel_size = 128

      for block_m in block_m_choices:
        for block_k in block_k_choices:
          for num_stages in num_stages_choices:
            for grid_minor_dim in grid_minor_dim_choices:
              for grid_tile_width in grid_tile_width_choices:
                for split_m in split_m_choices:
                  for collective in collective_choices:
                    for post_scale in post_scale_choices:
                      configs.add(
                          Config(
                              block_m=block_m,
                              block_n=128,
                              block_k=block_k,
                              num_stages=num_stages,
                              split_k=1,
                              persistent=False,
                              collective=collective,
                              post_scale=post_scale,
                              grid_minor_dim=grid_minor_dim,
                              grid_tile_width=grid_tile_width,
                              split_m=split_m,
                              epilogue_quant_qtype=epilogue_quant_qtype,
                              epilogue_quant_subchannel_size=epilogue_quant_subchannel_size,
                          )
                      )
      return configs

    if _is_quantized_input(lhs):
      if _input_qtype(lhs) in [jnp.int8, jnp.float8_e4m3fn]:
        m = lhs.shape[0]
        # Larger block_m improves utilization on large-M prefill shapes.
        quant_block_m_choices = (
            [16, 32, 48, 64]
            if isinstance(m, int) and m >= 32768
            else [8, 16, 32]
        )
        # Skip block_k values that do not divide the weight quantization tile.
        quant_block_k_choices = [
            bk
            for bk in [128, 256, 512]
            if scale_tile_shape == 0 or scale_tile_shape % bk == 0
        ]
        configs = _generate_configs(
            configs,
            block_m_choices=quant_block_m_choices,
            block_k_choices=quant_block_k_choices,
            num_stages_choices=[2],
            grid_minor_dim_choices=grid_minor_dim_choices,
            grid_tile_width_choices=grid_tile_width_choices,
            split_m_choices=[1],
            collective_choices=[False, True],
            post_scale_choices=[False],
        )
        # Keep cluster_block_m 64-aligned for TMA scale loads (excludes
        # block_m=48 with collective=True).
        configs = {
            c
            for c in configs
            if max(c.block_m * (2 if c.collective else 1), 64) % 64 == 0
        }
    else:
      # Configs for prefill
      configs = _generate_configs(
          configs,
          block_m_choices=[128],
          block_k_choices=block_k_choices,
          num_stages_choices=[2, 4],
          grid_minor_dim_choices=grid_minor_dim_choices,
          grid_tile_width_choices=grid_tile_width_choices,
          split_m_choices=[1],
          collective_choices=[True, False],
          post_scale_choices=[False],
      )
      # Config for generate
      configs = _generate_configs(
          configs,
          block_m_choices=[8, 16, 32, 64],
          block_k_choices=block_k_choices,
          num_stages_choices=[2, 4],
          grid_minor_dim_choices=grid_minor_dim_choices,
          grid_tile_width_choices=grid_tile_width_choices,
          split_m_choices=[1],
          collective_choices=[True, False],
          post_scale_choices=[True, False],
      )
    return configs

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return gpu_utils.has_mosaic_gpu_support(device) and (
        gpu_utils.is_sm80(device)
        or gpu_utils.is_sm90(device)
        or gpu_utils.is_sm100(device)
    )
