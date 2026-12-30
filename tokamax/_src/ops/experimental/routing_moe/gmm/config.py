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
"""Resolved static configuration of the routing GMM kernel.

Config is the single source of truth that kernel modules read. It assembles
the problem spec, output format, and resolved plan without applying tuning
heuristics or format defaults.
"""

import dataclasses
import enum
import json
from typing import Self

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import layout_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as plan_lib
from tokamax._src.ops.experimental.routing_moe.gmm import spec as gmm_spec_lib


class RoutingMode(enum.StrEnum):
  """Instructions on how DMA for input and output should be done."""

  DIRECT = enum.auto()  # DMA is performed on continuous memory region.
  LOCAL = enum.auto()  # Local DMA is performed in per-row basis.
  # Remote DMA to the device that owns the row, per row. Output only.
  # TODO: Unlike DIRECT and LOCAL, REMOTE also changes the output
  # layout (each device keeps only its rows). Consider renaming LOCAL to HBM and
  # moving remote-ness into ActivationConfig, so remote vs local differs only in
  # the per-row DMA.
  REMOTE = enum.auto()


class MatmulMode(enum.StrEnum):
  """How x and w are fed to the MXU and how their scales are applied."""

  # x and w are both passed in unquantized.
  UNQUANTIZED = enum.auto()
  # w is passed in quantized with subchannel scales. x is passed in unquantized,
  # and the kernel quantizes it before the matmul. The output is scaled by both
  # x and w scales.
  QUANTIZED = enum.auto()
  # w is passed in quantized with float8_e8m0fnu block scales. x is passed in
  # unquantized and block-scaled dynamically before the matmul.
  BLOCK_SCALED = enum.auto()
  # w is passed in quantized with scales. x is passed in unquantized and stays
  # unquantized. The output is scaled by w scales.
  WEIGHT_ONLY_SCALE_AFTER = enum.auto()
  # Like WEIGHT_ONLY_SCALE_AFTER, but w is dequantized before the matmul. Used
  # when w quant blocks are narrower than the MXU.
  WEIGHT_ONLY_SCALE_BEFORE = enum.auto()


class K2DispatchMode(enum.StrEnum):
  """Dispatch mode for selecting a K2Step branch at runtime."""

  SINGLE = enum.auto()
  BINARY = enum.auto()
  SWITCH = enum.auto()


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class K2Step:
  """Compile-time flags for one distinct k2-slice branch of the core kernel."""

  name: str
  is_first: bool
  is_last: bool
  copy_out: bool


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class IndexWindow:
  """Layout of a routing index table in SMEM.

  The index of global row `m` at N tile `n` is read from
  `(n % num_buffers) * buffer_size + m % ring_size`.

  Attributes:
    num_buffers: Number of buffers, alternated by N tile.
    buffer_size: Words per buffer.
    ring_size: Rows of the table addressable within one buffer.
  """

  num_buffers: int
  buffer_size: int
  ring_size: int


def _check_lhs_not_narrower(lhs_dtype: jnp.dtype, w_dtype: jnp.dtype) -> None:
  if jax.dtypes.itemsize_bits(lhs_dtype) < jax.dtypes.itemsize_bits(w_dtype):
    raise ValueError(
        f"matmul_dtype ({lhs_dtype}) must not be narrower than w dtype"
        f" ({w_dtype})."
    )


def _check_acc_not_narrower(
    acc_dtype: jnp.dtype, dst_dtype: jnp.dtype, dst_name: str
) -> None:
  if not extended_tpu_info.fits_in(dst_dtype, acc_dtype):
    raise ValueError(
        f"acc_dtype ({acc_dtype}) must not be narrower than {dst_name}"
        f" ({dst_dtype})."
    )


def _is_prequantized_matmul_supported(
    x_dtype: jnp.dtype,
    w_dtype: jnp.dtype,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> bool:
  """Returns whether `tpu_info` supports pre-quantized `x_dtype @ w_dtype`."""
  if tpu_info.is_matmul_supported(x_dtype, w_dtype):
    return True
  if jnp.issubdtype(x_dtype, jnp.floating):
    return extended_tpu_info.fits_in(
        w_dtype, x_dtype
    ) and tpu_info.is_matmul_supported(x_dtype, x_dtype)
  wi, xi = jnp.iinfo(w_dtype), jnp.iinfo(x_dtype)
  return wi.min >= xi.min and wi.max <= xi.max


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class ComputeConfig:
  """Resolved configuration for a single matrix multiplication."""

  matmul_mode: MatmulMode
  matmul_dtype: jnp.dtype
  w_dtype: jnp.dtype
  acc_dtype: jnp.dtype
  tpu_info: extended_tpu_info.ExtendedTpuInfo
  dynamic_quant: tensor_spec.SubchannelQuantSpec | None
  static_quant: (
      tensor_spec.SubchannelQuantSpec
      | tensor_spec.CompactBlockScaledQuantSpec
      | None
  )
  w_quant: tensor_spec.WeightQuantSpec | None

  def __post_init__(self) -> None:
    if self.acc_dtype not in (jnp.bfloat16.dtype, jnp.float32.dtype):
      raise ValueError(
          f"acc_dtype must be bfloat16 or float32. Got {self.acc_dtype}."
      )
    if self.dynamic_quant is not None and self.static_quant is not None:
      raise ValueError("dynamic_quant and static_quant cannot both be set.")
    if self.static_quant is not None:
      self._validate_static_quant()
    _check_lhs_not_narrower(self.matmul_dtype, self.w_dtype)

  @property
  def lhs_quant(self) -> tensor_spec.SubchannelQuantSpec | None:
    if self.dynamic_quant is not None:
      return self.dynamic_quant
    if isinstance(self.static_quant, tensor_spec.SubchannelQuantSpec):
      return self.static_quant
    return None

  @property
  def needs_w_cast(self) -> bool:
    """Whether weights must be cast to `matmul_dtype` before the matmul."""
    return not self.tpu_info.is_matmul_supported(
        self.matmul_dtype, self.w_dtype
    )

  @property
  def preferred_element_type(self) -> jnp.dtype:
    """The MXU accumulation dtype for `matmul_dtype`."""
    if jnp.issubdtype(self.matmul_dtype, jnp.floating):
      return jnp.float32.dtype
    return jnp.int32.dtype

  def _validate_static_quant(self) -> None:
    """Validates pre-quantized LHS and weight quantization invariants."""
    assert self.static_quant is not None
    if isinstance(self.static_quant, tensor_spec.CompactBlockScaledQuantSpec):
      if self.matmul_mode != MatmulMode.BLOCK_SCALED:
        raise ValueError(
            "CompactBlockScaledQuantSpec requires MatmulMode.BLOCK_SCALED. Got"
            f" {self.matmul_mode}."
        )
      if not isinstance(self.w_quant, tensor_spec.BlockScaledQuantSpec):
        raise ValueError(
            "CompactBlockScaledQuantSpec x requires BlockScaledQuantSpec w."
        )
      if self.static_quant.decontiguize != self.w_quant.decontiguize:
        raise ValueError(
            "Pre-quantized x decontiguize"
            f" ({self.static_quant.decontiguize}) must match weight"
            f" decontiguize ({self.w_quant.decontiguize})."
        )
      return
    if self.matmul_mode != MatmulMode.QUANTIZED:
      raise ValueError(
          "static_quant requires MatmulMode.QUANTIZED. Got"
          f" {self.matmul_mode}."
      )
    if not isinstance(self.w_quant, tensor_spec.SubchannelQuantSpec):
      raise NotImplementedError(
          "Pre-quantized x requires SubchannelQuantSpec weights."
      )
    if self.static_quant.block_size % self.tpu_info.num_lanes != 0:
      raise ValueError(
          f"Pre-quantized x block_size ({self.static_quant.block_size}) must be"
          f" a multiple of num_lanes ({self.tpu_info.num_lanes})."
      )
    x_dtype, w_dtype = self.matmul_dtype, self.w_dtype
    both_float = jnp.issubdtype(x_dtype, jnp.floating) and jnp.issubdtype(
        w_dtype, jnp.floating
    )
    both_int = jnp.issubdtype(x_dtype, jnp.integer) and jnp.issubdtype(
        w_dtype, jnp.integer
    )
    if not (both_float or both_int):
      raise ValueError(
          f"Pre-quantized x dtype ({x_dtype}) and w dtype ({w_dtype}) must"
          " both be floating-point or both be integer."
      )
    if jax.dtypes.itemsize_bits(x_dtype) != 8:
      raise ValueError(
          f"Pre-quantized x dtype must be 8 bits. Got {x_dtype}."
      )
    if not self.tpu_info.is_dtype_supported(
        x_dtype
    ) or not self.tpu_info.is_dtype_supported(w_dtype):
      raise NotImplementedError(
          f"Pre-quantized dtypes ({x_dtype}, {w_dtype}) are not supported on"
          f" {self.tpu_info.chip_version}."
      )
    if not _is_prequantized_matmul_supported(x_dtype, w_dtype, self.tpu_info):
      raise ValueError(
          f"Pre-quantized x dtype ({x_dtype}) with w dtype ({w_dtype}) is not"
          f" supported on {self.tpu_info.chip_version}."
      )


def _make_compute_config(
    x_dtype: jnp.dtype,
    matmul_dtype: jnp.dtype,
    *,
    x_quant: tensor_spec.QuantSpec | None = None,
    w: tensor_spec.WeightSpec,
    acc_dtype: jnp.dtype,
    block_size: int | None,
    tpu_info: extended_tpu_info.ExtendedTpuInfo,
) -> ComputeConfig:
  """Builds the `ComputeConfig` for one projection from its LHS dtype."""
  if x_quant is not None:
    match x_quant:
      case tensor_spec.CompactBlockScaledQuantSpec():
        matmul_mode = MatmulMode.BLOCK_SCALED
      case tensor_spec.SubchannelQuantSpec():
        matmul_mode = MatmulMode.QUANTIZED
      case _:
        raise NotImplementedError(
            "Only Subchannel or CompactBlockScaled pre-quantization is"
            " supported for x."
        )
    if matmul_dtype != x_dtype:
      raise ValueError(
          f"matmul_dtype ({matmul_dtype}) must match pre-quantized x dtype"
          f" ({x_dtype})."
      )
    return ComputeConfig(
        matmul_mode=matmul_mode,
        matmul_dtype=matmul_dtype,
        w_dtype=w.dtype,
        acc_dtype=acc_dtype,
        tpu_info=tpu_info,
        dynamic_quant=None,
        static_quant=x_quant,
        w_quant=w.quant,
    )

  match w.quant:
    case None:
      if matmul_dtype != x_dtype:
        raise NotImplementedError("Quantizing x requires a quantized w.")
      matmul_mode = MatmulMode.UNQUANTIZED
      dynamic_quant = None
    case tensor_spec.BlockScaledQuantSpec():
      matmul_mode = MatmulMode.BLOCK_SCALED
      dynamic_quant = None
    case tensor_spec.SubchannelQuantSpec():
      if matmul_dtype == x_dtype:
        is_scale_before = plan_lib.dequantizes_w_before_matmul(
            x_dtype=x_dtype,
            matmul_dtype=matmul_dtype,
            w=w,
            tpu_info=tpu_info,
        )
        matmul_mode = (
            MatmulMode.WEIGHT_ONLY_SCALE_BEFORE
            if is_scale_before
            else MatmulMode.WEIGHT_ONLY_SCALE_AFTER
        )
        dynamic_quant = None
      else:
        if block_size is None:
          raise ValueError(
              "plan.x_quant_block_size is required for subchannel dynamic"
              " quantization."
          )
        matmul_mode = MatmulMode.QUANTIZED
        dynamic_quant = tensor_spec.SubchannelQuantSpec(
            block_size=block_size,
            is_replicated_scale=False,
            scale_dtype=jnp.dtype(jnp.float32),
        )

  return ComputeConfig(
      matmul_mode=matmul_mode,
      matmul_dtype=matmul_dtype,
      w_dtype=w.dtype,
      acc_dtype=acc_dtype,
      tpu_info=tpu_info,
      dynamic_quant=dynamic_quant,
      static_quant=None,
      w_quant=w.quant,
  )


def _validate_block_scaled_weight(
    w_spec: tensor_spec.WeightSpec, lhs_dtype: jnp.dtype
) -> None:
  """Validates contracting size and scale_rows for a block-scaled weight."""
  assert isinstance(w_spec.quant, tensor_spec.BlockScaledQuantSpec)
  block_scaled.check_contracting_size(
      w_spec.in_size, lhs_dtype, decontiguize=w_spec.quant.decontiguize
  )
  compact_rows = block_scaled.scale_rows(w_spec.in_size, dtype=lhs_dtype)
  padded_rows = block_scaled.kernel_scale_rows(w_spec.in_size, dtype=lhs_dtype)
  if w_spec.quant.scale_rows not in (compact_rows, padded_rows):
    expected = " or ".join(map(str, dict.fromkeys((compact_rows, padded_rows))))
    raise ValueError(
        f"Block-scaled weight scale_rows must be {expected} for"
        f" in_size={w_spec.in_size}. Got {w_spec.quant.scale_rows}."
    )


def _resolve_mode(routing: tensor_spec.RoutingSpec | None) -> RoutingMode:
  """Resolves the routing mode from a routing specification."""
  if routing is None:
    return RoutingMode.DIRECT
  if routing.remote_axis is None:
    return RoutingMode.LOCAL
  return RoutingMode.REMOTE


def _resolve_out_spec(
    *,
    spec: gmm_spec_lib.RoutingGmmSpec,
    plan: plan_lib.ResolvedGmmPlan,
    out_format: out_format_lib.ResolvedActivationFormat,
) -> tensor_spec.ActivationSpec:
  """Materializes `out_format` against the problem spec and tiling."""
  # A remote scatter leaves each device only the rows it owns.
  return tensor_spec.ActivationSpec(
      row_size=spec.size_out_m // spec.size_ep,
      col_size=spec.size_out_n,
      dtype=out_format.dtype,
      quant=out_format_lib.to_quant_spec(
          out_format.quant, tile_col_size=plan.tile_n
      ),
  )


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class ActivationConfig:
  """Resolved spec, routing mode, and memory space of an activation.

  When `spec.quant` is `LaneStridedQuantSpec`, each row in compact layout
  `[m, n // (packing * lanes) + num_blocks, packing, lanes]` interleaves
  `num_blocks = n // block_col_size` blocks, each holding `block_col_size //
  (packing * lanes)` payload chunks followed by one chunk of `f32` per-lane
  scales (`absmax / dtype_max`, with lane `l` covering columns `l, l + lanes,
  ...` within that block). Because scale chunks store `f32` bit patterns inside
  a narrow-dtype buffer, consumers must reinterpret them as raw bytes rather
  than narrow-float values.
  """

  spec: tensor_spec.ActivationSpec
  mode: RoutingMode
  memory_space: pltpu.MemorySpace


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True)
class RoutingGmmConfig:
  """Compile-time static configuration of the routing GMM kernel."""

  spec: gmm_spec_lib.RoutingGmmSpec
  plan: plan_lib.ResolvedGmmPlan
  x: ActivationConfig
  compute: ComputeConfig
  compute2: ComputeConfig | None
  out: ActivationConfig
  tpu_info: extended_tpu_info.ExtendedTpuInfo

  @property
  def inter_dtype(self) -> jnp.dtype:
    """Unquantized activation dtype for intermediates and unquantized outputs."""
    return plan_lib.inter_dtype(self.spec.x)

  def __post_init__(self) -> None:
    self._validate_dtypes()
    self._validate_out()
    self._validate_tiling()
    self._validate_buffers()
    # Metadata helper and main kernel have separate SMEM lifetimes and budgets.
    plan_lib.check_smem(
        plan_lib.metadata_smem_estimate(self.spec, self.plan),
        self.tpu_info,
        kernel_name="Routing gmm metadata",
    )
    plan_lib.check_smem(
        plan_lib.smem_estimate(self.spec, self.plan), self.tpu_info
    )

  @classmethod
  def create(
      cls,
      *,
      spec: gmm_spec_lib.RoutingGmmSpec,
      out_format: out_format_lib.ResolvedActivationFormat,
      plan: plan_lib.ResolvedGmmPlan,
      tpu_info: extended_tpu_info.ExtendedTpuInfo,
  ) -> Self:
    """Assembles the config and validates the plan against specs and HW."""
    if spec.w2 is not None and (
        spec.w2.dtype != spec.w.dtype
        or type(spec.w2.quant) is not type(spec.w.quant)
    ):
      raise NotImplementedError("w2 must match the precision of w.")

    # Because x only states the input storage dtype while plan states the MXU
    # execution dtype, neither alone defines whether dynamic quantization runs.
    # Config reconciles both into ComputeConfig.
    compute_cfg = _make_compute_config(
        spec.x.dtype,
        plan.matmul_dtype,
        x_quant=spec.x.quant,
        w=spec.w,
        acc_dtype=plan.acc_dtype,
        block_size=plan.x_quant_block_size,
        tpu_info=tpu_info,
    )
    compute2_cfg = None
    if spec.w2 is not None and plan.w2_matmul_dtype is not None:
      compute2_cfg = _make_compute_config(
          plan_lib.inter_dtype(spec.x),
          plan.w2_matmul_dtype,
          w=spec.w2,
          acc_dtype=plan.acc_dtype,
          block_size=plan.x_quant_block_size,
          tpu_info=tpu_info,
      )
    out_spec = _resolve_out_spec(spec=spec, plan=plan, out_format=out_format)

    return cls(
        spec=spec,
        plan=plan,
        x=ActivationConfig(
            spec=spec.x,
            mode=_resolve_mode(spec.gather),
            memory_space=pltpu.VMEM if plan.prefetched_x else pltpu.HBM,
        ),
        compute=compute_cfg,
        compute2=compute2_cfg,
        out=ActivationConfig(
            spec=out_spec,
            mode=_resolve_mode(spec.scatter),
            memory_space=pltpu.HBM,
        ),
        tpu_info=tpu_info,
    )

  def _validate_dtypes(self) -> None:
    """Validates precision and quantization invariants."""
    if self.compute.static_quant != self.spec.x.quant:
      raise ValueError("compute.static_quant must match spec.x.quant.")
    self._validate_prequantized_x()
    w, w2 = self.spec.w, self.spec.w2
    if (w2 is None) != (self.plan.w2_matmul_dtype is None):
      raise ValueError("w2 and plan.w2_matmul_dtype must be set together.")
    if w2 is not None and (
        w2.dtype != w.dtype or type(w2.quant) is not type(w.quant)
    ):
      # The intermediate is fed to the second matmul in x's execution dtype,
      # which is only valid when both weights share a precision.
      raise NotImplementedError("w2 must match the precision of w.")
    w2_quant = None if self.compute2 is None else self.compute2.dynamic_quant
    if self.compute.matmul_mode == MatmulMode.BLOCK_SCALED:
      self._validate_block_scaled_dtypes()
    elif (
        self.compute.dynamic_quant is None
        and w2_quant is None
        and self.plan.x_quant_block_size is not None
    ):
      raise ValueError(
          "plan.x_quant_block_size has no effect when neither x nor the w2"
          " input is dynamically quantized."
      )
    if self.plan.acc_dtype not in (jnp.bfloat16.dtype, jnp.float32.dtype):
      raise ValueError(
          f"acc_dtype must be bfloat16 or float32. Got {self.plan.acc_dtype}."
      )
    _check_lhs_not_narrower(self.plan.matmul_dtype, w.dtype)
    if w2 is not None and self.plan.w2_matmul_dtype is not None:
      _check_lhs_not_narrower(self.plan.w2_matmul_dtype, w2.dtype)

  def _validate_prequantized_x(self) -> None:
    """Validates pre-quantized `x` against weight shape and plan dtypes."""
    x_quant = self.compute.static_quant
    if x_quant is None:
      return
    w = self.spec.w
    if isinstance(x_quant, tensor_spec.CompactBlockScaledQuantSpec):
      if not isinstance(w.quant, tensor_spec.BlockScaledQuantSpec):
        raise ValueError(
            "CompactBlockScaledQuantSpec x requires BlockScaledQuantSpec w."
        )
      if self.plan.matmul_dtype != self.spec.x.dtype:
        raise ValueError(
            f"matmul_dtype ({self.plan.matmul_dtype}) must match pre-quantized"
            f" x dtype ({self.spec.x.dtype})."
        )
      if x_quant.decontiguize != w.quant.decontiguize:
        raise ValueError(
            f"Pre-quantized x decontiguize ({x_quant.decontiguize}) must match"
            f" weight decontiguize ({w.quant.decontiguize})."
        )
      return
    if not isinstance(w.quant, tensor_spec.SubchannelQuantSpec):
      raise NotImplementedError(
          "Pre-quantized x requires SubchannelQuantSpec weights."
      )
    if self.plan.matmul_dtype != self.spec.x.dtype:
      raise ValueError(
          f"matmul_dtype ({self.plan.matmul_dtype}) must match pre-quantized x"
          f" dtype ({self.spec.x.dtype})."
      )
    if x_quant.is_replicated_scale and x_quant.block_size < w.in_size:
      raise ValueError(
          "is_replicated_scale=True requires a single block covering the"
          f" full row ({w.in_size}). Got block_size={x_quant.block_size}."
      )
    if w.quant.block_size < w.in_size:
      block_sizes = (x_quant.block_size, w.quant.block_size)
      if max(block_sizes) % min(block_sizes) != 0:
        raise ValueError(
            f"Pre-quantized x block_size ({x_quant.block_size}) and w"
            f" block_size ({w.quant.block_size}) must divide one another."
        )

  def _validate_block_scaled_dtypes(self) -> None:
    """Validates block-scaled precision and chip invariants."""
    if self.plan.x_quant_block_size is not None:
      raise ValueError(
          "plan.x_quant_block_size is not supported with BlockScaledQuantSpec."
      )
    if not self.tpu_info.supports_block_scaled:
      raise NotImplementedError(
          "Block-scaled quantization requires TPU_8T or newer. Got"
          f" {self.tpu_info.chip_version}."
      )
    if self.x.spec.quant is None and self.x.spec.dtype != jnp.bfloat16.dtype:
      raise NotImplementedError(
          "Block-scaled dynamic quantization requires bfloat16 x. Got"
          f" {self.x.spec.dtype}."
      )
    plan_lib.check_block_scaled_matmul_dtype(
        self.plan.matmul_dtype, "matmul_dtype"
    )
    if self.plan.w2_matmul_dtype is not None:
      plan_lib.check_block_scaled_matmul_dtype(
          self.plan.w2_matmul_dtype, "w2_matmul_dtype"
      )
    _validate_block_scaled_weight(self.spec.w, self.plan.matmul_dtype)
    if self.spec.w2 is not None:
      assert self.plan.w2_matmul_dtype is not None
      _validate_block_scaled_weight(self.spec.w2, self.plan.w2_matmul_dtype)

  def _validate_unquantized_out(
      self, out_spec: tensor_spec.ActivationSpec
  ) -> None:
    """Validates unquantized output dtype and stash overrides."""
    if out_spec.dtype != self.inter_dtype:
      raise NotImplementedError(
          "Unquantized output dtype conversion is not supported yet."
      )
    if out_spec.dtype not in (jnp.bfloat16.dtype, jnp.float32.dtype):
      raise NotImplementedError(
          "Unquantized output dtype must be bfloat16 or float32. Got"
          f" {out_spec.dtype}."
      )
    if self.plan.num_stash_buffers is not None:
      raise ValueError(
          "plan.num_stash_buffers has no effect when output is not quantized."
      )
    if self.plan.stash_dtype is not None:
      raise ValueError(
          "plan.stash_dtype has no effect when output is not quantized."
      )

  def _validate_out(self) -> None:
    """Validates output dtype, quantization, and chunk alignment."""
    out_spec = self.out.spec
    if out_spec.quant is None:
      self._validate_unquantized_out(out_spec)
      _check_acc_not_narrower(
          self.plan.acc_dtype, out_spec.dtype, "output dtype"
      )
    else:
      self._validate_quantized_out(out_spec)
      assert self.plan.stash_dtype is not None
      _check_acc_not_narrower(
          self.plan.acc_dtype, self.plan.stash_dtype, "stash_dtype"
      )

    if self.out.mode == RoutingMode.REMOTE:
      # Ensure a single positive integer (31-bits) can house both
      # 1. number of devices.
      # 2. number of maximum possible received rows.
      if self.remote_sem_shift <= 0 or out_spec.row_size >= (
          1 << self.remote_sem_shift
      ):
        raise ValueError(
            "Remote scatter semaphore (31 bits) cannot pack"
            f" size_ep={self.spec.size_ep} and row_size={out_spec.row_size}."
        )

  def _validate_quantized_out(
      self, out_spec: tensor_spec.ActivationSpec
  ) -> None:
    """Validates quantized output dtype and stash overrides."""
    if self.spec.scatter is None:
      raise NotImplementedError("Quantized output needs a scatter.")
    if not isinstance(out_spec.quant, tensor_spec.LaneStridedQuantSpec):
      raise NotImplementedError(
          "Only LaneStrided quantization is supported for quantized output."
      )
    if out_spec.dtype.itemsize != 1:
      raise ValueError(
          f"Quantized output requires a 1-byte dtype. Got {out_spec.dtype}."
      )
    if self.plan.num_stash_buffers != 2:
      raise NotImplementedError(
          "num_stash_buffers other than 2 is not supported yet. Got"
          f" {self.plan.num_stash_buffers}."
      )
    if self.plan.stash_dtype != jnp.bfloat16.dtype:
      raise NotImplementedError(
          "stash_dtype other than bfloat16 is not supported yet. Got"
          f" {self.plan.stash_dtype}."
      )
    if out_spec.quant.block_col_size != self.plan.tile_n:
      raise ValueError(
          "Output quantization block_col_size"
          f" ({out_spec.quant.block_col_size}) must equal tile_n"
          f" ({self.plan.tile_n})."
      )

  def _validate_tiling(self) -> None:
    """Validates tile sizes and sublane alignment."""
    self._validate_k_tiling()
    self._validate_w2_tiling()
    self._validate_n_tiling()
    self._validate_m_tiling()

  def _validate_k_tiling(self) -> None:
    """Validates that the K dim is not tiled."""
    is_k_tiled = self.plan.tile_k != self.spec.size_k
    if is_k_tiled and self.num_k2 > 1:
      raise NotImplementedError(
          "K dim tiling is not supported together with k2 tiling."
      )
    if is_k_tiled:
      raise NotImplementedError("K dim tiling is not supported yet.")
    if self.plan.tile_k % self.tpu_info.num_lanes != 0:
      raise ValueError(
          f"tile_k ({self.plan.tile_k}) must be a multiple of"
          f" {self.tpu_info.num_lanes}."
      )

  def _validate_w2_tiling(self) -> None:
    """Validates the k2 tiling of the fused w2."""
    if self.spec.w2 is None:
      return
    size_k2 = self.spec.size_k2
    assert size_k2 is not None and self.plan.tile_k2 is not None
    if size_k2 % self.plan.tile_k2 != 0:
      raise ValueError(
          f"tile_k2 ({self.plan.tile_k2}) must divide size_k2 ({size_k2})."
      )
    if self.plan.tile_k2 % self.tpu_info.num_lanes != 0:
      raise ValueError(
          f"tile_k2 ({self.plan.tile_k2}) must be a multiple of"
          f" {self.tpu_info.num_lanes}."
      )
    self._validate_w2_quant_tiling(size_k2)
    if self.plan.tile_n != self.spec.size_out_n:
      raise NotImplementedError(
          "N dim tiling is not supported when w2 is fused."
      )

  def _validate_w2_quant_tiling(self, size_k2: int) -> None:
    """Validates the k2 tiling of the fused w2 against its quantization."""
    assert self.spec.w2 is not None and self.plan.tile_k2 is not None
    w2_quant = self.spec.w2.quant
    if w2_quant is None:
      return
    if isinstance(w2_quant, tensor_spec.BlockScaledQuantSpec):
      if self.num_k2 > 1:
        raise NotImplementedError(
            "k2 tiling is not supported with BlockScaledQuantSpec."
        )
    elif isinstance(w2_quant, tensor_spec.SubchannelQuantSpec):
      sizes = (self.plan.tile_k2, w2_quant.block_size)
      if max(sizes) % min(sizes) != 0:
        raise ValueError(
            f"tile_k2 ({self.plan.tile_k2}) and the w2 quantization block"
            f" size ({w2_quant.block_size}) must divide one"
            " another."
        )
      if not plan_lib.k2_slice_holds_whole_scale_words(
          self.plan.tile_k2, size_k2, self.spec.w2
      ):
        num_blocks = max(1, self.plan.tile_k2 // w2_quant.block_size)
        raise ValueError(
            f"tile_k2 ({self.plan.tile_k2}) holds {num_blocks} scale"
            " blocks per slice, which must be a multiple of"
            f" {self.spec.w2.scale_packing} unless tile_k2 equals"
            f" size_k2 ({size_k2})."
        )
    else:
      raise NotImplementedError(
          f"Fused w2 does not support {type(w2_quant).__name__}."
      )

  def _validate_n_tiling(self) -> None:
    """Validates that tile_n evenly splits the output."""
    if self.spec.size_out_n % self.plan.tile_n != 0:
      raise ValueError(
          f"tile_n ({self.plan.tile_n}) must divide the output width"
          f" ({self.spec.size_out_n})."
      )
    if self.plan.tile_n % self.tpu_info.num_lanes != 0:
      raise ValueError(
          f"tile_n ({self.plan.tile_n}) must be a multiple of"
          f" {self.tpu_info.num_lanes}."
      )
    out_chunk_cols = (
        layout_util.get_packing(self.out.spec.dtype) * self.tpu_info.num_lanes
    )
    if self.num_n > 1 and self.plan.tile_n % out_chunk_cols != 0:
      raise ValueError(
          f"tile_n ({self.plan.tile_n}) must be a multiple of the output's"
          f" compact chunk width ({out_chunk_cols})."
      )

  def _validate_m_tiling(self) -> None:
    """Validates tile_m and bucket_base sizes and sublane alignment."""
    if not 0 < self.plan.bucket_base <= self.plan.tile_m:
      raise ValueError(
          f"bucket_base ({self.plan.bucket_base}) must be in (0, tile_m="
          f"{self.plan.tile_m}]."
      )
    sublanes = self.tpu_info.num_sublanes
    if (
        self.plan.tile_m % sublanes != 0
        or self.plan.bucket_base % sublanes != 0
    ):
      raise ValueError(
          f"tile_m ({self.plan.tile_m}) and bucket_base"
          f" ({self.plan.bucket_base}) must be multiples of {sublanes}."
      )

  def _validate_buffers(self) -> None:
    """Validates pipeline buffer counts and routing index placement."""
    if self.plan.num_xo_buffers < 3:
      raise ValueError(
          "To overlap DMA SALU, activation buffer counts must be at least 3."
      )
    if self.plan.num_w_buffers < 2:
      raise ValueError("Buffer counts must be at least 2.")
    has_routed_io = (
        self.spec.gather is not None or self.spec.scatter is not None
    )
    if self.plan.smem_indices and (
        not has_routed_io or self.spec.size_out_m <= 0
    ):
      raise ValueError(
          "smem_indices=True requires gather or scatter and size_out_m > 0."
      )
    if self.plan.prefetched_x and (
        self.x.mode != RoutingMode.LOCAL
        or self.x.memory_space != pltpu.VMEM
        or not self.plan.smem_indices
        or self.spec.x.row_size <= 0
    ):
      raise ValueError(
          "prefetched_x=True requires LOCAL input routing in VMEM,"
          " smem_indices=True, and size_m > 0."
      )
    if self.defer_out_to_stash:
      if self.plan.num_stash_buffers is None or self.plan.num_stash_buffers < 2:
        raise ValueError(
            "num_stash_buffers must be larger than 2. Got"
            f" {self.plan.num_stash_buffers}"
        )

  @property
  def idx_window(self) -> IndexWindow:
    """SMEM layout of the routing index tables read by the pipeline."""
    if self.plan.smem_indices:
      # The whole table is resident, so global and local addresses match.
      return IndexWindow(
          num_buffers=1, buffer_size=0, ring_size=self.spec.size_out_m
      )
    return IndexWindow(
        num_buffers=self.plan.num_idx_buffers,
        buffer_size=self.plan.idx_buffer_size,
        ring_size=self.plan.idx_ring_size,
    )

  @property
  def max_num_gm(self) -> int:
    """Maximum number of possible tiles."""
    max_num_single_group = pl.cdiv(self.spec.size_out_m, self.plan.tile_m)
    return self.spec.size_local_groups + max_num_single_group

  @property
  def sink_gm_id(self) -> int:
    """Sentinel tile index storing zeroed metadata for out-of-range steps."""
    return self.max_num_gm - 1

  @property
  def num_n(self) -> int:
    return pl.cdiv(self.spec.size_out_n, self.plan.tile_n)

  @property
  def split_step_across_n(self) -> bool:
    """Whether `MetadataRef.resolve` must split flat `step` into `(n, gm)`."""
    return self.num_n > 1

  @property
  def num_k(self) -> int:
    num_k = pl.cdiv(self.spec.size_k, self.plan.tile_k)
    # TODO: Add support for K dim tiling.
    assert num_k == 1
    return num_k

  @property
  def num_k2(self) -> int:
    """Number of intermediate (k2) slices the fused down projection runs."""
    size_k2 = self.spec.size_k2
    if size_k2 is None:
      return 1
    assert self.plan.tile_k2 is not None
    return pl.cdiv(size_k2, self.plan.tile_k2)

  @property
  def allocate_out_acc(self) -> bool:
    """Whether to allocate a VMEM output accumulator across k2 slices."""
    return self.num_k2 > 1

  @property
  def k2_steps(self) -> tuple[K2Step, ...]:
    """The distinct k2-slice branches ordered from first to last."""
    is_tiled = self.num_k2 > 1
    delay = self.plan.delay_copy_out and is_tiled
    first = K2Step(
        name="first",
        is_first=True,
        is_last=not is_tiled,
        copy_out=not delay,
    )
    second = K2Step(name="second", is_first=False, is_last=False, copy_out=True)
    mid = K2Step(name="mid", is_first=False, is_last=False, copy_out=False)
    last = K2Step(
        name="last",
        is_first=False,
        is_last=True,
        copy_out=delay and self.num_k2 == 2,
    )
    match self.num_k2:
      case 1:
        return (first,)
      case 2:
        return (first, last)
      case 3 if delay:
        return (first, second, last)
      case _ if delay:
        return (first, second, mid, last)
      case _:
        return (first, mid, last)

  @property
  def k2_dispatch(self) -> K2DispatchMode:
    """The dispatch form for selecting a `k2_steps` branch at runtime."""
    match self.num_k2:
      case 1:
        return K2DispatchMode.SINGLE
      case 2:
        return K2DispatchMode.BINARY
      case _:
        return K2DispatchMode.SWITCH

  @property
  def x_vmem_chunks(self) -> int:
    """The bank-conflict-aware VMEM chunk stride for an input tile."""
    tile_chunks = self.x.spec.num_physical_chunks // self.num_k
    return layout_util.to_bank_conflict_aware_stride(
        tile_chunks,
        bank_size=self.tpu_info.num_vmem_banks,
        num_steps=self.tpu_info.num_sublanes,
    )

  @property
  def out_vmem_chunks(self) -> int:
    """The bank-conflict-aware VMEM chunk stride for an output tile."""
    tile_chunks = self.out.spec.num_physical_chunks // self.num_n
    return layout_util.to_bank_conflict_aware_stride(
        tile_chunks,
        bank_size=self.tpu_info.num_vmem_banks,
        num_steps=self.tpu_info.num_sublanes,
    )

  @property
  def seek_group_start_row(self) -> bool:
    """Whether metadata walks must locate the starting row of `group_start`."""
    return self.spec.size_local_groups < self.spec.num_global_groups

  @property
  def fetch_contiguous_fused_w(self) -> bool:
    """Whether fused gate and up weights are fetched as one `[K, 2*N]` block."""
    return self.spec.is_fused_act and self.num_n == 1 and self.num_k2 == 1

  @property
  def defer_out_to_stash(self) -> bool:
    """Whether output VMEM writes are deferred to `out_stash` until copy-out."""
    return self.out.spec.quant is not None

  @property
  def metadata_kernel_name(self) -> str:
    """Kernel name for the standalone tile-metadata helper kernel."""
    walk = "live" if self.plan.live_group_walk else "sorted"
    return (
        f"routing_gmm_metadata-{walk}"
        f"-g{self.spec.size_local_groups}-m{self.spec.size_out_m}"
        f"-tm{self.plan.tile_m}"
    )

  @property
  def kernel_name(self) -> str:
    """Kernel name encoding the modes, shapes and tiling."""
    name = f"routing_gmm-{self.x.mode}-{self.out.mode}"
    name += f"-g{self.spec.size_local_groups}-m{self.spec.size_out_m}"
    name += f"-k{self.spec.size_k}"
    if self.spec.size_k2 is not None:
      name += f"-k2{self.spec.size_k2}"
    name += f"-n{self.spec.size_out_n}"
    name += f"-tm{self.plan.tile_m}"
    if self.plan.tile_k2 is not None:
      name += f"-tk2{self.plan.tile_k2}"
    name += f"-tn{self.plan.tile_n}"
    return name

  @property
  def collective_id(self) -> int | None:
    """Barrier collective ID for remote output, or None otherwise."""
    if self.out.mode == RoutingMode.REMOTE:
      return 0
    return None

  @property
  def remote_sem_shift(self) -> int:
    """Bit shift separating peer arrival count and received row count."""
    # Following upper bits are used to keep track of number of devices that has
    # sent semaphore to the current device.
    # TODO: Optimize further so that only (size_ep - 1).bit_length()
    # number of bits are needed.
    return 31 - self.spec.size_ep.bit_length()

  @property
  def kernel_metadata(self) -> dict[str, str]:
    """The JSON-serialized config metadata for XProf."""

    def to_json(obj: object) -> object:
      if isinstance(obj, extended_tpu_info.ExtendedTpuInfo):
        return str(obj.chip_version)
      if dataclasses.is_dataclass(obj):
        return vars(obj)
      return str(obj)

    return {"xprof_metadata": json.dumps(self, default=to_json)}
