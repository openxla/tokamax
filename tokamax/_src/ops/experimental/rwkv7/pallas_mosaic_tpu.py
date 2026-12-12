# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Tokamax operator wrapper for RWKV-7 Pallas TPU kernel."""

# Dimensions.
#   B      batch size
#   T      sequence length (nt * tt)
#   H      number of attention heads
#   K      key head dimension
#   V      value head dimension
#   tt     sequence chunk tile extent (chunk_size)
#   nt     grid extent over T: nt = T // tt

import dataclasses
from typing import Any, ClassVar

import jax
from jax import ad_checkpoint
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import jaxtyping
from tokamax._src import shape
from tokamax._src.ops import op
from tokamax._src.ops.experimental.rwkv7 import base
from tokamax._src.ops.experimental.rwkv7 import cp_utils
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_tpu_bwd_kernel
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_tpu_kernel
from typing_extensions import override


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Autotuning and execution configuration for Pallas TPU RWKV-7."""

  chunk_size: pydantic.PositiveInt = 64

  def __post_init__(self):
    if self.chunk_size & (self.chunk_size - 1) != 0:
      raise ValueError(
          f"chunk_size must be a power of 2, got {self.chunk_size}."
      )


def _tag_array(x: jax.Array | None, name: str) -> jax.Array | None:
  return ad_checkpoint.checkpoint_name(x, name=name) if x is not None else None


def _validate_tpu_chunk_size(chunk_size: int) -> None:
  if (
      chunk_size < pallas_mosaic_tpu_kernel.MIN_CHUNK_LEN
      or chunk_size > pallas_mosaic_tpu_kernel.MAX_CHUNK_LEN
      or (chunk_size & (chunk_size - 1)) != 0
  ):
    raise NotImplementedError(
        "TPU RWKV-7 requires power-of-2 chunk_size in"
        f" [{pallas_mosaic_tpu_kernel.MIN_CHUNK_LEN},"
        f" {pallas_mosaic_tpu_kernel.MAX_CHUNK_LEN}], got {chunk_size}."
    )


def _call_pallas_local(
    op_inst: "PallasMosaicTpuRwkv7",
    q: Array,
    k: Array,
    v: Array,
    alpha: Array,
    beta: Array,
    gk: Array,
    *,
    chunk_size: int,
    scale: float | None,
    initial_state: Array | None,
    output_final_state: bool,
    segment_ids: Array | None = None,
    reset: Array | None = None,
    residual_checkpoint_name: str | None = None,
) -> base.Output:
  """Single-rank Pallas call supporting custom VJP with precomputed `reset`."""
  if reset is None:
    return op_inst(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=chunk_size,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        segment_ids=segment_ids,
        residual_checkpoint_name=residual_checkpoint_name,
    )

  @jax.custom_vjp
  def _with_reset(q_, k_, v_, alpha_, beta_, gk_, s0_):
    o, s_final = pallas_mosaic_tpu_kernel.rwkv7_pallas_fwd(
        q_,
        k_,
        v_,
        alpha_,
        beta_,
        gk_,
        chunk_size=chunk_size,
        scale=scale,
        initial_state=s0_,
        output_final_state=output_final_state,
        reset=reset,
        precision=op_inst.precision,
        two_pass_bf16=op_inst.two_pass_bf16,
        head_pack=op_inst.head_pack,
        head_groups=op_inst.head_groups,
        return_residuals=False,
        interpret=op_inst.interpret,
    )
    return o, s_final

  def _with_reset_fwd(q_, k_, v_, alpha_, beta_, gk_, s0_):
    o, s_final, a_ab_inv, merged_out, s_in = (
        pallas_mosaic_tpu_kernel.rwkv7_pallas_fwd(
            q_,
            k_,
            v_,
            alpha_,
            beta_,
            gk_,
            chunk_size=chunk_size,
            scale=scale,
            initial_state=s0_,
            output_final_state=output_final_state,
            reset=reset,
            precision=op_inst.precision,
            two_pass_bf16=op_inst.two_pass_bf16,
            head_pack=op_inst.head_pack,
            head_groups=op_inst.head_groups,
            return_residuals=True,
            interpret=op_inst.interpret,
        )
    )
    if residual_checkpoint_name is not None:
      o = ad_checkpoint.checkpoint_name(o, name=residual_checkpoint_name)
      s_final = _tag_array(s_final, residual_checkpoint_name)
      a_ab_inv = ad_checkpoint.checkpoint_name(
          a_ab_inv, name=residual_checkpoint_name
      )
      merged_out = ad_checkpoint.checkpoint_name(
          merged_out, name=residual_checkpoint_name
      )
      s_in = ad_checkpoint.checkpoint_name(s_in, name=residual_checkpoint_name)
    return (o, s_final), (
        q_,
        k_,
        v_,
        alpha_,
        beta_,
        gk_,
        s0_,
        a_ab_inv,
        merged_out,
        s_in,
    )

  def _with_reset_bwd(res, dout):
    q_, k_, v_, alpha_, beta_, gk_, s0_, a_ab_inv, merged_out, s_in = res
    do, ds_final = dout
    dq, dk, dv, da, db, dgk, ds0 = (
        pallas_mosaic_tpu_bwd_kernel.rwkv7_pallas_bwd(
            q_,
            k_,
            v_,
            alpha_,
            beta_,
            gk_,
            do,
            chunk_size=chunk_size,
            scale=scale,
            initial_state=s0_,
            reset=reset,
            a_ab_inv=a_ab_inv,
            merged_out=merged_out,
            s_in=s_in,
            d_final_state=ds_final,
            precision=op_inst.precision,
            two_pass_bf16=op_inst.two_pass_bf16,
            head_pack=op_inst.head_pack,
            head_groups=op_inst.head_groups,
            interpret=op_inst.interpret,
        )
    )
    return dq, dk, dv, da, db, dgk, ds0

  _with_reset.defvjp(
      _with_reset_fwd,
      _with_reset_bwd,
      optimize_remat=residual_checkpoint_name is None,
  )
  return _with_reset(q, k, v, alpha, beta, gk, initial_state)


@dataclasses.dataclass(frozen=True, kw_only=True)
class PallasMosaicTpuRwkv7Vjp(base.Rwkv7Vjp[Config]):
  """Analytical Pallas TPU VJP operator for RWKV-7.

  Attributes:
    precision: Execution precision or string name (`"highest"`, `"high"`,
      `"mixed"`, `"default"`).
    two_pass_bf16: Whether to enable 2-pass bfloat16 refinement.
    head_pack: Lane head-packing factor (`1` or `2`).
    head_groups: Number of head groups unrolled per grid step.
    interpret: Whether to run in CPU interpret mode.
  """

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False
  precision: str | jax.lax.Precision | None = None
  two_pass_bf16: bool | None = None
  head_pack: int | None = None
  head_groups: int | None = None
  interpret: bool | None = None

  @override
  def _fwd(
      self,
      residuals: base.Residuals,
      out: base.Output | Float[Array, "B T H V"],
      dout: base.Output | Float[Array, "B T H V"],
      q: Float[Array, "B T H K"],
      k: Float[Array, "B T H K"],
      v: Float[Array, "B T H V"],
      alpha: Float[Array, "B T H K"],
      beta: Float[Array, "B T H K"],
      gk: Float[Array, "B T H K"],
      *,
      chunk_size: int = 64,
      scale: float | None = None,
      initial_state: Float[Array, "B H K V"] | None = None,
      output_final_state: bool = False,
      segment_ids: Int[Array, "B T"] | None = None,
      residual_checkpoint_name: str | None = None,
      context_parallel_metadata: cp_utils.ContextParallelMetadata | None = None,
      return_residuals: bool = False,
      config: Config | None = None,
  ) -> tuple[dict[str, Any], None]:
    del out, residual_checkpoint_name, return_residuals
    if context_parallel_metadata is not None:
      raise NotImplementedError(
          "Invoke PallasMosaicTpuRwkv7.__call__ for context-parallel VJP."
      )
    if isinstance(dout, tuple):
      grad_out, grad_final_state = dout
    else:
      grad_out, grad_final_state = dout, None
    if not output_final_state:
      grad_final_state = None

    a_ab_inv = None
    merged_out = None
    s_in = None
    if isinstance(residuals, tuple) and len(residuals) == 3:
      a_ab_inv, merged_out, s_in = residuals

    if config is not None:
      resolved_chunk_size = config.chunk_size
    elif a_ab_inv is not None and a_ab_inv.ndim >= 4:
      _, _, _, inv_chunk_len, *_ = a_ab_inv.shape
      resolved_chunk_size = int(inv_chunk_len)
    else:
      resolved_chunk_size = chunk_size

    if segment_ids is not None:
      reset, pad, _ = cp_utils.cp_canonicalize_segment_ids(
          segment_ids, has_initial_state=initial_state is not None
      )
      q, k, v, alpha, beta, gk = cp_utils.mask_padding_inputs(
          q, k, v, alpha, beta, gk, pad
      )
      grad_out = jnp.where(
          (~pad)[:, :, None, None], grad_out, jnp.zeros_like(grad_out)
      )
    else:
      reset = None
      pad = None

    dq, dk, dv, dalpha, dbeta, dgk, d_s0 = (
        pallas_mosaic_tpu_bwd_kernel.rwkv7_pallas_bwd(
            q,
            k,
            v,
            alpha,
            beta,
            gk,
            grad_out,
            chunk_size=resolved_chunk_size,
            scale=scale,
            initial_state=initial_state,
            reset=reset,
            a_ab_inv=a_ab_inv,
            merged_out=merged_out,
            s_in=s_in,
            d_final_state=grad_final_state,
            precision=self.precision,
            two_pass_bf16=self.two_pass_bf16,
            head_pack=self.head_pack,
            head_groups=self.head_groups,
            interpret=self.interpret,
        )
    )
    if pad is not None:
      dq, dk, dv, dalpha, dbeta, dgk = cp_utils.mask_padding_inputs(
          dq, dk, dv, dalpha, dbeta, dgk, pad
      )
    grads: dict[str, Any] = {
        "q": dq,
        "k": dk,
        "v": dv,
        "alpha": dalpha,
        "beta": dbeta,
        "gk": dgk,
    }
    if initial_state is not None:
      grads["initial_state"] = d_s0
    return grads, None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    chunk_size = ba.arguments.get("chunk_size", 64)
    _validate_tpu_chunk_size(chunk_size)
    return Config(chunk_size=chunk_size)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "tpu" and pltpu.get_tpu_info().generation >= 5


@dataclasses.dataclass(frozen=True, kw_only=True)
class PallasMosaicTpuRwkv7(base.Rwkv7[Config]):
  """Tokamax operator wrapper for RWKV-7 Pallas TPU kernel.

  Attributes:
    precision: Execution precision or string name (`"highest"`, `"high"`,
      `"mixed"`, `"default"`).
    two_pass_bf16: Whether to enable 2-pass bfloat16 refinement.
    head_pack: Lane head-packing factor (`1` or `2`).
    head_groups: Number of head groups unrolled per grid step.
    interpret: Whether to run in CPU interpret mode.
  """

  config_cls: ClassVar[type[Config]] = Config
  precision: str | jax.lax.Precision | None = None
  two_pass_bf16: bool | None = None
  head_pack: int | None = None
  head_groups: int | None = None
  interpret: bool | None = None

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(
          self,
          "vjp",
          PallasMosaicTpuRwkv7Vjp(
              config=self.config,
              precision=self.precision,
              two_pass_bf16=self.two_pass_bf16,
              head_pack=self.head_pack,
              head_groups=self.head_groups,
              interpret=self.interpret,
              bypass_device_check=self.bypass_device_check,
          ),
      )

  @override
  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    cp_meta = kwargs.get("context_parallel_metadata")
    if cp_meta is not None and not kwargs.get("return_residuals", False):
      if not self.supports_symbolic_shapes and shape.contains_symbolic_shape(
          (args, kwargs)
      ):
        raise NotImplementedError("This op does not support symbolic shapes.")
      ba = self.bind(*args, **kwargs)
      if not (self.bypass_device_check or op.config_lib.cross_compile.value):
        devices = op.infer_devices(ba) or {op.backend.get_default_device()}
        for device in devices:
          if not self.supported_on(device):
            raise NotImplementedError(f"Not supported on {device.device_kind}.")
      args_dict = ba.arguments
      resolved_chunk_size = ba.default_config.chunk_size
      return cp_utils.apply_context_parallel(
          lambda q_, k_, v_, a_, b_, gk_, **kw: _call_pallas_local(
              self, q_, k_, v_, a_, b_, gk_, **kw
          ),
          args_dict["q"],
          args_dict["k"],
          args_dict["v"],
          args_dict["alpha"],
          args_dict["beta"],
          args_dict["gk"],
          cp_metadata=cp_meta,
          initial_state=args_dict["initial_state"],
          output_final_state=args_dict["output_final_state"],
          segment_ids=args_dict["segment_ids"],
          chunk_size=resolved_chunk_size,
          scale=args_dict["scale"],
          residual_checkpoint_name=args_dict["residual_checkpoint_name"],
      )
    if (
        self.vjp is not None
        and kwargs.get("residual_checkpoint_name") is not None
        and not kwargs.get("return_residuals", False)
    ):
      return base.call_with_remat_vjp(self, *args, **kwargs)
    return super().__call__(*args, **kwargs)

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      q: Float[Array, "B T H K"],
      k: Float[Array, "B T H K"],
      v: Float[Array, "B T H V"],
      alpha: Float[Array, "B T H K"],
      beta: Float[Array, "B T H K"],
      gk: Float[Array, "B T H K"],
      *,
      chunk_size: int = 64,
      scale: float | None = None,
      initial_state: Float[Array, "B H K V"] | None = None,
      output_final_state: bool = False,
      segment_ids: Int[Array, "B T"] | None = None,
      residual_checkpoint_name: str | None = None,
      context_parallel_metadata: cp_utils.ContextParallelMetadata | None = None,
      return_residuals: bool = False,
      config: Config | None = None,
  ) -> tuple[base.Output, base.Residuals]:
    if context_parallel_metadata is not None:
      if return_residuals:
        raise NotImplementedError(
            "Context parallelism with return_residuals=True is not supported."
        )
      raise NotImplementedError(
          "Invoke PallasMosaicTpuRwkv7.__call__ for context-parallel execution."
      )
    resolved_chunk_size = (
        config.chunk_size if config is not None else chunk_size
    )
    if segment_ids is not None:
      reset, pad, _ = cp_utils.cp_canonicalize_segment_ids(
          segment_ids, has_initial_state=initial_state is not None
      )
      q, k, v, alpha, beta, gk = cp_utils.mask_padding_inputs(
          q, k, v, alpha, beta, gk, pad
      )
    else:
      reset = None

    if return_residuals:
      out, final_state, a_ab_inv, merged_out, s_in = (
          pallas_mosaic_tpu_kernel.rwkv7_pallas_fwd(
              q,
              k,
              v,
              alpha,
              beta,
              gk,
              chunk_size=resolved_chunk_size,
              scale=scale,
              initial_state=initial_state,
              output_final_state=output_final_state,
              reset=reset,
              precision=self.precision,
              two_pass_bf16=self.two_pass_bf16,
              head_pack=self.head_pack,
              head_groups=self.head_groups,
              return_residuals=True,
              interpret=self.interpret,
          )
      )
      if residual_checkpoint_name is not None:
        out = ad_checkpoint.checkpoint_name(out, name=residual_checkpoint_name)
        final_state = _tag_array(final_state, residual_checkpoint_name)
        a_ab_inv = ad_checkpoint.checkpoint_name(
            a_ab_inv, name=residual_checkpoint_name
        )
        merged_out = ad_checkpoint.checkpoint_name(
            merged_out, name=residual_checkpoint_name
        )
        s_in = ad_checkpoint.checkpoint_name(
            s_in, name=residual_checkpoint_name
        )
      return (out, final_state), (a_ab_inv, merged_out, s_in)

    out, final_state = pallas_mosaic_tpu_kernel.rwkv7_pallas_fwd(
        q,
        k,
        v,
        alpha,
        beta,
        gk,
        chunk_size=resolved_chunk_size,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        reset=reset,
        precision=self.precision,
        two_pass_bf16=self.two_pass_bf16,
        head_pack=self.head_pack,
        head_groups=self.head_groups,
        return_residuals=False,
        interpret=self.interpret,
    )
    if residual_checkpoint_name is not None:
      out = ad_checkpoint.checkpoint_name(out, name=residual_checkpoint_name)
      final_state = _tag_array(final_state, residual_checkpoint_name)
    return (out, final_state), None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    chunk_size = ba.arguments.get("chunk_size", 64)
    _validate_tpu_chunk_size(chunk_size)
    return Config(chunk_size=chunk_size)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "tpu" and pltpu.get_tpu_info().generation >= 5
