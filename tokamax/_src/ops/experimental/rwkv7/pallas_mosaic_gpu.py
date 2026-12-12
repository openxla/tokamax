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
"""Tokamax operator wrapper for RWKV-7 Pallas Mosaic GPU (Hopper SM90)."""

# Dimensions.
#   B      batch size
#   T      sequence length (nt * tt)
#   H      number of attention heads
#   K      key head dimension (64)
#   V      value head dimension (64)
#   tt     sequence chunk tile extent (chunk_size = 64)
#   nt     grid extent over T: nt = T // tt

import dataclasses
from typing import Any, ClassVar

import jax
from jax import ad_checkpoint
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import pydantic
from tokamax._src import gpu_utils
from tokamax._src import jaxtyping
from tokamax._src import shape
from tokamax._src.ops import op
from tokamax._src.ops.experimental.rwkv7 import base
from tokamax._src.ops.experimental.rwkv7 import cp_utils
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_gpu_bwd_kernel_sm90
from tokamax._src.ops.experimental.rwkv7 import pallas_mosaic_gpu_kernel_sm90
from typing_extensions import override


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Config:
  """Execution configuration for Hopper SM90 Mosaic GPU RWKV-7.

  Attributes:
    chunk_size: Sequence tile size (must equal `CHUNK_LEN = 64`).
    approx_math: Whether to enable approximate math in Mosaic GPU lowering.
  """

  chunk_size: pydantic.PositiveInt = pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN
  approx_math: bool = False

  def __post_init__(self):
    if self.chunk_size != pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN:
      raise ValueError(
          "SM90 RWKV-7 requires"
          f" chunk_size={pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN}, got"
          f" {self.chunk_size}."
      )


def _call_mgpu_local(
    op_inst: "PallasMosaicGpuRwkv7",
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
    approx_math: bool = False,
) -> base.Output:
  """Single-rank Mosaic GPU call supporting custom VJP with precomputed `reset`."""
  if reset is None:
    cur_approx = (
        op_inst.config.approx_math if op_inst.config is not None else False
    )
    target_op = (
        op_inst
        if cur_approx == approx_math
        else PallasMosaicGpuRwkv7(
            config=Config(chunk_size=chunk_size, approx_math=approx_math),
            bypass_device_check=op_inst.bypass_device_check,
        )
    )
    return target_op(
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
    return pallas_mosaic_gpu_kernel_sm90.rwkv7_mgpu_fwd(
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
        approx_math=approx_math,
        return_residuals=False,
    )

  def _with_reset_fwd(q_, k_, v_, alpha_, beta_, gk_, s0_):
    o, s_final, res = pallas_mosaic_gpu_kernel_sm90.rwkv7_mgpu_fwd(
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
        approx_math=approx_math,
        return_residuals=True,
    )
    if residual_checkpoint_name is not None:
      o = ad_checkpoint.checkpoint_name(o, name=residual_checkpoint_name)
      s_final = ad_checkpoint.checkpoint_name(
          s_final, name=residual_checkpoint_name
      )
      res = ad_checkpoint.checkpoint_name(res, name=residual_checkpoint_name)
    return (o, s_final), (q_, k_, v_, alpha_, beta_, gk_, s0_, res)

  def _with_reset_bwd(saved, dout):
    q_, k_, v_, alpha_, beta_, gk_, s0_, res = saved
    do, ds_final = dout
    return pallas_mosaic_gpu_bwd_kernel_sm90.rwkv7_mgpu_bwd(
        q_,
        k_,
        v_,
        alpha_,
        beta_,
        gk_,
        do,
        residuals=res,
        chunk_size=chunk_size,
        scale=scale,
        reset=reset,
        initial_state=s0_,
        d_final_state=ds_final if output_final_state else None,
        approx_math=approx_math,
    )

  _with_reset.defvjp(
      _with_reset_fwd,
      _with_reset_bwd,
      optimize_remat=residual_checkpoint_name is None,
  )
  return _with_reset(q, k, v, alpha, beta, gk, initial_state)


@dataclasses.dataclass(frozen=True, kw_only=True)
class PallasMosaicGpuRwkv7Vjp(base.Rwkv7Vjp[Config]):
  """Analytical Hopper SM90 Mosaic GPU VJP operator for RWKV-7."""

  config_cls: ClassVar[type[Config]] = Config
  supports_symbolic_shapes: ClassVar[bool] = False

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
      chunk_size: int = pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN,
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
          "Invoke PallasMosaicGpuRwkv7.__call__ for context-parallel VJP."
      )
    if residuals is None:
      raise ValueError("Forward residuals are required for SM90 RWKV-7 VJP.")
    if chunk_size != pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN:
      raise NotImplementedError(
          "SM90 RWKV-7 requires"
          f" chunk_size={pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN}, got"
          f" {chunk_size}."
      )
    resolved_chunk_size = (
        config.chunk_size if config is not None else chunk_size
    )
    approx_math = config.approx_math if config is not None else False
    if isinstance(dout, tuple):
      grad_out, grad_final_state = dout
    else:
      grad_out, grad_final_state = dout, None
    if not output_final_state:
      grad_final_state = None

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
        pallas_mosaic_gpu_bwd_kernel_sm90.rwkv7_mgpu_bwd(
            q,
            k,
            v,
            alpha,
            beta,
            gk,
            grad_out,
            residuals=residuals,
            chunk_size=resolved_chunk_size,
            scale=scale,
            reset=reset,
            initial_state=initial_state,
            d_final_state=grad_final_state,
            approx_math=approx_math,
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
    chunk_size = ba.arguments.get(
        "chunk_size", pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN
    )
    if chunk_size != pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN:
      raise NotImplementedError(
          "SM90 RWKV-7 requires"
          f" chunk_size={pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN}, got"
          f" {chunk_size}."
      )
    return Config(chunk_size=chunk_size)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return gpu_utils.is_sm90(device)


@dataclasses.dataclass(frozen=True, kw_only=True)
class PallasMosaicGpuRwkv7(base.Rwkv7[Config]):
  """Tokamax operator wrapper for Hopper SM90 Mosaic GPU RWKV-7."""

  config_cls: ClassVar[type[Config]] = Config

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(
          self,
          "vjp",
          PallasMosaicGpuRwkv7Vjp(
              config=self.config,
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
      if not (
          self.bypass_device_check
          or op.is_bypass_device_check_enabled()
          or op.config_lib.cross_compile.value
      ):
        devices = op.infer_devices(ba) or {op.backend.get_default_device()}
        for device in devices:
          if not self.supported_on(device):
            raise NotImplementedError(f"Not supported on {device.device_kind}.")
      config = ba.default_config
      args_dict = ba.arguments
      pallas_mosaic_gpu_kernel_sm90.validate_inputs(
          args_dict["q"],
          args_dict["k"],
          args_dict["v"],
          args_dict["alpha"],
          args_dict["beta"],
          args_dict["gk"],
          chunk_size=args_dict["chunk_size"],
          initial_state=args_dict["initial_state"],
          check_seq_len_divisible=(cp_meta.cp_mode == "seq"),
      )
      return cp_utils.apply_context_parallel(
          lambda q_, k_, v_, a_, b_, gk_, **kw: _call_mgpu_local(
              self,
              q_,
              k_,
              v_,
              a_,
              b_,
              gk_,
              approx_math=config.approx_math,
              **kw,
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
          chunk_size=config.chunk_size,
          scale=args_dict["scale"],
          residual_checkpoint_name=args_dict["residual_checkpoint_name"],
      )
    if (
        kwargs.get("residual_checkpoint_name") is not None
        and not kwargs.get("return_residuals", False)
        and self.vjp is not None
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
      chunk_size: int = pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN,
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
      raise NotImplementedError(
          "Invoke PallasMosaicGpuRwkv7.__call__ for context-parallel execution."
      )
    if chunk_size != pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN:
      raise NotImplementedError(
          "SM90 RWKV-7 requires"
          f" chunk_size={pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN}, got"
          f" {chunk_size}."
      )
    resolved_chunk_size = (
        config.chunk_size if config is not None else chunk_size
    )
    approx_math = config.approx_math if config is not None else False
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
      out, final_state, residuals = (
          pallas_mosaic_gpu_kernel_sm90.rwkv7_mgpu_fwd(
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
              approx_math=approx_math,
              return_residuals=True,
          )
      )
      if residual_checkpoint_name is not None:
        out = ad_checkpoint.checkpoint_name(out, name=residual_checkpoint_name)
        final_state = ad_checkpoint.checkpoint_name(
            final_state, name=residual_checkpoint_name
        )
        residuals = ad_checkpoint.checkpoint_name(
            residuals, name=residual_checkpoint_name
        )
      return (out, final_state), residuals

    out, final_state = pallas_mosaic_gpu_kernel_sm90.rwkv7_mgpu_fwd(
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
        approx_math=approx_math,
        return_residuals=False,
    )
    if residual_checkpoint_name is not None:
      out = ad_checkpoint.checkpoint_name(out, name=residual_checkpoint_name)
      final_state = ad_checkpoint.checkpoint_name(
          final_state, name=residual_checkpoint_name
      )
    return (out, final_state), None

  @override
  def _get_heuristics_config(self, ba: op.BoundArguments) -> Config:
    chunk_size = ba.arguments.get(
        "chunk_size", pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN
    )
    if chunk_size != pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN:
      raise NotImplementedError(
          "SM90 RWKV-7 requires"
          f" chunk_size={pallas_mosaic_gpu_kernel_sm90.CHUNK_LEN}, got"
          f" {chunk_size}."
      )
    return Config(chunk_size=chunk_size)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return gpu_utils.is_sm90(device)
