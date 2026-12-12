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
"""Flash Attention Pallas-Mosaic-GPU VJP implementation."""

# pylint: disable=invalid-name

import dataclasses
import functools
import math
from typing import Any, ClassVar, cast, override

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import gpu_utils
from tokamax._src import jaxtyping
from tokamax._src import precision as precision_lib
from tokamax._src.ops import op
from tokamax._src.ops.attention import base
from tokamax._src.ops.attention import pallas_mosaic_gpu_common as common
from tokamax._src.ops.attention import pallas_mosaic_gpu_vjp_common as vjp_common
from tokamax._src.ops.attention import pallas_mosaic_gpu_vjp_kernel_sm100 as sm100
from tokamax._src.ops.attention import pallas_mosaic_gpu_vjp_kernel_sm80 as sm80
from tokamax._src.ops.attention import pallas_mosaic_gpu_vjp_kernel_sm90 as sm90

CanonicalPrecision = base.CanonicalPrecision
Config = vjp_common.Config
Mask = base.Mask
PagingInfo = base.PagingInfo
Residuals = base.Residuals


def _broadcast_to_rank(x, rank):
  return None if x is None else jax.lax.broadcast_to_rank(x, rank)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class PallasMosaicGpuFlashAttentionVjp(
    base.DotProductAttentionVjp[Config, None]
):
  """Pallas-Mosaic-GPU FlashAttention VJP implementation.

  Attributes:
    dbias_intermediate_dtype: Optional dtype for intermediate `dS` when
      accumulating `dbias`.
    max_workspace_bytes: Maximum HBM bytes allowed for the SM100 `cached_ds` dS
      buffer across explicit leading batch dims of a single call (an outer
      `jax.vmap` replicates the workspace per mapped element).
  """

  config_cls: ClassVar[Any] = Config | sm100.Config
  supports_symbolic_shapes: ClassVar[bool] = False
  dbias_intermediate_dtype: jax.typing.DTypeLike | None = None
  max_workspace_bytes: int = sm100.DEFAULT_MAX_WORKSPACE_BYTES

  def __post_init__(self):
    if (
        isinstance(self.max_workspace_bytes, bool)
        or not isinstance(self.max_workspace_bytes, int)
        or self.max_workspace_bytes <= 0
    ):
      raise ValueError(
          "`max_workspace_bytes` must be a positive int, got"
          f" {self.max_workspace_bytes!r}."
      )

  @jaxtyping.jaxtyped
  @override
  def _fwd(
      self,
      residuals: Residuals,
      out: Float[Array, "*B T H d"],
      dout: Float[Array, "*B T H d"],
      q: Float[Array, "*B T H D"],
      k: Float[Array, "*B t h D"],
      v: Float[Array, "*B t h d"],
      *,
      precision: tuple[CanonicalPrecision, CanonicalPrecision],
      logits_dtype: jnp.dtype,
      logits_scale: float,
      bias: Float[Array, "*#B #H #T #t"] | None,
      logits_soft_cap: float | None,
      mask: base.Mask,
      dropout_mask: Bool[Array, "*#B #H #T #t"] | None,
      dropout_rate: float,
      paging_info: PagingInfo | None,
      q_indices: Int[Array, "*#B #H T"] | None,
      k_indices: Int[Array, "*#B #h t"] | None,
      normalize_output: bool,
      return_residuals: bool,
      config: Config | sm100.Config,
  ) -> tuple[base.DotProductAttentionGrads, None]:
    del dropout_rate

    if not gpu_utils.has_mosaic_gpu_support():
      raise NotImplementedError("Mosaic GPU not supported on this platform.")

    if not (gpu_utils.is_sm80() or gpu_utils.is_sm90() or gpu_utils.is_sm100()):
      raise NotImplementedError(
          "Mosaic GPU backend only supported for sm80, sm90 and sm100 GPUs."
      )

    if gpu_utils.is_sm100() and not isinstance(config, sm100.Config):
      raise ValueError(f"Unexpected config: {config=}")

    if gpu_utils.is_sm90() and not isinstance(config, sm90.Config):
      raise NotImplementedError("SM90 config required for sm90 GPUs.")

    if gpu_utils.is_sm80() and not isinstance(config, sm80.Config):
      raise NotImplementedError("SM80 config required for sm80 GPUs.")

    if paging_info is not None:
      raise NotImplementedError("Paged attention not supported.")

    if not normalize_output:
      raise NotImplementedError("`normalize_output=False` not supported.")

    if logits_dtype != jnp.float32:
      raise NotImplementedError("`logits_dtype` must be float32.")

    if dropout_mask is not None:
      raise NotImplementedError("dropout is not supported.")

    if return_residuals:
      raise NotImplementedError("`return_residuals` not supported.")

    orig_seq_len_k = k.shape[-3]
    q_start = q_end = None
    if gpu_utils.is_sm80():
      mask, q_start, q_end = common.extract_q_range(
          mask, q.ndim, q_indices, k_indices
      )
    max_kv_window = sm100.static_kv_window(mask, q_indices, k_indices)
    mask, is_causal, k_start, k_end = common.decompose_mask(
        mask, q, k, q_indices, k_indices
    )
    block_kv_dkv = config.block_kv_dkv
    if not isinstance(config, sm100.Config):
      block_kv_dkv *= config.compute_wgs
    if orig_seq_len_k % math.lcm(config.block_kv_dq, block_kv_dkv) != 0:
      if k_end is None:
        k_end = jnp.full([1] * (q.ndim - 1), orig_seq_len_k, jnp.int32)
      else:
        k_end = jnp.minimum(k_end, orig_seq_len_k)

    def cast(x, precision):
      msg = lambda dt: f"Only {dt} supported for {precision=}, got {x.dtype=}"
      if precision == jax.lax.DotAlgorithmPreset.DEFAULT:
        if x.dtype not in (jnp.float16, jnp.bfloat16):
          raise NotImplementedError(msg("f16 and bf16"))
        return x
      if x.dtype not in precision.supported_lhs_types:
        raise NotImplementedError(msg(precision.supported_lhs_types))
      if precision == jax.lax.DotAlgorithmPreset.BF16_BF16_F32:
        return common.safe_downcast(x, jnp.bfloat16)
      if precision == jax.lax.DotAlgorithmPreset.F16_F16_F32:
        return common.safe_downcast(x, jnp.float16)
      raise NotImplementedError(f"Unsupported {precision=}")

    q_k_dot_precision, weights_v_dot_precision = precision
    q_k_dot_precision = precision_lib.to_dot_algorithm_preset(
        q.dtype, k.dtype, q_k_dot_precision
    )
    weights_v_dot_precision = precision_lib.to_dot_algorithm_preset(
        v.dtype, v.dtype, weights_v_dot_precision
    )
    # TODO: Avoid silently downcasting types.
    orig_q_dtype, orig_k_dtype, orig_v_dtype = q.dtype, k.dtype, v.dtype
    q = cast(q, q_k_dot_precision)
    k = cast(k, q_k_dot_precision)
    v = cast(v, weights_v_dot_precision)
    dout = cast(dout, weights_v_dot_precision)

    orig_bias_shape = None if bias is None else bias.shape
    bias = _broadcast_to_rank(bias, q.ndim)
    mask = _broadcast_to_rank(mask, q.ndim)
    k_start = _broadcast_to_rank(k_start, q.ndim - 1)
    k_end = _broadcast_to_rank(k_end, q.ndim - 1)
    q_start = _broadcast_to_rank(q_start, q.ndim - 1)
    q_end = _broadcast_to_rank(q_end, q.ndim - 1)

    dbias_intermediate_dtype = self.dbias_intermediate_dtype
    kwargs = dict(
        is_causal=is_causal,
        logits_scale=logits_scale,
        logits_soft_cap=logits_soft_cap,
        ds_dtype=vjp_common.get_ds_dtype(q, k, bias, dbias_intermediate_dtype),
        config=config,
    )

    if isinstance(config, sm100.Config):
      kernel_fn = sm100.flash_attention_vjp_kernel
      kwargs["batch_size"] = max(math.prod(q.shape[:-3]), 1)
      kwargs["max_workspace_bytes"] = self.max_workspace_bytes
      kwargs["max_kv_window"] = max_kv_window
    elif gpu_utils.is_sm80():
      kernel_fn = sm80.flash_attention_vjp_kernel
    else:
      kernel_fn = sm90.flash_attention_vjp_kernel

    f = base.vmap_batch_dims(functools.partial(kernel_fn, **kwargs))
    if gpu_utils.is_sm80():
      dq, dk, dv, ds = f(
          q, k, v, residuals, out, dout, bias, mask, k_start, k_end, q_start, q_end  # pyrefly: ignore[bad-argument-type]
      )
    else:
      dq, dk, dv, ds = f(
          q, k, v, residuals, out, dout, bias, mask, k_start, k_end
      )

    dbias = None
    if bias is not None:
      assert ds is not None
      broadcast_bias_axes = [i for i, d in enumerate(bias.shape) if d == 1]
      dbias = jnp.sum(ds, axis=broadcast_bias_axes).astype(bias.dtype)
      dbias = dbias.reshape(orig_bias_shape)

    dq = dq.astype(orig_q_dtype)
    dk = dk.astype(orig_k_dtype)
    dv = dv.astype(orig_v_dtype)
    return base.DotProductAttentionGrads(q=dq, k=dk, v=dv, bias=dbias), None

  @property
  @override
  def _use_on_disk_autotuning_cache(self) -> bool:
    return self.max_workspace_bytes == sm100.DEFAULT_MAX_WORKSPACE_BYTES

  @override
  def _get_heuristics_config(
      self, ba: op.BoundArguments
  ) -> Config | sm100.Config:
    if gpu_utils.is_sm100():
      return sm100.get_heuristics_config(
          ba, max_workspace_bytes=self.max_workspace_bytes
      )
    if gpu_utils.is_sm80():
      return sm80.get_heuristics_config(ba)
    return sm90.get_heuristics_config(ba)

  @override
  def _get_autotuning_configs(
      self, ba: op.BoundArguments
  ) -> set[Config | sm100.Config]:
    if gpu_utils.is_sm100():
      return sm100.get_autotuning_configs(  # pyrefly: ignore[bad-return]
          ba, max_workspace_bytes=self.max_workspace_bytes
      )
    if gpu_utils.is_sm80():
      return sm80.get_autotuning_configs(ba)
    return sm90.get_autotuning_configs(ba)

  @override
  def supported_on(self, device: jax.Device) -> bool:
    return gpu_utils.has_mosaic_gpu_support(device) and (
        gpu_utils.is_sm80(device)
        or gpu_utils.is_sm90(device)
        or gpu_utils.is_sm100(device)
    )
