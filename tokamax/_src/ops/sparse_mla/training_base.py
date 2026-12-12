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
"""Base op for unpaged differentiable training SparseMLA."""

import contextlib
import dataclasses
from typing import Any, ClassVar, Literal, NotRequired, TypedDict, overload, override

import jax
from jax.extend import backend
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src import config as config_lib
from tokamax._src import jaxtyping
from tokamax._src import shape
from tokamax._src import utils
from tokamax._src.ops import fuser_adapter
from tokamax._src.ops import op
from tokamax._src.ops.sparse_mla import training_reference

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
type TrainingResiduals = tuple[Float[Array, "B T H"], Float[Array, "B T H"]]


def _validate_bind_args(
    q: Array | AbstractArray,
    k_nope: Array | AbstractArray,
    topk_indices: Array | AbstractArray,
    q_rope: Array | AbstractArray | None,
    k_rope: Array | AbstractArray | None,
    q_chunk_size: int | None,
) -> None:
  """Validates shapes and dtypes for `SparseMlaTraining.bind`."""
  b, t, h, d_q = q.shape
  s, d_nope = k_nope.shape[1], k_nope.shape[2]
  k = topk_indices.shape[2]
  if b <= 0 or t <= 0 or h <= 0 or s <= 0 or k <= 0:
    raise ValueError(
        f"Expected positive (B, T, H, S, K), got {(b, t, h, s, k)}."
    )
  if d_nope <= 0:
    raise ValueError(f"Expected positive d_nope, got {d_nope}.")
  if k_nope.dtype != q.dtype:
    raise ValueError(
        f"q ({q.dtype}) and k_nope ({k_nope.dtype}) must have matching dtypes."
    )
  if k_rope is None:
    if q_rope is not None:
      raise ValueError("q_rope requires k_rope to be provided.")
    d_rope = 0
  else:
    d_rope = k_rope.shape[2]
    if d_rope <= 0:
      raise ValueError(f"Expected positive d_rope, got {d_rope}.")
    if k_rope.dtype != q.dtype:
      raise ValueError(
          f"q ({q.dtype}) and k_rope ({k_rope.dtype}) must have matching"
          " dtypes."
      )
  if not jnp.issubdtype(topk_indices.dtype, jnp.integer):
    raise ValueError(
        f"topk_indices must have an integer dtype, got {topk_indices.dtype}."
    )
  if q_rope is None:
    if d_q != d_nope + d_rope:
      raise ValueError(
          f"Expected unified q dim {d_nope + d_rope} (d_nope + d_rope), got"
          f" {d_q}."
      )
  else:
    if d_q != d_nope:
      raise ValueError(
          f"With split q_rope, expected q dim {d_nope} (d_nope), got {d_q}."
      )
    if q_rope.dtype != q.dtype:
      raise ValueError(
          f"q_rope dtype ({q_rope.dtype}) must match q dtype ({q.dtype})."
      )
  if q_chunk_size is not None and (q_chunk_size <= 0 or t % q_chunk_size != 0):
    raise ValueError(
        f"q_chunk_size ({q_chunk_size}) must be positive and divide T ({t})."
    )


@dataclasses.dataclass(frozen=True)
class SparseMlaTraining[C](op.Op[Any, jax.Array, TrainingResiduals, C, Any]):
  """Unpaged training SparseMLA op, differentiable in Q, KV, and sinks."""

  supports_batched_args_capture: ClassVar[bool] = False

  @override
  @jaxtyping.jaxtyped
  def bind(
      self,
      q: Float[Array | AbstractArray, "B T H D_q"],
      k_nope: Float[Array | AbstractArray, "B S D_nope"],
      topk_indices: Int[Array | AbstractArray, "B T K"],
      *,
      q_rope: Float[Array | AbstractArray, "B T H D_rope"] | None = None,
      k_rope: Float[Array | AbstractArray, "B S D_rope"] | None = None,
      attention_sinks: Float[Array | AbstractArray, "H"] | None = None,
      sm_scale: float = 1.0,
      topk_is_sorted: bool = False,
      q_chunk_size: int | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates and binds arguments."""
    _validate_bind_args(q, k_nope, topk_indices, q_rope, k_rope, q_chunk_size)
    return super().bind(
        q=q,
        k_nope=k_nope,
        topk_indices=topk_indices,
        q_rope=q_rope,
        k_rope=k_rope,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        topk_is_sorted=topk_is_sorted,
        q_chunk_size=q_chunk_size,
        return_residuals=return_residuals,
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
      config: C,
  ) -> tuple[jax.Array, TrainingResiduals]:
    del topk_is_sorted, config
    return training_reference.sparse_mla_training_reference(
        q,
        k_nope,
        topk_indices,
        q_rope=q_rope,
        k_rope=k_rope,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        q_chunk_size=q_chunk_size,
        differentiate_lse=return_residuals,
    )

  @overload
  def __call__(
      self,
      *args: Any,
      return_residuals: Literal[False] = ...,  # pyrefly: ignore[bad-function-definition]
      **kwargs: Any,
  ) -> jax.Array:
    ...

  @overload
  def __call__(
      self,
      *args: Any,
      return_residuals: Literal[True],  # pyrefly: ignore[bad-function-definition]
      **kwargs: Any,
  ) -> tuple[jax.Array, TrainingResiduals]:
    ...

  @override
  def __call__(
      self,
      *args: Any,
      return_residuals: bool = False,  # pyrefly: ignore[bad-function-definition]
      **kwargs: Any,
  ) -> jax.Array | tuple[jax.Array, TrainingResiduals]:
    run_with_dlse = getattr(self.vjp, "run_with_dlse", None)
    if (
        not return_residuals
        or run_with_dlse is None
        or fuser_adapter.in_op_fusion_context()
    ):
      return super().__call__(
          *args, return_residuals=return_residuals, **kwargs
      )

    if not self.supports_symbolic_shapes and shape.contains_symbolic_shape(
        (args, kwargs)
    ):
      raise NotImplementedError("This op does not support symbolic shapes.")

    ba = self.bind(*args, return_residuals=True, **kwargs)
    propagate_bypass = (
        self.bypass_device_check or op.is_bypass_device_check_enabled()
    )
    if not (propagate_bypass or config_lib.cross_compile.value):
      for device in op.infer_devices(ba) or {backend.get_default_device()}:
        if not self.supported_on(device):
          raise NotImplementedError(f"Not supported on {device.device_kind}.")

    bypass_ctx = (
        op.bypass_device_check_context
        if propagate_bypass
        else contextlib.nullcontext
    )
    args_flat, args_tree = jax.tree.flatten((ba.args, ba.kwargs))
    is_array = lambda x: isinstance(x, (jax.Array, np.ndarray))
    arrays, other, merge = utils.split_merge(is_array, args_flat)
    checkpoint_name = self.residual_checkpoint_name

    def _run_fwd(*arrs: Any) -> tuple[jax.Array, TrainingResiduals]:
      call_args, call_kwargs = args_tree.unflatten(merge(arrs, other))
      call_kwargs["return_residuals"] = True
      ba_fwd = self.bind(*call_args, **call_kwargs)
      config = ba_fwd.default_config
      # pylint: disable-next=protected-access
      with ba_fwd._tokamax_metadata(config), bypass_ctx():
        return self._fwd(*call_args, config=config, **call_kwargs)

    def _f(*arrs: Any) -> tuple[jax.Array, TrainingResiduals]:
      return _run_fwd(*arrs)

    def _fwd(*arrs: Any):
      out, residuals = _run_fwd(*arrs)
      if checkpoint_name is not None:

        def _tag(x):
          if is_array(x):
            return jax.ad_checkpoint.checkpoint_name(x, name=checkpoint_name)
          return x

        out = jax.tree.map(_tag, out)
        residuals = jax.tree.map(_tag, residuals)
      return (out, residuals), (arrs, out, residuals[0])

    def _bwd(res, cotangents):
      arrs, out, lse = res
      dout, (dlse, _) = cotangents
      call_args, call_kwargs = args_tree.unflatten(merge(arrs, other))
      call_kwargs.pop("return_residuals", None)
      if self.autotuning_cache_miss_fallback is not None:
        fallback_ctx = config_lib.autotuning_cache_miss_fallback(
            self.autotuning_cache_miss_fallback
        )
      else:
        fallback_ctx = contextlib.nullcontext()
      with fallback_ctx, bypass_ctx():
        grads = run_with_dlse(
            lse, out, dout, dlse, *call_args, **call_kwargs
        )
      grads_ba = ba.signature.bind_partial(**grads)
      in_args = ba.signature.bind_partial(*call_args, **call_kwargs).arguments
      for k, v in in_args.items():
        if (dv := grads_ba.arguments.get(k)) is None:
          zeros_like = lambda x: jnp.zeros_like(x) if is_array(x) else x
          grads_ba.arguments[k] = jax.tree.map(zeros_like, v)
        else:
          grads_ba.arguments[k] = jax.tree.map(lambda _, g: g, v, dv)
      dargs = jax.tree.map(lambda _, g: g, call_args, grads_ba.args)
      return list(filter(is_array, jax.tree.leaves((dargs, grads_ba.kwargs))))

    fn = jax.custom_vjp(_f)
    fn.defvjp(_fwd, _bwd, optimize_remat=checkpoint_name is None)
    return fn(*arrays)


class SparseMlaTrainingGrads(TypedDict):
  """Gradients returned by `SparseMlaTrainingVjp`.

  Attributes:
    q: Gradient for unified or latent `q` (`[B, T, H, D_q]`).
    k_nope: Gradient for latent KV `k_nope` (`[B, S, D_nope]`).
    topk_indices: `float0` placeholder matching `topk_indices.shape`.
    q_rope: Optional gradient for split `q_rope` when provided.
    k_rope: Optional gradient for `k_rope` when provided.
    attention_sinks: Optional gradient for `attention_sinks` when provided.
  """

  q: Float[Array, "B T H D_q"]
  k_nope: Float[Array, "B S D_nope"]
  topk_indices: Any  # jax.dtypes.float0 is numpy-backed, not jax.Array.
  q_rope: NotRequired[Float[Array, "B T H D_rope"] | None]
  k_rope: NotRequired[Float[Array, "B S D_rope"] | None]
  attention_sinks: NotRequired[Float[Array, "H"] | None]


@dataclasses.dataclass(frozen=True)
class SparseMlaTrainingVjp[C](
    op.Op[Any, SparseMlaTrainingGrads, None, C, Any]
):
  """Reference XLA VJP for unpaged training SparseMLA."""

  supports_batched_args_capture: ClassVar[bool] = False

  @override
  @jaxtyping.jaxtyped
  def bind(
      self,
      residuals: tuple[
          Float[Array | AbstractArray, "B T H"],
          Float[Array | AbstractArray, "B T H"],
      ],
      out: Float[Array | AbstractArray, "B T H D_nope"],
      dout: Float[Array | AbstractArray, "B T H D_nope"],
      q: Float[Array | AbstractArray, "B T H D_q"],
      k_nope: Float[Array | AbstractArray, "B S D_nope"],
      topk_indices: Int[Array | AbstractArray, "B T K"],
      *,
      q_rope: Float[Array | AbstractArray, "B T H D_rope"] | None = None,
      k_rope: Float[Array | AbstractArray, "B S D_rope"] | None = None,
      attention_sinks: Float[Array | AbstractArray, "H"] | None = None,
      sm_scale: float = 1.0,
      topk_is_sorted: bool = False,
      q_chunk_size: int | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates and binds VJP arguments."""
    _validate_bind_args(q, k_nope, topk_indices, q_rope, k_rope, q_chunk_size)
    return super().bind(
        residuals=residuals,
        out=out,
        dout=dout,
        q=q,
        k_nope=k_nope,
        topk_indices=topk_indices,
        q_rope=q_rope,
        k_rope=k_rope,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        topk_is_sorted=topk_is_sorted,
        q_chunk_size=q_chunk_size,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      residuals: TrainingResiduals,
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
      config: C,
  ) -> tuple[SparseMlaTrainingGrads, None]:
    del residuals, out, topk_is_sorted, config
    if return_residuals:
      raise NotImplementedError("`return_residuals` not supported in VJP.")

    def _run(q_, kn_, kr_, qr_, sinks_):
      res_out, _ = training_reference.sparse_mla_training_reference(
          q_,
          kn_,
          topk_indices,
          q_rope=qr_,
          k_rope=kr_,
          attention_sinks=sinks_,
          sm_scale=sm_scale,
          q_chunk_size=q_chunk_size,
      )
      return res_out

    _, vjp_fn = jax.vjp(_run, q, k_nope, k_rope, q_rope, attention_sinks)
    dq, dkn, dkr, dqr, dsinks = vjp_fn(dout)
    grads: SparseMlaTrainingGrads = {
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
    return grads, None
