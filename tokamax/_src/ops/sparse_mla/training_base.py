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

import dataclasses
from typing import Any, ClassVar, NotRequired, TypedDict, override

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src.ops import op
from tokamax._src.ops.sparse_mla import training_reference

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
type TrainingResiduals = tuple[Float[Array, "B T H"], Float[Array, "B T H"]]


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
    b, t, h, d_q = q.shape
    s, d_nope = k_nope.shape[1], k_nope.shape[2]
    k = topk_indices.shape[2]
    if b <= 0 or t <= 0 or h <= 0 or s <= 0 or k <= 0:
      raise ValueError(
          f"Expected positive (B, T, H, S, K), got {(b, t, h, s, k)}."
      )
    if k_rope is None:
      if q_rope is not None:
        raise ValueError("q_rope requires k_rope to be provided.")
      raise NotImplementedError("k_rope=None (d_rope=0) is not yet supported.")
    d_rope = k_rope.shape[2]
    if d_nope <= 0 or d_rope <= 0:
      raise ValueError(
          f"Expected positive (d_nope, d_rope), got {(d_nope, d_rope)}."
      )
    if k_nope.dtype != q.dtype or k_rope.dtype != q.dtype:
      raise ValueError(
          f"q ({q.dtype}), k_nope ({k_nope.dtype}), and k_rope ({k_rope.dtype})"
          " must have matching dtypes."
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
    if q_chunk_size is not None:
      if q_chunk_size <= 0 or t % q_chunk_size != 0:
        raise ValueError(
            f"q_chunk_size ({q_chunk_size}) must be positive and divide T"
            f" ({t})."
        )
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
    del topk_is_sorted, return_residuals, config
    return training_reference.sparse_mla_training_reference(
        q,
        k_nope,
        topk_indices,
        q_rope=q_rope,
        k_rope=k_rope,
        attention_sinks=attention_sinks,
        sm_scale=sm_scale,
        q_chunk_size=q_chunk_size,
    )


class SparseMlaTrainingGrads(TypedDict):
  """Gradients returned by `SparseMlaTrainingVjp`."""

  q: Float[Array, "B T H D_q"]
  k_nope: Float[Array, "B S D_nope"]
  topk_indices: Any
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
    if k_rope is None:
      raise NotImplementedError("k_rope=None (d_rope=0) is not yet supported.")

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
        "k_rope": dkr,
        "topk_indices": jnp.zeros(topk_indices.shape, jax.dtypes.float0),
    }
    if q_rope is not None:
      grads["q_rope"] = dqr
    if attention_sinks is not None:
      grads["attention_sinks"] = dsinks
    return grads, None
