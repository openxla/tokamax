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
"""Chunked XLA implementation of linear softmax cross-entropy loss."""

import dataclasses
import math
from typing import Any, ClassVar, Literal, override

import jax
import jax.numpy as jnp
from jaxtyping import Array, Integer, Real  # pylint: disable=g-importing-member,g-multiple-import
from tokamax._src import precision as precision_lib
from tokamax._src.ops import op

type AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
type NumValidRows = Integer[Array, ""] | Integer[Array, "1"] | int | None
type AbstractNumValidRows = (
    Integer[Array | AbstractArray, ""]
    | Integer[Array | AbstractArray, "1"]
    | int
    | None
)
CanonicalPrecision = precision_lib.CanonicalPrecision
DEFAULT_PRECISION: CanonicalPrecision = (
    jax.lax.Precision.DEFAULT,
    jax.lax.Precision.DEFAULT,
)

# Residuals are (LSE,).
type Residuals = tuple[Real[Array, "B"],]
type AbstractResiduals = tuple[Real[Array | AbstractArray, "B"],]

_DEFAULT_B_BLOCK_SIZE = 1024
_DEFAULT_V_BLOCK_SIZE = 2048


def _chunk_dim(dim: int, block_size: int) -> tuple[int, int]:
  chunk = min(dim, block_size) or 1
  return chunk, -dim % chunk


def _chunk_batch(arr: jax.Array, b_pad: int, b_chunk: int) -> jax.Array:
  pad_width = ((0, b_pad),) + ((0, 0),) * (arr.ndim - 1)
  return jnp.pad(arr, pad_width).reshape(-1, b_chunk, *arr.shape[1:])


def _validate_and_clamp_num_valid_rows(
    num_valid_rows: AbstractNumValidRows,
) -> AbstractNumValidRows:
  """Validates `num_valid_rows` and clamps Python ints to int32 without alloc."""
  if num_valid_rows is None:
    return None
  if isinstance(num_valid_rows, bool):
    raise ValueError("num_valid_rows must have an integer dtype, got bool.")
  if isinstance(num_valid_rows, int):
    int32_info = jnp.iinfo(jnp.int32)
    return max(int32_info.min, min(num_valid_rows, int32_info.max))
  dtype_attr = getattr(num_valid_rows, "dtype", None)
  shape_attr = getattr(num_valid_rows, "shape", None)
  if dtype_attr is None or shape_attr is None:
    raise ValueError(
        "num_valid_rows must have an integer dtype, got"
        f" {type(num_valid_rows).__name__}."
    )
  dtype = jnp.dtype(dtype_attr)
  if not jnp.issubdtype(dtype, jnp.integer):
    raise ValueError(
        f"num_valid_rows must have an integer dtype, got {dtype}."
    )
  if len(shape_attr) > 1 or math.prod(shape_attr) != 1:
    raise ValueError(
        "num_valid_rows must be a scalar or shape (1,) integer array, got"
        f" shape {shape_attr}."
    )
  return num_valid_rows


def _normalize_num_valid_rows(
    num_valid_rows: NumValidRows, b_dim: int
) -> Integer[Array, ""] | None:
  """Validates and clips `num_valid_rows` to an `int32` scalar in `[0, b_dim]`."""
  if num_valid_rows is None:
    return None
  validated = _validate_and_clamp_num_valid_rows(num_valid_rows)
  if isinstance(validated, int):
    return jnp.int32(max(0, min(validated, b_dim)))
  raw = jnp.reshape(jnp.asarray(validated), ())
  raw_info = jnp.iinfo(raw.dtype)
  int32_info = jnp.iinfo(jnp.int32)
  if raw_info.max > int32_info.max:
    raw = jnp.minimum(raw, jnp.asarray(int32_info.max, dtype=raw.dtype))
  if raw_info.min < int32_info.min:
    raw = jnp.maximum(raw, jnp.asarray(int32_info.min, dtype=raw.dtype))
  return jnp.clip(raw.astype(jnp.int32), jnp.int32(0), jnp.int32(b_dim))


def _compute_bwd_scale(
    dout: Real[Array, "*"] | float,
    b_dim: int,
    reduction: Literal["sum", "mean", "none"],
    nv: Integer[Array, ""] | None = None,
) -> Real[Array, "B"]:
  """Computes per-row backward gradient scale for the given reduction mode."""
  dout_f32 = jnp.asarray(dout, dtype=jnp.float32)
  if nv is not None:
    valid_b = jnp.arange(b_dim, dtype=jnp.int32) < nv
    match reduction:
      case "none":
        return jnp.where(
            valid_b, jnp.broadcast_to(dout_f32, (b_dim,)), jnp.float32(0.0)
        )
      case "mean":
        mean_scale = jnp.where(
            nv > 0,
            dout_f32 / jnp.maximum(nv, 1).astype(jnp.float32),
            jnp.float32(0.0),
        )
        return jnp.where(valid_b, mean_scale, jnp.float32(0.0))
      case "sum":
        return jnp.where(valid_b, dout_f32, jnp.float32(0.0))
      case _:
        raise ValueError(f"Unsupported reduction method: {reduction}")
  match reduction:
    case "none":
      return jnp.broadcast_to(dout_f32, (b_dim,))
    case "mean":
      return jnp.full((b_dim,), dout_f32 / b_dim, dtype=jnp.float32)
    case "sum":
      return jnp.full((b_dim,), dout_f32, dtype=jnp.float32)
    case _:
      raise ValueError(f"Unsupported reduction method: {reduction}")


def _linear_softmax_cross_entropy_loss_fwd_xla(
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: NumValidRows = None,
    b_block_size: int = _DEFAULT_B_BLOCK_SIZE,
    v_block_size: int = _DEFAULT_V_BLOCK_SIZE,
) -> tuple[Real[Array, "*"], Real[Array, "B"]]:
  """Chunked XLA forward pass for linear softmax cross-entropy loss."""
  if reduction not in ("sum", "mean", "none"):
    raise ValueError(f"Unsupported reduction method: {reduction}")

  b_dim, _ = x.shape
  _, v_dim = w.shape
  nv = _normalize_num_valid_rows(num_valid_rows, b_dim)
  b_chunk, b_pad = _chunk_dim(b_dim, b_block_size)
  v_chunk, v_pad = _chunk_dim(v_dim, v_block_size)
  num_v_blocks = (v_dim + v_pad) // v_chunk

  x_blocks = _chunk_batch(x, b_pad, b_chunk)
  labels_blocks = _chunk_batch(labels, b_pad, b_chunk)
  w_padded = jnp.pad(w, ((0, 0), (0, v_pad)))
  if nv is not None:
    valid_b_blocks = _chunk_batch(
        jnp.arange(b_dim, dtype=jnp.int32) < nv, b_pad, b_chunk
    )
    scan_inputs = (x_blocks, labels_blocks, valid_b_blocks)
  else:
    scan_inputs = (x_blocks, labels_blocks)

  def b_step(_, inputs):
    if nv is not None:
      x_b, labels_b, valid_b = inputs
      x_b = jnp.where(valid_b[:, None], x_b, jnp.zeros((), dtype=x_b.dtype))
    else:
      x_b, labels_b = inputs
      valid_b = None

    def v_step(j, carry):
      lse_b, target_logit_b = carry
      v_start = j * v_chunk
      w_v = jax.lax.dynamic_slice_in_dim(w_padded, v_start, v_chunk, axis=1)
      logits = jnp.dot(
          x_b,
          w_v,
          precision=precision,
          preferred_element_type=jnp.float32,
      )

      v_indices = v_start + jnp.arange(v_chunk)
      valid_v = v_indices < v_dim
      masked_logits = jnp.where(valid_v, logits, -jnp.inf)
      lse_b = jnp.logaddexp(lse_b, jax.nn.logsumexp(masked_logits, axis=-1))

      is_target = (labels_b[:, None] == v_indices) & valid_v
      target_logit_b += jnp.sum(jnp.where(is_target, logits, 0.0), axis=-1)
      return lse_b, target_logit_b

    init = (
        jnp.full((b_chunk,), -jnp.inf, dtype=jnp.float32),
        jnp.zeros((b_chunk,), dtype=jnp.float32),
    )
    lse_b, target_logit_b = jax.lax.fori_loop(0, num_v_blocks, v_step, init)
    loss_b = lse_b - target_logit_b
    if valid_b is not None:
      lse_b = jnp.where(valid_b, lse_b, jnp.float32(0.0))
      loss_b = jnp.where(valid_b, loss_b, jnp.float32(0.0))
    return None, (lse_b, loss_b)

  _, (lse_blocks, loss_blocks) = jax.lax.scan(b_step, None, scan_inputs)
  lse = lse_blocks.reshape(-1)[:b_dim]
  loss_per_sample = loss_blocks.reshape(-1)[:b_dim]

  if reduction == "sum":
    return jnp.sum(loss_per_sample, dtype=jnp.float32), lse
  if reduction == "mean":
    if nv is not None:
      return (
          jnp.where(
              nv > 0,
              jnp.sum(loss_per_sample, dtype=jnp.float32)
              / jnp.maximum(nv, 1).astype(jnp.float32),
              jnp.float32(0.0),
          ),
          lse,
      )
    return jnp.mean(loss_per_sample, dtype=jnp.float32), lse
  return loss_per_sample, lse


def _linear_softmax_cross_entropy_loss_bwd_xla(
    dout: Real[Array, "*"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: NumValidRows = None,
    b_block_size: int = _DEFAULT_B_BLOCK_SIZE,
    v_block_size: int = _DEFAULT_V_BLOCK_SIZE,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]]:
  """Chunked XLA backward pass for linear softmax cross-entropy loss."""
  b_dim, h_dim = x.shape
  _, v_dim = w.shape
  nv = _normalize_num_valid_rows(num_valid_rows, b_dim)
  scale = _compute_bwd_scale(dout, b_dim, reduction, nv=nv)

  b_chunk, b_pad = _chunk_dim(b_dim, b_block_size)
  v_chunk, v_pad = _chunk_dim(v_dim, v_block_size)
  num_v_blocks = (v_dim + v_pad) // v_chunk

  x_blocks = _chunk_batch(x, b_pad, b_chunk)
  labels_blocks = _chunk_batch(labels, b_pad, b_chunk)
  lse_blocks = _chunk_batch(lse, b_pad, b_chunk)
  scale_blocks = _chunk_batch(scale, b_pad, b_chunk)
  w_padded = jnp.pad(w, ((0, 0), (0, v_pad)))
  if nv is not None:
    valid_b_blocks = _chunk_batch(
        jnp.arange(b_dim, dtype=jnp.int32) < nv, b_pad, b_chunk
    )
    scan_inputs = (
        x_blocks,
        labels_blocks,
        lse_blocks,
        scale_blocks,
        valid_b_blocks,
    )
  else:
    scan_inputs = (x_blocks, labels_blocks, lse_blocks, scale_blocks)

  def b_step(dw, inputs):
    if nv is not None:
      x_b, labels_b, lse_b, scale_b, valid_b = inputs
      x_b = jnp.where(valid_b[:, None], x_b, jnp.zeros((), dtype=x_b.dtype))
      lse_b = jnp.where(valid_b, lse_b, jnp.float32(0.0))
    else:
      x_b, labels_b, lse_b, scale_b = inputs
      valid_b = None

    def v_step(j, carry):
      dx_b, dw_acc = carry
      v_start = j * v_chunk
      w_v = jax.lax.dynamic_slice_in_dim(w_padded, v_start, v_chunk, axis=1)
      logits = jnp.dot(
          x_b,
          w_v,
          precision=precision,
          preferred_element_type=jnp.float32,
      )

      v_indices = v_start + jnp.arange(v_chunk)
      valid_v = v_indices < v_dim
      shifted = jnp.where(valid_v, logits - lse_b[:, None], -jnp.inf)
      is_target = (labels_b[:, None] == v_indices) & valid_v
      s_bv = (jnp.exp(shifted) - is_target.astype(jnp.float32)) * scale_b[
          :, None
      ]
      if valid_b is not None:
        s_bv = jnp.where(valid_b[:, None], s_bv, jnp.float32(0.0))

      dx_b += jnp.dot(
          s_bv,
          w_v.T,
          precision=precision,
          preferred_element_type=jnp.float32,
      )
      dw_v = jax.lax.dynamic_slice_in_dim(dw_acc, v_start, v_chunk, axis=1)
      dw_acc = jax.lax.dynamic_update_slice_in_dim(
          dw_acc,
          dw_v
          + jnp.dot(
              x_b.T,
              s_bv,
              precision=precision,
              preferred_element_type=jnp.float32,
          ),
          v_start,
          axis=1,
      )
      return dx_b, dw_acc

    dx_b_init = jnp.zeros((b_chunk, h_dim), dtype=jnp.float32)
    dx_b, dw = jax.lax.fori_loop(0, num_v_blocks, v_step, (dx_b_init, dw))
    if valid_b is not None:
      dx_b = jnp.where(valid_b[:, None], dx_b, jnp.float32(0.0))
    return dw, dx_b

  dw_init = jnp.zeros((h_dim, v_dim + v_pad), dtype=jnp.float32)
  dw, dx_blocks = jax.lax.scan(b_step, dw_init, scan_inputs)

  dx = dx_blocks.reshape(-1, h_dim)[:b_dim]
  dw = dw[:, :v_dim]
  return dx.astype(x.dtype), dw.astype(w.dtype)


@dataclasses.dataclass(frozen=True, kw_only=True)
class LinearSoftmaxCrossEntropyLoss[C](
    op.Op[Any, jax.Array, Residuals, C, None]
):
  """Linear Softmax Cross-Entropy Loss op using chunked XLA."""

  supports_symbolic_shapes: ClassVar[bool] = False

  def __post_init__(self):
    if self.vjp is None:
      object.__setattr__(
          self, "vjp", LinearSoftmaxCrossEntropyLossVjp(config=self.config)
      )

  @override
  def bind(
      self,
      x: Real[Array | AbstractArray, "B H"],
      labels: Integer[Array | AbstractArray, "B"],
      w: Real[Array | AbstractArray, "H V"],
      *,
      reduction: Literal["sum", "mean", "none"] = "sum",
      precision: jax.lax.PrecisionLike = None,
      num_valid_rows: AbstractNumValidRows = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    return super().bind(
        x=x,
        labels=labels,
        w=w,
        reduction=reduction,
        precision=precision_lib.canonicalize_precision(precision),
        num_valid_rows=_validate_and_clamp_num_valid_rows(num_valid_rows),
        return_residuals=return_residuals,
    )

  @override
  def _get_autotuning_cache_key(self, ba: op.BoundArguments) -> Any:
    if ba.arguments.get("num_valid_rows") is not None:
      ba = dataclasses.replace(
          ba, arguments=dict(ba.arguments) | dict(num_valid_rows=None)
      )
    return super()._get_autotuning_cache_key(ba)

  @override
  def _fwd(
      self,
      x: Real[Array, "B H"],
      labels: Integer[Array, "B"],
      w: Real[Array, "H V"],
      *,
      reduction: Literal["sum", "mean", "none"] = "sum",
      precision: CanonicalPrecision = DEFAULT_PRECISION,
      num_valid_rows: NumValidRows = None,
      config: C,
      return_residuals: bool,
  ) -> tuple[jax.Array, Residuals | None]:
    del config
    loss, lse = _linear_softmax_cross_entropy_loss_fwd_xla(
        x,
        labels,
        w,
        reduction=reduction,
        precision=precision,
        num_valid_rows=num_valid_rows,
    )
    return loss, (lse,) if return_residuals else None


@dataclasses.dataclass(frozen=True, kw_only=True)
class LinearSoftmaxCrossEntropyLossVjp[C](op.Op[Any, Any, None, C, None]):
  """Linear Softmax Cross-Entropy Loss VJP op using chunked XLA."""

  supports_symbolic_shapes: ClassVar[bool] = False

  @override
  def bind(
      self,
      residuals: AbstractResiduals,
      out: Real[Array | AbstractArray, "*"],
      dout: Real[Array | AbstractArray, "*"],
      x: Real[Array | AbstractArray, "B H"],
      labels: Integer[Array | AbstractArray, "B"],
      w: Real[Array | AbstractArray, "H V"],
      *,
      reduction: Literal["sum", "mean", "none"] = "sum",
      precision: jax.lax.PrecisionLike = None,
      num_valid_rows: AbstractNumValidRows = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    return super().bind(
        residuals=residuals,
        out=out,
        dout=dout,
        x=x,
        labels=labels,
        w=w,
        reduction=reduction,
        precision=precision_lib.canonicalize_precision(precision),
        num_valid_rows=_validate_and_clamp_num_valid_rows(num_valid_rows),
        return_residuals=return_residuals,
    )

  @override
  def _get_autotuning_cache_key(self, ba: op.BoundArguments) -> Any:
    if ba.arguments.get("num_valid_rows") is not None:
      ba = dataclasses.replace(
          ba, arguments=dict(ba.arguments) | dict(num_valid_rows=None)
      )
    return super()._get_autotuning_cache_key(ba)

  @override
  def _fwd(
      self,
      residuals: Residuals,
      out: jax.Array,
      dout: Real[Array, "*"],
      x: Real[Array, "B H"],
      labels: Integer[Array, "B"],
      w: Real[Array, "H V"],
      *,
      reduction: Literal["sum", "mean", "none"] = "sum",
      precision: CanonicalPrecision = DEFAULT_PRECISION,
      num_valid_rows: NumValidRows = None,
      config: C,
      return_residuals: bool,
  ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
    del out, config, return_residuals
    (lse,) = residuals
    x_grad, w_grad = _linear_softmax_cross_entropy_loss_bwd_xla(
        dout,
        lse,
        x,
        labels,
        w,
        reduction=reduction,
        precision=precision,
        num_valid_rows=num_valid_rows,
    )
    labels_grad = jnp.zeros_like(labels)
    return (x_grad.astype(x.dtype), labels_grad, w_grad.astype(w.dtype)), None
