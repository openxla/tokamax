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

"""Linear Softmax Cross-Entropy Loss reference implementation."""
from functools import partial
from typing import Literal
import jax
import jax.numpy as jnp
from jaxtyping import Array, Integer, Real  # pylint: disable=g-multiple-import


def _clamp_python_int_num_valid_rows(
    num_valid_rows: Integer[Array, ""] | Integer[Array, "1"] | int | None,
) -> Integer[Array, ""] | Integer[Array, "1"] | int | None:
  """Clamps wide Python ints before `@jax.jit` argument conversion."""
  if isinstance(num_valid_rows, bool):
    raise ValueError("num_valid_rows must have an integer dtype, got bool.")
  if isinstance(num_valid_rows, int):
    int32_info = jnp.iinfo(jnp.int32)
    return max(int32_info.min, min(num_valid_rows, int32_info.max))
  return num_valid_rows


def _clip_num_valid_rows(
    num_valid_rows: Integer[Array, ""] | Integer[Array, "1"] | int | None,
    b_dim: int,
) -> Integer[Array, ""] | None:
  """Validates and clips `num_valid_rows` to an `int32` scalar in `[0, b_dim]`."""
  if num_valid_rows is None:
    return None
  if isinstance(num_valid_rows, bool):
    raise ValueError("num_valid_rows must have an integer dtype, got bool.")
  if isinstance(num_valid_rows, int):
    return jnp.int32(max(0, min(num_valid_rows, b_dim)))
  raw = jnp.asarray(num_valid_rows)
  if not jnp.issubdtype(raw.dtype, jnp.integer):
    raise ValueError(
        f"num_valid_rows must have an integer dtype, got {raw.dtype}."
    )
  if raw.ndim > 1 or raw.size != 1:
    raise ValueError(
        "num_valid_rows must be a scalar or shape (1,) integer array, got"
        f" shape {raw.shape}."
    )
  raw = jnp.reshape(raw, ())
  raw_info = jnp.iinfo(raw.dtype)
  int32_info = jnp.iinfo(jnp.int32)
  if raw_info.max > int32_info.max:
    raw = jnp.minimum(raw, jnp.asarray(int32_info.max, dtype=raw.dtype))
  if raw_info.min < int32_info.min:
    raw = jnp.maximum(raw, jnp.asarray(int32_info.min, dtype=raw.dtype))
  return jnp.clip(raw.astype(jnp.int32), jnp.int32(0), jnp.int32(b_dim))


@partial(jax.jit, static_argnames=["reduction", "precision"])
def _linear_softmax_cross_entropy_loss_fwd_reference_jit(
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
) -> tuple[Real[Array, "*"], Real[Array, "B"]]:
  """Jitted reference implementation of linear softmax cross-entropy loss."""
  b_dim = x.shape[0]
  nv = _clip_num_valid_rows(num_valid_rows, b_dim)
  if nv is not None:
    valid_b = jnp.arange(b_dim, dtype=jnp.int32) < nv
    x = jnp.where(valid_b[:, None], x, jnp.zeros((), dtype=x.dtype))
  else:
    valid_b = None
  logits = jnp.matmul(x, w, precision=precision)
  log_probs = jax.nn.log_softmax(logits, axis=-1)
  labels_one_hot = jax.nn.one_hot(labels, num_classes=w.shape[1], dtype=x.dtype)
  loss = -labels_one_hot * log_probs
  lse = jax.nn.logsumexp(logits.astype(jnp.float32), axis=-1)
  loss_per_sample = jnp.sum(loss, axis=-1, dtype=jnp.float32)
  if valid_b is not None:
    lse = jnp.where(valid_b, lse, jnp.float32(0.0))
    loss_per_sample = jnp.where(valid_b, loss_per_sample, jnp.float32(0.0))

  if reduction == "sum":
    return jnp.sum(loss_per_sample, dtype=jnp.float32), lse
  elif reduction == "mean":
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
  elif reduction == "none":
    return loss_per_sample, lse
  else:
    raise ValueError(f"Unsupported reduction method: {reduction}")


def linear_softmax_cross_entropy_loss_fwd_reference(
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
) -> tuple[Real[Array, "*"], Real[Array, "B"]]:
  """The reference Jax implementation of the linear softmax cross-entropy loss."""
  return _linear_softmax_cross_entropy_loss_fwd_reference_jit(
      x,
      labels,
      w,
      reduction=reduction,
      precision=precision,
      num_valid_rows=_clamp_python_int_num_valid_rows(num_valid_rows),
  )


@partial(jax.jit, static_argnames=["reduction", "precision"])
def _linear_softmax_cross_entropy_loss_bwd_reference_jit(
    dout: Real[Array, "*"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]]:
  """Jitted reference implementation of LCE backward."""
  b_dim = x.shape[0]
  nv = _clip_num_valid_rows(num_valid_rows, b_dim)
  if nv is not None:
    valid_b = jnp.arange(b_dim, dtype=jnp.int32) < nv
    x = jnp.where(valid_b[:, None], x, jnp.zeros((), dtype=x.dtype))
    lse = jnp.where(valid_b, lse, jnp.float32(0.0))
  else:
    valid_b = None
  labels_one_hot = jax.nn.one_hot(labels, num_classes=w.shape[1], dtype=x.dtype)
  logits = jnp.matmul(x, w, precision=precision)
  s = -labels_one_hot + jnp.exp(logits - lse[:, None])
  if valid_b is not None:
    s = jnp.where(valid_b[:, None], s, jnp.zeros((), dtype=s.dtype))
  num_tokens = x.shape[0]

  if reduction == "none":
    dout_vec = jnp.broadcast_to(jnp.asarray(dout, dtype=s.dtype), (b_dim,))
    if valid_b is not None:
      dout_vec = jnp.where(valid_b, dout_vec, jnp.zeros((), dtype=s.dtype))
    s_scaled = s * dout_vec[:, None]
    x_grad = jnp.matmul(s_scaled, w.T, precision=precision)
    w_grad = jnp.matmul(x.T, s_scaled, precision=precision)
  elif reduction == "mean":
    if nv is not None:
      scale = jnp.where(
          nv > 0,
          dout / jnp.maximum(nv, 1).astype(jnp.float32),
          jnp.float32(0.0),
      )
    else:
      scale = dout / num_tokens
    x_grad = jnp.matmul(s, w.T, precision=precision) * scale
    w_grad = jnp.matmul(x.T, s, precision=precision) * scale
  elif reduction == "sum":
    x_grad = jnp.matmul(s, w.T, precision=precision) * dout
    w_grad = jnp.matmul(x.T, s, precision=precision) * dout
  else:
    raise ValueError(f"Unsupported reduction method: {reduction}")

  if valid_b is not None:
    x_grad = jnp.where(
        valid_b[:, None], x_grad, jnp.zeros((), dtype=x_grad.dtype)
    )
  return x_grad, w_grad


def linear_softmax_cross_entropy_loss_bwd_reference(
    dout: Real[Array, "*"] | float,
    lse: Real[Array, "B"],
    x: Real[Array, "B H"],
    labels: Integer[Array, "B"],
    w: Real[Array, "H V"],
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    precision: jax.lax.PrecisionLike = None,
    num_valid_rows: (
        Integer[Array, ""] | Integer[Array, "1"] | int | None
    ) = None,
) -> tuple[Real[Array, "B H"], Real[Array, "H V"]]:
  """The reference Jax implementation of the linear softmax cross-entropy loss backward kernel."""
  return _linear_softmax_cross_entropy_loss_bwd_reference_jit(
      dout,
      lse,
      x,
      labels,
      w,
      reduction=reduction,
      precision=precision,
      num_valid_rows=_clamp_python_int_num_valid_rows(num_valid_rows),
  )
