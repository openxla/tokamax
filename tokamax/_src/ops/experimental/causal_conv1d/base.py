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
"""Causal depthwise 1D convolution base op."""

# Dimensions.
#   B  batch size
#   S  sequence length
#   C  channel count
#   K  depthwise convolution kernel width

import dataclasses
from typing import Any, Literal, override

import jax
from jax import lax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Integer  # pylint: disable=g-multiple-import,g-importing-member
from tokamax._src import jaxtyping
from tokamax._src.ops import op

AbstractArray = jax.ShapeDtypeStruct | jax.core.ShapedArray
Activation = Literal["silu"] | None
Mask = Bool[Array, "B S"] | Integer[Array, "B S"]
AbstractMask = Bool[AbstractArray, "B S"] | Integer[AbstractArray, "B S"]
Output = Float[Array, "B S C"] | tuple[Float[Array, "B S _"], ...]
AbstractOutput = (
    Float[AbstractArray, "B S C"] | tuple[Float[AbstractArray, "B S _"], ...]
)
type Residuals = None

_SUPPORTED_ACTIVATIONS = (None, "silu")


def _canonicalize_dtype(
    x_dtype: jax.typing.DTypeLike, dtype: jax.typing.DTypeLike | None
) -> jnp.dtype:
  """Canonicalizes and validates a floating-point compute/output dtype."""
  canon_dtype = jnp.dtype(
      jax.dtypes.canonicalize_dtype(x_dtype if dtype is None else dtype)
  )
  if not jnp.issubdtype(canon_dtype, jnp.floating):
    raise ValueError(f"Expected floating-point dtype, got {canon_dtype}.")
  return canon_dtype


def _validate_args(
    x: jax.Array | AbstractArray,
    kernel: jax.Array | AbstractArray,
    *,
    activation: Activation,
    split_sizes: tuple[int, ...] | None,
    mask: jax.Array | AbstractArray | None,
    masked_splits: tuple[bool, ...] | None,
) -> tuple[tuple[int, ...] | None, tuple[bool, ...] | None]:
  """Validates and canonicalizes static causal_conv1d arguments."""
  if x.ndim != 3:
    raise ValueError(f"Expected 3D input x [B, S, C], got shape={x.shape}.")
  batch, seq_len, channels = x.shape
  if seq_len <= 0:
    raise ValueError(f"Expected seq_len > 0, got {seq_len}.")
  if channels <= 0:
    raise ValueError(f"Expected channels > 0, got {channels}.")
  if kernel.ndim != 3:
    raise ValueError(
        f"Expected kernel [K, 1, {channels}], got shape={kernel.shape}."
    )
  k_size, k_in, k_channels = kernel.shape
  if k_in != 1 or k_channels != channels:
    raise ValueError(
        f"Expected kernel [K, 1, {channels}], got shape={kernel.shape}."
    )
  if k_size < 1:
    raise ValueError(f"Expected kernel_size >= 1, got {k_size}.")
  if activation not in _SUPPORTED_ACTIVATIONS:
    raise ValueError(
        f"Unsupported activation {activation!r}; expected one of"
        f" {_SUPPORTED_ACTIVATIONS}."
    )
  if mask is not None:
    if mask.shape != (batch, seq_len):
      raise ValueError(
          f"mask shape {mask.shape} must match x[:2]={(batch, seq_len)}."
      )
    if not (
        jnp.issubdtype(mask.dtype, jnp.bool_)
        or jnp.issubdtype(mask.dtype, jnp.integer)
    ):
      raise ValueError(
          f"Expected boolean or integer mask dtype, got {mask.dtype}."
      )

  canon_splits: tuple[int, ...] | None = None
  if split_sizes is not None:
    canon_splits = tuple(int(s) for s in split_sizes)
    if not canon_splits or any(s <= 0 for s in canon_splits):
      raise ValueError(
          f"split_sizes must be a non-empty tuple of positive ints, got"
          f" {split_sizes!r}."
      )
    if sum(canon_splits) != channels:
      raise ValueError(
          f"sum(split_sizes)={sum(canon_splits)} must equal C={channels}."
      )

  canon_masked: tuple[bool, ...] | None = None
  if masked_splits is not None:
    if canon_splits is None:
      raise ValueError(
          "masked_splits can only be provided when split_sizes is not None."
      )
    canon_masked = tuple(bool(m) for m in masked_splits)
    if len(canon_masked) != len(canon_splits):
      raise ValueError(
          f"masked_splits length {len(canon_masked)} must match"
          f" split_sizes length {len(canon_splits)}."
      )
    if mask is None:
      canon_masked = None
  elif canon_splits is not None and mask is not None:
    canon_masked = (True,) * len(canon_splits)

  return canon_splits, canon_masked


def _validate_output_tree(
    name: str,
    val: Output | AbstractOutput,
    *,
    batch: int,
    seq_len: int,
    channels: int,
    split_sizes: tuple[int, ...] | None,
    expected_dtype: jnp.dtype | None = None,
) -> None:
  """Validates output or cotangent structure, shapes, and optional dtype."""
  if split_sizes is None:
    if isinstance(val, tuple):
      raise ValueError(f"Expected single array for {name} when unsplit.")
    if val.shape != (batch, seq_len, channels):
      raise ValueError(
          f"Expected {name} shape {(batch, seq_len, channels)}, got"
          f" {val.shape}."
      )
    if expected_dtype is not None and jnp.dtype(val.dtype) != expected_dtype:
      raise ValueError(
          f"Expected {name} dtype {expected_dtype}, got {val.dtype}."
      )
    return

  if not isinstance(val, tuple) or len(val) != len(split_sizes):
    raise ValueError(
        f"Expected {name} tuple of length {len(split_sizes)} matching"
        f" split_sizes={split_sizes}."
    )
  for idx, (part, split_size) in enumerate(
      zip(val, split_sizes, strict=True)
  ):
    expected_shape = (batch, seq_len, split_size)
    if part.shape != expected_shape:
      raise ValueError(
          f"Expected {name}[{idx}] shape {expected_shape}, got {part.shape}."
      )
    if expected_dtype is not None and jnp.dtype(part.dtype) != expected_dtype:
      raise ValueError(
          f"Expected {name}[{idx}] dtype {expected_dtype}, got {part.dtype}."
      )


def _reference_causal_conv1d(
    x: Float[Array, "B S C"],
    kernel: Float[Array, "K 1 C"],
    *,
    activation: Activation,
    split_sizes: tuple[int, ...] | None,
    mask: Mask | None,
    masked_splits: tuple[bool, ...] | None,
    dtype: jnp.dtype,
) -> Output:
  """Plain-JAX causal depthwise 1D convolution reference."""
  _, seq_len, channels = x.shape
  k_size, _, _ = kernel.shape
  x_pad = jnp.pad(jnp.asarray(x, dtype), ((0, 0), (k_size - 1, 0), (0, 0)))
  w_d = jnp.asarray(kernel, dtype)
  precision = (
      lax.Precision.HIGHEST
      if dtype == jnp.dtype(jnp.float32)
      else lax.Precision.DEFAULT
  )
  conv_out = lax.conv_general_dilated(
      x_pad,
      w_d,
      window_strides=(1,),
      padding=((0, 0),),
      dimension_numbers=("NWC", "WIO", "NWC"),
      feature_group_count=channels,
      precision=precision,
  )
  assert conv_out.shape[1] == seq_len

  valid_mask = (mask != 0)[:, :, None] if mask is not None else None
  compute_dtype = (
      jnp.float64 if dtype == jnp.dtype(jnp.float64) else jnp.float32
  )
  zero = jnp.zeros((), dtype=dtype)

  def _apply_act_and_mask(part: jax.Array, apply_m: bool) -> jax.Array:
    # Double-where guards both masked conv_out overflow (before SiLU) and
    # masked non-finite cotangents (after SiLU) during autodiff.
    if activation == "silu":
      if apply_m and valid_mask is not None:
        part = jnp.where(valid_mask, part, zero)
      out = jax.nn.silu(part.astype(compute_dtype)).astype(dtype)
    else:
      out = part.astype(dtype)
    if apply_m and valid_mask is not None:
      out = jnp.where(valid_mask, out, zero)
    return out

  if split_sizes is None:
    return _apply_act_and_mask(conv_out, valid_mask is not None)

  split_indices = []
  offset = 0
  for split_size in split_sizes[:-1]:
    offset += split_size
    split_indices.append(offset)
  parts = list(jnp.split(conv_out, split_indices, axis=-1))
  if valid_mask is None:
    apply_flags = (False,) * len(parts)
  else:
    apply_flags = (
        (True,) * len(parts) if masked_splits is None else masked_splits
    )
  return tuple(
      _apply_act_and_mask(part, apply_m)
      for part, apply_m in zip(parts, apply_flags, strict=True)
  )


@dataclasses.dataclass(frozen=True)
class CausalConv1d[C, K](op.Op[Any, Output, Residuals, C, K]):
  """Causal depthwise 1D convolution with optional SiLU, split, and masking."""

  @override
  @jaxtyping.jaxtyped
  def bind(
      self,
      x: Float[Array | AbstractArray, "B S C"],
      kernel: Float[Array | AbstractArray, "K 1 C"],
      *,
      activation: Activation = None,
      split_sizes: tuple[int, ...] | None = None,
      mask: Mask | AbstractMask | None = None,
      masked_splits: tuple[bool, ...] | None = None,
      dtype: jax.typing.DTypeLike | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates and binds arguments."""
    canon_splits, canon_masked = _validate_args(
        x,
        kernel,
        activation=activation,
        split_sizes=split_sizes,
        mask=mask,
        masked_splits=masked_splits,
    )
    canon_dtype = _canonicalize_dtype(x.dtype, dtype)
    return super().bind(
        x=x,
        kernel=kernel,
        activation=activation,
        split_sizes=canon_splits,
        mask=mask,
        masked_splits=canon_masked,
        dtype=canon_dtype,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      x: Float[Array, "B S C"],
      kernel: Float[Array, "K 1 C"],
      *,
      activation: Activation,
      split_sizes: tuple[int, ...] | None,
      mask: Mask | None,
      masked_splits: tuple[bool, ...] | None,
      dtype: jnp.dtype,
      return_residuals: bool,
      config: C,
  ) -> tuple[Output, Residuals]:
    del return_residuals, config
    out = _reference_causal_conv1d(
        x,
        kernel,
        activation=activation,
        split_sizes=split_sizes,
        mask=mask,
        masked_splits=masked_splits,
        dtype=dtype,
    )
    return out, None


@dataclasses.dataclass(frozen=True)
class CausalConv1dVjp[C, K](op.Op[Any, dict[str, Any], None, C, K]):
  """Causal depthwise 1D convolution VJP."""

  @override
  @jaxtyping.jaxtyped
  def bind(
      self,
      residuals: Residuals,
      out: Output | AbstractOutput,
      dout: Output | AbstractOutput,
      x: Float[Array | AbstractArray, "B S C"],
      kernel: Float[Array | AbstractArray, "K 1 C"],
      *,
      activation: Activation = None,
      split_sizes: tuple[int, ...] | None = None,
      mask: Mask | AbstractMask | None = None,
      masked_splits: tuple[bool, ...] | None = None,
      dtype: jax.typing.DTypeLike | None = None,
      return_residuals: bool = False,
  ) -> op.BoundArguments:
    """Validates and binds VJP arguments."""
    canon_splits, canon_masked = _validate_args(
        x,
        kernel,
        activation=activation,
        split_sizes=split_sizes,
        mask=mask,
        masked_splits=masked_splits,
    )
    canon_dtype = _canonicalize_dtype(x.dtype, dtype)
    batch, seq_len, channels = x.shape
    _validate_output_tree(
        "out",
        out,
        batch=batch,
        seq_len=seq_len,
        channels=channels,
        split_sizes=canon_splits,
    )
    _validate_output_tree(
        "dout",
        dout,
        batch=batch,
        seq_len=seq_len,
        channels=channels,
        split_sizes=canon_splits,
        expected_dtype=canon_dtype,
    )
    return super().bind(
        residuals=residuals,
        out=out,
        dout=dout,
        x=x,
        kernel=kernel,
        activation=activation,
        split_sizes=canon_splits,
        mask=mask,
        masked_splits=canon_masked,
        dtype=canon_dtype,
        return_residuals=return_residuals,
    )

  @override
  @jaxtyping.jaxtyped
  def _fwd(
      self,
      residuals: Residuals,
      out: Output,
      dout: Output,
      x: Float[Array, "B S C"],
      kernel: Float[Array, "K 1 C"],
      *,
      activation: Activation,
      split_sizes: tuple[int, ...] | None,
      mask: Mask | None,
      masked_splits: tuple[bool, ...] | None,
      dtype: jnp.dtype,
      return_residuals: bool,
      config: C,
  ) -> tuple[dict[str, Any], None]:
    del residuals, out, config
    if return_residuals:
      raise NotImplementedError("`return_residuals` not supported in VJP.")

    def _fn(xi, wi):
      return _reference_causal_conv1d(
          xi,
          wi,
          activation=activation,
          split_sizes=split_sizes,
          mask=mask,
          masked_splits=masked_splits,
          dtype=dtype,
      )

    _, vjp_fn = jax.vjp(_fn, x, kernel)
    dx, dw = vjp_fn(dout)
    grads: dict[str, Any] = {"x": dx, "kernel": dw}
    if mask is not None:
      grads["mask"] = jnp.zeros(mask.shape, jax.dtypes.float0)
    return grads, None
