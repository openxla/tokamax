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

"""Validated problem specification of the input_pack kernel."""

import dataclasses
from typing import Self

import jax
import jax.numpy as jnp
from tokamax._src import block_scaled
from tokamax._src.ops.experimental.routing_moe.common import dataclass_util
from tokamax._src.ops.experimental.routing_moe.common import out_format as out_format_lib
from tokamax._src.ops.experimental.routing_moe.common import spec as tensor_spec


@dataclass_util.require_no_default
@dataclasses.dataclass(frozen=True, kw_only=True)
class InputPackSpec:
  """Validated input and output specifications of input_pack."""

  batch_size: int
  dim_size: int
  in_dtype: jnp.dtype
  out_spec: tensor_spec.ActivationSpec
  rotation: str | None

  def __post_init__(self) -> None:
    if self.batch_size < 0:
      raise ValueError(
          f"batch_size must be non-negative. Got {self.batch_size}."
      )
    if self.dim_size <= 0:
      raise ValueError(f"dim_size must be positive. Got {self.dim_size}.")
    if (
        self.out_spec.row_size != self.batch_size
        or self.out_spec.col_size != self.dim_size
    ):
      raise ValueError(
          f"out_spec shape {(self.out_spec.row_size, self.out_spec.col_size)}"
          f" must match input shape {(self.batch_size, self.dim_size)}."
      )
    match self.out_spec.quant:
      case None:
        if self.out_spec.dtype != self.in_dtype:
          raise NotImplementedError(
              "input_pack does not support dtype conversion without"
              " quantization."
          )
      case tensor_spec.SubchannelQuantSpec():
        if (
            self.in_dtype not in (jnp.bfloat16, jnp.float32)
            or self.out_spec.dtype != jnp.float8_e4m3fn
        ):
          raise NotImplementedError(
              "input_pack only quantizes bfloat16 or float32 to"
              f" float8_e4m3fn. Got {self.in_dtype} to {self.out_spec.dtype}."
          )
      case _:
        raise NotImplementedError(
            "input_pack only supports no output quantization or"
            f" SubChannelQuantSpec. Got {self.out_spec.quant}."
        )
    if self.rotation is not None:
      if self.out_spec.quant is not None:
        raise ValueError("rotation cannot be combined with quantized output.")
      if self.in_dtype != jnp.bfloat16:
        raise NotImplementedError(
            f"rotation requires bfloat16 input. Got {self.in_dtype}."
        )
      block_scaled.check_rotation(self.rotation, self.dim_size)

  @classmethod
  def create(
      cls,
      *,
      batch_size: int,
      dim_size: int,
      in_dtype: jax.typing.DTypeLike,
      out_format: out_format_lib.ResolvedActivationFormat,
      rotation: str | None = None,
  ) -> Self:
    """Materializes `out_format` into an `InputPackSpec`."""
    quant_spec = out_format_lib.to_quant_spec(
        out_format.quant, tile_col_size=dim_size
    )
    out_spec = tensor_spec.ActivationSpec(
        row_size=batch_size,
        col_size=dim_size,
        dtype=out_format.dtype,
        quant=quant_spec,
    )
    return cls(
        batch_size=batch_size,
        dim_size=dim_size,
        in_dtype=jnp.dtype(in_dtype),
        out_spec=out_spec,
        rotation=rotation,
    )

  @property
  def out_dtype(self) -> jnp.dtype:
    return self.out_spec.dtype

  @property
  def out_quant(self) -> tensor_spec.SubchannelQuantSpec | None:
    quant = self.out_spec.quant
    assert quant is None or isinstance(quant, tensor_spec.SubchannelQuantSpec)
    return quant
