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
"""Tokamax operator wrapper for Pallas Mosaic TPU Fused MoE."""

from typing import Any, override

import jax
import numpy as np
from tokamax._src.ops.experimental.fused_moe import host as jax_host
from tokamax._src.ops.experimental.fused_moe import kernel as jax_kernel
from tokamax._src.ops.experimental.fused_moe import pallas_mosaic_tpu as jax_pallas_mosaic_tpu
from tokamax.experimental.torch_tpu.ops.fused_moe import torch_base
import torch

Config = jax_pallas_mosaic_tpu.Config


def _encode_slab_scatter(slab_scatter: str | None) -> int:
  """Config.slab_scatter as an int: its SLAB_SCATTER_MODES index, -1 if None."""
  if slab_scatter is None:
    return -1
  if slab_scatter not in jax_host.SLAB_SCATTER_MODES:
    raise ValueError(
        f"slab_scatter={slab_scatter!r}; expected one of"
        f" {jax_host.SLAB_SCATTER_MODES} or None"
    )
  return jax_host.SLAB_SCATTER_MODES.index(slab_scatter)


def _decode_slab_scatter(code: int) -> str | None:
  """Inverse of _encode_slab_scatter."""
  return None if code < 0 else jax_host.SLAB_SCATTER_MODES[int(code)]


def _encode_optional_bool(val: bool | None) -> int:
  return -1 if val is None else int(bool(val))


def _decode_optional_bool(code: int) -> bool | None:
  return None if code < 0 else bool(code)


class _PallasMosaicTpuFusedMoe(
    torch_base._FusedMoe[Config]  # pylint: disable=protected-access
):
  """Tokamax operator wrapper for Pallas Mosaic TPU Fused MoE."""

  def __init__(self) -> None:
    super().__init__()
    self.jax_op_name = "pallas_mosaic_tpu_fused_moe"
    self.op_impl_jax = jax_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe()
    self.is_vjp = False
    self.fake_impl = self._fake_impl

  @override
  def deconstruct_config(
      self, config: Config | tuple[Any, ...] | list[Any] | None
  ) -> tuple[int, int, int, int, int, int, int] | None:
    """Converts Config into a 7-int tuple for jax_op static_argnums.

    slab_scatter is encoded as its index in host.SLAB_SCATTER_MODES, or -1
    for None. sc_combine_gather is encoded as -1 (None), 0 (False), or 1
    (True). 5- and 6-field tuples/lists are also accepted.
    """
    if config is None:
      return None
    if isinstance(config, Config):
      capacity = config.capacity
      block = config.block
      ragged_stride = config.ragged_stride
      rhs_qb = config.rhs_qb
      sharded_plan = config.sharded_plan
      slab_scatter = _encode_slab_scatter(config.slab_scatter)
      sc_combine_gather = _encode_optional_bool(config.sc_combine_gather)
    elif len(config) == 5:
      capacity, block, ragged_stride, rhs_qb, sharded_plan = config
      slab_scatter = -1
      sc_combine_gather = -1
    elif len(config) == 6:
      capacity, block, ragged_stride, rhs_qb, sharded_plan, slab_scatter = (
          config
      )
      if slab_scatter is None or isinstance(slab_scatter, str):
        slab_scatter = _encode_slab_scatter(slab_scatter)
      sc_combine_gather = -1
    else:
      (
          capacity,
          block,
          ragged_stride,
          rhs_qb,
          sharded_plan,
          slab_scatter,
          sc_combine_gather,
      ) = config
      if slab_scatter is None or isinstance(slab_scatter, str):
        slab_scatter = _encode_slab_scatter(slab_scatter)
      if sc_combine_gather is None or isinstance(sc_combine_gather, bool):
        sc_combine_gather = _encode_optional_bool(sc_combine_gather)
    return (
        int(capacity),
        -1 if block is None else int(block),
        -1 if ragged_stride is None else int(ragged_stride),
        -1 if rhs_qb is None else int(rhs_qb),
        int(bool(sharded_plan)),
        int(slab_scatter),
        int(sc_combine_gather),
    )

  @override
  def reconstruct_config(self, *config_parts: Any) -> Config:
    """Rebuilds a 5-, 6-, or 7-int tuple back into a Config."""
    config = config_parts[0]
    assert config is not None, "Config not set."
    if len(config) == 5:
      capacity, block, ragged_stride, rhs_qb, sharded_plan = config
      slab_scatter = -1
      sc_combine_gather = -1
    elif len(config) == 6:
      capacity, block, ragged_stride, rhs_qb, sharded_plan, slab_scatter = (
          config
      )
      sc_combine_gather = -1
    else:
      (
          capacity,
          block,
          ragged_stride,
          rhs_qb,
          sharded_plan,
          slab_scatter,
          sc_combine_gather,
      ) = config
    return Config(
        capacity=int(capacity),
        block=None if block < 0 else int(block),
        ragged_stride=None if ragged_stride < 0 else int(ragged_stride),
        rhs_qb=None if rhs_qb < 0 else int(rhs_qb),
        sharded_plan=bool(sharded_plan),
        slab_scatter=_decode_slab_scatter(slab_scatter),
        sc_combine_gather=_decode_optional_bool(sc_combine_gather),
    )

  @override
  def __call__(
      self,
      x: torch.Tensor,
      w1: torch.Tensor,
      w2: torch.Tensor,
      gating: torch.Tensor,
      w1_scale: torch.Tensor | None = None,
      w2_scale: torch.Tensor | None = None,
      w1_bias: torch.Tensor | None = None,
      w2_bias: torch.Tensor | None = None,
      *,
      topk: int = 2,
      renormalize: bool = True,
      act_fn: str = "silu",
      config: Config | tuple[Any, ...] | list[Any] | None = None,
  ) -> torch.Tensor:
    assert self._torch_tokamax_op is not None, (
        "Forward op not registered. self.op_impl_jax was not set in the"
        " constructor."
    )
    return self._torch_tokamax_op(
        x,
        w1,
        w2,
        gating,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk=topk,
        renormalize=renormalize,
        act_fn=act_fn,
        config=self.deconstruct_config(config),
    )

  @override
  def op_impl_call(
      self,
      x: jax.Array,
      w1: jax.Array,
      w2: jax.Array,
      gating: jax.Array,
      w1_scale: jax.Array | None = None,
      w2_scale: jax.Array | None = None,
      w1_bias: jax.Array | None = None,
      w2_bias: jax.Array | None = None,
      topk: int = 2,
      renormalize: bool = True,
      act_fn: str = "silu",
      config: tuple[int, ...] | None = None,
  ) -> jax.Array:
    assert (
        self.op_impl_jax is not None
    ), "Forward class not set. self.op_impl_jax was not set in the constructor."
    assert config is not None, "Forward config not set."
    kernel_config = self.reconstruct_config(config)
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:1]), axis_names=(jax_kernel.AXIS,)
    )
    out, _ = self.op_impl_jax._fwd(  # pylint: disable=protected-access
        x,
        w1,
        w2,
        gating,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        topk=topk,
        renormalize=renormalize,
        act_fn=act_fn,
        mesh=mesh,
        config=kernel_config,
    )
    return out


PallasMosaicTpuFusedMoe = _PallasMosaicTpuFusedMoe()  # pylint: disable=invalid-name
