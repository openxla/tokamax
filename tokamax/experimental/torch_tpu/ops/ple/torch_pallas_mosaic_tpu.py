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
"""PyTorch ops for the Pallas Mosaic TPU PLE gate-conv kernel.

`ple_gate_conv_pallas` and `pool_to_context` are plain functions with no
tuning config, so these ops skip TorchOp's config setup.
"""

from typing import Any, override

import jax
from tokamax._src.ops.experimental.ple import ple_gate_conv
from tokamax.experimental.torch_tpu.ops import torch_op
import torch


class _PallasMosaicTpuPleGateConv(torch_op.TorchOp[None]):
  """`ple_gate_conv.ple_gate_conv_pallas` wrapped for PyTorch."""

  def __init__(self) -> None:
    torch_op.TorchOp.__init__(self)
    self.jax_op_name = "pallas_mosaic_tpu_ple_gate_conv"
    self.op_impl_jax = ple_gate_conv
    # The kernel returns the pool with the new states, so donate the input
    # (op_impl_call's `pool`) to save a copy of the whole pool.
    self.donate_argnums = (4,)
    self.fake_impl = self._fake_impl

  @override
  def op_impl_call_config_setup(
      self, *args: Any, config: Any = None, **kwargs: Any
  ) -> None:
    del args, config, kwargs

  @override
  def op_impl_call(
      self,
      key: jax.Array,
      value: jax.Array,
      hidden_states: jax.Array,
      input_ids: jax.Array,
      pool: jax.Array,
      block_ids: jax.Array,
      has_history: jax.Array,
      query_start_loc: jax.Array,
      w_norm_key: jax.Array,
      w_norm_query: jax.Array,
      w_norm_conv: jax.Array,
      w_conv: jax.Array,
      write_block_ids: jax.Array,
      checkpoint_block_ids: jax.Array,
      checkpoint_offsets: jax.Array,
      has_checkpoints: bool,
      pages_per_block: int,
      eos_token_id: int,
      conv_dilation: int,
      rms_norm_eps: float,
      rms_norm_offset: float,
  ) -> tuple[jax.Array, jax.Array]:
    assert self.op_impl_jax is not None, "Forward op module not set."
    lib = self.op_impl_jax
    return lib.ple_gate_conv_pallas(
        key,
        value,
        hidden_states,
        input_ids,
        pool,
        block_ids,
        has_history,
        query_start_loc,
        lib.GateConvWeights.prepare(
            w_norm_key,
            w_norm_query,
            w_norm_conv,
            w_conv,
            rms_norm_offset=rms_norm_offset,
        ),
        eos_token_id=eos_token_id,
        num_streams=w_norm_key.shape[0],
        conv_dilation=conv_dilation,
        rms_norm_eps=rms_norm_eps,
        pages_per_block=pages_per_block,
        write_block_ids=write_block_ids,
        checkpoint_block_ids=checkpoint_block_ids if has_checkpoints else None,
        checkpoint_offsets=checkpoint_offsets if has_checkpoints else None,
    )

  def _fake_impl(
      self,
      key: torch.Tensor,
      value: torch.Tensor,
      hidden_states: torch.Tensor,
      input_ids: torch.Tensor,
      pool: torch.Tensor,
      *args: Any,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Meta implementation for symbolic shape tracing in torch.compile."""
    del key, value, input_ids, args
    return torch.empty_like(hidden_states), torch.empty_like(pool)

  @override
  def __call__(
      self,
      key: torch.Tensor,
      value: torch.Tensor,
      hidden_states: torch.Tensor,
      input_ids: torch.Tensor,
      pool: torch.Tensor,
      block_ids: torch.Tensor,
      has_history: torch.Tensor,
      query_start_loc: torch.Tensor,
      norm_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
      conv_weight: torch.Tensor,
      *,
      eos_token_id: int,
      conv_dilation: int = 3,
      rms_norm_eps: float = 1e-6,
      rms_norm_offset: float = 1.0,
      pages_per_block: int = 1,
      write_block_ids: torch.Tensor | None = None,
      checkpoint_block_ids: torch.Tensor | None = None,
      checkpoint_offsets: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (hidden_states + PLE delta, pool with the new request states).

    Args are as for `ple_gate_conv.ple_gate_conv_pallas`, with the weights
    untiled: `norm_weights` are the key, query and conv GemmaRMSNorm weights,
    each [num_streams, D], and `conv_weight` is the depthwise conv's
    [num_streams * D, K]. `pool` (argument 4) is donated: use the returned pool,
    not the input handle.
    """
    if write_block_ids is None:
      write_block_ids = block_ids
    elif write_block_ids.shape != block_ids.shape:
      raise ValueError(
          f"write_block_ids must have shape {tuple(block_ids.shape)}, got"
          f" {tuple(write_block_ids.shape)}."
      )
    has_checkpoints = checkpoint_block_ids is not None
    if has_checkpoints != (checkpoint_offsets is not None):
      raise ValueError("Pass both checkpoint_block_ids and checkpoint_offsets.")
    if not has_checkpoints:  # Placeholders; the kernel ignores them.
      checkpoint_block_ids = checkpoint_offsets = block_ids
    else:
      assert checkpoint_block_ids is not None and checkpoint_offsets is not None
      if checkpoint_block_ids.shape != checkpoint_offsets.shape:
        raise ValueError(
            "checkpoint_block_ids and checkpoint_offsets must have the same"
            f" shape, got {tuple(checkpoint_block_ids.shape)} and"
            f" {tuple(checkpoint_offsets.shape)}."
        )
    assert self._torch_tokamax_op is not None, "Forward op not registered."
    return self._torch_tokamax_op(
        key,
        value,
        hidden_states,
        input_ids,
        pool,
        block_ids,
        has_history,
        query_start_loc,
        *norm_weights,
        conv_weight,
        write_block_ids,
        checkpoint_block_ids,
        checkpoint_offsets,
        has_checkpoints,
        pages_per_block,
        eos_token_id,
        conv_dilation,
        rms_norm_eps,
        rms_norm_offset,
    )


class _PallasMosaicTpuPleContext(torch_op.TorchOp[None]):
  """`ple_gate_conv.pool_to_context` wrapped for PyTorch."""

  def __init__(self) -> None:
    torch_op.TorchOp.__init__(self)
    self.jax_op_name = "pallas_mosaic_tpu_ple_context"
    self.op_impl_jax = ple_gate_conv
    self.fake_impl = self._fake_impl

  @override
  def op_impl_call_config_setup(
      self, *args: Any, config: Any = None, **kwargs: Any
  ) -> None:
    del args, config, kwargs

  @override
  def op_impl_call(
      self,
      pool: jax.Array,
      block_ids: jax.Array,
      hc_hidden: int,
      pages_per_block: int,
  ) -> jax.Array:
    assert self.op_impl_jax is not None, "Forward op module not set."
    return self.op_impl_jax.pool_to_context(
        pool, block_ids, hc_hidden, pages_per_block
    )

  def _fake_impl(
      self,
      pool: torch.Tensor,
      block_ids: torch.Tensor,
      hc_hidden: int,
      pages_per_block: int,
  ) -> torch.Tensor:
    """Meta implementation for symbolic shape tracing in torch.compile."""
    del hc_hidden, pages_per_block
    return pool.new_empty((block_ids.shape[0], 2), dtype=torch.int32)

  @override
  def __call__(
      self,
      pool: torch.Tensor,
      block_ids: torch.Tensor,
      *,
      hc_hidden: int,
      pages_per_block: int = 1,
  ) -> torch.Tensor:
    """i32 [R, 2]: the last 2 token ids saved in each request's block."""
    assert self._torch_tokamax_op is not None, "Forward op not registered."
    return self._torch_tokamax_op(pool, block_ids, hc_hidden, pages_per_block)


# Singleton instances.
PallasMosaicTpuPleGateConv = _PallasMosaicTpuPleGateConv()  # pylint: disable=invalid-name
PallasMosaicTpuPleContext = _PallasMosaicTpuPleContext()  # pylint: disable=invalid-name
