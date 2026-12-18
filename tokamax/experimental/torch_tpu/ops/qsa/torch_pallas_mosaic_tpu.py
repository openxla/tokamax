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
"""PyTorch op for query-selected sparse attention (QSA) on TPU.

`qsa.qsa_attention` is a plain function with no tuning config, so this op
skips TorchOp's config setup.
"""

from collections.abc import Sequence
import dataclasses
import inspect
from typing import Any, NoReturn, override

import jax
from tokamax._src.ops.batched_rpa.kernel import configs as rpa_configs
from tokamax._src.ops.experimental.qsa.common import config as config_lib
from tokamax._src.ops.experimental.qsa.layer import qsa
from tokamax.experimental.torch_tpu.ops import torch_op
import torch

# Positional indices of the pools in `op_impl_call`. The op returns updated
# pools, so donating the inputs avoids copying them on every call.
_MAIN_POOL_ARGNUM = 5
_INDEX_POOL_ARGNUM = 6
_RAW_RING_ARGNUM = 7


def _to_block_sizes(block_sizes: Sequence[int]) -> rpa_configs.BlockSizes:
  """Converts a sequence of ints to `BlockSizes`."""
  return rpa_configs.BlockSizes(*block_sizes)


def _block_sizes_to_tuple(
    block_sizes: Sequence[int] | rpa_configs.BlockSizes | None,
) -> tuple[int, ...] | None:
  """Converts `BlockSizes` or a sequence of ints to a tuple of ints."""
  if block_sizes is None:
    return None
  if isinstance(block_sizes, rpa_configs.BlockSizes):
    return dataclasses.astuple(block_sizes)
  return tuple(block_sizes)


class _PallasMosaicTpuQsaAttention(torch_op.TorchOp[None]):
  """`qsa.qsa_attention` wrapped for PyTorch."""

  def __init__(self) -> None:
    torch_op.TorchOp.__init__(self)
    self.jax_op_name = "pallas_mosaic_tpu_qsa_attention"
    self.op_impl_jax = qsa
    self.is_vjp = False
    # TODO: support donate_argnames.
    self.donate_argnums = (
        _MAIN_POOL_ARGNUM,
        _INDEX_POOL_ARGNUM,
        _RAW_RING_ARGNUM,
    )
    self.fake_impl = self._fake_impl

  @override
  def get_bound_args(self, *args: Any, **kwargs: Any) -> NoReturn:
    del args, kwargs
    raise NotImplementedError(
        "PallasMosaicTpuQsaAttention does not use Tokamax autotuning configs."
    )

  @override
  def op_impl_call_config_setup(
      self, *args: Any, config: Any = None, **kwargs: Any
  ) -> None:
    del args, config, kwargs

  @override
  def op_impl_call(
      self,
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      index_q: jax.Array,
      index_k: jax.Array,
      main_pool: jax.Array,
      index_pool: jax.Array,
      raw_ring: jax.Array,
      seq_lens: jax.Array,
      query_start_loc: jax.Array,
      block_tables: jax.Array,
      distribution: jax.Array | None = None,
      index_weights: jax.Array | None = None,
      index_norm_weight: jax.Array | None = None,
      index_block_tables: jax.Array | None = None,
      raw_ring_indices: jax.Array | None = None,
      *,
      compress_ratio: int = 4,
      topk_blocks: int = 512,
      rope_dim: int = 0,
      rope_theta: float = 10000.0,
      scale: float | None = None,
      index_scale: float | None = None,
      norm_eps: float = 1e-6,
      kv_layout: str = "head_along_sublane",
      chunk_size: int = 512,
      page_alignment: int = 128,
      decode_block_sizes: tuple[int, ...] | None = None,
      prefill_block_sizes: tuple[int, ...] | None = None,
      prefill_group_size: int = 16,
      max_union_blocks: int | None = None,
      prefill_chunk_groups: int | None = None,
      k_scale: float | None = None,
      v_scale: float | None = None,
      q_scale: float | None = None,
      quantize_p: bool = False,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    assert self.op_impl_jax is not None, "Forward op module not set."
    tilings: dict[str, rpa_configs.BlockSizes] = {}
    if decode_block_sizes is not None:
      tilings["decode_block_sizes"] = _to_block_sizes(decode_block_sizes)
    if prefill_block_sizes is not None:
      tilings["prefill_block_sizes"] = _to_block_sizes(prefill_block_sizes)
    _, num_q_heads, head_dim = q.shape
    _, num_kv_heads, _ = k.shape
    _, index_num_heads, index_head_dim = index_q.shape
    config = config_lib.QsaConfig(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        index_num_heads=index_num_heads,
        index_head_dim=index_head_dim,
        compress_ratio=compress_ratio,
        topk_blocks=topk_blocks,
        rope_dim=rope_dim,
        rope_theta=rope_theta,
        scale=scale,
        index_scale=index_scale,
        norm_eps=norm_eps,
        kv_layout=rpa_configs.KVLayout(kv_layout),
        chunk_size=chunk_size,
        page_alignment=page_alignment,
        prefill_group_size=prefill_group_size,
        max_union_blocks=max_union_blocks,
        prefill_chunk_groups=prefill_chunk_groups,
        **tilings,
    )
    # `jax_op` already jits this method and donates the pools, so call the
    # function underneath `qsa_attention`'s own `jax.jit`.
    qsa_attention = inspect.unwrap(self.op_impl_jax.qsa_attention)
    return qsa_attention(
        q,
        k,
        v,
        index_q,
        index_k,
        main_pool,
        index_pool,
        raw_ring,
        seq_lens,
        query_start_loc,
        block_tables,
        distribution,
        index_weights,
        index_norm_weight,
        index_block_tables,
        raw_ring_indices,
        config=config,
        k_scale=k_scale,
        v_scale=v_scale,
        q_scale=q_scale,
        quantize_p=quantize_p,
    )

  def _fake_impl(
      self,
      q: torch.Tensor,
      k: torch.Tensor,
      v: torch.Tensor,
      index_q: torch.Tensor,
      index_k: torch.Tensor,
      main_pool: torch.Tensor,
      index_pool: torch.Tensor,
      raw_ring: torch.Tensor,
      *args: Any,
      **kwargs: Any,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Meta implementation for symbolic shape tracing in torch.compile."""
    del k, v, index_q, index_k, args, kwargs
    return (
        torch.empty_like(q),
        torch.empty_like(main_pool),
        torch.empty_like(index_pool),
        torch.empty_like(raw_ring),
    )

  @override
  def __call__(
      self,
      q: torch.Tensor,
      k: torch.Tensor,
      v: torch.Tensor,
      index_q: torch.Tensor,
      index_k: torch.Tensor,
      main_pool: torch.Tensor,
      index_pool: torch.Tensor,
      raw_ring: torch.Tensor,
      seq_lens: torch.Tensor,
      query_start_loc: torch.Tensor,
      block_tables: torch.Tensor,
      distribution: torch.Tensor | None = None,
      index_weights: torch.Tensor | None = None,
      index_norm_weight: torch.Tensor | None = None,
      index_block_tables: torch.Tensor | None = None,
      raw_ring_indices: torch.Tensor | None = None,
      *,
      compress_ratio: int = 4,
      topk_blocks: int = 512,
      rope_dim: int = 0,
      rope_theta: float = 10000.0,
      scale: float | None = None,
      index_scale: float | None = None,
      norm_eps: float = 1e-6,
      kv_layout: str = "head_along_sublane",
      chunk_size: int = 512,
      page_alignment: int = 128,
      decode_block_sizes: Sequence[int] | rpa_configs.BlockSizes | None = None,
      prefill_block_sizes: Sequence[int] | rpa_configs.BlockSizes | None = None,
      prefill_group_size: int = 16,
      max_union_blocks: int | None = None,
      prefill_chunk_groups: int | None = None,
      k_scale: float | None = None,
      v_scale: float | None = None,
      q_scale: float | None = None,
      quantize_p: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(out, main_pool, index_pool, raw_ring)` after one QSA step.

    Tensor arguments and the result are as for `qsa.qsa_attention`. The
    keyword arguments are the fields of `QsaConfig`, whose head counts and
    head dims are inferred from `q`, `k` and `index_q`, plus the scales and
    `quantize_p` of `qsa.qsa_attention`. `None` block sizes use the
    `QsaConfig` defaults.

    Pass `prefill_group_size=1` for decode-only steps to skip the runtime
    grouped-prefill dispatch.

    `main_pool` (argument 5), `index_pool` (argument 6) and `raw_ring`
    (argument 7) are donated: the input handles are invalid after the call, so
    use the returned `(out, main_pool, index_pool, raw_ring)` tuple.
    """
    assert self._torch_tokamax_op is not None, "Forward op not registered."
    return self._torch_tokamax_op(
        q,
        k,
        v,
        index_q,
        index_k,
        main_pool,
        index_pool,
        raw_ring,
        seq_lens,
        query_start_loc,
        block_tables,
        distribution,
        index_weights,
        index_norm_weight,
        index_block_tables,
        raw_ring_indices,
        compress_ratio=compress_ratio,
        topk_blocks=topk_blocks,
        rope_dim=rope_dim,
        rope_theta=rope_theta,
        scale=scale,
        index_scale=index_scale,
        norm_eps=norm_eps,
        kv_layout=kv_layout,
        chunk_size=chunk_size,
        page_alignment=page_alignment,
        decode_block_sizes=_block_sizes_to_tuple(decode_block_sizes),
        prefill_block_sizes=_block_sizes_to_tuple(prefill_block_sizes),
        prefill_group_size=prefill_group_size,
        max_union_blocks=max_union_blocks,
        prefill_chunk_groups=prefill_chunk_groups,
        k_scale=k_scale,
        v_scale=v_scale,
        q_scale=q_scale,
        quantize_p=quantize_p,
    )


# pylint: disable=invalid-name  # Matches TorchOp singleton naming.
PallasMosaicTpuQsaAttention = _PallasMosaicTpuQsaAttention()
# pylint: enable=invalid-name
