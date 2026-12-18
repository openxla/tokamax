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
"""Tests for the PyTorch QSA op against the JAX `qsa_attention`."""

from collections.abc import Mapping
from typing import Any
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.batched_rpa.kernel import configs as rpa_configs
from tokamax._src.ops.batched_rpa.kernel import wrapper as rpa_wrapper
from tokamax._src.ops.experimental.qsa.common import config as config_lib
from tokamax._src.ops.experimental.qsa.layer import qsa
from tokamax.experimental.torch_tpu import ops as torch_tpu_ops
from tokamax.experimental.torch_tpu.ops import torch_test_utils
from tokamax.experimental.torch_tpu.ops import torch_utils
from tokamax.experimental.torch_tpu.ops.qsa import torch_pallas_mosaic_tpu
import torch
from torch._subclasses import fake_tensor
import torch_tpu  # pylint: disable=unused-import  # Registers the TPU device.

_Op = torch_pallas_mosaic_tpu.PallasMosaicTpuQsaAttention

_PAGE_SIZE = 64
_HEAD_DIM = 256
_NUM_KV_HEADS = 1
_NUM_Q_HEADS = 4
_INDEX_NUM_HEADS = 4
_INDEX_HEAD_DIM = 128
_COMPRESS_RATIO = 4
# Raw-key ring entries per request: the open block plus up to 3 rejected
# speculative tokens.
_RING_SIZE = 8
_FP8_KWARGS = {
    "k_scale": 0.02,
    "v_scale": 0.02,
    "q_scale": 0.5,
    "quantize_p": True,
}
# Static `QsaConfig` overrides shared by the JAX and PyTorch calls.
_BASE_CONFIG = {"rope_dim": 64}
_POOL_NAMES = ("main_pool", "index_pool", "raw_ring")


def _make_inputs(
    requests: tuple[tuple[int, int], ...],
    kv_dtype: jax.typing.DTypeLike,
    *,
    num_tokens: int | None = None,
    num_decode: int | None = None,
    weighted: bool = False,
    index_blocks_per_page: int | None = None,
    permute_ring: bool = False,
    seed: int = 0,
) -> dict[str, jax.Array | None]:
  """Returns random `qsa_attention` tensor arguments, in positional order.

  Args:
    requests: `(history_len, q_len)` per request.
    kv_dtype: Main pool dtype.
    num_tokens: Padded number of token rows (`None`: no padding).
    num_decode: Decode requests in `distribution` (`None`: no distribution).
    weighted: Whether to pass indexer and RMSNorm weights.
    index_blocks_per_page: Compressed keys per index page under separate index
      page tables. `None` shares the main block tables.
    permute_ring: Whether to assign shuffled ring slots (with spares).
    seed: Random seed.
  """
  rng = np.random.default_rng(seed)

  def normal(shape, dtype=jnp.bfloat16):
    return jnp.asarray(rng.normal(size=shape), jnp.float32).astype(dtype)

  num_seqs = len(requests)
  hist = np.array([h for h, _ in requests], np.int32)
  q_lens = np.array([n for _, n in requests], np.int32)
  seq_lens = hist + q_lens
  # One spare page per request leaves room for a following step.
  pages_per_seq = -(-int(seq_lens.max()) // _PAGE_SIZE) + 1
  num_pages = num_seqs * pages_per_seq + 3
  tables = rng.permutation(num_pages)[: num_seqs * pages_per_seq]
  tables = tables.reshape(num_seqs, pages_per_seq).astype(np.int32)

  index_block_tables = None
  if index_blocks_per_page is None:
    blocks_per_page = _PAGE_SIZE // _COMPRESS_RATIO
    num_index_pages = num_pages
  else:
    blocks_per_page = index_blocks_per_page
    index_pages = -(
        -pages_per_seq * _PAGE_SIZE // (blocks_per_page * _COMPRESS_RATIO)
    )
    num_index_pages = num_seqs * index_pages + 2
    index_tables = rng.permutation(num_index_pages)[: num_seqs * index_pages]
    index_block_tables = jnp.asarray(
        index_tables.reshape(num_seqs, index_pages), jnp.int32
    )

  num_ring_slots = num_seqs
  raw_ring_indices = None
  if permute_ring:
    num_ring_slots += 3
    raw_ring_indices = jnp.asarray(
        rng.permutation(num_ring_slots)[:num_seqs], jnp.int32
    )

  distribution = None
  if num_decode is not None:
    distribution = jnp.array([num_decode, num_decode, num_seqs], jnp.int32)

  num_tokens = num_tokens or int(q_lens.sum())
  index_weights = index_norm_weight = None
  if weighted:
    index_weights = jnp.asarray(
        rng.uniform(0.05, 0.2, size=(num_tokens, _INDEX_NUM_HEADS)),
        jnp.float32,
    )
    index_norm_weight = jnp.asarray(
        rng.uniform(0.5, 1.5, size=(_INDEX_HEAD_DIM,)), jnp.float32
    )
  main_pool_shape = rpa_wrapper.get_kv_cache_shape(
      num_pages, _PAGE_SIZE, _NUM_KV_HEADS, _HEAD_DIM, kv_dtype
  )
  return dict(
      q=normal((num_tokens, _NUM_Q_HEADS, _HEAD_DIM)),
      k=normal((num_tokens, _NUM_KV_HEADS, _HEAD_DIM)),
      v=normal((num_tokens, _NUM_KV_HEADS, _HEAD_DIM)),
      index_q=normal((num_tokens, _INDEX_NUM_HEADS, _INDEX_HEAD_DIM)),
      index_k=normal((num_tokens, _INDEX_HEAD_DIM)),
      main_pool=normal(main_pool_shape, kv_dtype),
      index_pool=normal(
          (num_index_pages, blocks_per_page // 2, 2, _INDEX_HEAD_DIM)
      ),
      raw_ring=normal((num_ring_slots, _RING_SIZE, _INDEX_HEAD_DIM)),
      seq_lens=jnp.asarray(seq_lens),
      query_start_loc=jnp.asarray(
          np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32
      ),
      block_tables=jnp.asarray(tables),
      distribution=distribution,
      index_weights=index_weights,
      index_norm_weight=index_norm_weight,
      index_block_tables=index_block_tables,
      raw_ring_indices=raw_ring_indices,
  )


def _next_step(
    inputs: Mapping[str, jax.Array | None], q_lens: tuple[int, ...], seed: int
) -> dict[str, jax.Array | None]:
  """Returns the next step's inputs, with pools unset, over the same pages."""
  rng = np.random.default_rng(seed)

  def normal(shape):
    return jnp.asarray(rng.normal(size=shape), jnp.bfloat16)

  num_tokens = sum(q_lens)
  seq_lens = inputs["seq_lens"]
  assert seq_lens is not None
  step = dict(inputs)
  step.update(
      q=normal((num_tokens, _NUM_Q_HEADS, _HEAD_DIM)),
      k=normal((num_tokens, _NUM_KV_HEADS, _HEAD_DIM)),
      v=normal((num_tokens, _NUM_KV_HEADS, _HEAD_DIM)),
      index_q=normal((num_tokens, _INDEX_NUM_HEADS, _INDEX_HEAD_DIM)),
      index_k=normal((num_tokens, _INDEX_HEAD_DIM)),
      seq_lens=seq_lens + jnp.asarray(q_lens, jnp.int32),
      query_start_loc=jnp.asarray(
          np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32
      ),
      index_weights=None,
      **dict.fromkeys(_POOL_NAMES),
  )
  return step


def _to_torch(val: Any) -> Any:
  """Copies JAX arrays to independent TPU tensors, keeping dict order."""
  if isinstance(val, Mapping):
    # Not `jax.tree.map`, which sorts dict keys.
    return {name: _to_torch(x) for name, x in val.items()}
  if isinstance(val, tuple):
    return tuple(_to_torch(x) for x in val)
  if not isinstance(val, jax.Array):
    return val
  if val.dtype == jnp.float8_e4m3fn:
    # Read raw fp8 bytes on host; XLA bitcast(f8 -> u8) canonicalizes
    # 0xFF -> 0x7F on TPU.
    bits = np.asarray(val).view(np.uint8).copy()
    return torch.from_numpy(bits).view(torch.float8_e4m3fn).to("tpu")
  return torch_test_utils.jax_to_torch(val)


def _clone(x: torch.Tensor) -> torch.Tensor:
  """Returns a copy of `x` that does not share its device buffer."""
  return x.cpu().to(x.device)


def _np(val: torch.Tensor | jax.Array) -> np.ndarray:
  """Returns the raw bits of `val` as a NumPy array."""
  if isinstance(val, torch.Tensor):
    val = val.cpu()
    if val.dtype == torch.bfloat16:
      val = val.view(torch.int16)
    elif val.dtype == torch.float8_e4m3fn:
      val = val.view(torch.uint8)
    return val.numpy()
  if val.dtype == jnp.bfloat16:
    return np.asarray(val).view(np.int16)
  if val.dtype == jnp.float8_e4m3fn:
    return np.asarray(val).view(np.uint8)
  return np.asarray(val)


def _jax_config(
    inputs: Mapping[str, Any], **kwargs: Any
) -> config_lib.QsaConfig:
  q, k, index_q = inputs["q"], inputs["k"], inputs["index_q"]
  return config_lib.QsaConfig(
      num_q_heads=q.shape[1],
      num_kv_heads=k.shape[1],
      head_dim=q.shape[2],
      index_num_heads=index_q.shape[1],
      index_head_dim=index_q.shape[2],
      **kwargs,
  )


def _jax_qsa(
    inputs: Mapping[str, Any],
    config: Mapping[str, Any],
    scales: Mapping[str, Any],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  return qsa.qsa_attention(
      *inputs.values(), config=_jax_config(inputs, **config), **scales
  )


class PallasMosaicTpuQsaAttentionTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Pallas Mosaic TPU kernels require a TPU backend.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("Only supported on TPU generation 7+.")

  def _call_torch(self, inputs, **kwargs):
    """Runs the torch op and checks that every pool was donated."""
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      result = _Op(*inputs.values(), **kwargs)
    donation_warnings = [
        str(w.message) for w in caught if "donat" in str(w.message).lower()
    ]
    self.assertEmpty(donation_warnings)
    return result

  def _assert_same(self, got, want):
    names = ("out", *_POOL_NAMES)
    for name, got_val, want_val in zip(names, got, want, strict=True):
      self.assertEqual(tuple(got_val.shape), want_val.shape, msg=name)
      np.testing.assert_array_equal(_np(got_val), _np(want_val), err_msg=name)

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_dense_bf16",
          requests=((0, 1), (516, 1), (2050, 1)),
      ),
      dict(
          testcase_name="decode_sparse_bf16",
          requests=((2051, 1), (3000, 1), (4095, 1)),
      ),
      dict(testcase_name="prefill_bf16", requests=((0, 64), (2020, 48))),
      dict(
          testcase_name="mixed_with_padding_bf16",
          requests=((100, 1), (2999, 1), (0, 40), (2040, 24)),
          input_kwargs=dict(num_tokens=80, num_decode=2),
      ),
      dict(
          testcase_name="decode_sparse_fp8",
          requests=((2051, 1), (3000, 1), (4095, 1)),
          kv_dtype=jnp.float8_e4m3fn,
      ),
      dict(
          testcase_name="mixed_with_padding_fp8",
          requests=((100, 1), (2999, 1), (0, 40), (2040, 24)),
          kv_dtype=jnp.float8_e4m3fn,
          input_kwargs=dict(num_tokens=80, num_decode=2),
      ),
      dict(
          testcase_name="optional_tensors_bf16",
          requests=((2051, 1), (100, 1), (2020, 48), (0, 30)),
          input_kwargs=dict(
              num_decode=2,
              weighted=True,
              index_blocks_per_page=64,
              permute_ring=True,
          ),
      ),
      dict(
          testcase_name="optional_tensors_fp8",
          requests=((2051, 1), (100, 1), (2020, 48), (0, 30)),
          kv_dtype=jnp.float8_e4m3fn,
          input_kwargs=dict(
              num_decode=2,
              weighted=True,
              index_blocks_per_page=64,
              permute_ring=True,
          ),
      ),
      dict(
          testcase_name="static_overrides",
          requests=((2051, 1), (3000, 1), (0, 40)),
          config=dict(
              rope_theta=500000.0,
              scale=0.05,
              index_scale=0.1,
              norm_eps=1e-5,
              chunk_size=256,
              decode_block_sizes=rpa_configs.BlockSizes(
                  bq_sz=1, bq_c_sz=1, bkv_sz=256, batch_size=2
              ),
              prefill_block_sizes=rpa_configs.BlockSizes(
                  bq_sz=16, bq_c_sz=16, bkv_sz=128, batch_size=1
              ),
          ),
          # Block sizes as plain tuples for the decode branch.
          torch_overrides=dict(decode_block_sizes=(1, 1, 256, 2)),
      ),
      dict(
          testcase_name="prefill_group_size_1",
          requests=((0, 64), (2020, 48)),
          config=dict(prefill_group_size=1),
      ),
      dict(
          testcase_name="prefill_group_size_1_decode",
          requests=((2051, 1), (3000, 1), (4095, 1)),
          config=dict(prefill_group_size=1),
      ),
      dict(
          testcase_name="union_blocks_and_chunk_groups",
          requests=((0, 64), (2020, 48)),
          config=dict(
              prefill_group_size=8,
              max_union_blocks=1024,
              prefill_chunk_groups=4,
          ),
      ),
  )
  def test_matches_jax(
      self,
      requests,
      kv_dtype=jnp.bfloat16,
      input_kwargs=None,
      config=None,
      torch_overrides=None,
  ):
    inputs = _make_inputs(requests, kv_dtype, **(input_kwargs or {}))
    is_fp8 = jnp.dtype(kv_dtype).itemsize == 1
    scales = _FP8_KWARGS if is_fp8 else {}
    config = {**_BASE_CONFIG, **(config or {})}
    # Copy everything to torch first: the JAX call donates its pools.
    torch_inputs = _to_torch(inputs)
    want = _jax_qsa(inputs, config, scales)
    got = self._call_torch(
        torch_inputs, **(config | scales | (torch_overrides or {}))
    )
    self._assert_same(got, want)

  @parameterized.named_parameters(
      dict(
          testcase_name="default",
          kwargs={},
          expected=dict(
              prefill_group_size=16,
              max_union_blocks=None,
              prefill_chunk_groups=None,
          ),
      ),
      dict(
          testcase_name="explicit",
          kwargs=dict(
              prefill_group_size=1,
              max_union_blocks=1024,
              prefill_chunk_groups=4,
          ),
          expected=dict(
              prefill_group_size=1,
              max_union_blocks=1024,
              prefill_chunk_groups=4,
          ),
      ),
  )
  def test_forwards_grouped_prefill_config(self, kwargs, expected):
    # 3 tokens over 3 request slots: a decode-sized step.
    num_tokens = max_num_seqs = 3
    configs = []

    def fake_qsa_attention(*args, config, **unused_kwargs):
      configs.append(config)
      return args[0], *args[5:8]

    bf16 = jnp.bfloat16
    pool = jnp.zeros((1,), bf16)
    with mock.patch.object(qsa, "qsa_attention", fake_qsa_attention):
      _Op.op_impl_call(
          jnp.zeros((num_tokens, _NUM_Q_HEADS, _HEAD_DIM), bf16),
          jnp.zeros((num_tokens, _NUM_KV_HEADS, _HEAD_DIM), bf16),
          jnp.zeros((num_tokens, _NUM_KV_HEADS, _HEAD_DIM), bf16),
          jnp.zeros((num_tokens, _INDEX_NUM_HEADS, _INDEX_HEAD_DIM), bf16),
          jnp.zeros((num_tokens, _INDEX_HEAD_DIM), bf16),
          pool,
          pool,
          pool,
          jnp.zeros((max_num_seqs,), jnp.int32),
          jnp.zeros((max_num_seqs + 1,), jnp.int32),
          jnp.zeros((max_num_seqs, 1), jnp.int32),
          **kwargs,
      )
    self.assertLen(configs, 1)
    for name, value in expected.items():
      self.assertEqual(getattr(configs[0], name), value, msg=name)

  @parameterized.named_parameters(
      ("bf16", jnp.bfloat16), ("fp8", jnp.float8_e4m3fn)
  )
  def test_consecutive_steps_reuse_donated_pools(self, kv_dtype):
    is_fp8 = jnp.dtype(kv_dtype).itemsize == 1
    scales = _FP8_KWARGS if is_fp8 else {}
    step1 = _make_inputs(
        ((1001, 3), (2041, 3)),
        kv_dtype,
        index_blocks_per_page=8,
        permute_ring=True,
    )
    step2 = _next_step(step1, (1, 2), seed=1)
    torch_step1, torch_step2 = _to_torch((step1, step2))

    want1 = _jax_qsa(step1, _BASE_CONFIG, scales)
    want2 = _jax_qsa(
        step2 | dict(zip(_POOL_NAMES, want1[1:])), _BASE_CONFIG, scales
    )
    got1 = self._call_torch(torch_step1, **_BASE_CONFIG, **scales)
    got2 = self._call_torch(
        torch_step2 | dict(zip(_POOL_NAMES, got1[1:])),
        **_BASE_CONFIG,
        **scales,
    )
    np.testing.assert_array_equal(_np(got1[0]), _np(want1[0]))
    self._assert_same(got2, want2)

  def test_torch_compile_matches_jax(self):
    step1 = _make_inputs(
        ((2051, 1), (100, 1), (0, 30)), jnp.bfloat16, num_decode=2
    )
    step2 = _next_step(step1, (1, 1, 30), seed=1)
    torch_step1, torch_step2 = _to_torch((step1, step2))
    want1 = _jax_qsa(step1, _BASE_CONFIG, {})
    want2 = _jax_qsa(
        step2 | dict(zip(_POOL_NAMES, want1[1:])), _BASE_CONFIG, {}
    )

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_step(*args):
      return _Op(*args, **_BASE_CONFIG)

    # The eager call donates its pools, so give it its own copies.
    eager_pools = [_clone(torch_step1[name]) for name in _POOL_NAMES]
    eager1 = self._call_torch(
        torch_step1 | dict(zip(_POOL_NAMES, eager_pools)), **_BASE_CONFIG
    )
    got1 = compiled_step(*torch_step1.values())
    # Check step 1 before step 2 donates its pools.
    self._assert_same(got1, eager1)
    np.testing.assert_array_equal(_np(got1[0]), _np(want1[0]))
    got2 = compiled_step(
        *(torch_step2 | dict(zip(_POOL_NAMES, got1[1:]))).values()
    )
    self._assert_same(got2, want2)

  @parameterized.named_parameters(
      ("bf16", torch.bfloat16), ("fp8", torch.float8_e4m3fn)
  )
  def test_fake_impl_shapes(self, pool_dtype):
    main_pool_shape = (40, _PAGE_SIZE, 1, 2, _HEAD_DIM)
    index_pool_shape = (40, 8, 2, _INDEX_HEAD_DIM)
    raw_ring_shape = (3, _RING_SIZE, _INDEX_HEAD_DIM)
    with fake_tensor.FakeTensorMode():
      bf16 = dict(dtype=torch.bfloat16)
      i32 = dict(dtype=torch.int32)
      out, main_pool, index_pool, raw_ring = _Op(
          torch.empty((12, _NUM_Q_HEADS, _HEAD_DIM), **bf16),
          torch.empty((12, _NUM_KV_HEADS, _HEAD_DIM), **bf16),
          torch.empty((12, _NUM_KV_HEADS, _HEAD_DIM), **bf16),
          torch.empty((12, _INDEX_NUM_HEADS, _INDEX_HEAD_DIM), **bf16),
          torch.empty((12, _INDEX_HEAD_DIM), **bf16),
          torch.empty(main_pool_shape, dtype=pool_dtype),
          torch.empty(index_pool_shape, **bf16),
          torch.empty(raw_ring_shape, **bf16),
          torch.empty((3,), **i32),
          torch.empty((4,), **i32),
          torch.empty((3, 13), **i32),
          torch.empty((3,), **i32),
          rope_dim=64,
      )
    self.assertEqual(tuple(out.shape), (12, _NUM_Q_HEADS, _HEAD_DIM))
    self.assertEqual(out.dtype, torch.bfloat16)
    self.assertEqual(tuple(main_pool.shape), main_pool_shape)
    self.assertEqual(main_pool.dtype, pool_dtype)
    self.assertEqual(tuple(index_pool.shape), index_pool_shape)
    self.assertEqual(index_pool.dtype, torch.bfloat16)
    self.assertEqual(tuple(raw_ring.shape), raw_ring_shape)
    self.assertEqual(raw_ring.dtype, torch.bfloat16)

  def test_fake_impl_symbolic_num_tokens(self):

    class _Module(torch.nn.Module):

      def forward(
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
      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _Op(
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
            rope_dim=64,
        )

    num_tokens = torch.export.Dim("num_tokens", min=2, max=1024)
    main_pool_shape = (40, _PAGE_SIZE, 1, 2, _HEAD_DIM)
    index_pool_shape = (40, 8, 2, _INDEX_HEAD_DIM)
    raw_ring_shape = (3, _RING_SIZE, _INDEX_HEAD_DIM)
    bf16 = dict(dtype=torch.bfloat16)
    args = (
        torch.ones((12, _NUM_Q_HEADS, _HEAD_DIM), **bf16),
        torch.ones((12, _NUM_KV_HEADS, _HEAD_DIM), **bf16),
        torch.ones((12, _NUM_KV_HEADS, _HEAD_DIM), **bf16),
        torch.ones((12, _INDEX_NUM_HEADS, _INDEX_HEAD_DIM), **bf16),
        torch.ones((12, _INDEX_HEAD_DIM), **bf16),
        torch.zeros(main_pool_shape, dtype=torch.float8_e4m3fn),
        torch.zeros(index_pool_shape, **bf16),
        torch.zeros(raw_ring_shape, **bf16),
        torch.tensor([4, 4, 4], dtype=torch.int32),
        torch.tensor([0, 4, 8, 12], dtype=torch.int32),
        torch.zeros((3, 13), dtype=torch.int32),
    )
    tokens = {0: num_tokens}
    exported = torch.export.export(
        _Module(),
        args,
        dynamic_shapes=(tokens,) * 5 + (None,) * 6,
    )
    op_nodes = [
        node
        for node in exported.graph.nodes
        if node.op == "call_function" and _Op.jax_op_name in str(node.target)
    ]
    self.assertLen(op_nodes, 1)
    out, main_pool, index_pool, raw_ring = op_nodes[0].meta["val"]
    self.assertIsInstance(out.shape[0], torch.SymInt)
    self.assertEqual(tuple(out.shape[1:]), (_NUM_Q_HEADS, _HEAD_DIM))
    self.assertEqual(out.dtype, torch.bfloat16)
    self.assertEqual(tuple(main_pool.shape), main_pool_shape)
    self.assertEqual(main_pool.dtype, torch.float8_e4m3fn)
    self.assertEqual(tuple(index_pool.shape), index_pool_shape)
    self.assertEqual(index_pool.dtype, torch.bfloat16)
    self.assertEqual(tuple(raw_ring.shape), raw_ring_shape)
    self.assertEqual(raw_ring.dtype, torch.bfloat16)

  def test_get_bound_args_raises(self):
    with self.assertRaisesRegex(NotImplementedError, "autotuning configs"):
      _Op.get_bound_args()
    with self.assertRaisesRegex(NotImplementedError, "autotuning configs"):
      torch_utils.get_configs(_Op)

  def test_top_level_export(self):
    self.assertIs(torch_tpu_ops.qsa_attention, _Op)


if __name__ == "__main__":
  absltest.main()
