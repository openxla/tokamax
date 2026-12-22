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
"""CPU tests for jagged HSTU attention."""

from __future__ import annotations

import collections
from collections.abc import Iterator, Sequence
import contextlib
import itertools
import math
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import pydantic
from tokamax._src.autotuning import autotuner as autotuner_lib
from tokamax._src.autotuning import cache as cache_lib
from tokamax._src.ops.experimental.jagged_hstu import api
from tokamax._src.ops.experimental.jagged_hstu import arg_specs
from tokamax._src.ops.experimental.jagged_hstu import base
from tokamax._src.ops.experimental.jagged_hstu import bwd_kernel
from tokamax._src.ops.experimental.jagged_hstu import common
from tokamax._src.ops.experimental.jagged_hstu import fwd_kernel
from tokamax._src.ops.experimental.jagged_hstu import jagged_hstu_attention_reference_utils as reference_utils
from tokamax._src.ops.experimental.jagged_hstu import pallas_mosaic_tpu
from tokamax._src.ops.experimental.jagged_hstu import pallas_mosaic_tpu_vjp


def _lower_jaxpr(value: Any) -> Any:
  jaxpr = getattr(value, 'jaxpr', value)
  if getattr(jaxpr, 'is_high', False):
    return jax.interpreters.partial_eval.lower_jaxpr2(jaxpr)
  return jaxpr


def _nested_eqns(root: Any, primitive_name: str) -> list[Any]:
  """Collects all equations named `primitive_name` across nested jaxprs."""
  matches = []
  seen: set[int] = set()
  queue: collections.deque[Any] = collections.deque([root])
  while queue:
    node = queue.popleft()
    if isinstance(node, jax.extend.core.Jaxpr):
      node = _lower_jaxpr(node)
      if id(node) in seen:
        continue
      seen.add(id(node))
      for eqn in node.eqns:
        if eqn.primitive.name == primitive_name:
          matches.append(eqn)
        queue.extend(eqn.params.values())
    elif isinstance(node, jax.extend.core.ClosedJaxpr):
      queue.append(node.jaxpr)
    elif isinstance(node, dict):
      queue.extend(node.values())
    elif isinstance(node, (list, tuple)):
      queue.extend(node)
  return matches


@contextlib.contextmanager
def _abstract_tpu_mesh(
    device_kind: str = 'TPU7x', *, num_cores: int = 1
) -> Iterator[None]:
  tpu_device = jax.sharding.AbstractDevice(
      device_kind=device_kind, num_cores=num_cores, platform='tpu'
  )
  with jax.sharding.use_abstract_mesh(
      jax.sharding.AbstractMesh((), (), abstract_device=tpu_device)
  ):
    yield


def _explicit_numpy_jagged_hstu_oracle(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    lengths: Sequence[int],
    num_targets: Sequence[int],
    alpha: float,
    inv_n: float,
) -> np.ndarray:
  """Independent float64 loop-over-sequences oracle for HSTU attention."""
  q64 = q.astype(np.float64)
  k64 = k.astype(np.float64)
  v64 = v.astype(np.float64)
  outputs = []
  cursor = 0
  for length, targets in zip(lengths, num_targets, strict=True):
    if length == 0:
      continue
    q_seq = q64[cursor : cursor + length]  # [L, H, Dqk]
    k_seq = k64[cursor : cursor + length]  # [L, H, Dqk]
    v_seq = v64[cursor : cursor + length]  # [L, H, Dv]
    cursor += length

    history_len = length - targets
    out_seq = np.zeros_like(v_seq)
    for head in range(q_seq.shape[1]):
      scores = (q_seq[:, head, :] @ k_seq[:, head, :].T) * alpha
      silu_scores = scores / (1.0 + np.exp(-scores))
      weights = silu_scores * inv_n
      for q_idx in range(length):
        for k_idx in range(length):
          q_id = min(q_idx, history_len)
          k_id = min(k_idx, history_len)
          keep = (q_idx == k_idx) or (q_id > k_id)
          if not keep:
            weights[q_idx, k_idx] = 0.0
      out_seq[:, head, :] = weights @ v_seq[:, head, :]
    outputs.append(out_seq)

  if not outputs:
    return np.zeros((0, q.shape[1], v.shape[2]), dtype=np.float32)
  return np.concatenate(outputs, axis=0).astype(np.float32)


def _make_packed_inputs(
    lengths: Sequence[int],
    *,
    heads: int = 2,
    dqk: int = 8,
    dv: int = 6,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Creates random float32 packed Q/K/V tensors and cumulative offsets."""
  rng = np.random.default_rng(seed)
  total = sum(lengths)
  q = jnp.asarray(rng.standard_normal((total, heads, dqk), dtype=np.float32))
  k = jnp.asarray(rng.standard_normal((total, heads, dqk), dtype=np.float32))
  v = jnp.asarray(rng.standard_normal((total, heads, dv), dtype=np.float32))
  offsets = jnp.cumsum(jnp.asarray([0, *lengths], dtype=jnp.int32))
  return q, k, v, offsets


def _native_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    offsets: jax.Array,
    targets: jax.Array,
    *,
    max_seq_len: int,
    scale: float | None = None,
    inv_n: float | jax.Array | None = None,
    block_q: int | None = None,
    block_k: int | None = None,
    config: pallas_mosaic_tpu.Config | None = None,
) -> jax.Array:
  if config is None and (block_q is not None or block_k is not None):
    cfg_kwargs = {}
    if block_q is not None:
      cfg_kwargs['block_q'] = block_q
    if block_k is not None:
      cfg_kwargs['block_k'] = block_k
    config = pallas_mosaic_tpu.Config(**cfg_kwargs)
  op = pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention(
      config=config, bypass_device_check=True
  )
  return op(
      q,
      k,
      v,
      offsets,
      targets,
      max_seq_len=max_seq_len,
      scale=scale,
      inv_n=inv_n,
  )


def _native_backward(
    do: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    offsets: jax.Array,
    targets: jax.Array,
    inv_n: float | jax.Array,
    *,
    max_seq_len: int,
    alpha: float,
    block_q: int | None = None,
    block_k: int | None = None,
    config: pallas_mosaic_tpu_vjp.Config | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  if config is None and (block_q is not None or block_k is not None):
    cfg_kwargs = {}
    if block_q is not None:
      cfg_kwargs['block_q'] = block_q
    if block_k is not None:
      cfg_kwargs['block_k'] = block_k
    config = pallas_mosaic_tpu_vjp.Config(**cfg_kwargs)
  vjp_op = pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp(
      config=config, bypass_device_check=True
  )
  grads = vjp_op(
      None,
      None,
      do,
      q,
      k,
      v,
      offsets,
      targets,
      max_seq_len=max_seq_len,
      scale=alpha,
      inv_n=inv_n,
  )
  return grads['q'], grads['k'], grads['v']


class JaggedHstuAttentionCpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(jax.default_device(jax.devices('cpu')[0]))

  def test_reference_matches_explicit_per_sequence_numpy_oracle(self):
    lengths = [0, 5, 1, 7, 4, 0]
    num_targets = [0, 2, 1, 0, 4, 0]
    max_seq_len = 8
    alpha = 0.31
    inv_n = 0.125
    q, k, v, offsets = _make_packed_inputs(lengths, heads=3, dqk=8, dv=10)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)

    ref_dense = base.jagged_hstu_attention_reference(
        q, k, v, offsets, targets, max_seq_len, alpha, inv_n
    )
    ref_packed = reference_utils.pack_dense_output(ref_dense, lengths)
    oracle = _explicit_numpy_jagged_hstu_oracle(
        np.asarray(q), np.asarray(k), np.asarray(v), lengths, num_targets,
        alpha, inv_n,
    )

    np.testing.assert_allclose(ref_packed, oracle, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='multi_group_3072',
          total_tokens=4000,
          lengths=[1500, 2500],
          max_seq_len=3072,
          heads=4,
          dqk=128,
          dv=128,
          block_q=256,
          block_k=128,
      ),
      dict(
          testcase_name='unaligned_asymmetric_513',
          total_tokens=513,
          lengths=[513],
          max_seq_len=513,
          heads=2,
          dqk=128,
          dv=256,
          block_q=128,
          block_k=256,
      ),
      dict(
          testcase_name='short_sequence_512',
          total_tokens=512,
          lengths=[512],
          max_seq_len=512,
          heads=4,
          dqk=128,
          dv=128,
          block_q=256,
          block_k=128,
      ),
  )
  def test_native_tpu_path_traces_with_valid_output_contract(
      self,
      total_tokens: int,
      lengths: Sequence[int],
      max_seq_len: int,
      heads: int,
      dqk: int,
      dv: int,
      block_q: int,
      block_k: int,
  ):
    q_spec = jax.ShapeDtypeStruct((total_tokens, heads, dqk), jnp.bfloat16)
    v_spec = jax.ShapeDtypeStruct((total_tokens, heads, dv), jnp.bfloat16)
    offsets = jnp.asarray([0, *np.cumsum(lengths)], dtype=jnp.int32)
    targets = jnp.zeros((len(lengths),), dtype=jnp.int32)
    inv_n = jnp.asarray(1.0 / max_seq_len, dtype=jnp.float32)

    with _abstract_tpu_mesh():
      fwd_jaxpr = jax.make_jaxpr(
          lambda q_, k_, v_: _native_forward(
              q_,
              k_,
              v_,
              offsets,
              targets,
              max_seq_len=max_seq_len,
              scale=1.0 / math.sqrt(dqk),
              inv_n=inv_n,
              block_q=block_q,
              block_k=block_k,
          )
      )(q_spec, q_spec, v_spec)

      bwd_jaxpr = jax.make_jaxpr(
          lambda do_, q_, k_, v_: _native_backward(
              do_,
              q_,
              k_,
              v_,
              offsets,
              targets,
              inv_n,
              max_seq_len=max_seq_len,
              alpha=1.0 / math.sqrt(dqk),
              block_q=block_q,
              block_k=block_k,
          )
      )(v_spec, q_spec, q_spec, v_spec)

    self.assertLen(fwd_jaxpr.out_avals, 1)
    fwd_out_aval: Any = fwd_jaxpr.out_avals[0]
    self.assertEqual(fwd_out_aval.shape, (total_tokens, heads, dv))
    self.assertEqual(fwd_out_aval.dtype, jnp.bfloat16)

    fwd_kernels = _nested_eqns(fwd_jaxpr, 'mpmd_map')
    self.assertLen(fwd_kernels, 1)
    self.assertEmpty(_nested_eqns(fwd_jaxpr, 'pallas_call'))

    bwd_out_avals: list[Any] = list(bwd_jaxpr.out_avals)
    self.assertEqual(
        [aval.shape for aval in bwd_out_avals],
        [
            (total_tokens, heads, dqk),
            (total_tokens, heads, dqk),
            (total_tokens, heads, dv),
        ],
    )
    for aval in bwd_out_avals:
      self.assertEqual(aval.dtype, jnp.bfloat16)

    bwd_kernels = _nested_eqns(bwd_jaxpr, 'mpmd_map')
    self.assertLen(bwd_kernels, 1)

  @parameterized.named_parameters(
      dict(testcase_name='tpu7x', device_kind='TPU7x', num_cores=1),
      dict(
          testcase_name='v5p_stays_single_core',
          device_kind='TPU v5p',
          num_cores=2,
      ),
  )
  def test_native_forward_traces_chunked(
      self, device_kind: str, num_cores: int
  ):
    packed = jax.ShapeDtypeStruct((1024, 4, 128), jnp.bfloat16)
    offsets = jnp.asarray([0, 300, 700, 1024], dtype=jnp.int32)
    targets = jnp.asarray([10, 0, 32], dtype=jnp.int32)
    cfg = pallas_mosaic_tpu.Config(block_q=128, block_k=128, chunk_rows=256)
    with _abstract_tpu_mesh(device_kind, num_cores=num_cores):
      fwd_jaxpr = jax.make_jaxpr(
          lambda q_, k_, v_: _native_forward(
              q_,
              k_,
              v_,
              offsets,
              targets,
              max_seq_len=1024,
              config=cfg,
          )
      )(packed, packed, packed)
    fwd_kernels = _nested_eqns(fwd_jaxpr, 'mpmd_map')
    self.assertLen(fwd_kernels, 1)
    self.assertEqual(fwd_kernels[0].params['meshes'][0].num_cores, 1)
    self.assertEmpty(_nested_eqns(fwd_jaxpr, 'pallas_call'))

  def test_native_forward_rejects_smem_overflow(self):
    with _abstract_tpu_mesh():
      # 4096 sequences x 32 chunks needs ~1.03 MiB SMEM (> 960 KiB budget).
      num_seqs = 4096
      packed = jax.ShapeDtypeStruct((num_seqs, 4, 128), jnp.bfloat16)
      offsets = jnp.arange(num_seqs + 1, dtype=jnp.int32)
      targets = jnp.zeros((num_seqs,), dtype=jnp.int32)
      cfg = pallas_mosaic_tpu.Config(block_q=128, block_k=128, chunk_rows=256)
      with self.assertRaisesRegex(ValueError, 'SMEM'):
        jax.make_jaxpr(
            lambda q_, k_, v_: _native_forward(
                q_,
                k_,
                v_,
                offsets,
                targets,
                max_seq_len=8192,
                config=cfg,
            )
        )(packed, packed, packed)

  def test_fused_forward_chunk_rows_balances_within_vmem(self):
    vmem_limit = 64 * 1024 * 1024
    expected_cases = (
        (512, 256, 4, 128, 512),
        (4096, 256, 4, 128, 4096),
        (3488, 640, 4, 128, 3840),
        (16384, 256, 4, 128, 8192),
        (16384, 512, 4, 128, 8192),
        (16384, 640, 4, 128, 5760),
        (16384, 512, 8, 256, 1024),
    )
    for max_seq_len, block, heads, head_dim, expected_chunk in expected_cases:
      with self.subTest(
          max_seq_len=max_seq_len, block=block, heads=heads, head_dim=head_dim
      ):
        self.assertEqual(
            fwd_kernel.fused_forward_chunk_rows(
                max_seq_len,
                block_q=block,
                block_k=block,
                num_heads=heads,
                dqk=head_dim,
                dv_dim=head_dim,
                vmem_limit_bytes=vmem_limit,
            ),
            expected_chunk,
        )

  def test_fused_forward_vmem_bytes_accounts_for_all_transient_terms(self):
    with _abstract_tpu_mesh('TPU7x'):
      # out_update_f32 dominates on wide Dv + block_q > block_k.
      self.assertEqual(
          fwd_kernel.fused_forward_vmem_bytes(
              512,
              block_q=512,
              block_k=128,
              num_heads=8,
              dqk=128,
              dv_dim=512,
          ),
          36_438_016,
      )
      # Wide Dv + H=16 at 512x128 exceeds 64 MiB VMEM (out_update_f32=34 MiB).
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM'):
        fwd_kernel.fused_forward_chunk_rows(
            1024,
            block_q=512,
            block_k=128,
            num_heads=16,
            dqk=128,
            dv_dim=512,
            vmem_limit_bytes=64 * 1024 * 1024,
        )
      # kv_stage_f32 dominates when block_k > block_q on wide head dims.
      self.assertEqual(
          fwd_kernel.fused_forward_vmem_bytes(
              128,
              block_q=128,
              block_k=256,
              num_heads=8,
              dqk=256,
              dv_dim=256,
          ),
          17_301_504,
      )
      # q_stage_f32 dominates on sublane-padded H=5 with wide Dv.
      self.assertEqual(
          fwd_kernel.fused_forward_vmem_bytes(
              256,
              block_q=256,
              block_k=128,
              num_heads=5,
              dqk=128,
              dv_dim=512,
          ),
          15_826_944,
      )

  def test_fused_forward_direct_validation(self):
    with _abstract_tpu_mesh():
      with self.assertRaisesRegex(ValueError, 'max_seq_len and num_heads'):
        fwd_kernel.fused_forward_chunk_rows(
            0, block_q=128, block_k=128, num_heads=4, dqk=128, dv_dim=128
        )
      with self.assertRaisesRegex(ValueError, 'max_seq_len and num_heads'):
        fwd_kernel.fused_forward_chunk_rows(
            128, block_q=128, block_k=128, num_heads=0, dqk=128, dv_dim=128
        )
      packed = jnp.zeros((1, 4, 128), dtype=jnp.bfloat16)
      offsets = jnp.asarray([0, 1], dtype=jnp.int32)
      targets = jnp.zeros((1,), dtype=jnp.int32)
      for bad_chunk_rows in (0, -128, 192):
        with self.assertRaisesRegex(ValueError, 'positive multiple of block_q'):
          fwd_kernel.native_jagged_hstu_attention(
              packed,
              packed,
              packed,
              offsets,
              targets,
              max_seq_len=128,
              scale=1.0,
              inv_n=1.0 / 128,
              block_k=128,
              block_q=128,
              chunk_rows=bad_chunk_rows,
          )
      with self.assertRaisesRegex(ValueError, 'max_seq_len and num_heads'):
        fwd_kernel.native_jagged_hstu_attention(
            packed,
            packed,
            packed,
            offsets,
            targets,
            max_seq_len=0,
            scale=1.0,
            inv_n=1.0,
            block_k=128,
            block_q=128,
        )
      zero_head = jnp.zeros((1, 0, 128), dtype=jnp.bfloat16)
      with self.assertRaisesRegex(ValueError, 'max_seq_len and num_heads'):
        fwd_kernel.native_jagged_hstu_attention(
            zero_head,
            zero_head,
            zero_head,
            offsets,
            targets,
            max_seq_len=128,
            scale=1.0,
            inv_n=1.0 / 128,
            block_k=128,
            block_q=128,
        )

  def test_clamped_seq_bounds(self):
    offsets = jnp.asarray([-5, 10, 5, 40, 100, 120], dtype=jnp.int32)
    cases = (
        (0, (0, 10, 10)),  # negative start clamped to 0
        (1, (10, 10, 0)),  # non-monotonic end < start clamped to empty
        (2, (5, 25, 20)),  # length > max_seq_len clamped to max_seq_len
        (3, (40, 60, 20)),  # end > total_tokens then clamped to max_seq_len
        (4, (80, 80, 0)),  # start and end past total_tokens clamped to total
    )
    for seq, expected in cases:
      with self.subTest(seq=seq):
        got = tuple(
            map(
                int,
                fwd_kernel._clamped_seq_bounds(
                    offsets, seq, total_tokens=80, max_seq_len=20
                ),
            )
        )
        self.assertEqual(got, expected)

  def test_native_forward_rejects_blocks_too_large_for_vmem(self):
    packed = jax.ShapeDtypeStruct((1024, 16, 256), jnp.bfloat16)
    offsets = jnp.asarray([0, 1024], dtype=jnp.int32)
    targets = jnp.zeros((1,), dtype=jnp.int32)
    packed_640 = jax.ShapeDtypeStruct((2048, 8, 256), jnp.bfloat16)
    offsets_640 = jnp.asarray([0, 2048], dtype=jnp.int32)
    with _abstract_tpu_mesh():
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM'):
        jax.make_jaxpr(
            lambda q_, k_, v_: _native_forward(
                q_,
                k_,
                v_,
                offsets,
                targets,
                max_seq_len=1024,
                block_q=512,
                block_k=512,
            )
        )(packed, packed, packed)
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM'):
        jax.make_jaxpr(
            lambda q_, k_, v_: _native_forward(
                q_,
                k_,
                v_,
                offsets_640,
                targets,
                max_seq_len=2048,
                block_q=640,
                block_k=640,
            )
        )(packed_640, packed_640, packed_640)

  def _bind_fwd(
      self,
      fwd_op: pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention,
      seq_len: int,
      heads: int = 4,
      dim: int = 128,
      *,
      num_seqs: int = 1,
      dtype: jax.typing.DTypeLike = jnp.bfloat16,
  ):
    qkv = jax.ShapeDtypeStruct((seq_len, heads, dim), dtype)
    return fwd_op.bind(
        qkv,
        qkv,
        qkv,
        jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
        max_seq_len=seq_len,
    )

  def test_fwd_heuristics_block_thresholds(self):
    fwd_op = pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention(
        bypass_device_check=True
    )
    with _abstract_tpu_mesh():
      ba_200 = self._bind_fwd(fwd_op, 200)
      cfg_200 = fwd_op._get_heuristics_config(ba_200)
      self.assertEqual(
          cfg_200,
          pallas_mosaic_tpu.Config(block_q=128, block_k=128, chunk_rows=256),
      )
      self.assertEqual(fwd_op._get_autotuning_configs(ba_200), {cfg_200})

      ba_384 = self._bind_fwd(fwd_op, 384)
      cfg_384 = fwd_op._get_heuristics_config(ba_384)
      self.assertEqual(
          cfg_384,
          pallas_mosaic_tpu.Config(block_q=256, block_k=256, chunk_rows=512),
      )
      self.assertIn(cfg_384, fwd_op._get_autotuning_configs(ba_384))

      ba_512 = self._bind_fwd(fwd_op, 512)
      cfg_512 = fwd_op._get_heuristics_config(ba_512)
      self.assertEqual(
          cfg_512,
          pallas_mosaic_tpu.Config(block_q=512, block_k=512, chunk_rows=512),
      )
      self.assertIn(cfg_512, fwd_op._get_autotuning_configs(ba_512))

      ba_523 = self._bind_fwd(fwd_op, 523)
      cfg_523 = fwd_op._get_heuristics_config(ba_523)
      self.assertEqual(
          cfg_523,
          pallas_mosaic_tpu.Config(block_q=640, block_k=640, chunk_rows=640),
      )
      autotune_523 = fwd_op._get_autotuning_configs(ba_523)
      self.assertIn(cfg_523, autotune_523)
      self.assertTrue(
          all(
              (c.block_q == 640) == (c.block_k == 640)
              for c in autotune_523
          )
      )

      ba_640 = self._bind_fwd(fwd_op, 640)
      cfg_640 = fwd_op._get_heuristics_config(ba_640)
      self.assertEqual(
          cfg_640,
          pallas_mosaic_tpu.Config(block_q=640, block_k=640, chunk_rows=640),
      )
      self.assertIn(cfg_640, fwd_op._get_autotuning_configs(ba_640))

      ba_641 = self._bind_fwd(fwd_op, 641)
      cfg_641 = fwd_op._get_heuristics_config(ba_641)
      self.assertEqual(
          cfg_641,
          pallas_mosaic_tpu.Config(block_q=512, block_k=512, chunk_rows=1024),
      )
      self.assertIn(cfg_641, fwd_op._get_autotuning_configs(ba_641))

      ba_2048 = self._bind_fwd(fwd_op, 2048)
      cfg_2048 = fwd_op._get_heuristics_config(ba_2048)
      self.assertEqual(
          cfg_2048,
          pallas_mosaic_tpu.Config(block_q=512, block_k=512, chunk_rows=2048),
      )
      self.assertIn(cfg_2048, fwd_op._get_autotuning_configs(ba_2048))

      ba_3488 = self._bind_fwd(fwd_op, 3488)
      cfg_3488 = fwd_op._get_heuristics_config(ba_3488)
      self.assertEqual(
          cfg_3488,
          pallas_mosaic_tpu.Config(block_q=640, block_k=640, chunk_rows=3840),
      )
      self.assertFalse(cfg_3488.bf16_tanh_silu)
      autotune_3488 = fwd_op._get_autotuning_configs(ba_3488)
      self.assertIn(cfg_3488, autotune_3488)
      self.assertTrue(all(not c.bf16_tanh_silu for c in autotune_3488))

  def test_fwd_heuristics_vmem_step_down_and_fallback(self):
    fwd_op = pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention(
        bypass_device_check=True
    )
    with _abstract_tpu_mesh():
      # H=8, D=256 at N=3488 overflows 90% TPU7x VMEM at block=640 -> 512.
      ba_640 = self._bind_fwd(fwd_op, 3488, heads=8, dim=256)
      cfg_640 = fwd_op._get_heuristics_config(ba_640)
      self.assertEqual((cfg_640.block_q, cfg_640.block_k), (512, 512))
      self.assertIsNotNone(cfg_640.chunk_rows)
      autotune_640 = fwd_op._get_autotuning_configs(ba_640)
      self.assertIn(cfg_640, autotune_640)
      self.assertTrue(
          all((c.block_q, c.block_k) != (640, 640) for c in autotune_640)
      )

      # H=16, D=128 at N=2048 overflows 90% TPU7x VMEM at block=512 -> 256.
      ba_mid = self._bind_fwd(fwd_op, 2048, heads=16)
      cfg_mid = fwd_op._get_heuristics_config(ba_mid)
      self.assertEqual((cfg_mid.block_q, cfg_mid.block_k), (256, 256))
      self.assertIsNotNone(cfg_mid.chunk_rows)
      autotune_mid = fwd_op._get_autotuning_configs(ba_mid)
      self.assertIn(cfg_mid, autotune_mid)
      self.assertTrue(
          all((c.block_q, c.block_k) != (512, 512) for c in autotune_mid)
      )

      # H=32, D=256 overflows 90% TPU7x VMEM at block=512/256 -> 128.
      cfg_wide = fwd_op._get_heuristics_config(
          self._bind_fwd(fwd_op, 512, heads=32, dim=256)
      )
      self.assertEqual((cfg_wide.block_q, cfg_wide.block_k), (128, 128))
      self.assertIsNotNone(cfg_wide.chunk_rows)

      # Valid bf16 shapes exceeding VMEM even at block=128 fall back to XLA.
      too_wide_bf16 = jax.ShapeDtypeStruct((128, 80, 256), jnp.bfloat16)
      short_offsets = jnp.asarray([0, 128], dtype=jnp.int32)
      targets = jnp.zeros((1,), dtype=jnp.int32)
      with self.assertRaisesRegex(NotImplementedError, r'does not fit in VMEM'):
        fwd_op._get_heuristics_config(
            self._bind_fwd(fwd_op, 128, heads=80, dim=256)
        )
      fallback_jaxpr = jax.make_jaxpr(
          lambda q_, k_, v_: api.jagged_hstu_attention(
              q_,
              k_,
              v_,
              short_offsets,
              targets,
              max_seq_len=128,
              implementation=(fwd_op, 'xla'),
          )
      )(too_wide_bf16, too_wide_bf16, too_wide_bf16)
      self.assertEqual(fallback_jaxpr.out_avals[0].shape, (128, 80, 256))
      self.assertEmpty(_nested_eqns(fallback_jaxpr, 'mpmd_map'))

  def test_fwd_heuristics_smem_step_down_and_fallback(self):
    fwd_op = pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention(
        bypass_device_check=True
    )
    with _abstract_tpu_mesh():
      # At B=4096, block=640 overflows VMEM and block=512 overflows SMEM
      # (max_chunks=32), so heuristics steps down to block=256 (max_chunks=8).
      ba_smem = self._bind_fwd(
          fwd_op, 16384, heads=8, dim=256, num_seqs=4096
      )
      cfg_smem = fwd_op._get_heuristics_config(ba_smem)
      self.assertEqual((cfg_smem.block_q, cfg_smem.block_k), (256, 256))
      autotune_smem = fwd_op._get_autotuning_configs(ba_smem)
      self.assertIn(cfg_smem, autotune_smem)
      self.assertTrue(
          all((c.block_q, c.block_k) != (512, 512) for c in autotune_smem)
      )

      # At B=15000, block=256 overflows SMEM (max_chunks=8), so heuristics
      # steps down to block=128 (max_chunks=7) instead of falling back to XLA.
      ba_smem_128 = self._bind_fwd(
          fwd_op, 16384, heads=8, dim=256, num_seqs=15000
      )
      cfg_smem_128 = fwd_op._get_heuristics_config(ba_smem_128)
      self.assertEqual((cfg_smem_128.block_q, cfg_smem_128.block_k), (128, 128))
      self.assertIn(cfg_smem_128, fwd_op._get_autotuning_configs(ba_smem_128))

      # Batches exceeding SMEM even at block=128 fall back to XLA.
      ba_overflow = self._bind_fwd(fwd_op, 128, num_seqs=200_000)
      with self.assertRaisesRegex(NotImplementedError, 'SMEM'):
        fwd_op._get_heuristics_config(ba_overflow)
      self.assertEmpty(fwd_op._get_autotuning_configs(ba_overflow))
      smem_fallback_jaxpr = jax.make_jaxpr(
          lambda q_, k_, v_, off_, tgt_: api.jagged_hstu_attention(
              q_,
              k_,
              v_,
              off_,
              tgt_,
              max_seq_len=128,
              implementation=(fwd_op, 'xla'),
          )
      )(
          ba_overflow.arguments['q'],
          ba_overflow.arguments['k'],
          ba_overflow.arguments['v'],
          ba_overflow.arguments['seq_offsets'],
          ba_overflow.arguments['num_targets'],
      )
      self.assertEmpty(_nested_eqns(smem_fallback_jaxpr, 'mpmd_map'))

  def test_fwd_heuristics_rejects_non_bf16(self):
    fwd_op = pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention(
        bypass_device_check=True
    )
    with _abstract_tpu_mesh():
      # Large float32 inputs raise NotImplementedError (allowing XLA fallback)
      # rather than a VMEM ValueError from sizing f32 buffers.
      ba_f32 = self._bind_fwd(
          fwd_op, 512, heads=8, dim=256, dtype=jnp.float32
      )
      with self.assertRaisesRegex(NotImplementedError, 'bf16'):
        fwd_op._get_heuristics_config(ba_f32)
      self.assertEmpty(fwd_op._get_autotuning_configs(ba_f32))

  def test_fwd_diag_strips_and_long_block_tracing(self):
    self.assertEqual(
        fwd_kernel._diag_query_strips(512),
        ((0, 256, 256), (256, 256, 512)),
    )
    self.assertEqual(
        fwd_kernel._diag_query_strips(640),
        ((0, 256, 256), (256, 256, 512), (512, 128, 640)),
    )
    q = jax.ShapeDtypeStruct((2048, 4, 128), jnp.bfloat16)
    offsets = jax.ShapeDtypeStruct((3,), jnp.int32)
    targets = jax.ShapeDtypeStruct((2,), jnp.int32)
    with _abstract_tpu_mesh():
      for max_seq_len, block in ((512, 512), (3488, 512), (3488, 640)):
        with self.subTest(max_seq_len=max_seq_len, block=block):
          jaxpr = jax.make_jaxpr(
              lambda q_, k_, v_, off_, tgt_, n=max_seq_len, b=block: (
                  _native_forward(
                      q_,
                      k_,
                      v_,
                      off_,
                      tgt_,
                      max_seq_len=n,
                      block_q=b,
                      block_k=b,
                  )
              )
          )(q, q, q, offsets, targets)
          self.assertEqual(jaxpr.out_avals[0].shape, (2048, 4, 128))
          self.assertIn(
              'pallas_jagged_hstu_attention_fwd_fused',
              str(_lower_jaxpr(jaxpr)),
          )

  def test_fwd_config_vmem_limit_bytes_enforced_and_propagated(self):
    packed = jax.ShapeDtypeStruct((1024, 4, 128), jnp.bfloat16)
    offsets = jnp.asarray([0, 1024], dtype=jnp.int32)
    targets = jnp.zeros((1,), dtype=jnp.int32)
    too_small = pallas_mosaic_tpu.Config(
        block_q=256,
        block_k=256,
        chunk_rows=1024,
        vmem_limit_bytes=8 * 1024 * 1024,
    )
    custom_limit = 48 * 1024 * 1024
    valid_cfg = pallas_mosaic_tpu.Config(
        block_q=256,
        block_k=256,
        chunk_rows=1024,
        vmem_limit_bytes=custom_limit,
    )
    with _abstract_tpu_mesh():
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM.*8 MiB'):
        jax.make_jaxpr(
            lambda q_, k_, v_: _native_forward(
                q_,
                k_,
                v_,
                offsets,
                targets,
                max_seq_len=1024,
                config=too_small,
            )
        )(packed, packed, packed)

      jaxpr = jax.make_jaxpr(
          lambda q_, k_, v_: _native_forward(
              q_,
              k_,
              v_,
              offsets,
              targets,
              max_seq_len=1024,
              config=valid_cfg,
          )
      )(packed, packed, packed)
    self.assertIn(f'vmem_limit_bytes={custom_limit}', str(jaxpr))

  def test_native_forward_handles_zero_total_rows(self):
    q = jnp.zeros((0, 4, 128), dtype=jnp.bfloat16)
    v = jnp.zeros((0, 4, 256), dtype=jnp.bfloat16)
    offsets = jnp.asarray([0, 0], dtype=jnp.int32)
    targets = jnp.zeros((1,), dtype=jnp.int32)
    with _abstract_tpu_mesh():
      out = _native_forward(
          q,
          q,
          v,
          offsets,
          targets,
          max_seq_len=128,
          block_q=128,
          block_k=128,
      )
      self.assertEqual(out.shape, (0, 4, 256))
      self.assertEqual(out.dtype, jnp.bfloat16)
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM'):
        _native_forward(
            q,
            q,
            v,
            offsets,
            targets,
            max_seq_len=128,
            config=pallas_mosaic_tpu.Config(
                block_q=128, block_k=128, chunk_rows=32768
            ),
        )

  @parameterized.named_parameters(
      dict(
          testcase_name='power_of_two_items',
          active_counts=[2, 3, 1],
          stale_tail=[99, 99, 99, 99, 99],
      ),
      dict(
          testcase_name='non_power_of_two_items',
          active_counts=[1, 4, 2],
          stale_tail=[0, 0, 0, 0],
      ),
      dict(
          testcase_name='single_item',
          active_counts=[3],
          stale_tail=[0, 0, 0],
      ),
  )
  def test_decode_worklist_item_respects_hi_bound(
      self, active_counts: Sequence[int], stale_tail: Sequence[int]
  ):
    active_offsets = [0, *np.cumsum(active_counts).tolist()]
    offsets = jnp.asarray([*active_offsets, *stale_tail], dtype=jnp.int32)
    hi = jnp.int32(len(active_counts))
    decoded = [
        tuple(
            map(
                int,
                fwd_kernel._decode_worklist_item(jnp.int32(w), offsets, hi),
            )
        )
        for w in range(active_offsets[-1])
    ]
    expected = []
    for item, count in enumerate(active_counts):
      expected.extend((item, local) for local in range(count))
    self.assertEqual(decoded, expected)

  @parameterized.named_parameters(
      dict(testcase_name='block_128', block_q=128, block_k=128),
      dict(testcase_name='block_256', block_q=256, block_k=256),
      dict(testcase_name='block_512', block_q=512, block_k=512),
      dict(testcase_name='block_640', block_q=640, block_k=640),
      dict(testcase_name='block_q_128_block_k_256', block_q=128, block_k=256),
      dict(testcase_name='h8', block_q=256, block_k=256, heads=8),
      dict(testcase_name='h8_block_512', block_q=512, block_k=512, heads=8),
      dict(testcase_name='d256', block_q=256, block_k=256, dqk=256, dv=256),
      dict(testcase_name='dv_256', block_q=256, block_k=256, dv=256),
      dict(
          testcase_name='h8_d256',
          block_q=256,
          block_k=256,
          heads=8,
          dqk=256,
          dv=256,
      ),
      dict(
          testcase_name='h5_dqk128_dv512_bq128_bk512',
          block_q=128,
          block_k=512,
          heads=5,
          dqk=128,
          dv=512,
      ),
      dict(
          testcase_name='h5_d256_bq128_bk512',
          block_q=128,
          block_k=512,
          heads=5,
          dqk=256,
          dv=256,
      ),
      dict(
          testcase_name='h5_dqk128_dv256_bq128_bk256',
          block_q=128,
          block_k=256,
          heads=5,
          dqk=128,
          dv=256,
      ),
      dict(testcase_name='bq512_bk128', block_q=512, block_k=128),
  )
  def test_fused_backward_chunk_rows(
      self,
      block_q: int,
      block_k: int,
      heads: int = 4,
      dqk: int = 128,
      dv: int = 128,
      max_seq_len: int = 1 << 20,
  ):
    """Checks VMEM chunk-sizing invariants for bf16 inputs."""
    vmem_limit = 64 * 1024 * 1024
    budget = vmem_limit - bwd_kernel.FUSED_BWD_VMEM_HEADROOM_BYTES
    unit = math.lcm(block_q, block_k)
    kwargs = dict(
        block_q=block_q,
        block_k=block_k,
        num_heads=heads,
        dqk=dqk,
        dv_dim=dv,
        dtype=jnp.bfloat16,
    )
    chunk_rows = bwd_kernel.fused_backward_chunk_rows(
        max_seq_len, vmem_limit_bytes=vmem_limit, **kwargs
    )
    self.assertGreater(chunk_rows, 0)
    self.assertEqual(chunk_rows % unit, 0)
    self.assertLessEqual(
        bwd_kernel.fused_backward_vmem_bytes(chunk_rows, **kwargs), budget
    )
    self.assertGreater(
        bwd_kernel.fused_backward_vmem_bytes(chunk_rows + unit, **kwargs),
        budget,
    )

  def test_fused_backward_chunk_rows_caps_at_padded_max_seq_len(self):
    chunk_rows = bwd_kernel.fused_backward_chunk_rows(
        1000,
        block_q=256,
        block_k=256,
        num_heads=4,
        dqk=128,
        dv_dim=128,
        dtype=jnp.bfloat16,
        vmem_limit_bytes=64 * 1024 * 1024,
    )
    self.assertEqual(chunk_rows, 1024)

  def test_fused_backward_chunk_rows_scales_with_shape_and_vmem(self):
    base_rows = bwd_kernel.fused_backward_chunk_rows(
        1 << 20,
        block_q=256,
        block_k=256,
        num_heads=4,
        dqk=128,
        dv_dim=128,
        dtype=jnp.bfloat16,
        vmem_limit_bytes=64 * 1024 * 1024,
    )
    more_heads = bwd_kernel.fused_backward_chunk_rows(
        1 << 20,
        block_q=256,
        block_k=256,
        num_heads=8,
        dqk=128,
        dv_dim=128,
        dtype=jnp.bfloat16,
        vmem_limit_bytes=64 * 1024 * 1024,
    )
    larger_vmem = bwd_kernel.fused_backward_chunk_rows(
        1 << 20,
        block_q=256,
        block_k=256,
        num_heads=4,
        dqk=128,
        dv_dim=128,
        dtype=jnp.bfloat16,
        vmem_limit_bytes=128 * 1024 * 1024,
    )
    self.assertLess(more_heads, base_rows)
    self.assertGreater(larger_vmem, base_rows)

  def test_vmem_bytes_respects_sublanes_and_wide_head_temps(self):
    with _abstract_tpu_mesh('TPU7x'):
      vmem_7x = common.vmem_bytes((256, 17, 128), jnp.bfloat16)
      expected_limit = int(64 * 1024 * 1024 * 0.9)
      self.assertEqual(
          common.resolve_vmem_budget(None, 2 * 1024 * 1024),
          (expected_limit, expected_limit - 2 * 1024 * 1024),
      )
    with mock.patch.object(
        common.pltpu,
        'get_tpu_info',
        return_value=mock.Mock(num_sublanes=16, num_lanes=128),
    ):
      vmem_16_sublanes = common.vmem_bytes((256, 17, 128), jnp.bfloat16)
    self.assertEqual(vmem_7x, 256 * 24 * 128 * 2)
    self.assertEqual(vmem_16_sublanes, 256 * 32 * 128 * 2)

    fake_info = mock.Mock(num_sublanes=8, num_lanes=64)
    with mock.patch.object(
        common.pltpu, 'get_tpu_info', return_value=fake_info
    ):
      self.assertEqual(
          common.vmem_bytes((2, 8, 65), jnp.bfloat16), 2 * 8 * 128 * 2
      )
      self.assertEqual(
          common.vmem_bytes((2, 8, 64), jnp.bfloat16), 2 * 8 * 64 * 2
      )

    self.assertEqual(common.cdiv(0, 4), 0)
    self.assertEqual(common.cdiv(5, 4), 2)
    cdiv_arr = common.cdiv(jnp.int32(5), 4)
    self.assertEqual(cdiv_arr.dtype, jnp.int32)
    self.assertEqual(int(cdiv_arr), 2)
    self.assertEqual(int(common.cdiv(jnp.int32(0), 4)), 0)

    # At H=4, Dqk=Dv=512, block=256 on 64 MiB VMEM, the returned f32 update
    # tiles exceed 4 score tiles so chunk_rows steps down below 2048.
    with _abstract_tpu_mesh('TPU7x'):
      chunk_rows = bwd_kernel.fused_backward_chunk_rows(
          4096,
          block_q=256,
          block_k=256,
          num_heads=4,
          dqk=512,
          dv_dim=512,
          dtype=jnp.bfloat16,
          vmem_limit_bytes=64 * 1024 * 1024,
      )
    self.assertLess(chunk_rows, 2048)

    self.assertEqual(
        common.resolve_vmem_budget(1024 * 1024, 2 * 1024 * 1024),
        (1024 * 1024, 0),
    )

  def test_fused_backward_tile_math_and_common_helpers_match_vjp(self):
    self.assertEqual(
        common.clamped_packed_window(
            jnp.int32(0), jnp.int32(0), jnp.int32(0), 0, 4
        ),
        (jnp.int32(0), jnp.int32(0)),
    )
    self.assertEqual(
        common.clamped_packed_window(
            jnp.int32(0), jnp.int32(0), jnp.int32(4), 0, 4
        ),
        (jnp.int32(0), jnp.int32(0)),
    )
    self.assertEqual(
        common.clamped_packed_window(
            jnp.int32(10), jnp.int32(0), jnp.int32(5), 10, 4
        ),
        (jnp.int32(9), jnp.int32(0)),
    )
    self.assertEqual(
        common.clamped_packed_window(
            jnp.int32(-5), jnp.int32(0), jnp.int32(10), 10, 4
        ),
        (jnp.int32(0), jnp.int32(0)),
    )
    self.assertEqual(
        common.clamped_packed_window(
            jnp.int32(5), jnp.int32(4), jnp.int32(6), 20, 4
        ),
        (jnp.int32(9), jnp.int32(2)),
    )
    self.assertEqual(
        common.clamped_packed_window(
            jnp.int32(8), jnp.int32(0), jnp.int32(5), 10, 4
        ),
        (jnp.int32(8), jnp.int32(2)),
    )
    length, num_targets = 11, 3
    heads, dqk, dv = 2, 8, 6
    block_q, block_k, chunk_rows, max_seq_len = 4, 4, 8, 12
    alpha, inv_n = 0.25, 1.0 / max_seq_len
    rng = np.random.default_rng(7)
    q = jnp.asarray(rng.standard_normal((length, heads, dqk)), jnp.float32)
    k = jnp.asarray(rng.standard_normal((length, heads, dqk)), jnp.float32)
    v = jnp.asarray(rng.standard_normal((length, heads, dv)), jnp.float32)
    do = jnp.asarray(rng.standard_normal((length, heads, dv)), jnp.float32)
    _, (expected_dq, expected_dk, expected_dv) = (
        reference_utils.fp32_reference_fwd_and_bwd(
            q,
            k,
            v,
            do,
            jnp.asarray([0, length], jnp.int32),
            jnp.asarray([num_targets], jnp.int32),
            [length],
            max_seq_len=max_seq_len,
            alpha=alpha,
            inv_n=inv_n,
        )
    )

    def _stage(buf: jax.Array, offset: int, block: int) -> jax.Array:
      row_start, size = common.clamped_packed_window(
          jnp.int32(0), jnp.int32(offset), jnp.int32(length), length, block
      )
      s, n = int(row_start), int(size)
      padded = jnp.zeros((block, buf.shape[1], buf.shape[2]), buf.dtype)
      if n:
        padded = padded.at[:n].set(buf[s : s + n])
      return jnp.swapaxes(padded, 0, 1)

    num_chunks = math.ceil(max_seq_len / chunk_rows)
    dq_acc = np.zeros((max_seq_len, heads, dqk), np.float32)
    dk_out = np.zeros((length, heads, dqk), np.float32)
    dv_out = np.zeros((length, heads, dv), np.float32)
    max_id = jnp.int32(length - num_targets)
    for chunk in range(num_chunks):
      chunk_start = chunk * chunk_rows
      num_kv, first_q, num_q = bwd_kernel._key_chunk_extent(
          jnp.int32(length),
          jnp.int32(chunk),
          block_q=block_q,
          block_k=block_k,
          chunk_rows=chunk_rows,
      )
      num_kv_i, first_q_i, num_q_i = int(num_kv), int(first_q), int(num_q)
      k_tiles = [
          _stage(k, chunk_start + i * block_k, block_k) for i in range(num_kv_i)
      ]
      v_tiles = [
          _stage(v, chunk_start + i * block_k, block_k) for i in range(num_kv_i)
      ]
      dk_acc = [
          jnp.zeros((heads, dqk, block_k), jnp.float32) for _ in range(num_kv_i)
      ]
      dv_acc = [
          jnp.zeros((heads, dv, block_k), jnp.float32) for _ in range(num_kv_i)
      ]
      for q_step in range(num_q_i):
        q_block = first_q_i + q_step
        q_pos = q_block * block_q + jnp.arange(block_q, dtype=jnp.int32)
        q_tile = _stage(q, q_block * block_q, block_q)
        do_tile = _stage(do, q_block * block_q, block_q)
        q_t_tile = jnp.swapaxes(q_tile, 1, 2)
        do_t_tile = jnp.swapaxes(do_tile, 1, 2)
        num_pairs = int(
            bwd_kernel._num_pair_blocks(
                jnp.int32(q_block),
                jnp.int32(length),
                jnp.int32(chunk),
                jnp.int32(num_kv_i),
                block_q=block_q,
                block_k=block_k,
                chunk_rows=chunk_rows,
            )
        )
        num_interior = int(
            bwd_kernel._num_interior_blocks(
                jnp.int32(q_block),
                max_id,
                jnp.int32(chunk),
                jnp.int32(num_pairs),
                block_q=block_q,
                block_k=block_k,
                chunk_rows=chunk_rows,
            )
        )
        dq_block = jnp.zeros((heads, block_q, dqk), jnp.float32)
        for kv_block in range(num_pairs):
          if kv_block < num_interior:
            valid = None
          else:
            k_pos = (
                chunk_start
                + kv_block * block_k
                + jnp.arange(block_k, dtype=jnp.int32)
            )
            valid = common.causal_target_mask(
                q_pos, k_pos, jnp.int32(length), max_id
            )
          dq_u, dk_u, dv_u = bwd_kernel._fused_backward_tile_updates(
              q_tile,
              do_tile,
              q_t_tile,
              do_t_tile,
              k_tiles[kv_block],
              v_tiles[kv_block],
              valid,
              alpha=alpha,
          )
          dq_block = dq_block + dq_u
          dk_acc[kv_block] = dk_acc[kv_block] + dk_u
          dv_acc[kv_block] = dv_acc[kv_block] + dv_u
        dq_acc[q_block * block_q : (q_block + 1) * block_q] += np.asarray(
            common.scale_to_packed(dq_block, alpha * inv_n, jnp.float32)
        )
      for kv_block in range(num_kv_i):
        row_start, size = common.clamped_packed_window(
            jnp.int32(0),
            jnp.int32(chunk_start + kv_block * block_k),
            jnp.int32(length),
            length,
            block_k,
        )
        s, n = int(row_start), int(size)
        dk_out[s : s + n] = np.asarray(
            bwd_kernel._scale_transposed_to_packed(
                dk_acc[kv_block], alpha * inv_n, jnp.float32
            )
        )[:n]
        dv_out[s : s + n] = np.asarray(
            bwd_kernel._scale_transposed_to_packed(
                dv_acc[kv_block], inv_n, jnp.float32
            )
        )[:n]

    np.testing.assert_allclose(
        dq_acc[:length], expected_dq, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(dk_out, expected_dk, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dv_out, expected_dv, rtol=1e-5, atol=1e-5)
    sample_acc_t = jnp.asarray(
        rng.standard_normal((heads, dv, block_k)), jnp.float32
    )
    dv_bf16 = bwd_kernel._scale_transposed_to_packed(
        sample_acc_t, inv_n, jnp.bfloat16
    )
    self.assertEqual(dv_bf16.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(
        dv_bf16,
        common.scale_to_packed(
            jnp.swapaxes(sample_acc_t, 1, 2), inv_n, jnp.bfloat16
        ),
    )

  def test_fp32_reference_per_sequence_matches_batched(self):
    lengths = [5, 0, 7]
    num_targets = [1, 0, 2]
    total = sum(lengths)
    rng = np.random.default_rng(11)
    q = jnp.asarray(rng.standard_normal((total, 2, 8)), jnp.float32)
    k = jnp.asarray(rng.standard_normal((total, 2, 8)), jnp.float32)
    v = jnp.asarray(rng.standard_normal((total, 2, 6)), jnp.float32)
    do = jnp.asarray(rng.standard_normal((total, 2, 6)), jnp.float32)
    offsets = jnp.asarray([0, 5, 5, 12], jnp.int32)
    targets = jnp.asarray(num_targets, jnp.int32)
    batched_out, batched_grads = reference_utils.fp32_reference_fwd_and_bwd(
        q,
        k,
        v,
        do,
        offsets,
        targets,
        lengths,
        max_seq_len=7,
        alpha=0.5,
        inv_n=1.0 / 7,
    )
    per_seq_out, per_seq_grads = (
        reference_utils.fp32_reference_fwd_and_bwd_per_sequence(
            q, k, v, do, lengths, num_targets, alpha=0.5, inv_n=1.0 / 7
        )
    )
    np.testing.assert_allclose(per_seq_out, batched_out, rtol=1e-5, atol=1e-5)
    for got, want in zip(per_seq_grads, batched_grads, strict=True):
      np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

    empty_q = jnp.zeros((0, 2, 8), jnp.float32)
    empty_v = jnp.zeros((0, 2, 6), jnp.float32)
    empty_out, empty_grads = (
        reference_utils.fp32_reference_fwd_and_bwd_per_sequence(
            empty_q,
            empty_q,
            empty_v,
            empty_v,
            [0, 0],
            [0, 0],
            alpha=0.5,
            inv_n=1.0,
        )
    )
    self.assertEqual(empty_out.shape, (0, 2, 6))
    self.assertEqual(
        [g.shape for g in empty_grads], [(0, 2, 8), (0, 2, 8), (0, 2, 6)]
    )

  def test_fused_backward_rejects_degenerate_shapes(self):
    for max_seq_len, num_heads in ((0, 4), (128, 0)):
      with self.assertRaisesRegex(
          ValueError, r'max_seq_len and num_heads must be positive'
      ):
        bwd_kernel.fused_backward_chunk_rows(
            max_seq_len,
            block_q=128,
            block_k=128,
            num_heads=num_heads,
            dqk=128,
            dv_dim=128,
            vmem_limit_bytes=64 * 1024 * 1024,
        )
      packed = jnp.zeros((128, num_heads, 128), dtype=jnp.bfloat16)
      with self.assertRaisesRegex(
          ValueError, r'max_seq_len and num_heads must be positive'
      ):
        bwd_kernel.native_jagged_hstu_attention_backward(
            packed,
            packed,
            packed,
            packed,
            jnp.asarray([0, 128], dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.asarray(1.0 / 128, dtype=jnp.float32),
            max_seq_len=max_seq_len,
            alpha=1.0,
            block_k=128,
            block_q=128,
            chunk_rows=128,
            vmem_limit_bytes=64 * 1024 * 1024,
        )

  def test_native_backward_handles_zero_total_rows(self):
    q = jnp.zeros((0, 4, 128), dtype=jnp.bfloat16)
    v = jnp.zeros((0, 4, 256), dtype=jnp.bfloat16)
    with _abstract_tpu_mesh():
      dq, dk, dv = _native_backward(
          v,
          q,
          q,
          v,
          jnp.asarray([0, 0], dtype=jnp.int32),
          jnp.zeros((1,), dtype=jnp.int32),
          jnp.asarray(1.0 / 128, dtype=jnp.float32),
          max_seq_len=128,
          alpha=1.0,
          block_q=128,
          block_k=128,
      )
    self.assertEqual(dq.shape, (0, 4, 128))
    self.assertEqual(dk.shape, (0, 4, 128))
    self.assertEqual(dv.shape, (0, 4, 256))
    self.assertEqual(dq.dtype, jnp.bfloat16)
    self.assertEqual(dk.dtype, jnp.bfloat16)
    self.assertEqual(dv.dtype, jnp.bfloat16)

  def test_native_backward_rejects_blocks_too_large_for_vmem(self):
    packed = jnp.zeros((1024, 8, 256), dtype=jnp.bfloat16)
    with _abstract_tpu_mesh():
      with self.assertRaisesRegex(
          ValueError,
          r'does not fit in VMEM.*block_q=512, block_k=512, H=8, Dqk=256, '
          r'Dv=256.*57\.6 MiB',
      ):
        _native_backward(
            packed,
            packed,
            packed,
            packed,
            jnp.asarray([0, 1024], dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.asarray(1.0 / 1024, dtype=jnp.float32),
            max_seq_len=1024,
            alpha=1.0 / 16,
            block_q=512,
            block_k=512,
        )

  def test_native_backward_explicit_config_fails_fast_on_vmem_oom(self):
    packed = jax.ShapeDtypeStruct((2048, 4, 128), jnp.bfloat16)
    offsets = jnp.asarray([0, 2048], dtype=jnp.int32)
    targets = jnp.zeros((1,), dtype=jnp.int32)
    oversized = pallas_mosaic_tpu_vjp.Config(
        block_q=256, block_k=256, chunk_rows=32768
    )
    with _abstract_tpu_mesh():
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM'):
        jax.make_jaxpr(
            lambda do_, q_, k_, v_: _native_backward(
                do_,
                q_,
                k_,
                v_,
                offsets,
                targets,
                jnp.asarray(1.0 / 2048, dtype=jnp.float32),
                max_seq_len=2048,
                alpha=1.0 / math.sqrt(128),
                config=oversized,
            )
        )(packed, packed, packed, packed)

      # Direct kernel validation of prefetch_blocks bounds and VMEM budget.
      empty = jnp.zeros((0, 4, 128), jnp.bfloat16)
      empty_offsets = jnp.asarray([0, 0], dtype=jnp.int32)
      scale = jnp.asarray(1.0 / 2048, dtype=jnp.float32)
      for bad_prefetch in (0, 3):
        with self.assertRaisesRegex(ValueError, 'prefetch_blocks'):
          bwd_kernel.native_jagged_hstu_attention_backward(
              empty,
              empty,
              empty,
              empty,
              empty_offsets,
              targets,
              scale,
              max_seq_len=2048,
              alpha=1.0 / math.sqrt(128),
              block_q=256,
              block_k=256,
              chunk_rows=512,
              prefetch_blocks=bad_prefetch,
          )
      # chunk_rows=7680 fits at prefetch_blocks=4, but OOMs at 30.
      _, budget = common.resolve_vmem_budget(
          None, bwd_kernel.FUSED_BWD_VMEM_HEADROOM_BYTES
      )
      self.assertLessEqual(
          bwd_kernel.fused_backward_vmem_bytes(
              7680,
              block_q=256,
              block_k=256,
              num_heads=4,
              dqk=128,
              dv_dim=128,
              prefetch_blocks=4,
          ),
          budget,
      )
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM'):
        bwd_kernel.native_jagged_hstu_attention_backward(
            empty,
            empty,
            empty,
            empty,
            empty_offsets,
            targets,
            scale,
            max_seq_len=7680,
            alpha=1.0 / math.sqrt(128),
            block_q=256,
            block_k=256,
            chunk_rows=7680,
            prefetch_blocks=30,
        )
      # H=8, block=512 overflows 90% TPU7x VMEM even at a single chunk.
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM'):
        bwd_kernel.resolve_backward_tiling(
            16384,
            block_q=512,
            block_k=512,
            num_heads=8,
            dqk=128,
            dv_dim=128,
        )

  def _simulate_sequence_chunks(
      self,
      length: int,
      *,
      block_q: int,
      block_k: int,
      chunk_rows: int,
      num_slots: int,
  ) -> tuple[
      collections.Counter[tuple[int, int]],
      collections.Counter[int],
      dict[int, tuple[int, int]],
  ]:
    sizes = dict(block_q=block_q, block_k=block_k, chunk_rows=chunk_rows)
    chunk_blocks = chunk_rows // block_k
    visits: collections.Counter[tuple[int, int]] = collections.Counter()
    dq_writes: collections.Counter[int] = collections.Counter()
    stored: dict[int, tuple[int, int]] = {}
    for chunk in range(common.cdiv(length, chunk_rows)):
      num_kv_blocks, first_query_block, num_query_blocks = map(
          int, bwd_kernel._key_chunk_extent(length, chunk, **sizes)
      )
      self.assertBetween(num_kv_blocks, 0, chunk_blocks)
      for query_block in range(
          first_query_block, first_query_block + num_query_blocks
      ):
        if chunk > 0:
          self.assertIn(query_block, stored)
          self.assertEqual(stored.pop(query_block), (query_block, chunk - 1))
        num_pair_blocks = int(
            bwd_kernel._num_pair_blocks(
                query_block, length, chunk, num_kv_blocks, **sizes
            )
        )
        for kv_block in range(num_pair_blocks):
          visits[query_block, chunk * chunk_blocks + kv_block] += 1
        if bwd_kernel._is_last_visit(
            query_block, chunk, block_q=block_q, chunk_rows=chunk_rows
        ):
          dq_writes[query_block] += 1
        else:
          self.assertLess(query_block, num_slots)
          stored[query_block] = (query_block, chunk)
    return visits, dq_writes, stored

  @parameterized.named_parameters(
      dict(
          testcase_name='two_block_chunks',
          block_q=128,
          block_k=128,
          chunk_rows=256,
      ),
      dict(
          testcase_name='one_block_chunks',
          block_q=128,
          block_k=128,
          chunk_rows=128,
      ),
      dict(
          testcase_name='wide_key_blocks',
          block_q=128,
          block_k=256,
          chunk_rows=512,
      ),
      dict(
          testcase_name='wide_query_blocks',
          block_q=256,
          block_k=128,
          chunk_rows=256,
      ),
      dict(
          testcase_name='one_chunk',
          block_q=128,
          block_k=128,
          chunk_rows=1024,
      ),
  )
  def test_fused_backward_chunks_visit_each_block_pair_once(
      self, block_q: int, block_k: int, chunk_rows: int
  ):
    """Checks causal block-pair coverage and dQ partial handoff across chunks."""
    max_seq_len = 1024
    lengths = (
        0,
        1,
        127,
        128,
        129,
        255,
        256,
        257,
        383,
        384,
        385,
        511,
        512,
        513,
        700,
        1,
        0,
        1024,
        1000,
        1023,
        31,
    )
    num_slots = math.ceil(max_seq_len / block_q)
    for length in lengths:
      visits, dq_writes, stored = self._simulate_sequence_chunks(
          length,
          block_q=block_q,
          block_k=block_k,
          chunk_rows=chunk_rows,
          num_slots=num_slots,
      )
      self.assertEmpty(stored, msg='a stored dQ partial sum was never read')
      num_query_blocks = math.ceil(length / block_q)
      expected_visits: dict[tuple[int, int], int] = {}
      for query_block in range(num_query_blocks):
        query_end = min((query_block + 1) * block_q, length)
        for kv_block in range(math.ceil(length / block_k)):
          if kv_block * block_k < query_end:
            expected_visits[query_block, kv_block] = 1
      self.assertEqual(visits, expected_visits)
      self.assertEqual(
          dq_writes, {query_block: 1 for query_block in range(num_query_blocks)}
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='square_128', block_q=128, block_k=128, chunk_rows=256
      ),
      dict(testcase_name='wide_k', block_q=128, block_k=256, chunk_rows=512),
      dict(testcase_name='wide_q', block_q=256, block_k=128, chunk_rows=256),
      dict(
          testcase_name='one_chunk', block_q=256, block_k=256, chunk_rows=1024
      ),
      dict(
          testcase_name='non_divisible',
          block_q=256,
          block_k=384,
          chunk_rows=768,
      ),
  )
  def test_fused_backward_interior_blocks_match_causal_target_mask(
      self, block_q: int, block_k: int, chunk_rows: int
  ):
    max_seq_len = 1024
    num_chunks = math.ceil(max_seq_len / chunk_rows)
    cases = (
        (0, 0),
        (1, 0),
        (1, 1),
        (127, 0),
        (128, 32),
        (128, 200),
        (257, 0),
        (257, 1),
        (257, 129),
        (257, 257),
        (513, 100),
        (700, 128),
        (1024, 256),
    )
    q_offsets = jnp.arange(block_q, dtype=jnp.int32)
    k_offsets = jnp.arange(block_k, dtype=jnp.int32)
    for length, num_targets in cases:
      max_id = length - num_targets
      length_arr = jnp.int32(length)
      max_id_arr = jnp.int32(max_id)
      for chunk in range(num_chunks):
        num_kv_blocks, first_q, num_q_blocks = bwd_kernel._key_chunk_extent(
            length,
            chunk,
            block_q=block_q,
            block_k=block_k,
            chunk_rows=chunk_rows,
        )
        num_kv = int(num_kv_blocks)
        if num_kv == 0:
          continue
        chunk_start = chunk * chunk_rows
        for query_step in range(int(num_q_blocks)):
          query_block = int(first_q) + query_step
          pair_blocks = int(
              bwd_kernel._num_pair_blocks(
                  query_block,
                  length,
                  chunk,
                  num_kv,
                  block_q=block_q,
                  block_k=block_k,
                  chunk_rows=chunk_rows,
              )
          )
          interior = int(
              bwd_kernel._num_interior_blocks(
                  query_block,
                  max_id,
                  chunk,
                  pair_blocks,
                  block_q=block_q,
                  block_k=block_k,
                  chunk_rows=chunk_rows,
              )
          )
          self.assertBetween(interior, 0, pair_blocks)
          if num_targets > length:
            self.assertEqual(interior, 0)
          q_pos = query_block * block_q + q_offsets
          expected_interior_mask = jnp.broadcast_to(
              (q_pos < length)[:, None], (block_q, block_k)
          )
          for kv_block in range(interior):
            k_pos = chunk_start + kv_block * block_k + k_offsets
            mask = common.causal_target_mask(
                q_pos, k_pos, length_arr, max_id_arr
            )
            np.testing.assert_array_equal(mask, expected_interior_mask)
          if interior < pair_blocks:
            k_pos = chunk_start + interior * block_k + k_offsets
            mask = common.causal_target_mask(
                q_pos, k_pos, length_arr, max_id_arr
            )
            self.assertFalse(
                bool(jnp.array_equal(mask, expected_interior_mask))
            )

  def test_fused_backward_unmasked_matches_masked_bf16(self):
    """Unmasked interior tile math matches masked tile math bit-for-bit."""
    key = jax.random.key(0)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    heads, block_q, block_k, dqk, dv = 2, 8, 6, 10, 4
    q_tile = jax.random.normal(k1, (heads, block_q, dqk), dtype=jnp.bfloat16)
    do_tile = jax.random.normal(k2, (heads, block_q, dv), dtype=jnp.bfloat16)
    k_tile = jax.random.normal(k3, (heads, block_k, dqk), dtype=jnp.bfloat16)
    v_tile = jax.random.normal(k4, (heads, block_k, dv), dtype=jnp.bfloat16)
    q_pos = block_k + jnp.arange(block_q, dtype=jnp.int32)
    k_pos = jnp.arange(block_k, dtype=jnp.int32)
    length, max_id = 11, 9
    row_valid = (q_pos < length)[None, :, None]
    q_tile = jnp.where(row_valid, q_tile, 0)
    do_tile = jnp.where(row_valid, do_tile, 0)
    valid = common.causal_target_mask(
        q_pos, k_pos, jnp.int32(length), jnp.int32(max_id)
    )
    unmasked = bwd_kernel._fused_backward_tile_updates(
        q_tile,
        do_tile,
        jnp.swapaxes(q_tile, 1, 2),
        jnp.swapaxes(do_tile, 1, 2),
        k_tile,
        v_tile,
        None,
        alpha=0.35,
    )
    masked = bwd_kernel._fused_backward_tile_updates(
        q_tile,
        do_tile,
        jnp.swapaxes(q_tile, 1, 2),
        jnp.swapaxes(do_tile, 1, 2),
        k_tile,
        v_tile,
        valid,
        alpha=0.35,
    )
    expected_shapes = (
        (heads, block_q, dqk),
        (heads, dqk, block_k),
        (heads, dv, block_k),
    )
    for actual, expected, shape in zip(
        unmasked, masked, expected_shapes, strict=True
    ):
      self.assertEqual(actual.shape, shape)
      self.assertTrue(bool(jnp.isfinite(actual).all()))
      self.assertTrue(bool(jnp.any(actual != 0)))
      np.testing.assert_array_equal(actual, expected)

  def test_fused_backward_lean_mask_matches_causal_target_mask_on_padded_diag(
      self,
  ):
    """Dropping `< length` matches `causal_target_mask` on zero-padded tiles."""
    key = jax.random.key(7)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    heads, block, dqk, dv = 2, 8, 10, 4
    q_raw = jax.random.normal(k1, (heads, block, dqk), dtype=jnp.bfloat16)
    do_raw = jax.random.normal(k2, (heads, block, dv), dtype=jnp.bfloat16)
    k_raw = jax.random.normal(k3, (heads, block, dqk), dtype=jnp.bfloat16)
    v_raw = jax.random.normal(k4, (heads, block, dv), dtype=jnp.bfloat16)
    pos = jnp.arange(block, dtype=jnp.int32)
    for length, num_targets in ((5, 0), (5, 2), (5, 5)):
      with self.subTest(length=length, num_targets=num_targets):
        max_id = length - num_targets
        row_valid = (pos < length)[None, :, None]
        q_tile = jnp.where(row_valid, q_raw, 0)
        do_tile = jnp.where(row_valid, do_raw, 0)
        k_tile = jnp.where(row_valid, k_raw, 0)
        v_tile = jnp.where(row_valid, v_raw, 0)
        q_pos, q_ids = bwd_kernel._make_query_mask_coords(
            jnp.int32(0), jnp.int32(max_id), block
        )
        lean_valid = (pos[None, :] < q_ids) | (pos[None, :] == q_pos)
        full_valid = common.causal_target_mask(
            pos, pos, jnp.int32(length), jnp.int32(max_id)
        )
        lean = bwd_kernel._fused_backward_tile_updates(
            q_tile,
            do_tile,
            jnp.swapaxes(q_tile, 1, 2),
            jnp.swapaxes(do_tile, 1, 2),
            k_tile,
            v_tile,
            lean_valid,
            alpha=0.35,
        )
        full = bwd_kernel._fused_backward_tile_updates(
            q_tile,
            do_tile,
            jnp.swapaxes(q_tile, 1, 2),
            jnp.swapaxes(do_tile, 1, 2),
            k_tile,
            v_tile,
            full_valid,
            alpha=0.35,
        )
        for actual, expected in zip(lean, full, strict=True):
          np.testing.assert_array_equal(actual, expected)

  def test_stage_head_major_masks_nan_invalid_rows(self):
    k1, k2, k3, k4 = jax.random.split(jax.random.key(1), 4)
    q_staged = jax.random.normal(k1, (8, 2, 8), dtype=jnp.bfloat16)
    do_staged = jax.random.normal(k2, (8, 2, 8), dtype=jnp.bfloat16)
    q_staged = q_staged.at[5:].set(jnp.nan)
    do_staged = do_staged.at[5:].set(jnp.nan)
    row_valid = (jnp.arange(8) < 5)[None, :, None]

    q_tile = common.stage_head_major(q_staged, row_valid, jnp.bfloat16)
    do_tile = common.stage_head_major(do_staged, row_valid, jnp.bfloat16)
    expected_q = jnp.where(row_valid, jnp.swapaxes(q_staged, 0, 1), 0).astype(
        jnp.bfloat16
    )
    self.assertFalse(bool(jnp.isnan(q_tile).any()))
    np.testing.assert_array_equal(q_tile, expected_q)
    np.testing.assert_array_equal(q_tile[:, 5:, :], 0)

    k_tile = jax.random.normal(k3, (2, 8, 8), dtype=jnp.bfloat16)
    v_tile = jax.random.normal(k4, (2, 8, 8), dtype=jnp.bfloat16)
    unmasked = bwd_kernel._fused_backward_tile_updates(
        q_tile,
        do_tile,
        jnp.swapaxes(q_tile, 1, 2),
        jnp.swapaxes(do_tile, 1, 2),
        k_tile,
        v_tile,
        None,
        alpha=0.35,
    )
    for grad in unmasked:
      self.assertFalse(bool(jnp.isnan(grad).any()))

  @parameterized.named_parameters(
      dict(testcase_name='one_chunk', max_seq_len=512, has_partials=False),
      dict(testcase_name='two_chunks', max_seq_len=16384, has_partials=True),
      dict(
          testcase_name='multi_chunk_v5p_stays_single_core',
          max_seq_len=16384,
          has_partials=True,
          device_kind='TPU v5p',
          num_cores=2,
      ),
  )
  def test_native_backward_has_dq_partials_only_with_several_chunks(
      self,
      max_seq_len: int,
      has_partials: bool,
      device_kind: str = 'TPU7x',
      num_cores: int = 1,
  ):
    total_tokens, heads, dim, block = 32768, 4, 128, 256
    packed = jax.ShapeDtypeStruct((total_tokens, heads, dim), jnp.bfloat16)
    offsets = jnp.arange(0, total_tokens + 1, 512, dtype=jnp.int32)
    targets = jnp.zeros((offsets.shape[0] - 1,), dtype=jnp.int32)
    inv_n = jnp.asarray(1.0 / max_seq_len, dtype=jnp.float32)
    with _abstract_tpu_mesh(device_kind, num_cores=num_cores):
      jaxpr = jax.make_jaxpr(
          lambda do_, q_, k_, v_: _native_backward(
              do_,
              q_,
              k_,
              v_,
              offsets,
              targets,
              inv_n,
              max_seq_len=max_seq_len,
              alpha=1.0 / math.sqrt(dim),
              block_q=block,
              block_k=block,
          )
      )(packed, packed, packed, packed)
    self.assertEmpty(_nested_eqns(jaxpr, 'new_ref'))
    bwd_kernels = _nested_eqns(jaxpr, 'mpmd_map')
    self.assertLen(bwd_kernels, 1)
    self.assertEqual(bwd_kernels[0].params['meshes'][0].num_cores, 1)
    self.assertEmpty(bwd_kernels[0].params['input_output_aliases'])
    out_avals = [var.aval for var in bwd_kernels[0].outvars]
    grad = ((total_tokens, heads, dim), jnp.dtype(jnp.bfloat16))
    partials = (
        (math.ceil(max_seq_len / block), heads, block, dim),
        jnp.dtype(jnp.float32),
    )
    self.assertCountEqual(
        [(aval.shape, aval.dtype) for aval in out_avals],
        [grad, grad, grad] + ([partials] if has_partials else []),
    )

  def _bind_vjp(
      self,
      vjp_op: pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp,
      seq_len: int,
      heads: int = 4,
      dim: int = 128,
      *,
      dtype: jax.typing.DTypeLike = jnp.bfloat16,
  ):
    qkv = jax.ShapeDtypeStruct((seq_len, heads, dim), dtype)
    return vjp_op.bind(
        None,
        None,
        qkv,
        qkv,
        qkv,
        qkv,
        jax.ShapeDtypeStruct((2,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        max_seq_len=seq_len,
    )

  def test_vjp_heuristics_block_thresholds(self):
    vjp_op = pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp(
        bypass_device_check=True
    )
    square_640_and_3x3 = set(itertools.product((128, 256, 512), repeat=2)) | {
        (640, 640)
    }
    with _abstract_tpu_mesh():
      expected_cases = (
          (255, 128, 256),
          (256, 256, 256),
          (512, 256, 512),
          (513, 640, 640),
          (640, 640, 640),
          (641, 512, 1024),
          (1024, 512, 1024),
          (2048, 512, 2048),
          (3488, 512, 3584),
          (4096, 512, 4096),
          (8192, 512, 4608),
          (16384, 512, 4608),
      )
      for max_seq_len, block, chunk_rows in expected_cases:
        with self.subTest(max_seq_len=max_seq_len):
          ba = self._bind_vjp(vjp_op, max_seq_len)
          cfg = vjp_op._get_heuristics_config(ba)
          self.assertEqual(
              cfg,
              pallas_mosaic_tpu_vjp.Config(
                  block_q=block, block_k=block, chunk_rows=chunk_rows
              ),
          )
          autotune = vjp_op._get_autotuning_configs(ba)
          self.assertIn(cfg, autotune)
          if max_seq_len > 512:
            self.assertEqual(
                {(c.block_q, c.block_k) for c in autotune},
                square_640_and_3x3,
            )

      # H=6, D=128 at N=640 overflows 90% TPU7x VMEM at block=640 -> 512,
      # and autotuning prunes (640, 640) while keeping (512, 512).
      ba_step_512 = self._bind_vjp(vjp_op, 640, heads=6, dim=128)
      cfg_step_512 = vjp_op._get_heuristics_config(ba_step_512)
      self.assertEqual((cfg_step_512.block_q, cfg_step_512.block_k), (512, 512))
      autotune_step_512 = vjp_op._get_autotuning_configs(ba_step_512)
      self.assertIn(cfg_step_512, autotune_step_512)
      self.assertNotIn(
          (640, 640), {(c.block_q, c.block_k) for c in autotune_step_512}
      )

      # H=8, D=128 at N=640 and N=3488 overflows 640/512 -> 256.
      for seq_len in (640, 3488):
        with self.subTest(step_256_seq_len=seq_len):
          ba_step_256 = self._bind_vjp(vjp_op, seq_len, heads=8, dim=128)
          cfg_step_256 = vjp_op._get_heuristics_config(ba_step_256)
          self.assertEqual(
              (cfg_step_256.block_q, cfg_step_256.block_k), (256, 256)
          )
          autotune_step_256 = vjp_op._get_autotuning_configs(ba_step_256)
          self.assertIn(cfg_step_256, autotune_step_256)
          self.assertNotIn(
              (512, 512), {(c.block_q, c.block_k) for c in autotune_step_256}
          )

  def test_bwd_diag_strips_and_long_block_tracing(self):
    self.assertEqual(
        bwd_kernel._diag_query_strips(256),
        ((0, 256, 256),),
    )
    self.assertEqual(
        bwd_kernel._diag_query_strips(512),
        ((0, 256, 256), (256, 256, 512)),
    )
    self.assertEqual(
        bwd_kernel._diag_query_strips(640),
        ((0, 256, 256), (256, 256, 512), (512, 128, 640)),
    )
    packed = jax.ShapeDtypeStruct((2048, 4, 128), jnp.bfloat16)
    offsets = jax.ShapeDtypeStruct((3,), jnp.int32)
    targets = jax.ShapeDtypeStruct((2,), jnp.int32)
    with _abstract_tpu_mesh():
      for max_seq_len, block_q, block_k in (
          (512, 512, 512),
          (640, 640, 640),
          (3488, 512, 512),
          (3488, 640, 640),
          (1100, 512, 256),
      ):
        with self.subTest(
            max_seq_len=max_seq_len, block_q=block_q, block_k=block_k
        ):
          jaxpr = jax.make_jaxpr(
              lambda do_, q_, k_, v_, off_, tgt_, n=max_seq_len, bq=block_q, bk=block_k: (
                  _native_backward(
                      do_,
                      q_,
                      k_,
                      v_,
                      off_,
                      tgt_,
                      1.0 / n,
                      max_seq_len=n,
                      alpha=1.0 / math.sqrt(128),
                      block_q=bq,
                      block_k=bk,
                  )
              )
          )(packed, packed, packed, packed, offsets, targets)
          self.assertLen(jaxpr.out_avals, 3)
          bwd_kernels = _nested_eqns(jaxpr, 'mpmd_map')
          self.assertLen(bwd_kernels, 1)
          self.assertIn(
              'pallas_jagged_hstu_attention_bwd_fused', str(bwd_kernels[0])
          )

  def test_vjp_heuristics_vmem_fallback_short_seq_and_non_bf16(self):
    vjp_op = pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp(
        bypass_device_check=True
    )
    offsets = jnp.asarray([0, 512], dtype=jnp.int32)
    targets = jnp.zeros((1,), dtype=jnp.int32)

    with _abstract_tpu_mesh():
      # H=24, D=256 overflows the 90% TPU7x VMEM budget (~55.6 MiB) at
      # block=256, so heuristics falls back to block=128.
      ba_wide = self._bind_vjp(vjp_op, 512, heads=24, dim=256)
      cfg_wide = vjp_op._get_heuristics_config(ba_wide)
      self.assertEqual((cfg_wide.block_q, cfg_wide.block_k), (128, 128))
      self.assertIsNotNone(cfg_wide.chunk_rows)
      self.assertGreater(cfg_wide.chunk_rows, 0)

      # Short sequences (max_seq_len < 256) pick 128x128 directly.
      self.assertEqual(
          vjp_op._get_heuristics_config(self._bind_vjp(vjp_op, 128)),
          pallas_mosaic_tpu_vjp.Config(
              block_q=128, block_k=128, chunk_rows=128
          ),
      )
      ba_200 = self._bind_vjp(vjp_op, 200)
      self.assertEqual(
          vjp_op._get_heuristics_config(ba_200),
          pallas_mosaic_tpu_vjp.Config(
              block_q=128, block_k=128, chunk_rows=256
          ),
      )

      # Valid bf16 shapes exceeding VMEM even at block=128 raise
      # NotImplementedError rather than ValueError.
      with self.assertRaisesRegex(NotImplementedError, r'does not fit in VMEM'):
        vjp_op._get_heuristics_config(
            self._bind_vjp(vjp_op, 128, heads=64, dim=256)
        )

      # Large float32 inputs raise NotImplementedError rather than a VMEM
      # ValueError from sizing f32 buffers.
      ba_f32 = self._bind_vjp(vjp_op, 512, heads=32, dim=256, dtype=jnp.float32)
      with self.assertRaisesRegex(NotImplementedError, 'bf16'):
        vjp_op._get_heuristics_config(ba_f32)
      self.assertEmpty(vjp_op._get_autotuning_configs(ba_f32))

      small_bf16 = jax.ShapeDtypeStruct((512, 4, 128), jnp.bfloat16)
      small_f32 = jax.ShapeDtypeStruct((512, 4, 128), jnp.float32)
      for q_spec, k_spec, v_spec in (
          (small_bf16, small_f32, small_bf16),
          (small_bf16, small_bf16, small_f32),
      ):
        ba_mixed = vjp_op.bind(
            None,
            None,
            v_spec,
            q_spec,
            k_spec,
            v_spec,
            offsets,
            targets,
            max_seq_len=512,
        )
        with self.assertRaisesRegex(NotImplementedError, 'bf16'):
          vjp_op._get_heuristics_config(ba_mixed)
        self.assertEmpty(vjp_op._get_autotuning_configs(ba_mixed))

      # Directly verify bf16 autotuning candidate pruning across shapes.
      self.assertEqual(
          {
              (c.block_q, c.block_k)
              for c in vjp_op._get_autotuning_configs(ba_200)
          },
          {(128, 128)},
      )
      self.assertEqual(
          {
              (c.block_q, c.block_k)
              for c in vjp_op._get_autotuning_configs(ba_wide)
          },
          {(128, 128)},
      )
      self.assertLen(
          vjp_op._get_autotuning_configs(self._bind_vjp(vjp_op, 16384)), 10
      )

  def test_vjp_config_vmem_limit_bytes_enforced_and_propagated(self):
    packed = jax.ShapeDtypeStruct((1024, 4, 128), jnp.bfloat16)
    offsets = jnp.asarray([0, 1024], dtype=jnp.int32)
    targets = jnp.zeros((1,), dtype=jnp.int32)
    inv_n = jnp.asarray(1.0 / 1024, dtype=jnp.float32)
    too_small = pallas_mosaic_tpu_vjp.Config(
        block_q=256,
        block_k=256,
        chunk_rows=1024,
        vmem_limit_bytes=8 * 1024 * 1024,
    )
    custom_limit = 48 * 1024 * 1024
    valid_cfg = pallas_mosaic_tpu_vjp.Config(
        block_q=256,
        block_k=256,
        chunk_rows=1024,
        vmem_limit_bytes=custom_limit,
    )
    with _abstract_tpu_mesh():
      with self.assertRaisesRegex(ValueError, r'does not fit in VMEM.*8 MiB'):
        jax.make_jaxpr(
            lambda do_, q_, k_, v_: _native_backward(
                do_,
                q_,
                k_,
                v_,
                offsets,
                targets,
                inv_n,
                max_seq_len=1024,
                alpha=1.0 / math.sqrt(128),
                config=too_small,
            )
        )(packed, packed, packed, packed)

      jaxpr = jax.make_jaxpr(
          lambda do_, q_, k_, v_: _native_backward(
              do_,
              q_,
              k_,
              v_,
              offsets,
              targets,
              inv_n,
              max_seq_len=1024,
              alpha=1.0 / math.sqrt(128),
              config=valid_cfg,
          )
      )(packed, packed, packed, packed)
    self.assertIn(f'vmem_limit_bytes={custom_limit}', str(jaxpr))

  def test_bwd_tiling_resolution_and_piecewise_vmem(self):
    vjp_op = pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp(
        bypass_device_check=True
    )
    with _abstract_tpu_mesh('TPU7x'):
      # Prefers 1 chunk (pb=2) over 2 chunks (pb=4) at N=7936.
      cr, pb = bwd_kernel.resolve_backward_tiling(
          7936, block_q=256, block_k=256, num_heads=4, dqk=128, dv_dim=128
      )
      self.assertEqual((cr, pb), (7936, 2))
      self.assertEqual(
          bwd_kernel.resolve_backward_tiling(
              7936,
              block_q=256,
              block_k=256,
              num_heads=4,
              dqk=128,
              dv_dim=128,
              chunk_rows=cr,
          ),
          (cr, pb),
      )
      # Verify the traced kernel allocates k_raw_ref for prefetch_blocks=2.
      packed = jax.ShapeDtypeStruct((7936, 4, 128), jnp.bfloat16)
      offsets = jnp.asarray([0, 7936], dtype=jnp.int32)
      targets = jnp.zeros((1,), dtype=jnp.int32)
      inv_n = jnp.asarray(1.0 / 7936, dtype=jnp.float32)
      jaxpr = jax.make_jaxpr(
          lambda do_, q_, k_, v_: _native_backward(
              do_,
              q_,
              k_,
              v_,
              offsets,
              targets,
              inv_n,
              max_seq_len=7936,
              alpha=1.0 / math.sqrt(128),
              config=pallas_mosaic_tpu_vjp.Config(
                  block_q=256, block_k=256, chunk_rows=7936
              ),
          )
      )(packed, packed, packed, packed)
      self.assertIn('bf16[512,4,128]', str(_lower_jaxpr(jaxpr)))
      self.assertLen(_nested_eqns(jaxpr, 'run_scoped'), 2)

      # Explicit oversized chunk_rows still caps prefetch_blocks by max_seq_len,
      # and skips tracing a dead `_stage_rest_kv_blocks` pipeline.
      self.assertEqual(
          bwd_kernel.resolve_backward_tiling(
              512,
              block_q=256,
              block_k=256,
              num_heads=4,
              dqk=128,
              dv_dim=128,
              chunk_rows=1024,
          ),
          (1024, 2),
      )
      packed_short = jax.ShapeDtypeStruct((384, 4, 128), jnp.bfloat16)
      jaxpr_short = jax.make_jaxpr(
          lambda do_, q_, k_, v_: _native_backward(
              do_,
              q_,
              k_,
              v_,
              jnp.asarray([0, 384], dtype=jnp.int32),
              targets,
              jnp.asarray(1.0 / 384, dtype=jnp.float32),
              max_seq_len=384,
              alpha=1.0 / math.sqrt(128),
              config=pallas_mosaic_tpu_vjp.Config(
                  block_q=256, block_k=128, chunk_rows=512
              ),
          )
      )(packed_short, packed_short, packed_short, packed_short)
      self.assertLen(_nested_eqns(jaxpr_short, 'run_scoped'), 1)

      # Tight 14.4 MiB limit: steps prefetch_blocks down smoothly instead of
      # shrinking chunk_rows or cliff-dropping straight to 1.
      tight_limit = int(16 * 1024 * 1024 * 0.9)
      self.assertEqual(
          bwd_kernel.resolve_backward_tiling(
              4096,
              block_q=256,
              block_k=256,
              num_heads=4,
              dqk=128,
              dv_dim=128,
              vmem_limit_bytes=tight_limit,
          ),
          (512, 2),
      )
      self.assertEqual(
          bwd_kernel.resolve_backward_tiling(
              2048,
              block_q=512,
              block_k=512,
              num_heads=1,
              dqk=128,
              dv_dim=256,
              vmem_limit_bytes=tight_limit,
          ),
          (1024, 2),
      )

    # Verify exact v6e tiling across the piecewise `raw_blocks < chunk_blocks`
    # step and that autotuning surfaces the exact VMEM-tight config.
    with _abstract_tpu_mesh('TPU v6e'):
      for max_seq_len, heads, dqk, dv, expected in (
          (2048, 8, 256, 512, (1536, 1)),
          (8192, 5, 128, 512, (4096, 1)),
      ):
        self.assertEqual(
            bwd_kernel.resolve_backward_tiling(
                max_seq_len,
                block_q=128,
                block_k=512,
                num_heads=heads,
                dqk=dqk,
                dv_dim=dv,
            ),
            expected,
        )
        q_spec = jax.ShapeDtypeStruct((max_seq_len, heads, dqk), jnp.bfloat16)
        v_spec = jax.ShapeDtypeStruct((max_seq_len, heads, dv), jnp.bfloat16)
        ba = vjp_op.bind(
            None,
            None,
            v_spec,
            q_spec,
            q_spec,
            v_spec,
            jnp.asarray([0, max_seq_len], dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            max_seq_len=max_seq_len,
        )
        self.assertIn(
            pallas_mosaic_tpu_vjp.Config(
                block_q=128, block_k=512, chunk_rows=expected[0]
            ),
            vjp_op._get_autotuning_configs(ba),
        )

  def test_fused_backward_prefetch_blocks(self):
    for block_k, heads, dim, expected in (
        (128, 4, 128, 8),
        (256, 4, 128, 4),
        (512, 4, 128, 2),
        (256, 4, 64, 4),
        (256, 8, 256, 1),
        (1280, 8, 256, 1),
    ):
      self.assertEqual(
          bwd_kernel.fused_backward_prefetch_blocks(
              block_k=block_k,
              num_heads=heads,
              dqk=dim,
              dv_dim=dim,
              dtype=jnp.bfloat16,
          ),
          expected,
      )
    with self.assertRaisesRegex(ValueError, 'positive'):
      bwd_kernel.fused_backward_prefetch_blocks(
          block_k=256, num_heads=0, dqk=128, dv_dim=128
      )

  def test_rejects_invalid_num_targets_shape(self):
    q, k, v, offsets = _make_packed_inputs([3, 2])
    with self.assertRaisesRegex(ValueError, r'shape \[B\]'):
      api.jagged_hstu_attention(
          q,
          k,
          v,
          offsets,
          jnp.zeros((3,), dtype=jnp.int32),
          max_seq_len=4,
          implementation='xla',
      )

  def test_rejects_dense_grad_out_in_backward(self):
    q, k, v, offsets = _make_packed_inputs([3, 2])
    targets = jnp.zeros((2,), dtype=jnp.int32)
    grad_out = jnp.zeros((2, 2, 4, 6), dtype=v.dtype)

    with self.assertRaisesRegex(ValueError, 'packed shape'):
      base.JaggedHstuAttentionVjp()(
          None,
          None,
          grad_out,
          q,
          k,
          v,
          offsets,
          targets,
          max_seq_len=4,
          scale=0.5,
          inv_n=0.25,
      )

  def test_native_ops_reject_non_bf16(self):
    q_f32, k_f32, v_f32, offsets = _make_packed_inputs(
        [128], heads=2, dqk=128, dv=128
    )
    targets = jnp.zeros((1,), dtype=jnp.int32)
    with _abstract_tpu_mesh():
      with self.assertRaisesRegex(NotImplementedError, 'bf16'):
        _native_forward(
            q_f32,
            k_f32,
            v_f32,
            offsets,
            targets,
            max_seq_len=128,
            block_q=128,
            block_k=128,
        )
      with self.assertRaisesRegex(NotImplementedError, 'bf16'):
        _native_backward(
            v_f32,
            q_f32,
            k_f32,
            v_f32,
            offsets,
            targets,
            1.0 / 128,
            max_seq_len=128,
            alpha=1.0 / math.sqrt(128),
            block_q=128,
            block_k=128,
        )

  def test_pydantic_configs_validate_block_alignment(self):
    with self.assertRaisesRegex(pydantic.ValidationError, 'multiple of 128'):
      pallas_mosaic_tpu.Config(block_q=64, block_k=128, chunk_rows=128)
    with self.assertRaisesRegex(ValueError, 'multiple of block_q'):
      pallas_mosaic_tpu.Config(block_q=256, block_k=128, chunk_rows=384)
    with self.assertRaisesRegex(pydantic.ValidationError, 'multiple of 128'):
      pallas_mosaic_tpu_vjp.Config(block_q=128, block_k=96, chunk_rows=256)
    with self.assertRaisesRegex(ValueError, 'lcm'):
      pallas_mosaic_tpu_vjp.Config(block_q=256, block_k=128, chunk_rows=384)

  def test_api_xla_forward_vjp_and_cpu_fallback(self):
    lengths = [5, 0, 7]
    q, k, v, offsets = _make_packed_inputs(lengths, heads=2, dqk=8, dv=6)
    targets = jnp.asarray([1, 0, 2], dtype=jnp.int32)
    max_seq_len = 8
    alpha = 0.25
    inv_n = 0.125

    def ref_fn(q_: jax.Array, k_: jax.Array, v_: jax.Array) -> jax.Array:
      dense = base.jagged_hstu_attention_reference(
          q_, k_, v_, offsets, targets, max_seq_len, alpha, inv_n
      )
      return reference_utils.pack_dense_output(dense, lengths)

    def api_fn(q_: jax.Array, k_: jax.Array, v_: jax.Array) -> jax.Array:
      return api.jagged_hstu_attention(
          q_,
          k_,
          v_,
          offsets,
          targets,
          max_seq_len=max_seq_len,
          scale=alpha,
          inv_n=inv_n,
      )

    expected_out, ref_vjp = jax.vjp(ref_fn, q, k, v)
    actual_out, api_vjp = jax.vjp(api_fn, q, k, v)
    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-5, atol=1e-5)

    grad_out = jax.random.normal(jax.random.key(13), expected_out.shape)
    for actual_g, expected_g in zip(
        api_vjp(grad_out), ref_vjp(grad_out), strict=True
    ):
      np.testing.assert_allclose(actual_g, expected_g, rtol=1e-5, atol=1e-5)

    callable_out = api.jagged_hstu_attention(
        q,
        k,
        v,
        offsets,
        targets,
        max_seq_len=max_seq_len,
        scale=alpha,
        inv_n=inv_n,
        implementation=api.IMPLEMENTATIONS['xla'],
    )
    np.testing.assert_allclose(
        callable_out, expected_out, rtol=1e-5, atol=1e-5
    )

    with self.assertRaisesRegex(NotImplementedError, 'Not supported on'):
      api.jagged_hstu_attention(
          q,
          k,
          v,
          offsets,
          targets,
          max_seq_len=max_seq_len,
          implementation='mosaic',
      )
    with self.assertRaises(ExceptionGroup) as exc_ctx:
      api.jagged_hstu_attention(
          q,
          k,
          v,
          offsets,
          targets,
          max_seq_len=max_seq_len,
          implementation=('mosaic_tpu', 'mosaic'),
      )
    self.assertLen(exc_ctx.exception.exceptions, 2)

    with self.assertRaises(jaxtyping.TypeCheckError):
      api.jagged_hstu_attention(
          q, k, v, offsets, targets, max_seq_len=max_seq_len,
          implementation=cast(Any, 'unknown'),
      )
    with self.assertRaisesRegex(ValueError, 'empty sequence'):
      api.jagged_hstu_attention(
          q, k, v, offsets, targets, max_seq_len=max_seq_len,
          implementation=(),
      )

  def test_autotuning_cache_key_normalizes_scalars_and_round_trips(self):
    spec = arg_specs.ARG_SPECS[0]
    fwd_op = pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention()
    ba_a = fwd_op.bind(**spec.args)
    # ArgSpec arrays are hashable so BoundArguments and spec dicts can be keyed.
    self.assertIsInstance(hash(ba_a), int)
    self.assertIsInstance(hash(tuple(spec.args.items())), int)
    alt_args: dict[str, Any] = {
        **spec.args,
        'seq_offsets': np.asarray(spec.args['seq_offsets'], dtype=np.int64),
        'num_targets': None,
        'scale': 0.5,
        'inv_n': 0.25,
    }
    ba_b = fwd_op.bind(**alt_args)
    self.assertEqual(ba_a.autotuning_cache_key, ba_b.autotuning_cache_key)

    fwd_adapter = cache_lib._get_cache_adapter(fwd_op)
    fwd_json = fwd_adapter.dump_json(
        {ba_a.autotuning_cache_key: autotuner_lib.AutotuningData()},
        round_trip=True,
    )
    decoded_fwd = fwd_adapter.validate_json(fwd_json)
    self.assertLen(decoded_fwd, 1)
    rebound_key = fwd_op.bind(**next(iter(decoded_fwd))).autotuning_cache_key
    self.assertEqual(rebound_key, ba_a.autotuning_cache_key)

    vjp_op = pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp()
    fwd_args = ba_a.arguments
    vjp_a = vjp_op.bind(
        residuals=None, out=None, dout=fwd_args['v'], **fwd_args
    )
    vjp_b = vjp_op.bind(
        residuals=None,
        out=fwd_args['v'],
        dout=fwd_args['v'],
        **(
            dict(fwd_args)
            | {
                'seq_offsets': np.asarray(
                    fwd_args['seq_offsets'], dtype=np.int64
                ),
                'num_targets': None,
            }
        ),
    )
    self.assertEqual(vjp_a.autotuning_cache_key, vjp_b.autotuning_cache_key)

  def test_explicit_config_tracing(self):
    q_spec = jax.ShapeDtypeStruct((640, 4, 128), jnp.bfloat16)
    offsets = jnp.asarray([0, 640], dtype=jnp.int32)
    targets = jnp.zeros((1,), dtype=jnp.int32)
    fwd_cfg = pallas_mosaic_tpu.Config(
        block_q=640, block_k=640, chunk_rows=1280
    )
    fwd_bf16_silu_cfg = pallas_mosaic_tpu.Config(
        block_q=640, block_k=640, chunk_rows=1280, bf16_tanh_silu=True
    )
    bwd_cfg = pallas_mosaic_tpu_vjp.Config(
        block_q=128, block_k=128, chunk_rows=256
    )
    bwd_auto_chunk_cfg = pallas_mosaic_tpu_vjp.Config(block_q=128, block_k=256)
    with _abstract_tpu_mesh():
      for cfg in (fwd_cfg, fwd_bf16_silu_cfg):
        fwd_jaxpr = jax.make_jaxpr(
            lambda q_, k_, v_, cfg_=cfg: _native_forward(
                q_, k_, v_, offsets, targets, max_seq_len=1280, config=cfg_
            )
        )(q_spec, q_spec, q_spec)
        self.assertEqual(fwd_jaxpr.out_avals[0].shape, (640, 4, 128))
      for cfg in (bwd_cfg, bwd_auto_chunk_cfg):
        bwd_jaxpr = jax.make_jaxpr(
            lambda do_, q_, k_, v_, cfg_=cfg: _native_backward(
                do_,
                q_,
                k_,
                v_,
                offsets,
                targets,
                jnp.asarray(1.0 / 640, dtype=jnp.float32),
                max_seq_len=640,
                alpha=1.0 / math.sqrt(128),
                config=cfg_,
            )
        )(q_spec, q_spec, q_spec, q_spec)
        self.assertLen(bwd_jaxpr.out_avals, 3)

  def test_bypass_device_check_propagates_to_vjp(self):
    op = pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention(
        bypass_device_check=True
    )
    self.assertIsInstance(
        op.vjp, pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp
    )
    assert isinstance(
        op.vjp, pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp
    )
    self.assertTrue(op.vjp.bypass_device_check)

  def test_vjp_rejects_return_residuals_and_non_bf16(self):
    vjp_op = pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp(
        bypass_device_check=True
    )
    x_bf16 = jnp.zeros((128, 2, 128), dtype=jnp.bfloat16)
    x_f32 = jnp.zeros((128, 2, 128), dtype=jnp.float32)
    offsets = jnp.asarray([0, 128], dtype=jnp.int32)
    targets = jnp.zeros((1,), dtype=jnp.int32)
    with _abstract_tpu_mesh():
      with self.assertRaisesRegex(NotImplementedError, 'return_residuals'):
        vjp_op(
            None,
            None,
            x_bf16,
            x_bf16,
            x_bf16,
            x_bf16,
            offsets,
            targets,
            max_seq_len=128,
            return_residuals=True,
        )
      with self.assertRaisesRegex(NotImplementedError, 'bf16'):
        vjp_op(
            None,
            None,
            x_f32,
            x_f32,
            x_f32,
            x_f32,
            offsets,
            targets,
            max_seq_len=128,
        )

  def test_base_xla_vjp_matches_reference_and_rejects_residuals(self):
    lengths = [5, 0, 7]
    q, k, v, offsets = _make_packed_inputs(lengths, heads=2, dqk=8, dv=6)
    targets = jnp.asarray([1, 0, 2], dtype=jnp.int32)
    max_seq_len = 8
    alpha = 0.25
    inv_n = 0.125
    dout = jax.random.normal(jax.random.key(19), v.shape)
    vjp_op = base.JaggedHstuAttentionVjp()

    def _ref_for_targets(resolved: jax.Array):
      def _ref(q_: jax.Array, k_: jax.Array, v_: jax.Array) -> jax.Array:
        dense = base.jagged_hstu_attention_reference(
            q_, k_, v_, offsets, resolved, max_seq_len, alpha, inv_n
        )
        return base.dense_values_to_packed(
            (dense,), offsets, q_.shape[0]
        )[0]

      return _ref

    for num_targets in (targets, None):
      resolved = base.resolve_num_targets(num_targets, offsets)
      _, pullback = jax.vjp(_ref_for_targets(resolved), q, k, v)
      expected = pullback(dout)
      grads = vjp_op(
          None,
          None,
          dout,
          q,
          k,
          v,
          offsets,
          num_targets,
          max_seq_len=max_seq_len,
          scale=alpha,
          inv_n=inv_n,
      )
      for actual, exp in zip(
          (grads['q'], grads['k'], grads['v']), expected, strict=True
      ):
        np.testing.assert_allclose(actual, exp, rtol=1e-5, atol=1e-5)

    with self.assertRaisesRegex(NotImplementedError, 'return_residuals'):
      vjp_op(
          None,
          None,
          dout,
          q,
          k,
          v,
          offsets,
          targets,
          max_seq_len=max_seq_len,
          return_residuals=True,
      )

  def test_validate_packed_qkv_rejects_non_integer_and_empty_dims(self):
    q = jnp.zeros((4, 1, 4), dtype=jnp.float32)
    float_offsets = jnp.asarray([0.0, 4.0], dtype=jnp.float32)
    int_offsets = jnp.asarray([0, 4], dtype=jnp.int32)
    float_targets = jnp.asarray([1.0], dtype=jnp.float32)
    with self.assertRaises(jaxtyping.TypeCheckError):
      api.jagged_hstu_attention(
          q, q, q, float_offsets, None, max_seq_len=4, implementation='xla'
      )
    with self.assertRaisesRegex(ValueError, 'seq_offsets.*integer'):
      base.validate_packed_qkv(q, q, q, float_offsets, None, max_seq_len=4)
    with self.assertRaises(jaxtyping.TypeCheckError):
      api.jagged_hstu_attention(
          q,
          q,
          q,
          int_offsets,
          float_targets,
          max_seq_len=4,
          implementation='xla',
      )
    with self.assertRaisesRegex(ValueError, 'num_targets.*integer'):
      base.validate_packed_qkv(
          q, q, q, int_offsets, float_targets, max_seq_len=4
      )
    ref_jaxpr = jax.make_jaxpr(
        lambda q_, k_, v_: api.jagged_hstu_attention(
            q_, k_, v_, int_offsets, None, max_seq_len=4, implementation='xla'
        )
    )(q, q, q)
    dot_eqns = _nested_eqns(ref_jaxpr, 'dot_general')
    self.assertLen(dot_eqns, 2)
    for eqn in dot_eqns:
      self.assertEqual(
          eqn.params['precision'],
          (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST),
      )
    q_empty = jnp.zeros((4, 1, 0), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'feature dimensions'):
      api.jagged_hstu_attention(
          q_empty,
          q_empty,
          q_empty,
          jnp.asarray([0, 4], dtype=jnp.int32),
          None,
          max_seq_len=4,
          implementation='xla',
      )
    q_zero_heads = jnp.zeros((4, 0, 4), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'head and feature dimensions'):
      api.jagged_hstu_attention(
          q_zero_heads,
          q_zero_heads,
          q_zero_heads,
          jnp.asarray([0, 4], dtype=jnp.int32),
          None,
          max_seq_len=4,
          implementation='xla',
      )


if __name__ == '__main__':
  absltest.main()
