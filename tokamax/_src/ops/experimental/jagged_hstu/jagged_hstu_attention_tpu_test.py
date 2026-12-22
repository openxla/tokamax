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
"""Numerical parity tests for native TPU Pallas jagged HSTU attention."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import json
import math
from typing import Any
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.jagged_hstu import api
from tokamax._src.ops.experimental.jagged_hstu import base
from tokamax._src.ops.experimental.jagged_hstu import bwd_kernel
from tokamax._src.ops.experimental.jagged_hstu import fwd_kernel
from tokamax._src.ops.experimental.jagged_hstu import jagged_hstu_attention_reference_utils as reference_utils
from tokamax._src.ops.experimental.jagged_hstu import pallas_mosaic_tpu
from tokamax._src.ops.experimental.jagged_hstu import pallas_mosaic_tpu_vjp

import pytest


def _append_nan_tail(x: jax.Array, tail_rows: int) -> jax.Array:
  """Appends `tail_rows` NaN rows along axis 0 to a packed tensor."""
  tail = jnp.full((tail_rows, *x.shape[1:]), jnp.nan, dtype=x.dtype)
  return jnp.concatenate([x, tail], axis=0)


@contextlib.contextmanager
def _poison_pallas_outputs(
    launch_fn: Any,
    poison_keys: Sequence[str] | None = None,
    *,
    module: Any = fwd_kernel,
):
  """Patches `pl.kernel` to alias NaN-filled HBM refs as kernel outputs."""
  orig_kernel = module.pl.kernel

  def _wrapped_kernel(body: Any, out_type: Any = (), **kwargs: Any) -> Any:
    if poison_keys is None:

      def _call(*args: Any) -> jax.Array:
        poison_ref = jax.new_ref(
            jnp.full(out_type.shape, jnp.nan, out_type.dtype)
        )
        orig_kernel(body, out_type=(), **kwargs)(*args, poison_ref)
        return jax.freeze(poison_ref)

      return _call

    keys = tuple(poison_keys)
    new_out_type = {k: (None if k in keys else v) for k, v in out_type.items()}

    def _call_dict(*args: Any) -> dict[str, Any]:
      poison_refs = {
          k: jax.new_ref(
              jnp.full(out_type[k].shape, jnp.nan, out_type[k].dtype)
          )
          for k in keys
      }

      def _body(*kernel_args: Any, **kernel_kwargs: Any) -> None:
        *in_refs, p_refs, out_refs = kernel_args
        body(*in_refs, {**out_refs, **p_refs}, **kernel_kwargs)

      res = orig_kernel(_body, out_type=new_out_type, **kwargs)(
          *args, poison_refs
      )
      return {**res, **{k: jax.freeze(r) for k, r in poison_refs.items()}}

    return _call_dict

  launch_fn.clear_cache()
  try:
    with mock.patch.object(
        module.pl, 'kernel', autospec=True, side_effect=_wrapped_kernel
    ):
      yield
  finally:
    launch_fn.clear_cache()


def _make_bf16_inputs(
    lengths: Sequence[int],
    *,
    heads: int = 4,
    dqk: int = 128,
    dv: int = 128,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  total_length = sum(lengths)
  q_key, k_key, v_key, do_key = jax.random.split(jax.random.key(seed), 4)
  q = jax.random.normal(q_key, (total_length, heads, dqk), dtype=jnp.bfloat16)
  k = jax.random.normal(k_key, (total_length, heads, dqk), dtype=jnp.bfloat16)
  v = jax.random.normal(v_key, (total_length, heads, dv), dtype=jnp.bfloat16)
  do = jax.random.normal(do_key, (total_length, heads, dv), dtype=jnp.bfloat16)
  offsets = jnp.asarray([0, *np.cumsum(lengths)], dtype=jnp.int32)
  return q, k, v, do, offsets


def _native_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    *,
    max_seq_len: int,
    scale: float,
    inv_n: float | jax.Array,
    block_q: int | None = None,
    block_k: int | None = None,
    chunk_rows: int | None = None,
    bf16_tanh_silu: bool | None = None,
) -> jax.Array:
  """Runs the native TPU forward op, optionally with explicit tiling."""
  knobs = {
      name: value
      for name, value in (
          ('block_q', block_q),
          ('block_k', block_k),
          ('chunk_rows', chunk_rows),
          ('bf16_tanh_silu', bf16_tanh_silu),
      )
      if value is not None
  }
  config = pallas_mosaic_tpu.Config(**knobs) if knobs else None
  return pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention(config=config)(
      q,
      k,
      v,
      seq_offsets,
      num_targets,
      max_seq_len=max_seq_len,
      scale=scale,
      inv_n=inv_n,
  )


def _native_backward(
    do: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    inv_n: float | jax.Array,
    *,
    max_seq_len: int,
    alpha: float,
    block_q: int | None = None,
    block_k: int | None = None,
    chunk_rows: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs the native TPU backward op, optionally with explicit tiling."""
  knobs = {
      name: value
      for name, value in (
          ('block_q', block_q),
          ('block_k', block_k),
          ('chunk_rows', chunk_rows),
      )
      if value is not None
  }
  config = pallas_mosaic_tpu_vjp.Config(**knobs) if knobs else None
  grads = pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp(
      config=config
  )(
      None,
      None,
      do,
      q,
      k,
      v,
      seq_offsets,
      num_targets,
      max_seq_len=max_seq_len,
      scale=alpha,
      inv_n=inv_n,
  )
  return grads['q'], grads['k'], grads['v']


def _jit_native_backward(
    *,
    max_seq_len: int,
    alpha: float,
    block_q: int,
    block_k: int,
    chunk_rows: int | None = None,
    prefetch_blocks: int | None = None,
) -> Any:
  """Returns a jitted backward callable, supporting explicit prefetch_blocks."""
  if prefetch_blocks is None:
    return jax.jit(
        lambda *xs: _native_backward(
            *xs,
            max_seq_len=max_seq_len,
            alpha=alpha,
            block_q=block_q,
            block_k=block_k,
            chunk_rows=chunk_rows,
        )
    )
  return jax.jit(
      lambda *xs: bwd_kernel.native_jagged_hstu_attention_backward(
          *xs,
          max_seq_len=max_seq_len,
          alpha=alpha,
          block_q=block_q,
          block_k=block_k,
          chunk_rows=chunk_rows,
          prefetch_blocks=prefetch_blocks,
      )
  )


def _scoped_vmem_bytes(compiled_hlo: str | None, kernel_name: str) -> int:
  """Returns the scoped VMEM Mosaic reports for a kernel in compiled HLO."""
  if compiled_hlo is None:
    raise ValueError('the compiled HLO text is not available')
  decoder = json.JSONDecoder()
  marker = 'backend_config='
  for line in compiled_hlo.splitlines():
    if 'custom_call_target="tpu_custom_call"' not in line:
      continue
    if kernel_name not in line:
      continue
    config_pos = line.find(marker)
    if config_pos == -1:
      continue
    config, _ = decoder.raw_decode(line, config_pos + len(marker))
    configs = config.get('used_scoped_memory_configs')
    if configs is None:
      continue
    # Memory space 1 is VMEM.
    return sum(
        int(entry['size'])
        for entry in configs
        if str(entry.get('memory_space')) == '1'
    )
  raise ValueError(f'no scoped memory config for {kernel_name} in compiled HLO')


# Paired (length, num_targets) cases around multiples of 128 up to 512, plus
# empty sequences and a 31-row tail ending inside a block.
_CHUNK_EDGE_CASES: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 1),
    (127, 5),
    (128, 0),
    (129, 129),
    (255, 64),
    (256, 0),
    (257, 1),
    (383, 100),
    (384, 0),
    (385, 385),
    (511, 300),
    (512, 0),
    (513, 13),
    (700, 20),
    (1, 0),
    (0, 0),
    (1024, 64),
    (1000, 700),
    (31, 3),
)
_CHUNK_EDGE_LENGTHS = tuple(length for length, _ in _CHUNK_EDGE_CASES)
_CHUNK_EDGE_TARGETS = tuple(target for _, target in _CHUNK_EDGE_CASES)


def _relative_l2_error(actual: np.ndarray, expected: np.ndarray) -> float:
  actual_f64 = actual.astype(np.float64)
  expected_f64 = expected.astype(np.float64)
  denom = float(np.linalg.norm(expected_f64))
  if denom == 0.0:
    return float(np.linalg.norm(actual_f64))
  return float(np.linalg.norm(actual_f64 - expected_f64) / denom)


def _skip_unless_supported_tpu(case: absltest.TestCase) -> None:
  if jax.default_backend() != 'tpu':
    case.skipTest('Native Pallas HSTU tests require a TPU backend.')
  if pltpu.get_tpu_info().generation < 5:
    case.skipTest('Native Pallas HSTU tests require TPU v5 or newer.')


def _assert_bf16_matches_fp32_oracle(
    case: absltest.TestCase,
    actual: jax.Array,
    expected_f32: np.ndarray,
    *,
    label: str,
    rtol: float = 2e-2,
    atol: float = 2e-2,
    max_rel_l2: float = 5e-3,
) -> None:
  case.assertEqual(actual.dtype, jnp.bfloat16)
  case.assertEqual(actual.shape, expected_f32.shape)
  actual_f32 = np.asarray(actual.astype(jnp.float32))
  rel_l2 = _relative_l2_error(actual_f32, expected_f32)
  case.assertLess(
      rel_l2,
      max_rel_l2,
      msg=f'{label} relative L2 error {rel_l2:.6f} exceeded {max_rel_l2}',
  )
  np.testing.assert_allclose(
      actual_f32,
      expected_f32,
      rtol=rtol,
      atol=atol,
      err_msg=f'{label} elementwise mismatch against fp32 oracle',
  )


def _assert_gradients_match_oracle(
    case: absltest.TestCase,
    actuals: Sequence[jax.Array],
    expected: Sequence[np.ndarray],
) -> None:
  for label, actual, expected_grad in zip(
      ('dq', 'dk', 'dv'), actuals, expected, strict=True
  ):
    with case.subTest(output=label):
      nan_rows = np.flatnonzero(
          np.isnan(np.asarray(actual.astype(jnp.float32))).any(axis=(1, 2))
      )
      case.assertEmpty(
          nan_rows.tolist(), msg=f'{label} has NaN in these rows'
      )
      _assert_bf16_matches_fp32_oracle(
          case, actual, expected_grad, label=label
      )


class JaggedHstuAttentionTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_supported_tpu(self)

  @parameterized.named_parameters(
      dict(
          testcase_name='single_tile_causal',
          lengths=[64, 128, 95],
          num_targets=[0, 0, 0],
          max_seq_len=128,
          heads=4,
          dqk=128,
          dv=128,
          block_q=128,
          block_k=128,
      ),
      dict(
          testcase_name='multi_tile_exact_multiples',
          lengths=[256, 512, 1024],
          num_targets=[0, 0, 0],
          max_seq_len=1024,
          heads=4,
          dqk=128,
          dv=128,
          block_q=256,
          block_k=256,
      ),
      dict(
          testcase_name='multi_group_unaligned_lengths_2048',
          lengths=[513, 1025, 1700, 2048],
          num_targets=[0, 32, 100, 64],
          max_seq_len=2048,
          heads=4,
          dqk=128,
          dv=128,
          block_q=256,
          block_k=256,
      ),
      dict(
          testcase_name='all_eight_dma_offset_residues',
          lengths=[1, 2, 3, 4, 5, 6, 7, 260, 517],
          num_targets=[0, 1, 0, 2, 1, 0, 3, 15, 40],
          max_seq_len=517,
          heads=4,
          dqk=128,
          dv=128,
          block_q=256,
          block_k=256,
      ),
      dict(
          testcase_name='targets_spanning_tile_boundaries',
          lengths=[700, 1100],
          num_targets=[300, 600],
          max_seq_len=1100,
          heads=4,
          dqk=128,
          dv=128,
          block_q=256,
          block_k=256,
      ),
      dict(
          testcase_name='all_tokens_are_targets_diagonal_only',
          lengths=[128, 300],
          num_targets=[128, 300],
          max_seq_len=300,
          heads=4,
          dqk=128,
          dv=128,
          block_q=128,
          block_k=128,
      ),
      dict(
          testcase_name='empty_and_single_token_sequences',
          lengths=[0, 1, 0, 520, 1, 256, 0],
          num_targets=[0, 0, 0, 25, 1, 0, 0],
          max_seq_len=520,
          heads=4,
          dqk=128,
          dv=128,
          block_q=256,
          block_k=256,
      ),
      dict(
          testcase_name='many_short_sequences',
          lengths=[((i * 17) % 45) + 1 for i in range(24)],
          num_targets=[
              i % 5 if ((i * 17) % 45) + 1 >= 5 else 0 for i in range(24)
          ],
          max_seq_len=64,
          heads=4,
          dqk=128,
          dv=128,
          block_q=128,
          block_k=128,
      ),
      dict(
          testcase_name='single_head_geometry',
          lengths=[300, 512],
          num_targets=[10, 40],
          max_seq_len=512,
          heads=1,
          dqk=128,
          dv=128,
          block_q=128,
          block_k=128,
      ),
      dict(
          testcase_name='two_heads_geometry',
          lengths=[300, 512],
          num_targets=[10, 40],
          max_seq_len=512,
          heads=2,
          dqk=128,
          dv=128,
          block_q=128,
          block_k=128,
      ),
      dict(
          testcase_name='asymmetric_dv_256',
          lengths=[270, 530],
          num_targets=[20, 50],
          max_seq_len=530,
          heads=4,
          dqk=128,
          dv=256,
          block_q=128,
          block_k=128,
      ),
      dict(
          testcase_name='asymmetric_blocks_bq128_bk256',
          lengths=[135, 600],
          num_targets=[5, 75],
          max_seq_len=600,
          heads=4,
          dqk=128,
          dv=128,
          block_q=128,
          block_k=256,
          alpha=0.11,
          inv_n=0.0021,
      ),
      dict(
          testcase_name='asymmetric_blocks_bq256_bk128',
          lengths=[135, 600],
          num_targets=[5, 75],
          max_seq_len=600,
          heads=4,
          dqk=128,
          dv=128,
          block_q=256,
          block_k=128,
          alpha=0.07,
          inv_n=0.0019,
      ),
      dict(
          testcase_name='default_blocks_multi_tile',
          lengths=[700, 1300, 1500, 257],
          num_targets=[20, 64, 0, 10],
          max_seq_len=1500,
          heads=4,
          dqk=128,
          dv=128,
      ),
      dict(
          testcase_name='default_blocks_block_edges',
          lengths=[1500, 1025, 0, 513, 7, 1023, 512, 257, 255, 256],
          num_targets=[20, 0, 0, 37, 1, 100, 10, 257, 0, 5],
          max_seq_len=1536,
          heads=4,
          dqk=128,
          dv=128,
      ),
      dict(
          testcase_name='default_blocks_long_sequence',
          lengths=[8100, 517],
          num_targets=[64, 5],
          max_seq_len=8192,
          heads=4,
          dqk=128,
          dv=128,
      ),
  )
  def test_native_forward_and_backward_numerical_parity(
      self,
      lengths: Sequence[int],
      num_targets: Sequence[int],
      max_seq_len: int,
      heads: int,
      dqk: int,
      dv: int,
      block_q: int | None = None,
      block_k: int | None = None,
      alpha: float | None = None,
      inv_n: float | None = None,
  ):
    resolved_alpha = 1.0 / math.sqrt(dqk) if alpha is None else alpha
    resolved_inv_n = 1.0 / max_seq_len if inv_n is None else inv_n
    # Omitted block sizes exercise the kernels' default blocks.
    block_kwargs = {}
    if block_q is not None:
      block_kwargs['block_q'] = block_q
    if block_k is not None:
      block_kwargs['block_k'] = block_k
    q, k, v, do, offsets = _make_bf16_inputs(
        lengths, heads=heads, dqk=dqk, dv=dv
    )
    targets = jnp.asarray(num_targets, dtype=jnp.int32)

    expected_out, (expected_dq, expected_dk, expected_dv) = (
        reference_utils.fp32_reference_fwd_and_bwd(
            q,
            k,
            v,
            do,
            offsets,
            targets,
            lengths,
            max_seq_len=max_seq_len,
            alpha=resolved_alpha,
            inv_n=resolved_inv_n,
        )
    )

    actual_out = jax.jit(
        lambda q_, k_, v_, off_, tgt_: _native_forward(
            q_,
            k_,
            v_,
            off_,
            tgt_,
            max_seq_len=max_seq_len,
            scale=resolved_alpha,
            inv_n=resolved_inv_n,
            **block_kwargs,
        )
    )(q, k, v, offsets, targets)

    actual_dq, actual_dk, actual_dv = jax.jit(
        lambda do_, q_, k_, v_, off_, tgt_, inv_n_arr_: _native_backward(
            do_,
            q_,
            k_,
            v_,
            off_,
            tgt_,
            inv_n_arr_,
            max_seq_len=max_seq_len,
            alpha=resolved_alpha,
            **block_kwargs,
        )
    )(
        do,
        q,
        k,
        v,
        offsets,
        targets,
        jnp.asarray(resolved_inv_n, dtype=jnp.float32),
    )

    with self.subTest(output='forward'):
      _assert_bf16_matches_fp32_oracle(
          self, actual_out, expected_out, label='out'
      )
    with self.subTest(output='dq'):
      _assert_bf16_matches_fp32_oracle(
          self, actual_dq, expected_dq, label='dq'
      )
    with self.subTest(output='dk'):
      _assert_bf16_matches_fp32_oracle(
          self, actual_dk, expected_dk, label='dk'
      )
    with self.subTest(output='dv'):
      _assert_bf16_matches_fp32_oracle(
          self, actual_dv, expected_dv, label='dv'
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='block_128',
          block=128,
          max_seq_len=256,
          lengths=(256, 200),
          num_targets=(0, 0),
      ),
      dict(
          testcase_name='block_512',
          block=512,
          max_seq_len=1536,
          lengths=(1536, 700, 1536, 300, 1536, 1200),
          num_targets=(0, 700, 0, 20, 0, 100),
      ),
      dict(
          testcase_name='block_640',
          block=640,
          max_seq_len=1920,
          lengths=(1920, 800, 1920, 1100, 1920, 1200),
          num_targets=(0, 800, 0, 50, 0, 100),
      ),
  )
  def test_native_backward_masks_stale_vmem_nan_rows(
      self,
      block: int,
      max_seq_len: int,
      lengths: Sequence[int],
      num_targets: Sequence[int],
  ):
    """NaN rows left in VMEM staging by an earlier sequence do not leak."""
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    q, k, v, do, offsets = _make_bf16_inputs(lengths, heads=4, dqk=128, dv=128)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    spans = [
        slice(int(offsets[i]), int(offsets[i + 1])) for i in range(len(lengths))
    ]
    # Even-indexed full sequences fill VMEM staging buffers with NaNs;
    # odd-indexed sequences hit diagonal strips, partial tails, and targets.
    do_nan, q_nan, k_nan, v_nan = do, q, k, v
    for s in spans[::2]:
      do_nan = do_nan.at[s].set(jnp.nan)
      q_nan = q_nan.at[s].set(jnp.nan)
      k_nan = k_nan.at[s].set(jnp.nan)
      v_nan = v_nan.at[s].set(jnp.nan)
    bwd = jax.jit(
        lambda do_, q_, k_, v_, off_, tgt_: _native_backward(
            do_,
            q_,
            k_,
            v_,
            off_,
            tgt_,
            jnp.asarray(inv_n, dtype=jnp.float32),
            max_seq_len=max_seq_len,
            alpha=alpha,
            block_q=block,
            block_k=block,
        )
    )
    batched = bwd(do_nan, q_nan, k_nan, v_nan, offsets, targets)
    clean_lengths = [lengths[i] for i in range(1, len(lengths), 2)]
    clean_targets = [num_targets[i] for i in range(1, len(num_targets), 2)]
    alone = bwd(
        jnp.concatenate([do[s] for s in spans[1::2]], axis=0),
        jnp.concatenate([q[s] for s in spans[1::2]], axis=0),
        jnp.concatenate([k[s] for s in spans[1::2]], axis=0),
        jnp.concatenate([v[s] for s in spans[1::2]], axis=0),
        jnp.asarray([0, *np.cumsum(clean_lengths)], dtype=jnp.int32),
        jnp.asarray(clean_targets, dtype=jnp.int32),
    )
    for label, got, want in zip(
        ('dq', 'dk', 'dv'), batched, alone, strict=True
    ):
      with self.subTest(output=label):
        got_clean = np.concatenate(
            [np.asarray(got[s].astype(jnp.float32)) for s in spans[1::2]],
            axis=0,
        )
        want_clean = np.asarray(want.astype(jnp.float32))
        self.assertFalse(np.isnan(got_clean).any())
        np.testing.assert_array_equal(got_clean, want_clean)

  @parameterized.named_parameters(
      dict(testcase_name='n4096', max_seq_len=4096),
      dict(testcase_name='n16384', max_seq_len=16384),
      dict(
          testcase_name='n16384_block_512',
          max_seq_len=16384,
          block_q=512,
          block_k=512,
      ),
      dict(
          testcase_name='n16384_h8_d256_block_512',
          max_seq_len=16384,
          heads=8,
          head_dim=256,
          block_q=512,
          block_k=512,
      ),
      dict(
          testcase_name='n16384_block_q_128_block_k_256_dv_256',
          max_seq_len=16384,
          block_q=128,
          block_k=256,
          dv_dim=256,
      ),
      dict(
          testcase_name='n16384_h8_dv512_block_q_512_block_k_128',
          max_seq_len=16384,
          heads=8,
          head_dim=128,
          dv_dim=512,
          block_q=512,
          block_k=128,
      ),
      dict(
          testcase_name='n16384_h5_d256',
          max_seq_len=16384,
          heads=5,
          head_dim=256,
      ),
  )
  def test_native_fused_forward_compiles_in_vmem(
      self,
      max_seq_len: int,
      heads: int = 4,
      head_dim: int = 128,
      block_q: int | None = None,
      block_k: int | None = None,
      dv_dim: int | None = None,
  ):
    """Checks the query chunk the forward picks compiles within TPU VMEM."""
    dv_dim = dv_dim or head_dim
    total_length = 2 * max_seq_len
    packed = jax.ShapeDtypeStruct((total_length, heads, head_dim), jnp.bfloat16)
    packed_v = jax.ShapeDtypeStruct((total_length, heads, dv_dim), jnp.bfloat16)
    offsets = jax.ShapeDtypeStruct((3,), jnp.int32)
    targets = jax.ShapeDtypeStruct((2,), jnp.int32)
    if block_q is None and block_k is None:
      fwd_op = pallas_mosaic_tpu.PallasMosaicTpuJaggedHstuAttention()
      cfg = fwd_op._get_heuristics_config(
          fwd_op.bind(
              packed,
              packed,
              packed_v,
              offsets,
              targets,
              max_seq_len=max_seq_len,
          )
      )
      resolved_q, resolved_k = cfg.block_q, cfg.block_k
      if cfg.chunk_rows is None:
        self.fail('expected heuristics config to populate chunk_rows')
      chunk_rows = cfg.chunk_rows
    else:
      resolved_q = (
          pallas_mosaic_tpu.DEFAULT_BLOCK if block_q is None else block_q
      )
      resolved_k = (
          pallas_mosaic_tpu.DEFAULT_BLOCK if block_k is None else block_k
      )
      chunk_rows = fwd_kernel.fused_forward_chunk_rows(
          max_seq_len,
          block_q=resolved_q,
          block_k=resolved_k,
          num_heads=heads,
          dqk=head_dim,
          dv_dim=dv_dim,
          dtype=jnp.bfloat16,
      )
    fwd = jax.jit(
        lambda q_, k_, v_, off_, tgt_: _native_forward(
            q_,
            k_,
            v_,
            off_,
            tgt_,
            max_seq_len=max_seq_len,
            scale=1.0 / math.sqrt(head_dim),
            inv_n=1.0 / max_seq_len,
            block_q=block_q,
            block_k=block_k,
        )
    )
    lowered = fwd.lower(packed, packed, packed_v, offsets, targets)
    self.assertIn('pallas_jagged_hstu_attention_fwd_fused', lowered.as_text())
    compiled = lowered.compile()
    scoped_vmem = _scoped_vmem_bytes(
        compiled.as_text(), 'pallas_jagged_hstu_attention_fwd_fused'
    )
    estimate = fwd_kernel.fused_forward_vmem_bytes(
        chunk_rows,
        block_q=resolved_q,
        block_k=resolved_k,
        num_heads=heads,
        dqk=head_dim,
        dv_dim=dv_dim,
        dtype=jnp.bfloat16,
    )
    logging.info(
        'fwd scoped vmem: %s used=%d estimate=%d chunk=%d',
        self.id(),
        scoped_vmem,
        estimate,
        chunk_rows,
    )
    self.assertGreater(
        scoped_vmem, 0, msg='no VMEM entry was parsed from the compiled HLO'
    )
    self.assertLessEqual(scoped_vmem, estimate)

  @parameterized.named_parameters(
      dict(
          testcase_name='block_128',
          block=128,
          max_seq_len=1024,
          lengths=_CHUNK_EDGE_LENGTHS,
          num_targets=_CHUNK_EDGE_TARGETS,
          chunk_sizes=(128, 384, 1024),
      ),
      dict(
          testcase_name='block_512',
          block=512,
          max_seq_len=2048,
          lengths=(0, 1, 256, 257, 512, 700, 1024, 1300, 2048),
          num_targets=(0, 1, 256, 10, 0, 700, 32, 600, 64),
          chunk_sizes=(512, 1536, 2048),
      ),
      dict(
          testcase_name='block_640',
          block=640,
          max_seq_len=2048,
          lengths=(0, 1, 256, 400, 513, 640, 700, 1100, 1400, 2048),
          num_targets=(0, 1, 256, 20, 513, 0, 300, 1100, 50, 64),
          chunk_sizes=(640, 1280, 2560),
      ),
  )
  def test_native_fused_forward_does_not_depend_on_chunk_rows(
      self,
      block: int,
      max_seq_len: int,
      lengths: Sequence[int],
      num_targets: Sequence[int],
      chunk_sizes: Sequence[int],
  ):
    """Query chunking matches one chunk bit-for-bit across block sizes."""
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    q, k, v, _, offsets = _make_bf16_inputs(lengths)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)

    def run(chunk_rows: int) -> np.ndarray:
      fwd = jax.jit(
          lambda q_, k_, v_, off_, tgt_: _native_forward(
              q_,
              k_,
              v_,
              off_,
              tgt_,
              max_seq_len=max_seq_len,
              scale=alpha,
              inv_n=inv_n,
              block_q=block,
              block_k=block,
              chunk_rows=chunk_rows,
          )
      )
      return np.asarray(fwd(q, k, v, offsets, targets).view(jnp.uint16))

    one_chunk = run(chunk_sizes[-1])
    self.assertFalse(
        np.isnan(one_chunk.view(jnp.bfloat16).astype(np.float32)).any()
    )
    for chunk_rows in chunk_sizes[:-1]:
      with self.subTest(chunk_rows=chunk_rows):
        np.testing.assert_array_equal(run(chunk_rows), one_chunk)

  @parameterized.named_parameters(
      dict(testcase_name='bq128_bk256', block_q=128, block_k=256),
      dict(testcase_name='bq256_bk128', block_q=256, block_k=128),
      dict(
          testcase_name='bq512_bk256', block_q=512, block_k=256, chunk_rows=512
      ),
      dict(
          testcase_name='bq640_bk256', block_q=640, block_k=256, chunk_rows=640
      ),
  )
  def test_native_fused_forward_asymmetric_chunks_match_oracle(
      self, block_q: int, block_k: int, chunk_rows: int = 256
  ):
    max_seq_len = 1024
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    q, k, v, _, offsets = _make_bf16_inputs(_CHUNK_EDGE_LENGTHS)
    targets = jnp.asarray(_CHUNK_EDGE_TARGETS, dtype=jnp.int32)
    with jax.default_matmul_precision('float32'):
      dense = base.jagged_hstu_attention_reference(
          q.astype(jnp.float32),
          k.astype(jnp.float32),
          v.astype(jnp.float32),
          offsets,
          targets,
          max_seq_len,
          alpha,
          inv_n,
      )
    expected = np.asarray(
        reference_utils.pack_dense_output(dense, _CHUNK_EDGE_LENGTHS),
        dtype=np.float32,
    )
    chunked = jax.jit(
        lambda q_, k_, v_, off_, tgt_: _native_forward(
            q_,
            k_,
            v_,
            off_,
            tgt_,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=inv_n,
            block_q=block_q,
            block_k=block_k,
            chunk_rows=chunk_rows,
        )
    )(q, k, v, offsets, targets)
    _assert_bf16_matches_fp32_oracle(self, chunked, expected, label='out')

  def test_native_fused_forward_sequence_alone_matches_batch(self):
    """Each multi-chunk sequence matches running on its own, bit-for-bit."""
    lengths = [513, 0, 129, 700, 1, 256]
    num_targets = [20, 0, 129, 300, 0, 5]
    max_seq_len = 1024
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    q, k, v, _, offsets = _make_bf16_inputs(lengths)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    fwd = jax.jit(
        lambda q_, k_, v_, off_, tgt_: _native_forward(
            q_,
            k_,
            v_,
            off_,
            tgt_,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=inv_n,
            block_q=128,
            block_k=128,
            chunk_rows=256,
        )
    )
    batched = np.asarray(fwd(q, k, v, offsets, targets).astype(jnp.float32))
    self.assertFalse(np.isnan(batched).any())
    begin = 0
    for idx, (length, tgt) in enumerate(
        zip(lengths, num_targets, strict=True)
    ):
      if length == 0:
        continue
      rows = slice(begin, begin + length)
      pad = max_seq_len - length
      alone = np.asarray(
          fwd(
              _append_nan_tail(q[rows], pad),
              _append_nan_tail(k[rows], pad),
              _append_nan_tail(v[rows], pad),
              jnp.asarray([0, length], dtype=jnp.int32),
              jnp.asarray([tgt], dtype=jnp.int32),
          )[:length].astype(jnp.float32)
      )
      with self.subTest(seq=idx, length=length):
        np.testing.assert_array_equal(batched[rows], alone)
      begin += length

  @parameterized.named_parameters(
      dict(
          testcase_name='tail_rows_chunked',
          lengths=[300, 0, 513, 1, 700, 0, 135],
          num_targets=[10, 0, 20, 0, 64, 0, 5],
          max_seq_len=1024,
          tail_rows=300,
          block_q=128,
          block_k=128,
          chunk_rows=256,
      ),
      dict(
          testcase_name='tail_rows_block_512',
          lengths=[300, 135, 7, 200, 512, 700, 1024],
          num_targets=[10, 135, 1, 0, 0, 700, 64],
          max_seq_len=1024,
          tail_rows=13,
          block_q=512,
          block_k=512,
      ),
      dict(
          testcase_name='tail_rows_block_640',
          lengths=[1, 256, 400, 513, 640, 750, 1100, 1400, 2048],
          num_targets=[1, 256, 20, 513, 0, 100, 1100, 400, 64],
          max_seq_len=2048,
          tail_rows=19,
          block_q=640,
          block_k=640,
      ),
      dict(
          testcase_name='only_empty_sequences',
          lengths=[0, 0],
          num_targets=[0, 0],
          max_seq_len=1024,
          tail_rows=200,
          block_q=128,
          block_k=128,
      ),
  )
  def test_native_fused_forward_writes_or_zeroes_every_row(
      self,
      lengths: Sequence[int],
      num_targets: Sequence[int],
      max_seq_len: int,
      tail_rows: int,
      block_q: int,
      block_k: int,
      chunk_rows: int | None = None,
  ):
    """Every output row is written or zeroed even with poisoned HBM and tail."""
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    q, k, v, _, offsets = _make_bf16_inputs(lengths)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    total = sum(lengths)

    args = (
        *(_append_nan_tail(x, tail_rows) for x in (q, k, v)),
        offsets,
        targets,
    )
    fwd = jax.jit(
        lambda q_, k_, v_, off_, tgt_: _native_forward(
            q_,
            k_,
            v_,
            off_,
            tgt_,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=inv_n,
            block_q=block_q,
            block_k=block_k,
            chunk_rows=chunk_rows,
        )
    )
    with _poison_pallas_outputs(fwd_kernel._launch_fused_forward_kernel):
      actual = fwd(*args)
    actual_f32 = np.asarray(actual.astype(jnp.float32))
    self.assertEmpty(np.flatnonzero(np.isnan(actual_f32).any(axis=(1, 2))))
    np.testing.assert_array_equal(actual_f32[total:], 0.0)
    if total > 0:
      with jax.default_matmul_precision('float32'):
        dense = base.jagged_hstu_attention_reference(
            q.astype(jnp.float32),
            k.astype(jnp.float32),
            v.astype(jnp.float32),
            offsets,
            targets,
            max_seq_len,
            alpha,
            inv_n,
        )
      expected = np.asarray(
          reference_utils.pack_dense_output(dense, lengths), dtype=np.float32
      )
      _assert_bf16_matches_fp32_oracle(
          self, actual[:total], expected, label='out'
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='block_128_chunked',
          block=128,
          max_seq_len=512,
          chunk_rows=256,
          lengths=(512, 400, 512, 300),
          num_targets=(0, 400, 0, 20),
      ),
      dict(
          testcase_name='block_512',
          block=512,
          max_seq_len=1536,
          lengths=(1536, 700, 1536, 300, 1536, 1200),
          num_targets=(0, 700, 0, 20, 0, 100),
      ),
      dict(
          testcase_name='block_640',
          block=640,
          max_seq_len=1920,
          lengths=(1920, 800, 1920, 1100, 1920, 1200),
          num_targets=(0, 800, 0, 50, 0, 100),
      ),
  )
  def test_native_forward_masks_stale_vmem_nan_rows(
      self,
      block: int,
      max_seq_len: int,
      lengths: Sequence[int],
      num_targets: Sequence[int],
      chunk_rows: int | None = None,
  ):
    """NaN Q/K/V and stale out_acc rows from earlier sequences do not leak."""
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    q, k, v, _, offsets = _make_bf16_inputs(lengths)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    spans = [
        slice(int(offsets[i]), int(offsets[i + 1]))
        for i in range(len(lengths))
    ]
    # Even-indexed full sequences fill Q, K/V, and out_acc VMEM scratch with
    # NaNs; odd-indexed sequences hit diagonal strips, partial unmasked tails,
    # multi-chunk out_acc reuse, eff_max_id == 0 (all-target), and targets.
    q_nan, k_nan, v_nan = q, k, v
    for s in spans[::2]:
      q_nan = q_nan.at[s].set(jnp.nan)
      k_nan = k_nan.at[s].set(jnp.nan)
      v_nan = v_nan.at[s].set(jnp.nan)
    fwd = jax.jit(
        lambda q_, k_, v_, off_, tgt_: _native_forward(
            q_,
            k_,
            v_,
            off_,
            tgt_,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=inv_n,
            block_q=block,
            block_k=block,
            chunk_rows=chunk_rows,
        )
    )
    batched = np.asarray(
        fwd(q_nan, k_nan, v_nan, offsets, targets).astype(jnp.float32)
    )
    batched_clean = np.concatenate([batched[s] for s in spans[1::2]], axis=0)
    clean_lengths = [lengths[i] for i in range(1, len(lengths), 2)]
    clean_targets = [num_targets[i] for i in range(1, len(num_targets), 2)]
    alone = np.asarray(
        fwd(
            jnp.concatenate([q[s] for s in spans[1::2]], axis=0),
            jnp.concatenate([k[s] for s in spans[1::2]], axis=0),
            jnp.concatenate([v[s] for s in spans[1::2]], axis=0),
            jnp.asarray([0, *np.cumsum(clean_lengths)], dtype=jnp.int32),
            jnp.asarray(clean_targets, dtype=jnp.int32),
        ).astype(jnp.float32)
    )
    self.assertFalse(np.isnan(batched_clean).any())
    np.testing.assert_array_equal(batched_clean, alone)

  @parameterized.named_parameters(
      dict(testcase_name='block_512', block=512, max_seq_len=2048),
      dict(testcase_name='block_640', block=640, max_seq_len=2048),
      dict(testcase_name='block_512_no_interior', block=512, max_seq_len=512),
      dict(testcase_name='block_640_no_interior', block=640, max_seq_len=640),
      dict(
          testcase_name='block_640_bf16_tanh_silu',
          block=640,
          max_seq_len=2048,
          bf16_tanh_silu=True,
      ),
  )
  def test_native_forward_diag_strips_and_partial_tail_parity(
      self, block: int, max_seq_len: int, bf16_tanh_silu: bool = False
  ):
    """Checks f32/bf16 tanh SiLU + diag strips + partial tail against fp32."""
    all_cases = (
        (0, 0),
        (1, 1),
        (255, 255),
        (256, 16),
        (400, 20),
        (512, 0),
        (640, 640),
        (750, 200),
        (1100, 1100),
        (1400, 450),
        (2048, 64),
    )
    lengths = [length for length, _ in all_cases if length <= max_seq_len]
    num_targets = [
        target for length, target in all_cases if length <= max_seq_len
    ]
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    offsets = jnp.asarray([0, *np.cumsum(lengths)], dtype=jnp.int32)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    total = sum(lengths)

    # 1. Unit-normal N(0, 1) inputs: rel L2 <= 5e-3, 0 NaNs.
    q_n, k_n, v_n, _, _ = _make_bf16_inputs(lengths, seed=29)
    # 2. Realistic [-0.05, 0.05] inputs: rel L2 <= 3e-3, 0 NaNs.
    qk_key, v_key = jax.random.split(jax.random.key(31), 2)
    q_s = jax.random.uniform(
        qk_key, q_n.shape, jnp.float32, -0.05, 0.05
    ).astype(jnp.bfloat16)
    k_s = jax.random.uniform(
        jax.random.fold_in(qk_key, 1), k_n.shape, jnp.float32, -0.05, 0.05
    ).astype(jnp.bfloat16)
    v_s = jax.random.uniform(
        v_key, v_n.shape, jnp.float32, -0.05, 0.05
    ).astype(jnp.bfloat16)
    # 3. Negative-biased logits (`scores * alpha` centered around -4 in
    # [-10, -2], where bf16 tanh SiLU suffers cancellation): rel L2 <= 5e-3.
    q_neg = (q_n.astype(jnp.float32) + 0.6).astype(jnp.bfloat16)
    k_neg = (k_n.astype(jnp.float32) - 0.6).astype(jnp.bfloat16)

    fwd = jax.jit(
        lambda q_, k_, v_, off_, tgt_: _native_forward(
            q_,
            k_,
            v_,
            off_,
            tgt_,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=inv_n,
            block_q=block,
            block_k=block,
            bf16_tanh_silu=bf16_tanh_silu,
        )
    )
    regimes = [
        ('normal', q_n, k_n, v_n, 5e-3),
        ('scaled', q_s, k_s, v_s, 3e-3),
        ('neg_bias', q_neg, k_neg, v_n, 7e-2 if bf16_tanh_silu else 5e-3),
    ]
    tol = 3e-2 if bf16_tanh_silu else 2e-2
    for label, q_, k_, v_, max_rel_l2 in regimes:
      with jax.default_matmul_precision('float32'):
        dense = base.jagged_hstu_attention_reference(
            q_.astype(jnp.float32),
            k_.astype(jnp.float32),
            v_.astype(jnp.float32),
            offsets,
            targets,
            max_seq_len,
            alpha,
            inv_n,
        )
      expected = np.asarray(
          reference_utils.pack_dense_output(dense, lengths), dtype=np.float32
      )
      actual = fwd(q_, k_, v_, offsets, targets)
      actual_f32 = np.asarray(actual.astype(jnp.float32))
      self.assertTrue(
          bool(np.isfinite(actual_f32).all()), f'{label} non-finite'
      )
      rel_l2 = _relative_l2_error(actual_f32[:total], expected)
      logging.info(
          'fwd_b%d_%s_bf16silu=%s rel_l2=%.6f',
          block,
          label,
          bf16_tanh_silu,
          rel_l2,
      )
      _assert_bf16_matches_fp32_oracle(
          self,
          actual[:total],
          expected,
          label=f'fwd_b{block}_{label}',
          rtol=tol,
          atol=tol,
          max_rel_l2=max_rel_l2,
      )


class JaggedHstuAttentionFusedBwdTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_supported_tpu(self)

  @parameterized.named_parameters(
      dict(testcase_name='n523', max_seq_len=523),
      dict(testcase_name='n4096', max_seq_len=4096),
      dict(testcase_name='n8192', max_seq_len=8192),
      dict(testcase_name='n12288', max_seq_len=12288),
      dict(testcase_name='n16384', max_seq_len=16384),
      dict(
          testcase_name='n16384_block_256',
          max_seq_len=16384,
          block_q=256,
          block_k=256,
      ),
      dict(
          testcase_name='n16384_block_128',
          max_seq_len=16384,
          block_q=128,
          block_k=128,
      ),
      dict(
          testcase_name='n3488_block_640',
          max_seq_len=3488,
          block_q=640,
          block_k=640,
      ),
      dict(
          testcase_name='n16384_block_640',
          max_seq_len=16384,
          block_q=640,
          block_k=640,
      ),
      dict(testcase_name='n16384_h8', max_seq_len=16384, heads=8),
      dict(testcase_name='n16384_d256', max_seq_len=16384, head_dim=256),
      dict(
          testcase_name='n16384_h8_d256',
          max_seq_len=16384,
          heads=8,
          head_dim=256,
      ),
      dict(
          testcase_name='n16384_block_q_128_block_k_256_dv_256',
          max_seq_len=16384,
          block_q=128,
          block_k=256,
          dv_dim=256,
      ),
      dict(
          testcase_name='n16384_h5_d256',
          max_seq_len=16384,
          heads=5,
          head_dim=256,
      ),
      dict(
          testcase_name='n4096_d512',
          max_seq_len=4096,
          heads=4,
          head_dim=512,
      ),
  )
  def test_native_fused_backward_compiles_in_vmem(
      self,
      max_seq_len: int,
      heads: int = 4,
      head_dim: int = 128,
      block_q: int | None = None,
      block_k: int | None = None,
      dv_dim: int | None = None,
  ):
    """Checks the key chunk the backward picks compiles within TPU VMEM."""
    dv_dim = dv_dim or head_dim
    total_length = 2 * max_seq_len
    packed = jax.ShapeDtypeStruct((total_length, heads, head_dim), jnp.bfloat16)
    packed_v = jax.ShapeDtypeStruct((total_length, heads, dv_dim), jnp.bfloat16)
    offsets = jax.ShapeDtypeStruct((3,), jnp.int32)
    targets = jax.ShapeDtypeStruct((2,), jnp.int32)
    scale = jax.ShapeDtypeStruct((), jnp.float32)
    if block_q is None and block_k is None:
      vjp_op = pallas_mosaic_tpu_vjp.PallasMosaicTpuJaggedHstuAttentionVjp()
      cfg = vjp_op._get_heuristics_config(
          vjp_op.bind(
              None,
              None,
              packed_v,
              packed,
              packed,
              packed_v,
              offsets,
              targets,
              max_seq_len=max_seq_len,
          )
      )
      resolved_q, resolved_k = cfg.block_q, cfg.block_k
    else:
      resolved_q = (
          pallas_mosaic_tpu_vjp.DEFAULT_BLOCK if block_q is None else block_q
      )
      resolved_k = (
          pallas_mosaic_tpu_vjp.DEFAULT_BLOCK if block_k is None else block_k
      )
    chunk_kwargs = dict(
        block_q=resolved_q,
        block_k=resolved_k,
        num_heads=heads,
        dqk=head_dim,
        dv_dim=dv_dim,
        dtype=jnp.bfloat16,
    )
    backward = jax.jit(
        lambda do_, q_, k_, v_, off_, tgt_, scale_: _native_backward(
            do_,
            q_,
            k_,
            v_,
            off_,
            tgt_,
            scale_,
            max_seq_len=max_seq_len,
            alpha=1.0 / math.sqrt(head_dim),
            block_q=block_q,
            block_k=block_k,
        )
    )
    chunk_rows, prefetch_blocks = bwd_kernel.resolve_backward_tiling(
        max_seq_len, **chunk_kwargs
    )
    lowered = backward.lower(
        packed_v, packed, packed, packed_v, offsets, targets, scale
    )
    self.assertIn('pallas_jagged_hstu_attention_bwd_fused', lowered.as_text())
    compiled = lowered.compile()
    scoped_vmem = _scoped_vmem_bytes(
        compiled.as_text(), 'pallas_jagged_hstu_attention_bwd_fused'
    )
    estimate = bwd_kernel.fused_backward_vmem_bytes(
        chunk_rows, prefetch_blocks=prefetch_blocks, **chunk_kwargs
    )
    logging.info(
        'scoped vmem: %s used=%d estimate=%d', self.id(), scoped_vmem, estimate
    )
    self.assertGreater(
        scoped_vmem, 0, msg='no VMEM entry was parsed from the compiled HLO'
    )
    self.assertLessEqual(
        scoped_vmem,
        estimate,
        msg=(
            'the VMEM estimate no longer errs high; the chunk still fits only'
            ' because of FUSED_BWD_VMEM_HEADROOM_BYTES'
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='targets_and_empty_sequences',
          lengths=[135, 0, 257, 64, 7],
          num_targets=[5, 0, 64, 64, 1],
          max_seq_len=384,
          block_q=128,
          block_k=128,
      ),
      dict(
          testcase_name='single_chunk_block_512',
          lengths=[700, 1300, 257],
          num_targets=[20, 64, 10],
          max_seq_len=1536,
          block_q=512,
          block_k=512,
      ),
      dict(
          testcase_name='single_block',
          lengths=[100, 256, 31],
          num_targets=[0, 17, 3],
          max_seq_len=256,
          block_q=256,
          block_k=256,
      ),
      dict(
          testcase_name='short_packed_buffer_padding',
          lengths=[31],
          num_targets=[5],
          max_seq_len=256,
          block_q=256,
          block_k=256,
      ),
      dict(
          testcase_name='single_chunk_h8',
          lengths=[1800, 517],
          num_targets=[32, 5],
          max_seq_len=2560,
          block_q=256,
          block_k=256,
          heads=8,
      ),
  )
  def test_native_fused_backward_single_chunk_matches_oracle(
      self,
      lengths: Sequence[int],
      num_targets: Sequence[int],
      max_seq_len: int,
      block_q: int,
      block_k: int,
      heads: int = 4,
      dv: int = 128,
  ):
    """Checks the public backward against the fp32 oracle on single chunks."""
    dqk = 128
    alpha = 1.0 / math.sqrt(dqk)
    inv_n = 1.0 / max_seq_len
    q, k, v, do, offsets = _make_bf16_inputs(
        lengths, heads=heads, dqk=dqk, dv=dv
    )
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    _, expected = reference_utils.fp32_reference_fwd_and_bwd(
        q,
        k,
        v,
        do,
        offsets,
        targets,
        lengths,
        max_seq_len=max_seq_len,
        alpha=alpha,
        inv_n=inv_n,
    )
    actuals = jax.jit(
        lambda *xs: _native_backward(
            *xs,
            max_seq_len=max_seq_len,
            alpha=alpha,
            block_q=block_q,
            block_k=block_k,
        )
    )(do, q, k, v, offsets, targets, jnp.asarray(inv_n, jnp.float32))
    _assert_gradients_match_oracle(self, actuals, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='chunk_edges_block_128_chunk_256',
          lengths=_CHUNK_EDGE_LENGTHS,
          num_targets=_CHUNK_EDGE_TARGETS,
          max_seq_len=1024,
          block_q=128,
          block_k=128,
          chunk_rows=256,
      ),
      dict(
          testcase_name='chunk_edges_block_256_chunk_512',
          lengths=[513, 1025, 1700, 2048, 511, 512, 1536, 1537, 1023, 300],
          num_targets=[0, 32, 100, 64, 0, 512, 1, 600, 10, 0],
          max_seq_len=2048,
          block_q=256,
          block_k=256,
          chunk_rows=512,
      ),
      dict(
          testcase_name='one_block_chunks',
          lengths=[128, 300, 700, 129],
          num_targets=[128, 300, 700, 0],
          max_seq_len=700,
          block_q=128,
          block_k=128,
          chunk_rows=128,
      ),
      dict(
          testcase_name='chunks_block_q_128_block_k_256',
          lengths=[135, 600, 1100, 513],
          num_targets=[5, 75, 300, 0],
          max_seq_len=1100,
          block_q=128,
          block_k=256,
          chunk_rows=512,
          alpha=0.11,
          inv_n=0.0021,
      ),
      dict(
          testcase_name='chunks_block_q_256_block_k_128',
          lengths=[135, 600, 1100, 513],
          num_targets=[5, 75, 300, 0],
          max_seq_len=1100,
          block_q=256,
          block_k=128,
          chunk_rows=256,
          alpha=0.07,
          inv_n=0.0019,
      ),
      dict(
          testcase_name='chunks_block_q_512_block_k_256',
          lengths=[200, 513, 768, 1100],
          num_targets=[20, 0, 200, 50],
          max_seq_len=1100,
          block_q=512,
          block_k=256,
          chunk_rows=512,
      ),
      dict(
          testcase_name='chunks_empty_and_single_token_sequences',
          lengths=[0, 1, 0, 520, 1, 256, 0],
          num_targets=[0, 0, 0, 25, 1, 0, 0],
          max_seq_len=520,
          block_q=128,
          block_k=128,
          chunk_rows=256,
      ),
      dict(
          testcase_name='chunks_h8',
          lengths=[1800, 517],
          num_targets=[32, 5],
          max_seq_len=2560,
          block_q=256,
          block_k=256,
          chunk_rows=512,
          heads=8,
      ),
      dict(
          testcase_name='chunks_dv_256',
          lengths=[270, 530],
          num_targets=[20, 50],
          max_seq_len=530,
          block_q=128,
          block_k=128,
          chunk_rows=256,
          dv=256,
      ),
  )
  def test_native_fused_backward_explicit_chunks_matches_oracle(
      self,
      lengths: Sequence[int],
      num_targets: Sequence[int],
      max_seq_len: int,
      block_q: int,
      block_k: int,
      chunk_rows: int,
      heads: int = 4,
      dv: int = 128,
      alpha: float | None = None,
      inv_n: float | None = None,
  ):
    """Checks the fused backward across explicit multi-chunk splits."""
    dqk = 128
    alpha = 1.0 / math.sqrt(dqk) if alpha is None else alpha
    inv_n = 1.0 / max_seq_len if inv_n is None else inv_n
    q, k, v, do, offsets = _make_bf16_inputs(
        lengths, heads=heads, dqk=dqk, dv=dv
    )
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    _, expected = reference_utils.fp32_reference_fwd_and_bwd(
        q,
        k,
        v,
        do,
        offsets,
        targets,
        lengths,
        max_seq_len=max_seq_len,
        alpha=alpha,
        inv_n=inv_n,
    )
    actuals = jax.jit(
        lambda *xs: _native_backward(
            *xs,
            max_seq_len=max_seq_len,
            alpha=alpha,
            block_q=block_q,
            block_k=block_k,
            chunk_rows=chunk_rows,
        )
    )(do, q, k, v, offsets, targets, jnp.asarray(inv_n, jnp.float32))
    _assert_gradients_match_oracle(self, actuals, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='block_640_16384',
          lengths=[16384, 517, 0, 9000],
          num_targets=[64, 5, 0, 3000],
          max_seq_len=16384,
          fwd_block=640,
          bwd_block=640,
      ),
      dict(
          testcase_name='block_512_12288',
          lengths=[12288, 4097, 8191],
          num_targets=[20, 0, 1],
          max_seq_len=12288,
          fwd_block=512,
          bwd_block=512,
      ),
  )
  @pytest.mark.long
  def test_native_fused_long_sequences_match_oracle(
      self,
      lengths: Sequence[int],
      num_targets: Sequence[int],
      max_seq_len: int,
      fwd_block: int | None = None,
      bwd_block: int | None = None,
  ):
    """Checks long multi-chunk forward and backward against a per-seq oracle."""
    dqk = 128
    alpha = 1.0 / math.sqrt(dqk)
    inv_n = 1.0 / max_seq_len
    q, k, v, do, offsets = _make_bf16_inputs(lengths, heads=4, dqk=dqk, dv=128)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    expected_out, expected_grads = (
        reference_utils.fp32_reference_fwd_and_bwd_per_sequence(
            q, k, v, do, lengths, num_targets, alpha=alpha, inv_n=inv_n
        )
    )
    actual_out = jax.jit(
        lambda q_, k_, v_, off_, tgt_: _native_forward(
            q_,
            k_,
            v_,
            off_,
            tgt_,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=inv_n,
            block_q=fwd_block,
            block_k=fwd_block,
        )
    )(q, k, v, offsets, targets)
    _assert_bf16_matches_fp32_oracle(
        self, actual_out, expected_out, label='out'
    )
    actual_grads = jax.jit(
        lambda *xs: _native_backward(
            *xs,
            max_seq_len=max_seq_len,
            alpha=alpha,
            block_q=bwd_block,
            block_k=bwd_block,
        )
    )(do, q, k, v, offsets, targets, jnp.asarray(inv_n, jnp.float32))
    _assert_gradients_match_oracle(self, actual_grads, expected_grads)

  @parameterized.named_parameters(
      dict(testcase_name='one_chunk', chunk_rows=None),
      dict(
          testcase_name='several_chunks_one_prefetch',
          chunk_rows=256,
          prefetch_blocks=1,
      ),
  )
  def test_native_fused_backward_sequence_alone_matches_batch(
      self, chunk_rows: int | None, prefetch_blocks: int | None = None
  ):
    """Each sequence gets the exact same gradient bits alone as in a batch."""
    lengths = [300, 0, 1, 513, 256, 0, 700, 127, 1024, 31]
    num_targets = [10, 0, 1, 0, 256, 0, 64, 5, 300, 3]
    max_seq_len = 1024
    pad_rows = 13
    alpha = 1.0 / math.sqrt(128)
    inv_n = jnp.asarray(1.0 / max_seq_len, jnp.float32)
    q, k, v, do, _ = _make_bf16_inputs(lengths)

    backward = _jit_native_backward(
        max_seq_len=max_seq_len,
        alpha=alpha,
        block_q=128,
        block_k=128,
        chunk_rows=chunk_rows,
        prefetch_blocks=prefetch_blocks,
    )

    def run(
        begin: int,
        end: int,
        seq_lengths: Sequence[int],
        targets: Sequence[int],
    ) -> tuple[np.ndarray, ...]:
      tail = max(end - begin, max_seq_len) + pad_rows - (end - begin)
      args = (
          *(_append_nan_tail(x[begin:end], tail) for x in (do, q, k, v)),
          jnp.asarray(
              np.concatenate([[0], np.cumsum(seq_lengths)]), dtype=jnp.int32
          ),
          jnp.asarray(targets, dtype=jnp.int32),
          inv_n,
      )
      return tuple(np.asarray(x.astype(jnp.float32)) for x in backward(*args))

    total = sum(lengths)
    batch = run(0, total, lengths, num_targets)
    for output in batch:
      self.assertFalse(np.isnan(output).any())
      np.testing.assert_array_equal(output[total:], 0.0)
    begin = 0
    for index, length in enumerate(lengths):
      if length == 0:
        continue
      alone = run(begin, begin + length, [length], [num_targets[index]])
      for label, actual, expected in zip(
          ('dq', 'dk', 'dv'), alone, batch, strict=True
      ):
        with self.subTest(sequence=index, output=label):
          np.testing.assert_array_equal(
              actual[:length], expected[begin : begin + length]
          )
          np.testing.assert_array_equal(actual[length:], 0.0)
      begin += length

  def test_native_fused_backward_writes_or_zeroes_every_row(self):
    """Every gradient row is written or zeroed even with poisoned HBM/tail."""
    max_seq_len = 1024
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    cases: tuple[
        tuple[
            str,
            tuple[int, ...],
            tuple[int, ...],
            int,
            int,
            int,
            int | None,
            int | None,
            int,
        ],
        ...,
    ] = (
        (
            'tail_rows_several_chunks_asym_blocks',
            (300, 0, 513, 1, 700, 0, 135),
            (10, 0, 64, 1, 200, 0, 5),
            300,
            256,
            128,
            256,
            1,
            128,
        ),
        (
            'no_tail_rows_several_chunks',
            (300, 0, 513, 1, 700, 0, 135),
            (10, 0, 64, 1, 200, 0, 5),
            0,
            128,
            128,
            512,
            1,
            128,
        ),
        (
            'short_odd_and_empty_blocks',
            (0, 64, 128, 1, 0, 300, 7, 0),
            (0, 16, 128, 1, 0, 50, 3, 0),
            13,
            128,
            128,
            None,
            None,
            256,
        ),
        (
            'block_512_tail_rows',
            (300, 135, 7, 200, 512, 700, 1024),
            (10, 135, 1, 0, 0, 700, 64),
            13,
            512,
            512,
            None,
            None,
            128,
        ),
        (
            'block_640_tail_rows',
            (1, 256, 400, 513, 640, 750, 1024),
            (1, 256, 20, 513, 0, 100, 64),
            19,
            640,
            640,
            None,
            None,
            128,
        ),
        (
            'only_empty_sequences',
            (0, 0),
            (0, 0),
            200,
            128,
            128,
            None,
            None,
            128,
        ),
    )
    inputs_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], Any] = {}
    with _poison_pallas_outputs(
        bwd_kernel._launch_fused_backward_kernel,
        poison_keys=('dq', 'dk', 'dv'),
        module=bwd_kernel,
    ):
      for (
          name,
          lengths,
          num_targets,
          tail_rows,
          block_q,
          block_k,
          chunk_rows,
          prefetch_blocks,
          dv,
      ) in cases:
        key = (lengths, num_targets, dv)
        if key not in inputs_cache:
          q, k, v, do, offsets = _make_bf16_inputs(lengths, dv=dv)
          targets = jnp.asarray(num_targets, dtype=jnp.int32)
          expected = None
          if sum(lengths) > 0:
            _, expected = reference_utils.fp32_reference_fwd_and_bwd(
                q,
                k,
                v,
                do,
                offsets,
                targets,
                lengths,
                max_seq_len=max_seq_len,
                alpha=alpha,
                inv_n=inv_n,
            )
          inputs_cache[key] = (q, k, v, do, offsets, targets, expected)
        q, k, v, do, offsets, targets, expected = inputs_cache[key]
        total = sum(lengths)
        args = (
            *(_append_nan_tail(x, tail_rows) for x in (do, q, k, v)),
            offsets,
            targets,
            jnp.asarray(inv_n, jnp.float32),
        )
        actuals = _jit_native_backward(
            max_seq_len=max_seq_len,
            alpha=alpha,
            block_q=block_q,
            block_k=block_k,
            chunk_rows=chunk_rows,
            prefetch_blocks=prefetch_blocks,
        )(*args)
        for idx, (label, actual) in enumerate(
            zip(('dq', 'dk', 'dv'), actuals, strict=True)
        ):
          actual_f32 = np.asarray(actual.astype(jnp.float32))
          with self.subTest(case=name, output=label):
            nan_rows = np.flatnonzero(np.isnan(actual_f32).any(axis=(1, 2)))
            self.assertEmpty(
                nan_rows.tolist(), msg=f'{label}: rows the kernel did not write'
            )
            np.testing.assert_array_equal(actual_f32[total:], 0.0)
            if expected is not None:
              _assert_bf16_matches_fp32_oracle(
                  self, actual[:total], expected[idx], label=label
              )

  @parameterized.named_parameters(
      dict(
          testcase_name='block_128',
          block=128,
          max_seq_len=1024,
          lengths=_CHUNK_EDGE_LENGTHS,
          num_targets=_CHUNK_EDGE_TARGETS,
          chunk_sizes=(128, 256, 512, 1024),
      ),
      dict(
          testcase_name='block_512',
          block=512,
          max_seq_len=2048,
          lengths=(0, 1, 256, 257, 512, 700, 1024, 1300, 2048),
          num_targets=(0, 1, 256, 10, 0, 700, 32, 600, 64),
          chunk_sizes=(512, 1536, 2048),
      ),
      dict(
          testcase_name='block_640',
          block=640,
          max_seq_len=2048,
          lengths=(0, 1, 256, 400, 513, 640, 700, 1100, 1400, 2048),
          num_targets=(0, 1, 256, 20, 513, 0, 300, 1100, 50, 64),
          chunk_sizes=(640, 1280, 2560),
      ),
  )
  def test_native_fused_backward_does_not_depend_on_chunk_rows(
      self,
      block: int,
      max_seq_len: int,
      lengths: Sequence[int],
      num_targets: Sequence[int],
      chunk_sizes: Sequence[int],
  ):
    """Splitting sequences into key chunks does not change a single bit."""
    alpha = 1.0 / math.sqrt(128)
    q, k, v, do, offsets = _make_bf16_inputs(lengths)
    args = (
        do,
        q,
        k,
        v,
        offsets,
        jnp.asarray(num_targets, dtype=jnp.int32),
        jnp.asarray(1.0 / max_seq_len, jnp.float32),
    )

    def run(rows_per_chunk: int) -> tuple[np.ndarray, ...]:
      backward = jax.jit(
          lambda *xs: _native_backward(
              *xs,
              max_seq_len=max_seq_len,
              alpha=alpha,
              block_q=block,
              block_k=block,
              chunk_rows=rows_per_chunk,
          )
      )
      return tuple(
          np.asarray(x.astype(jnp.float32)) for x in backward(*args)
      )

    one_chunk = run(chunk_sizes[-1])
    for output in one_chunk:
      self.assertFalse(np.isnan(output).any())
    for rows_per_chunk in chunk_sizes[:-1]:
      for label, chunked, unchunked in zip(
          ('dq', 'dk', 'dv'), run(rows_per_chunk), one_chunk, strict=True
      ):
        with self.subTest(chunk_rows=rows_per_chunk, output=label):
          np.testing.assert_array_equal(chunked, unchunked)

  @parameterized.named_parameters(
      dict(testcase_name='block_512', block=512, max_seq_len=2048),
      dict(testcase_name='block_640', block=640, max_seq_len=2048),
      dict(testcase_name='block_512_no_off_diag', block=512, max_seq_len=512),
      dict(
          testcase_name='block_640_no_off_diag',
          block=640,
          max_seq_len=640,
          check_extra_regimes=True,
      ),
  )
  def test_native_backward_diag_strips_and_partial_tail_parity(
      self,
      block: int,
      max_seq_len: int,
      check_extra_regimes: bool = False,
  ):
    """Checks f32 logistic SiLU + diag strips + partial tail against fp32."""
    all_cases = (
        (0, 0),
        (1, 1),
        (255, 255),
        (256, 16),
        (257, 0),
        (511, 20),
        (512, 0),
        (513, 257),
        (639, 64),
        (640, 640),
        (768, 0),
        (769, 256),
        (896, 100),
        (897, 897),
        (1152, 0),
        (1153, 300),
        (2048, 64),
    )
    lengths = [length for length, _ in all_cases if length <= max_seq_len]
    num_targets = [
        target for length, target in all_cases if length <= max_seq_len
    ]
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    offsets = jnp.asarray([0, *np.cumsum(lengths)], dtype=jnp.int32)
    targets = jnp.asarray(num_targets, dtype=jnp.int32)

    q_n, k_n, v_n, do_n, _ = _make_bf16_inputs(lengths, seed=37)
    bwd = jax.jit(
        lambda do_, q_, k_, v_, off_, tgt_: _native_backward(
            do_,
            q_,
            k_,
            v_,
            off_,
            tgt_,
            jnp.asarray(inv_n, dtype=jnp.float32),
            max_seq_len=max_seq_len,
            alpha=alpha,
            block_q=block,
            block_k=block,
        )
    )
    regimes = [('normal', do_n, q_n, k_n, v_n, 5e-3)]
    if check_extra_regimes:
      qk_key, v_key, do_key = jax.random.split(jax.random.key(41), 3)
      q_s = jax.random.uniform(
          qk_key, q_n.shape, jnp.float32, -0.05, 0.05
      ).astype(jnp.bfloat16)
      k_s = jax.random.uniform(
          jax.random.fold_in(qk_key, 1), k_n.shape, jnp.float32, -0.05, 0.05
      ).astype(jnp.bfloat16)
      v_s = jax.random.uniform(
          v_key, v_n.shape, jnp.float32, -0.05, 0.05
      ).astype(jnp.bfloat16)
      do_s = jax.random.uniform(
          do_key, do_n.shape, jnp.float32, -0.05, 0.05
      ).astype(jnp.bfloat16)
      # Negative-biased scores centered around -4 in [-10, -2].
      q_neg = (q_n.astype(jnp.float32) + 0.6).astype(jnp.bfloat16)
      k_neg = (k_n.astype(jnp.float32) - 0.6).astype(jnp.bfloat16)
      regimes.extend([
          ('scaled', do_s, q_s, k_s, v_s, 3e-3),
          ('neg_bias', do_n, q_neg, k_neg, v_n, 5e-3),
      ])
    for label, do_, q_, k_, v_, max_rel_l2 in regimes:
      _, expected = reference_utils.fp32_reference_fwd_and_bwd(
          q_,
          k_,
          v_,
          do_,
          offsets,
          targets,
          lengths,
          max_seq_len=max_seq_len,
          alpha=alpha,
          inv_n=inv_n,
      )
      actuals = bwd(do_, q_, k_, v_, offsets, targets)
      for grad_name, actual, exp in zip(
          ('dq', 'dk', 'dv'), actuals, expected, strict=True
      ):
        with self.subTest(regime=label, output=grad_name):
          actual_f32 = np.asarray(actual.astype(jnp.float32))
          self.assertTrue(
              bool(np.isfinite(actual_f32).all()),
              f'{label} {grad_name} non-finite',
          )
          _assert_bf16_matches_fp32_oracle(
              self,
              actual,
              exp,
              label=f'bwd_b{block}_{label}_{grad_name}',
              max_rel_l2=max_rel_l2,
          )

  def test_api_mosaic_tpu_forward_and_jax_vjp_parity(self):
    lengths = [135, 600, 256]
    num_targets = [5, 75, 0]
    max_seq_len = 600
    alpha = 1.0 / math.sqrt(128)
    inv_n = 1.0 / max_seq_len
    q, k, v, do, offsets = _make_bf16_inputs(
        lengths, heads=4, dqk=128, dv=128, seed=7
    )
    targets = jnp.asarray(num_targets, dtype=jnp.int32)
    expected_out, (expected_dq, expected_dk, expected_dv) = (
        reference_utils.fp32_reference_fwd_and_bwd(
            q,
            k,
            v,
            do,
            offsets,
            targets,
            lengths,
            max_seq_len=max_seq_len,
            alpha=alpha,
            inv_n=inv_n,
        )
    )

    @jax.jit
    def fwd_and_vjp(q_, k_, v_, do_):
      def fwd(a, b, c):
        return api.jagged_hstu_attention(
            a,
            b,
            c,
            offsets,
            targets,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=inv_n,
            implementation='mosaic_tpu',
        )

      out, pullback = jax.vjp(fwd, q_, k_, v_)
      return out, pullback(do_)

    actual_out, (actual_dq, actual_dk, actual_dv) = fwd_and_vjp(q, k, v, do)
    _assert_bf16_matches_fp32_oracle(
        self, actual_out, expected_out, label='out'
    )
    _assert_bf16_matches_fp32_oracle(self, actual_dq, expected_dq, label='dq')
    _assert_bf16_matches_fp32_oracle(self, actual_dk, expected_dk, label='dk')
    _assert_bf16_matches_fp32_oracle(self, actual_dv, expected_dv, label='dv')


if __name__ == '__main__':
  absltest.main()
