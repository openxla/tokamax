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
"""Tests for the PyTorch PLE gate-conv ops against the JAX kernel."""

from typing import NamedTuple

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.ple import ple_gate_conv
from tokamax.experimental.torch_tpu.ops import torch_test_utils
from tokamax.experimental.torch_tpu.ops.ple import torch_pallas_mosaic_tpu
import torch
from torch._subclasses import fake_tensor
import torch_tpu  # pylint: disable=unused-import

_GateConv = torch_pallas_mosaic_tpu.PallasMosaicTpuPleGateConv
_Context = torch_pallas_mosaic_tpu.PallasMosaicTpuPleContext


class _Inputs(NamedTuple):
  """Positional args of the torch op, as JAX arrays."""

  key: jax.Array
  value: jax.Array
  hidden_states: jax.Array
  input_ids: jax.Array
  pool: jax.Array
  block_ids: jax.Array
  has_history: jax.Array
  query_start_loc: jax.Array
  norm_weights: tuple[jax.Array, jax.Array, jax.Array]
  conv_weight: jax.Array


def _inputs(
    lens,
    *,
    pages_per_block,
    pool_dtype=jnp.uint8,
    num_streams=4,
    hidden_size=2560,
    conv_taps=4,
    blocks_per_req=2,
):
  """Random activations and weights, and a random-bit pool."""
  num_tokens, num_reqs, hidden = sum(lens), len(lens), hidden_size
  hc_hidden = num_streams * hidden
  keys = iter(jax.random.split(jax.random.key(0), 12))

  def normal(shape, scale=1.0):
    arr = jax.random.normal(next(keys), shape, jnp.float32) * scale
    return arr.astype(jnp.bfloat16)

  pages = (
      (blocks_per_req * num_reqs + 1) * pages_per_block,
      400 // pages_per_block,
      1,
      4,
      256,
  )
  pool = jax.lax.bitcast_convert_type(
      jax.random.bits(next(keys), pages, jnp.uint8), pool_dtype
  )
  return _Inputs(
      key=normal((num_tokens, hc_hidden)),
      value=normal((num_tokens, hidden)),
      hidden_states=normal((num_tokens, hc_hidden)),
      input_ids=jax.random.randint(
          next(keys), (num_tokens,), 0, 248320, jnp.int32
      ),
      pool=pool,
      block_ids=jnp.arange(num_reqs, dtype=jnp.int32) * blocks_per_req + 1,
      has_history=jnp.arange(num_reqs) % 3 != 1,
      query_start_loc=jnp.asarray([0, *np.cumsum(lens)], jnp.int32),
      norm_weights=(
          normal((num_streams, hidden), 0.1),
          normal((num_streams, hidden), 0.1),
          normal((num_streams, hidden), 0.1),
      ),
      conv_weight=normal((hc_hidden, conv_taps), 0.25),
  )


def _checkpoints(jax_inputs: _Inputs, lens):
  """Block ids (some skipped) and offsets of each request's checkpoint."""
  skip = jnp.arange(len(lens)) % 4 == 3
  ids = jnp.where(skip, -1, jax_inputs.block_ids + 1)
  return ids, jnp.asarray([min(n, 5) for n in lens], jnp.int32)


def _torch(tree):
  def convert(val):
    if isinstance(val, jax.Array):
      if val.dtype == jnp.float8_e4m3fn:
        # Read raw fp8 bytes on host; XLA bitcast(f8 -> u8) canonicalizes
        # 0xFF -> 0x7F on TPU.
        bits = np.asarray(val).view(np.uint8).copy()
        return torch.from_numpy(bits).view(torch.float8_e4m3fn).to("tpu")
      return torch_test_utils.jax_to_torch(val)
    return val

  return jax.tree.map(convert, tree)


def _np(val):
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


class PallasMosaicTpuPleTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Pallas Mosaic TPU kernels require a TPU backend.")
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("Only supported on TPU generation 7+.")

  @parameterized.named_parameters(
      ("decode", [1] * 64, 1, False, jnp.uint8),
      ("decode_fp8_pool", [1] * 64, 1, False, jnp.float8_e4m3fn),
      (
          "ragged_checkpoints_two_pages",
          [0, 1, 7, 23, 33],
          2,
          True,
          jnp.float8_e4m3fn,
      ),
  )
  def test_gate_conv_matches_jax_kernel(
      self, lens, pages_per_block, ckpts, pool_dtype
  ):
    jax_inputs = _inputs(
        lens, pages_per_block=pages_per_block, pool_dtype=pool_dtype
    )
    eos_token_id = 248044
    ckpt_ids, ckpt_offsets = (
        _checkpoints(jax_inputs, lens) if ckpts else (None, None)
    )
    norm_key, norm_query, norm_conv = jax_inputs.norm_weights
    want = ple_gate_conv.ple_gate_conv_pallas(
        jax_inputs.key,
        jax_inputs.value,
        jax_inputs.hidden_states,
        jax_inputs.input_ids,
        jax_inputs.pool,
        jax_inputs.block_ids,
        jax_inputs.has_history,
        jax_inputs.query_start_loc,
        ple_gate_conv.GateConvWeights.prepare(
            norm_key, norm_query, norm_conv, jax_inputs.conv_weight
        ),
        eos_token_id=eos_token_id,
        pages_per_block=pages_per_block,
        checkpoint_block_ids=ckpt_ids,
        checkpoint_offsets=ckpt_offsets,
    )
    got = _GateConv(
        *_torch(jax_inputs),
        eos_token_id=eos_token_id,
        pages_per_block=pages_per_block,
        checkpoint_block_ids=_torch(ckpt_ids),
        checkpoint_offsets=_torch(ckpt_offsets),
    )
    for want_val, got_val in zip(want, got, strict=True):
      np.testing.assert_array_equal(_np(got_val), _np(want_val))

  def test_context_matches_jax(self):
    jax_inputs = _inputs(
        [3, 1, 9], pages_per_block=2, pool_dtype=jnp.float8_e4m3fn
    )
    hc_hidden = jax_inputs.hidden_states.shape[1]
    want = ple_gate_conv.pool_to_context(
        jax_inputs.pool, jax_inputs.block_ids, hc_hidden, 2
    )
    pool, block_ids = _torch((jax_inputs.pool, jax_inputs.block_ids))
    got = _Context(pool, block_ids, hc_hidden=hc_hidden, pages_per_block=2)
    np.testing.assert_array_equal(_np(got), _np(want))

  def test_torch_compile_matches_jax(self):
    lens = [1] * 64
    jax_inputs = _inputs(lens, pages_per_block=1, pool_dtype=jnp.float8_e4m3fn)
    eos_token_id = 248044
    hc_hidden = jax_inputs.hidden_states.shape[1]
    norm_key, norm_query, norm_conv = jax_inputs.norm_weights
    want_ctx = ple_gate_conv.pool_to_context(
        jax_inputs.pool, jax_inputs.block_ids, hc_hidden, 1
    )
    want_out, want_pool = ple_gate_conv.ple_gate_conv_pallas(
        jax_inputs.key,
        jax_inputs.value,
        jax_inputs.hidden_states,
        jax_inputs.input_ids,
        jax_inputs.pool,
        jax_inputs.block_ids,
        jax_inputs.has_history,
        jax_inputs.query_start_loc,
        ple_gate_conv.GateConvWeights.prepare(
            norm_key, norm_query, norm_conv, jax_inputs.conv_weight
        ),
        eos_token_id=eos_token_id,
    )

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_fn(
        key,
        value,
        hidden_states,
        input_ids,
        pool,
        block_ids,
        has_history,
        query_start_loc,
        norm_key,
        norm_query,
        norm_conv,
        conv_weight,
    ):
      ctx = _Context(pool, block_ids, hc_hidden=hc_hidden)
      out, new_pool = _GateConv(
          key,
          value,
          hidden_states,
          input_ids,
          pool,
          block_ids,
          has_history,
          query_start_loc,
          (norm_key, norm_query, norm_conv),
          conv_weight,
          eos_token_id=eos_token_id,
      )
      return ctx, out, new_pool

    torch_inputs = _torch(jax_inputs)
    t_norm_key, t_norm_query, t_norm_conv = torch_inputs.norm_weights
    got_ctx, got_out, got_pool = compiled_fn(
        torch_inputs.key,
        torch_inputs.value,
        torch_inputs.hidden_states,
        torch_inputs.input_ids,
        torch_inputs.pool,
        torch_inputs.block_ids,
        torch_inputs.has_history,
        torch_inputs.query_start_loc,
        t_norm_key,
        t_norm_query,
        t_norm_conv,
        torch_inputs.conv_weight,
    )
    for want_val, got_val in zip(
        (want_ctx, want_out, want_pool),
        (got_ctx, got_out, got_pool),
        strict=True,
    ):
      np.testing.assert_array_equal(_np(got_val), _np(want_val))

  def test_write_block_ids_and_2d_checkpoints_match_jax(self):
    # Mixes MTP verify requests (write_block_ids=-1, 4 checkpoint slots with
    # slot 0 aliasing block_ids[r]), separate write blocks, and an empty req.
    lens = [5, 4, 4, 4, 1, 0, 14]
    num_slots = 4
    jax_inputs = _inputs(
        lens,
        pages_per_block=2,
        pool_dtype=jnp.float8_e4m3fn,
        blocks_per_req=6,
    )
    eos_token_id = 248044
    num_reqs = len(lens)
    base = np.asarray(jax_inputs.block_ids)
    write_ids = base + 1
    ckpt_ids = np.full((num_reqs, num_slots), -1, dtype=np.int32)
    ckpt_offs = np.zeros((num_reqs, num_slots), dtype=np.int32)
    for req_idx in (1, 2, 3):
      write_ids[req_idx] = -1
      ckpt_ids[req_idx] = base[req_idx] + np.arange(num_slots, dtype=np.int32)
      ckpt_offs[req_idx] = np.arange(1, num_slots + 1, dtype=np.int32)
    ckpt_ids[0, 0] = base[0] + 2
    ckpt_offs[0, 0] = 2
    write_ids[4] = -1
    ckpt_ids[4, 0] = base[4] + 2
    ckpt_offs[4, 0] = 1
    write_ids_jax = jnp.asarray(write_ids, jnp.int32)
    ckpt_ids_jax = jnp.asarray(ckpt_ids, jnp.int32)
    ckpt_offs_jax = jnp.asarray(ckpt_offs, jnp.int32)

    norm_key, norm_query, norm_conv = jax_inputs.norm_weights
    want = ple_gate_conv.ple_gate_conv_pallas(
        jax_inputs.key,
        jax_inputs.value,
        jax_inputs.hidden_states,
        jax_inputs.input_ids,
        jax_inputs.pool,
        jax_inputs.block_ids,
        jax_inputs.has_history,
        jax_inputs.query_start_loc,
        ple_gate_conv.GateConvWeights.prepare(
            norm_key, norm_query, norm_conv, jax_inputs.conv_weight
        ),
        eos_token_id=eos_token_id,
        pages_per_block=2,
        write_block_ids=write_ids_jax,
        checkpoint_block_ids=ckpt_ids_jax,
        checkpoint_offsets=ckpt_offs_jax,
    )
    got = _GateConv(
        *_torch(jax_inputs),
        eos_token_id=eos_token_id,
        pages_per_block=2,
        write_block_ids=_torch(write_ids_jax),
        checkpoint_block_ids=_torch(ckpt_ids_jax),
        checkpoint_offsets=_torch(ckpt_offs_jax),
    )
    for want_val, got_val in zip(want, got, strict=True):
      np.testing.assert_array_equal(_np(got_val), _np(want_val))

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_mtp(
        key,
        value,
        hidden_states,
        input_ids,
        pool,
        block_ids,
        has_history,
        query_start_loc,
        t_norm_key,
        t_norm_query,
        t_norm_conv,
        conv_weight,
        t_write_ids,
        t_ckpt_ids,
        t_ckpt_offs,
    ):
      return _GateConv(
          key,
          value,
          hidden_states,
          input_ids,
          pool,
          block_ids,
          has_history,
          query_start_loc,
          (t_norm_key, t_norm_query, t_norm_conv),
          conv_weight,
          eos_token_id=eos_token_id,
          pages_per_block=2,
          write_block_ids=t_write_ids,
          checkpoint_block_ids=t_ckpt_ids,
          checkpoint_offsets=t_ckpt_offs,
      )

    torch_inputs = _torch(jax_inputs)
    t_norm_key, t_norm_query, t_norm_conv = torch_inputs.norm_weights
    compiled_got = compiled_mtp(
        torch_inputs.key,
        torch_inputs.value,
        torch_inputs.hidden_states,
        torch_inputs.input_ids,
        torch_inputs.pool,
        torch_inputs.block_ids,
        torch_inputs.has_history,
        torch_inputs.query_start_loc,
        t_norm_key,
        t_norm_query,
        t_norm_conv,
        torch_inputs.conv_weight,
        _torch(write_ids_jax),
        _torch(ckpt_ids_jax),
        _torch(ckpt_offs_jax),
    )
    for want_val, got_val in zip(want, compiled_got, strict=True):
      np.testing.assert_array_equal(_np(got_val), _np(want_val))

  def test_fake_impl_shapes(self):
    lens = [5, 11]
    jax_inputs = _inputs(lens, pages_per_block=1, blocks_per_req=4)
    ckpt_ids_2d = jnp.stack(
        [jax_inputs.block_ids + 1, jax_inputs.block_ids + 2], axis=1
    )
    ckpt_offs_2d = jnp.asarray([[1, 5], [3, 11]], jnp.int32)
    real = _torch(
        (jax_inputs, jax_inputs.block_ids + 3, (ckpt_ids_2d, ckpt_offs_2d))
    )
    with fake_tensor.FakeTensorMode() as mode:
      fake_inputs, fake_write_ids, (ckpt_ids, ckpt_offsets) = jax.tree.map(
          mode.from_tensor, real
      )
      hidden, pool = _GateConv(
          *fake_inputs,
          eos_token_id=0,
          write_block_ids=fake_write_ids,
          checkpoint_block_ids=ckpt_ids,
          checkpoint_offsets=ckpt_offsets,
      )
      context = _Context(
          fake_inputs.pool,
          fake_inputs.block_ids,
          hc_hidden=jax_inputs.hidden_states.shape[1],
      )
    self.assertEqual(hidden.shape, jax_inputs.hidden_states.shape)
    self.assertEqual(pool.shape, jax_inputs.pool.shape)
    self.assertEqual(context.shape, (len(lens), 2))
    self.assertEqual(context.dtype, torch.int32)

  def test_mismatched_checkpoint_args_raises(self):
    lens = [1, 3]
    jax_inputs = _inputs(lens, pages_per_block=1)
    ckpt_ids, ckpt_offsets = _checkpoints(jax_inputs, lens)
    torch_inputs = _torch(jax_inputs)
    with self.assertRaisesRegex(ValueError, "Pass both"):
      _GateConv(
          *torch_inputs,
          eos_token_id=0,
          checkpoint_block_ids=_torch(ckpt_ids),
      )
    with self.assertRaisesRegex(ValueError, "Pass both"):
      _GateConv(
          *torch_inputs,
          eos_token_id=0,
          checkpoint_offsets=_torch(ckpt_offsets),
      )
    with self.assertRaisesRegex(ValueError, "same shape"):
      _GateConv(
          *torch_inputs,
          eos_token_id=0,
          checkpoint_block_ids=_torch(ckpt_ids[:, None]),
          checkpoint_offsets=_torch(ckpt_offsets),
      )
    with self.assertRaisesRegex(ValueError, "write_block_ids must have shape"):
      _GateConv(
          *torch_inputs,
          eos_token_id=0,
          write_block_ids=_torch(jnp.zeros(3, jnp.int32)),
      )


if __name__ == "__main__":
  absltest.main()
