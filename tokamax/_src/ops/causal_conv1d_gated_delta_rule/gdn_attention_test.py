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
"""Tests for GDN kernel synced from tpu-inference."""

import dataclasses
import functools
import inspect
import math
import sys
from typing import Any
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.causal_conv1d_gated_delta_rule import arg_specs
from tokamax._src.ops.causal_conv1d_gated_delta_rule import compute_gdn
from tokamax._src.ops.causal_conv1d_gated_delta_rule import config
from tokamax._src.ops.causal_conv1d_gated_delta_rule import memory_ref
from tokamax._src.ops.causal_conv1d_gated_delta_rule import test_base
from tokamax._src.ops.causal_conv1d_gated_delta_rule import tiling
from tokamax._src.ops.causal_conv1d_gated_delta_rule import vmem_ldst
from tokamax._src.ops.causal_conv1d_gated_delta_rule import wrapper

_RACE_REPEATS = flags.DEFINE_integer(
    "race_repeats",
    2,
    "Number of repeated kernel launches in state-slot race parity tests.",
)
_DECODE_TILE = flags.DEFINE_integer(
    "gdn_decode_tile_size",
    0,
    "Optional decode_tile_size override (0 uses tiling.get_tile_sizes).",
)


def _l2_normalize(x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
  x_f32 = x.astype(jnp.float32)
  norm = jnp.sqrt(jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
  return (x_f32 / norm).astype(x.dtype)


def gdn_attention_ref(
    qkv: jnp.ndarray,
    b: jnp.ndarray,
    a: jnp.ndarray,
    conv_state: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    conv_weight: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    a_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    read_state_indices: jnp.ndarray | None = None,
) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
  """Runs reference GDN attention sequence-by-sequence in eager mode.

  Bypasses XLA ragged masking complexity required for jax.jit by slicing
  sequence chunks directly in Python loop using query_start_loc boundaries.
  """

  num_tokens = qkv.shape[0]
  num_valid_seqs = int(distribution[2])

  if read_state_indices is None:
    read_state_indices = state_indices

  out_mixed_qkv = jnp.zeros_like(qkv)
  new_conv_state = jnp.array(conv_state)
  new_recurrent_state = jnp.array(recurrent_state)
  output = jnp.zeros((num_tokens, n_v * d_v), dtype=qkv.dtype)

  for req_idx in range(num_valid_seqs):
    s_read = int(read_state_indices[req_idx])
    s_write = int(state_indices[req_idx])
    start = int(query_start_loc[req_idx])
    end = int(query_start_loc[req_idx + 1])
    query_len = end - start
    if query_len <= 0:
      continue

    has_init = bool((seq_lens[req_idx] - query_len) > 0)
    if has_init:
      c_state = conv_state[s_read]
    else:
      c_state = jnp.zeros_like(conv_state[s_read])

    # Part 1: Conv1D
    X = qkv[start:end]
    x_full = jnp.concatenate([c_state, X], axis=0)
    acc = jnp.zeros((query_len, qkv.shape[-1]), dtype=jnp.float32)
    for k in range(kernel_size):
      acc += (
          x_full[k : k + query_len].astype(jnp.float32)
          * conv_weight[:, 0, k].astype(jnp.float32)[None, :]
      )
    if conv_bias is not None:
      acc += conv_bias.astype(jnp.float32)[None, :]
    conv_out = acc.astype(qkv.dtype)
    new_conv_state = new_conv_state.at[s_write].set(
        x_full[-(kernel_size - 1) :]
    )
    out_mixed_qkv = out_mixed_qkv.at[start:end].set(conv_out)

  out_mixed_qkv = jax.nn.silu(out_mixed_qkv)

  for req_idx in range(num_valid_seqs):
    s_read = int(read_state_indices[req_idx])
    s_write = int(state_indices[req_idx])
    start = int(query_start_loc[req_idx])
    end = int(query_start_loc[req_idx + 1])
    query_len = end - start
    if query_len <= 0:
      continue

    has_init = bool((seq_lens[req_idx] - query_len) > 0)
    if has_init:
      r_state = recurrent_state[s_read]
    else:
      r_state = jnp.zeros_like(recurrent_state[s_read])

    qkv_seq = out_mixed_qkv[start:end]
    key_dim = n_kq * d_k
    q_seq = qkv_seq[:, :key_dim].reshape(query_len, n_kq, d_k)
    k_seq = qkv_seq[:, key_dim : key_dim * 2].reshape(query_len, n_kq, d_k)
    v_seq = qkv_seq[:, key_dim * 2 :].reshape(query_len, n_v, d_v)

    repeat_factor = n_v // n_kq
    if repeat_factor > 1:
      q_seq = jnp.repeat(q_seq, repeat_factor, axis=1)
      k_seq = jnp.repeat(k_seq, repeat_factor, axis=1)

    q_seq = _l2_normalize(q_seq)
    k_seq = _l2_normalize(k_seq)
    v_seq = v_seq.astype(jnp.float32)

    b_seq = b[start:end]
    a_seq = a[start:end]

    beta_seq = jax.nn.sigmoid(b_seq.astype(jnp.float32))
    g_seq = -jnp.exp(a_log.astype(jnp.float32))[None, :] * jax.nn.softplus(
        a_seq.astype(jnp.float32) + dt_bias.astype(jnp.float32)[None, :]
    )

    def step_fn(carry_state, xs):
      q_t, k_t, v_t, beta_t, g_t = xs
      q_t = q_t * (d_k**-0.5)
      exp_g = jnp.exp(g_t)

      k_state = jnp.einsum("hd, hdm -> hm", k_t, carry_state)
      v_diff = v_t - exp_g[:, None] * k_state
      v_new = beta_t[:, None] * v_diff

      q_state = jnp.einsum("hd, hdm -> hm", q_t, carry_state)
      q_k = jnp.sum(q_t * k_t, axis=-1, keepdims=True)
      out_step = exp_g[:, None] * q_state + q_k * v_new

      k_v_new = jnp.einsum("hd, hm -> hdm", k_t, v_new)
      new_state = carry_state * exp_g[:, None, None] + k_v_new

      return new_state.astype(recurrent_state.dtype), out_step.astype(qkv.dtype)

    final_r_state, out_seq = jax.lax.scan(
        step_fn, r_state, (q_seq, k_seq, v_seq, beta_seq, g_seq)
    )
    new_recurrent_state = new_recurrent_state.at[s_write].set(final_r_state)
    output = output.at[start:end].set(out_seq.reshape(query_len, n_v * d_v))

  return (new_conv_state, new_recurrent_state), output


def gdn_attention_spec_ref(
    qkv: jnp.ndarray,
    b: jnp.ndarray,
    a: jnp.ndarray,
    conv_state: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    conv_weight: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    a_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    read_offsets: jnp.ndarray,
    num_spec_seqs: int,
    seq_lens: jnp.ndarray,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
  """Reference for SPEC mode: per-token state checkpoints with read offsets.

  Sequence s reads its initial state from slot
  `state_indices[s] + read_offsets[s]` and writes the state after window
  position t to slot `state_indices[s] + t`.
  """
  num_tokens = qkv.shape[0]
  new_conv_state = jnp.array(conv_state)
  new_recurrent_state = jnp.array(recurrent_state)
  output = jnp.zeros((num_tokens, n_v * d_v), dtype=qkv.dtype)

  for req_idx in range(num_spec_seqs):
    base = int(state_indices[req_idx])
    read_slot = base + int(read_offsets[req_idx])
    start = int(query_start_loc[req_idx])
    end = int(query_start_loc[req_idx + 1])
    query_len = end - start
    if query_len <= 0:
      continue

    has_init = bool((seq_lens[req_idx] - query_len) > 0)
    c_state = (
        conv_state[read_slot]
        if has_init
        else jnp.zeros_like(conv_state[read_slot])
    )
    r_state = (
        recurrent_state[read_slot]
        if has_init
        else jnp.zeros_like(recurrent_state[read_slot])
    )

    # Conv1D with per-token windows.
    X = qkv[start:end]
    x_full = jnp.concatenate([c_state, X], axis=0)
    acc = jnp.zeros((query_len, qkv.shape[-1]), dtype=jnp.float32)
    for k in range(kernel_size):
      acc += (
          x_full[k : k + query_len].astype(jnp.float32)
          * conv_weight[:, 0, k].astype(jnp.float32)[None, :]
      )
    if conv_bias is not None:
      acc += conv_bias.astype(jnp.float32)[None, :]
    conv_out = jax.nn.silu(acc).astype(qkv.dtype)
    for t in range(query_len):
      new_conv_state = new_conv_state.at[base + t].set(
          x_full[t + 1 : t + kernel_size]
      )

    # Recurrent GDN with per-token states.
    key_dim = n_kq * d_k
    q_seq = conv_out[:, :key_dim].reshape(query_len, n_kq, d_k)
    k_seq = conv_out[:, key_dim : key_dim * 2].reshape(query_len, n_kq, d_k)
    v_seq = conv_out[:, key_dim * 2 :].reshape(query_len, n_v, d_v)

    repeat_factor = n_v // n_kq
    if repeat_factor > 1:
      q_seq = jnp.repeat(q_seq, repeat_factor, axis=1)
      k_seq = jnp.repeat(k_seq, repeat_factor, axis=1)

    q_seq = _l2_normalize(q_seq)
    k_seq = _l2_normalize(k_seq)
    v_seq = v_seq.astype(jnp.float32)

    beta_seq = jax.nn.sigmoid(b[start:end].astype(jnp.float32))
    g_seq = -jnp.exp(a_log.astype(jnp.float32))[None, :] * jax.nn.softplus(
        a[start:end].astype(jnp.float32) + dt_bias.astype(jnp.float32)[None, :]
    )

    def step_fn(carry_state, xs):
      q_t, k_t, v_t, beta_t, g_t = xs
      q_t = q_t * (d_k**-0.5)
      exp_g = jnp.exp(g_t)

      k_state = jnp.einsum("hd, hdm -> hm", k_t, carry_state)
      v_diff = v_t - exp_g[:, None] * k_state
      v_new = beta_t[:, None] * v_diff

      q_state = jnp.einsum("hd, hdm -> hm", q_t, carry_state)
      q_k = jnp.sum(q_t * k_t, axis=-1, keepdims=True)
      out_step = exp_g[:, None] * q_state + q_k * v_new

      k_v_new = jnp.einsum("hd, hm -> hdm", k_t, v_new)
      new_state = carry_state * exp_g[:, None, None] + k_v_new
      new_state = new_state.astype(recurrent_state.dtype)

      return new_state, (out_step.astype(qkv.dtype), new_state)

    _, (out_seq, states_seq) = jax.lax.scan(
        step_fn, r_state, (q_seq, k_seq, v_seq, beta_seq, g_seq)
    )
    for t in range(query_len):
      new_recurrent_state = new_recurrent_state.at[base + t].set(states_seq[t])
    output = output.at[start:end].set(out_seq.reshape(query_len, n_v * d_v))

  return (new_conv_state, new_recurrent_state), output


class GDNAttentionTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    try:
      if not pltpu.get_tpu_info().generation >= 6:
        self.skipTest("Pallas TPU kernel requires TPU v6 or newer.")
    except Exception:
      self.skipTest("Failed to get TPU info.")

  def _run_jax_gdn_attention_local(
      self,
      max_reqs,
      lengths,
      q_loc,
      distribution,
      n_kq=2,
      n_v=8,
      num_spec_tokens=0,
      state_dtype=jnp.float32,
  ):
    """Compares fused_conv1d_gdn against the local JAX reference."""
    kq_head_dim = 128
    v_head_dim = 128
    kernel_size = 4

    num_tokens = sum(lengths)

    q_loc = jnp.array(q_loc)
    distribution = jnp.array(distribution, dtype=jnp.int32)

    # recurrent_state[0] and conv_state[0] are reserved for null blocks
    # (invalid / padded tokens). With speculative decoding, each sequence
    # owns `window_size = num_spec_tokens + 1` consecutive slots.
    w_sz = num_spec_tokens + 1
    state_indices = jnp.array(
        [1 + i * w_sz for i in range(max_reqs)], dtype=jnp.int32
    )
    num_blocks = 1 + max_reqs * w_sz

    rngs = iter(jax.random.split(jax.random.key(0), 12))

    query = jax.random.normal(next(rngs), (num_tokens, n_kq * kq_head_dim))
    key = jax.random.normal(next(rngs), (num_tokens, n_kq * kq_head_dim))
    value = jax.random.normal(next(rngs), (num_tokens, n_v * v_head_dim))
    b = jax.random.normal(next(rngs), (num_tokens, n_v))
    a = jax.random.normal(next(rngs), (num_tokens, n_v))

    conv_state_q = jnp.zeros((num_blocks, kernel_size - 1, n_kq * kq_head_dim))
    conv_state_k = jnp.zeros((num_blocks, kernel_size - 1, n_kq * kq_head_dim))
    conv_state_v = jnp.zeros((num_blocks, kernel_size - 1, n_v * v_head_dim))
    recurrent_state = jnp.zeros(
        (num_blocks, n_v, kq_head_dim, v_head_dim), state_dtype
    )

    conv_weight_q = jax.random.normal(
        next(rngs), (n_kq * kq_head_dim, 1, kernel_size)
    )
    conv_weight_k = jax.random.normal(
        next(rngs), (n_kq * kq_head_dim, 1, kernel_size)
    )
    conv_weight_v = jax.random.normal(
        next(rngs), (n_v * v_head_dim, 1, kernel_size)
    )

    conv_bias_q = jax.random.normal(next(rngs), (n_kq * kq_head_dim,))
    conv_bias_k = jax.random.normal(next(rngs), (n_kq * kq_head_dim,))
    conv_bias_v = jax.random.normal(next(rngs), (n_v * v_head_dim,))

    A_log = jax.random.normal(next(rngs), (n_v,))
    dt_bias = jax.random.normal(jax.random.key(0), (n_v,))

    mixed_qkv = jnp.concatenate([query, key, value], axis=-1)
    conv_state = jnp.concatenate(
        [conv_state_q, conv_state_k, conv_state_v], axis=-1
    )
    conv_weight = jnp.concatenate(
        [conv_weight_q, conv_weight_k, conv_weight_v], axis=0
    )
    conv_bias = jnp.concatenate(
        [conv_bias_q, conv_bias_k, conv_bias_v], axis=-1
    )

    gdn_attention_jitted = jax.jit(
        wrapper.fused_conv1d_gdn,
        static_argnames=[
            "n_kq",
            "n_v",
            "d_k",
            "d_v",
            "kernel_size",
            "num_spec_tokens",
        ],
    )

    # All sequences in this test start from a fresh slot; the existing
    # parametrizations don't exercise prefix-cache-hit / chunked-prefill
    # continuation. ``seq_lens == query_lens`` (context_len = 0)
    # reproduces the prior behavior (zero initial state regardless of
    # slot contents).
    seq_lens = jnp.asarray(
        q_loc[1 : max_reqs + 1] - q_loc[:max_reqs], dtype=jnp.int32
    )

    common_kwargs = dict(
        qkv=mixed_qkv,
        b=b,
        a=a,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=A_log,
        dt_bias=dt_bias,
        query_start_loc=q_loc,
        state_indices=state_indices,
        distribution=distribution,
        seq_lens=seq_lens,
        read_state_indices=state_indices,
        n_kq=n_kq,
        n_v=n_v,
        d_k=kq_head_dim,
        d_v=v_head_dim,
        kernel_size=kernel_size,
    )

    # Run ref
    if num_spec_tokens > 0:
      read_offsets_arr = jnp.zeros(max_reqs, dtype=jnp.int32)
      num_spec_seqs = int(distribution[0])
      num_valid_seqs = int(distribution[2])
      (ref_conv, ref_rec), output_ref = gdn_attention_spec_ref(
          qkv=mixed_qkv,
          b=b,
          a=a,
          conv_state=conv_state,
          recurrent_state=recurrent_state,
          conv_weight=conv_weight,
          conv_bias=conv_bias,
          a_log=A_log,
          dt_bias=dt_bias,
          query_start_loc=q_loc,
          state_indices=state_indices,
          read_offsets=read_offsets_arr,
          num_spec_seqs=num_spec_seqs,
          seq_lens=seq_lens,
          n_kq=n_kq,
          n_v=n_v,
          d_k=kq_head_dim,
          d_v=v_head_dim,
          kernel_size=kernel_size,
      )
      if num_valid_seqs > num_spec_seqs:
        spec_token_end = int(q_loc[num_spec_seqs])
        (ref_conv, ref_rec), prefill_output = gdn_attention_ref(
            qkv=mixed_qkv[spec_token_end:],
            b=b[spec_token_end:],
            a=a[spec_token_end:],
            conv_state=ref_conv,
            recurrent_state=ref_rec,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc[num_spec_seqs:] - q_loc[num_spec_seqs],
            state_indices=state_indices[num_spec_seqs:],
            distribution=jnp.array(
                [0, 0, num_valid_seqs - num_spec_seqs], dtype=jnp.int32
            ),
            seq_lens=seq_lens[num_spec_seqs:],
            n_kq=n_kq,
            n_v=n_v,
            d_k=kq_head_dim,
            d_v=v_head_dim,
            kernel_size=kernel_size,
            read_state_indices=state_indices[num_spec_seqs:],
        )
        output_ref = output_ref.at[spec_token_end:].set(prefill_output)
      new_states_ref = (ref_conv, ref_rec)
    else:
      new_states_ref, output_ref = gdn_attention_ref(
          conv_state=conv_state,
          recurrent_state=recurrent_state,
          **common_kwargs,
      )

    # Run chunked
    chunked_kwargs = dict(common_kwargs)
    if num_spec_tokens > 0:
      chunked_kwargs["read_offsets"] = jnp.zeros(max_reqs, dtype=jnp.int32)
      chunked_kwargs["num_spec_tokens"] = num_spec_tokens
    new_states_chunked, output_chunked = gdn_attention_jitted(
        states=(conv_state, recurrent_state),
        **chunked_kwargs,  # pyrefly: ignore[bad-argument-type]. # https://github.com/jax-ml/jax/pull/14688
    )

    # Compare results
    np.testing.assert_allclose(output_chunked, output_ref, rtol=2e-2, atol=2e-2)
    num_active = int(distribution[2])
    if num_spec_tokens > 0:
      num_spec_seqs = int(distribution[0])
      for i in range(num_spec_seqs):
        base = int(state_indices[i])
        length = int(lengths[i])
        for t in range(length):
          slot = base + t
          np.testing.assert_allclose(
              new_states_chunked[0][slot],
              new_states_ref[0][slot],
              rtol=2e-2,
              atol=2e-2,
          )
          np.testing.assert_allclose(
              new_states_chunked[1][slot],
              new_states_ref[1][slot],
              rtol=2e-2,
              atol=2e-2,
          )
      for i in range(num_spec_seqs, num_active):
        slot = int(state_indices[i])
        np.testing.assert_allclose(
            new_states_chunked[0][slot],
            new_states_ref[0][slot],
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            new_states_chunked[1][slot],
            new_states_ref[1][slot],
            rtol=2e-2,
            atol=2e-2,
        )
    elif num_active == max_reqs:
      np.testing.assert_allclose(
          new_states_chunked[0], new_states_ref[0], rtol=2e-2, atol=2e-2
      )
      np.testing.assert_allclose(
          new_states_chunked[1], new_states_ref[1], rtol=2e-2, atol=2e-2
      )
    else:
      for s in range(num_active):
        slot = int(state_indices[s])
        np.testing.assert_allclose(
            new_states_chunked[0][slot],
            new_states_ref[0][slot],
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            new_states_chunked[1][slot],
            new_states_ref[1][slot],
            rtol=2e-2,
            atol=2e-2,
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="prefill",
          max_reqs=1,
          lengths=[8192],
          q_loc=[0, 8192],
          distribution=[0, 0, 3],
      ),
      dict(
          testcase_name="mixed",
          max_reqs=3,
          lengths=[256, 128, 128],
          q_loc=[0, 256, 384, 512],
          distribution=[0, 3, 3],
      ),
      dict(
          testcase_name="decode_only",
          max_reqs=64,
          lengths=[1] * 64,
          q_loc=list(range(65)),
          distribution=[64, 64, 64],
      ),
      dict(
          testcase_name="mixed_prefill_decode",
          max_reqs=11,
          lengths=[1] * 8 + [128, 128, 256],
          q_loc=[0, 1, 2, 3, 4, 5, 6, 7, 8, 136, 264, 520],
          distribution=[8, 11, 11],
      ),
      dict(
          testcase_name="non_fused_b1",
          max_reqs=1,
          lengths=[1],
          q_loc=[0, 1],
          distribution=[1, 1, 1],
      ),
      dict(
          testcase_name="non_fused_b2",
          max_reqs=2,
          lengths=[1, 1],
          q_loc=[0, 1, 2],
          distribution=[2, 2, 2],
      ),
      dict(
          testcase_name="non_fused_b8",
          max_reqs=8,
          lengths=[1] * 8,
          q_loc=list(range(9)),
          distribution=[8, 8, 8],
      ),
      dict(
          testcase_name="padded_mixed_prefill",
          max_reqs=16,
          lengths=[128, 64, 32, 16, 8],
          q_loc=[0, 128, 192, 224, 240, 248] + [1] * 11,
          distribution=[0, 5, 5],
      ),
      dict(
          testcase_name="padded_decode_only",
          max_reqs=512,
          lengths=[1] * 64,
          q_loc=list(range(65)) + [1] * 448,
          distribution=[64, 64, 64],
      ),
      dict(
          testcase_name="prefill_fused",
          max_reqs=1,
          lengths=[8192],
          q_loc=[0, 8192],
          distribution=[0, 0, 3],
      ),
      dict(
          testcase_name="mixed_fused",
          max_reqs=3,
          lengths=[256, 128, 128],
          q_loc=[0, 256, 384, 512],
          distribution=[0, 3, 3],
      ),
  )
  def test_run_jax_gdn_attention_local(
      self, max_reqs, lengths, q_loc, distribution
  ):
    """Verifies fused_conv1d_gdn across prefill, decode, and mixed batches."""
    self._run_jax_gdn_attention_local(
        max_reqs=max_reqs,
        lengths=lengths,
        q_loc=q_loc,
        distribution=distribution,
    )

  @parameterized.product(
      heads=test_base.SERVED_GDN_HEADS,
      state_dtype=(jnp.bfloat16, jnp.float32),
      window=(1, 4),
  )
  def test_every_reachable_tile_matches_reference(
      self, heads, state_dtype, window
  ):
    """Verifies every reachable decode and mixed tile size against reference."""
    n_kq, n_v = heads
    for batch in test_base.reachable_tile_batches(
        n_kq, n_v, state_dtype, window, config.AttentionMode.GDN
    ):
      with self.subTest(max_reqs=batch["max_reqs"], tokens=batch["q_loc"][-1]):
        self._run_jax_gdn_attention_local(
            n_kq=n_kq,
            n_v=n_v,
            num_spec_tokens=window - 1,
            state_dtype=state_dtype,
            **batch,
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="spec_windows",
          # 3 verify windows: full (5), partial drafts (3), no drafts (1).
          spec_lengths=[5, 3, 1],
          read_offsets=[2, 0, 4],
          prefill_lengths=[],
      ),
      dict(
          testcase_name="spec_windows_padded",
          # More windows than one tile (decode_tile_size=4).
          spec_lengths=[5, 1, 3, 2, 4],
          read_offsets=[0, 1, 2, 3, 4],
          prefill_lengths=[],
      ),
      dict(
          testcase_name="spec_and_prefill",
          spec_lengths=[5, 2],
          read_offsets=[3, 1],
          prefill_lengths=[64],
      ),
  )
  def test_spec_mode_checkpoints(
      self, spec_lengths, read_offsets, prefill_lengths
  ):
    """SPEC mode: initial state comes from `base + read_offset` and one

    state checkpoint per window position lands at `base + t`, matching a
    token-by-token eager reference. Prefill sequences in the same batch
    keep the original PER_SEQ behavior (read/write the base slot).
    """
    kq_head_dim = 128
    v_head_dim = 128
    n_kq = 2
    n_v = 8
    kernel_size = 4
    num_spec_tokens = 4
    window = num_spec_tokens + 1

    lengths = list(spec_lengths) + list(prefill_lengths)
    num_seqs = len(lengths)
    num_spec_seqs = len(spec_lengths)
    num_tokens = sum(lengths)
    q_loc = jnp.array(
        np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32
    )
    distribution = jnp.array(
        [num_spec_seqs, num_spec_seqs, num_seqs], dtype=jnp.int32
    )

    # Slot groups of `window` consecutive slots per sequence; slot 0 is
    # the null block.
    state_indices = jnp.array(
        [1 + i * window for i in range(num_seqs)], dtype=jnp.int32
    )
    num_blocks = 1 + num_seqs * window
    read_offsets_arr = jnp.array(
        list(read_offsets) + [0] * len(prefill_lengths), dtype=jnp.int32
    )

    rngs = iter(jax.random.split(jax.random.key(3), 12))
    conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim

    mixed_qkv = jax.random.normal(next(rngs), (num_tokens, conv_dim))
    b = jax.random.normal(next(rngs), (num_tokens, n_v))
    a = jax.random.normal(next(rngs), (num_tokens, n_v))

    # Every slot holds a distinct random state so a read from the wrong
    # slot (or a write to the wrong slot) is caught.
    conv_state = jax.random.normal(
        next(rngs), (num_blocks, kernel_size - 1, conv_dim)
    )
    recurrent_state = jax.random.normal(
        next(rngs), (num_blocks, n_v, kq_head_dim, v_head_dim)
    )

    conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
    conv_bias = jax.random.normal(next(rngs), (conv_dim,))
    A_log = jax.random.normal(next(rngs), (n_v,))
    dt_bias = jax.random.normal(next(rngs), (n_v,))

    # All sequences continue an existing context (has_initial=True) for
    # the spec windows; prefills start fresh (context_len = 0).
    seq_lens = jnp.array(
        [16 + length for length in spec_lengths] + list(prefill_lengths),
        dtype=jnp.int32,
    )

    run_jitted = jax.jit(
        wrapper.fused_conv1d_gdn,
        static_argnames=[
            "n_kq",
            "n_v",
            "d_k",
            "d_v",
            "kernel_size",
            "num_spec_tokens",
        ],
    )

    (new_conv, new_rec), output = run_jitted(
        mixed_qkv,
        b,
        a,
        (conv_state, recurrent_state),
        conv_weight,
        conv_bias,
        A_log,
        dt_bias,
        q_loc,
        state_indices,
        distribution,
        seq_lens,
        state_indices,
        read_offsets_arr,
        n_kq=n_kq,
        n_v=n_v,
        d_k=kq_head_dim,
        d_v=v_head_dim,
        kernel_size=kernel_size,
        num_spec_tokens=num_spec_tokens,
    )

    # Reference: spec windows token-by-token with checkpoints.
    (ref_conv, ref_rec), ref_output = gdn_attention_spec_ref(
        qkv=mixed_qkv,
        b=b,
        a=a,
        conv_state=conv_state,
        recurrent_state=recurrent_state,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=A_log,
        dt_bias=dt_bias,
        query_start_loc=q_loc,
        state_indices=state_indices,
        read_offsets=read_offsets_arr,
        num_spec_seqs=num_spec_seqs,
        seq_lens=seq_lens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=kq_head_dim,
        d_v=v_head_dim,
        kernel_size=kernel_size,
    )
    # Reference for the prefill tail: original eager reference over the
    # same buffers (spec sequences excluded via the distribution).
    if prefill_lengths:
      spec_token_end = int(q_loc[num_spec_seqs])
      (ref_conv, ref_rec), prefill_output = gdn_attention_ref(
          qkv=mixed_qkv[spec_token_end:],
          b=b[spec_token_end:],
          a=a[spec_token_end:],
          conv_state=ref_conv,
          recurrent_state=ref_rec,
          conv_weight=conv_weight,
          conv_bias=conv_bias,
          a_log=A_log,
          dt_bias=dt_bias,
          query_start_loc=q_loc[num_spec_seqs:] - q_loc[num_spec_seqs],
          state_indices=state_indices[num_spec_seqs:],
          distribution=jnp.array(
              [0, 0, num_seqs - num_spec_seqs], dtype=jnp.int32
          ),
          seq_lens=seq_lens[num_spec_seqs:],
          n_kq=n_kq,
          n_v=n_v,
          d_k=kq_head_dim,
          d_v=v_head_dim,
          kernel_size=kernel_size,
      )
      ref_output = ref_output.at[spec_token_end:].set(prefill_output)

    np.testing.assert_allclose(output, ref_output, rtol=2e-2, atol=2e-2)

    # Verify every written checkpoint slot; untouched slots must keep
    # their original contents.
    touched = set()
    for i, length in enumerate(spec_lengths):
      base = int(state_indices[i])
      touched.update(range(base, base + length))
    for i in range(len(prefill_lengths)):
      touched.add(int(state_indices[num_spec_seqs + i]))
    for slot in range(num_blocks):
      expected_conv = ref_conv[slot] if slot in touched else conv_state[slot]
      expected_rec = (
          ref_rec[slot] if slot in touched else (recurrent_state[slot])
      )
      np.testing.assert_allclose(
          new_conv[slot],
          expected_conv,
          rtol=2e-2,
          atol=2e-2,
          err_msg=f"conv checkpoint mismatch at slot {slot}",
      )
      np.testing.assert_allclose(
          new_rec[slot],
          expected_rec,
          rtol=2e-2,
          atol=2e-2,
          err_msg=f"recurrent checkpoint mismatch at slot {slot}",
      )

  def test_has_initial_state_zeros_stale_slot(self):
    """Ensure stale states are ignore by new request.

    A new prefill landing on a slot whose previous tenant left
    non-zero state must produce the same output and final state as it
    would on a fresh-zero slot. This exercises the production bug fixed
    by the `has_initial_state` plumbing: vLLM's mamba pool reuses
    freed slots without clearing them, and previously the TPU GDN
    kernel consumed the stale state, silently corrupting the new
    request's recurrent trajectory.
    """
    kq_head_dim = 128
    v_head_dim = 128
    n_kq = 2
    n_v = 8
    kernel_size = 4

    # Two requests, one prefill of 64 tokens each.
    max_reqs = 2
    lengths = [64, 64]
    q_loc = jnp.array([0, 64, 128])
    distribution = jnp.array([0, 2, 2], dtype=jnp.int32)
    num_tokens = sum(lengths)

    state_indices = jnp.arange(1, max_reqs + 1)
    num_blocks = max_reqs + 1

    rngs = iter(jax.random.split(jax.random.key(7), 12))
    query = jax.random.normal(next(rngs), (num_tokens, n_kq * kq_head_dim))
    key = jax.random.normal(next(rngs), (num_tokens, n_kq * kq_head_dim))
    value = jax.random.normal(next(rngs), (num_tokens, n_v * v_head_dim))
    b = jax.random.normal(next(rngs), (num_tokens, n_v))
    a = jax.random.normal(next(rngs), (num_tokens, n_v))

    conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim
    conv_state_fresh = jnp.zeros((num_blocks, kernel_size - 1, conv_dim))
    recurrent_state_fresh = jnp.zeros(
        (num_blocks, n_v, kq_head_dim, v_head_dim)
    )

    # Build a "stale" pair where the slots that the two new requests
    # land on are filled with arbitrary nonzero values (simulating a
    # prior request that finished without the pool clearing the slot).
    stale_conv = jax.random.normal(
        next(rngs), (num_blocks, kernel_size - 1, conv_dim)
    )
    stale_recurrent = jax.random.normal(
        next(rngs), (num_blocks, n_v, kq_head_dim, v_head_dim)
    )
    # Slot 0 is the null block; leave it zero.
    conv_state_stale = conv_state_fresh.at[1:].set(stale_conv[1:])
    recurrent_state_stale = recurrent_state_fresh.at[1:].set(
        stale_recurrent[1:]
    )

    conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
    conv_bias = jax.random.normal(next(rngs), (conv_dim,))
    A_log = jax.random.normal(next(rngs), (n_v,))
    dt_bias = jax.random.normal(next(rngs), (n_v,))

    mixed_qkv = jnp.concatenate([query, key, value], axis=-1)

    run_jitted = jax.jit(
        wrapper.fused_conv1d_gdn,
        static_argnames=[
            "n_kq",
            "n_v",
            "d_k",
            "d_v",
            "kernel_size",
            "num_spec_tokens",
        ],
    )

    # Both requests are brand new — no prior context. seq_lens equals
    # query_lens so context_len = 0 → has_initial_state = False.
    seq_lens_new = jnp.asarray(lengths, dtype=jnp.int32)

    common_kwargs = dict(
        qkv=mixed_qkv,
        b=b,
        a=a,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=A_log,
        dt_bias=dt_bias,
        query_start_loc=q_loc,
        state_indices=state_indices,
        distribution=distribution,
        seq_lens=seq_lens_new,
        read_state_indices=state_indices,
        n_kq=n_kq,
        n_v=n_v,
        d_k=kq_head_dim,
        d_v=v_head_dim,
        kernel_size=kernel_size,
    )

    # Reference run: fresh-zero slots.
    (new_conv_fresh, new_rec_fresh), output_fresh = run_jitted(
        states=(conv_state_fresh, recurrent_state_fresh),
        **common_kwargs,
    )
    # Stale-slot run: same inputs, but the slots already contain a
    # prior request's state. With the fix, has_initial_state=False
    # masks that out — outputs and the writeback at the active slots
    # must match the fresh-zero run.
    (new_conv_stale, new_rec_stale), output_stale = run_jitted(
        states=(conv_state_stale, recurrent_state_stale),
        **common_kwargs,
    )

    np.testing.assert_allclose(output_fresh, output_stale, rtol=1e-5, atol=1e-5)
    # Compare the active slots (1..max_reqs+1); slot 0 (null) is
    # untouched in both runs and inactive slots are unused.
    np.testing.assert_allclose(
        new_conv_fresh[1 : max_reqs + 1],
        new_conv_stale[1 : max_reqs + 1],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        new_rec_fresh[1 : max_reqs + 1],
        new_rec_stale[1 : max_reqs + 1],
        rtol=1e-5,
        atol=1e-5,
    )

  def test_has_initial_state_preserves_continuation(self):
    """Ensure existing slots are read during multi-step execution.

    When `has_initial_state[i]` is True, the kernel must use the
    slot's existing state as the prefill's initial state. This is the
    chunked-prefill / prefix-cache continuation path: a prior step
    wrote a recurrent/conv state to the slot, and the next prefill
    chunk for the same request must continue from that state — not
    from zero. Compares against running the equivalent single-shot
    prefill on the concatenated token stream from a zero state.
    """

    kq_head_dim = 128
    v_head_dim = 128
    n_kq = 2
    n_v = 8
    kernel_size = 4

    # One request, prefill split into two halves of 32 tokens each.
    # Step A: tokens [0, 32) starting from zero state.
    # Step B: tokens [32, 64) starting from Step A's final state.
    # Reference: tokens [0, 64) in a single shot from zero state.
    half = 32
    full = 64
    state_indices = jnp.array([1])
    num_blocks = 2

    rngs = iter(jax.random.split(jax.random.key(11), 12))
    query = jax.random.normal(next(rngs), (full, n_kq * kq_head_dim))
    key = jax.random.normal(next(rngs), (full, n_kq * kq_head_dim))
    value = jax.random.normal(next(rngs), (full, n_v * v_head_dim))
    b = jax.random.normal(next(rngs), (full, n_v))
    a = jax.random.normal(next(rngs), (full, n_v))

    conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim
    conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
    conv_bias = jax.random.normal(next(rngs), (conv_dim,))
    A_log = jax.random.normal(next(rngs), (n_v,))
    dt_bias = jax.random.normal(next(rngs), (n_v,))

    mixed_qkv_full = jnp.concatenate([query, key, value], axis=-1)
    mixed_qkv_a = mixed_qkv_full[:half]
    mixed_qkv_b = mixed_qkv_full[half:]

    conv_state_zero = jnp.zeros((num_blocks, kernel_size - 1, conv_dim))
    recurrent_state_zero = jnp.zeros((num_blocks, n_v, kq_head_dim, v_head_dim))

    run_jitted = jax.jit(
        wrapper.fused_conv1d_gdn,
        static_argnames=[
            "n_kq",
            "n_v",
            "d_k",
            "d_v",
            "kernel_size",
            "num_spec_tokens",
        ],
    )
    common_static = dict(
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=A_log,
        dt_bias=dt_bias,
        state_indices=state_indices,
        read_state_indices=state_indices,
        n_kq=n_kq,
        n_v=n_v,
        d_k=kq_head_dim,
        d_v=v_head_dim,
        kernel_size=kernel_size,
    )

    # Single-shot reference (all 64 tokens, zero state, has_initial=False
    # encoded as seq_lens == query_lens == [full]).
    (_, _), output_ref = run_jitted(
        qkv=mixed_qkv_full,
        b=b,
        a=a,
        states=(conv_state_zero, recurrent_state_zero),
        query_start_loc=jnp.array([0, full]),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([full], dtype=jnp.int32),
        **common_static,
    )

    # Step A: first 32 tokens, zero state, has_initial=False.
    (conv_after_a, rec_after_a), output_a = run_jitted(
        qkv=mixed_qkv_a,
        b=b[:half],
        a=a[:half],
        states=(conv_state_zero, recurrent_state_zero),
        query_start_loc=jnp.array([0, half]),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([half], dtype=jnp.int32),
        **common_static,
    )

    # Step B: next 32 tokens, slot now holds Step A's state.
    # seq_lens=[full] with query_lens=[half] gives context_len=half>0,
    # i.e., has_initial=True so the kernel continues from that state.
    (_, _), output_b = run_jitted(
        qkv=mixed_qkv_b,
        b=b[half:],
        a=a[half:],
        states=(conv_after_a, rec_after_a),
        query_start_loc=jnp.array([0, half]),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([full], dtype=jnp.int32),
        **common_static,
    )

    # Step A's output must match the first half of the single-shot
    # reference; Step B (continuation) must match the second half.
    np.testing.assert_allclose(
        output_a, output_ref[:half], rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        output_b, output_ref[half:], rtol=2e-2, atol=2e-2
    )

  def test_split_read_write_state_slots(self):
    """Resume from one state slot while checkpointing into another.

    This is the mamba prefix-caching path (`mamba_cache_mode="align"`):
    a request continues from the state block cached at the last block
    boundary and writes its new checkpoint into the block covering the
    current position. The continuation must be numerically identical to
    reading and writing one slot, and the slot that was read must be
    left untouched so other requests can still hit it in the cache.
    """

    kq_head_dim = 128
    v_head_dim = 128
    n_kq = 2
    n_v = 8
    kernel_size = 4

    half = 32
    full = 64
    # Slot 0 is the null block; step A writes slot 1, step B reads slot 1
    # and writes slot 2.
    read_slot, write_slot = 1, 2
    num_blocks = 3

    rngs = iter(jax.random.split(jax.random.key(23), 12))
    query = jax.random.normal(next(rngs), (full, n_kq * kq_head_dim))
    key = jax.random.normal(next(rngs), (full, n_kq * kq_head_dim))
    value = jax.random.normal(next(rngs), (full, n_v * v_head_dim))
    b = jax.random.normal(next(rngs), (full, n_v))
    a = jax.random.normal(next(rngs), (full, n_v))

    conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim
    conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
    conv_bias = jax.random.normal(next(rngs), (conv_dim,))
    A_log = jax.random.normal(next(rngs), (n_v,))
    dt_bias = jax.random.normal(next(rngs), (n_v,))

    mixed_qkv_full = jnp.concatenate([query, key, value], axis=-1)

    conv_state_zero = jnp.zeros((num_blocks, kernel_size - 1, conv_dim))
    recurrent_state_zero = jnp.zeros((num_blocks, n_v, kq_head_dim, v_head_dim))

    run_jitted = jax.jit(
        wrapper.fused_conv1d_gdn,
        static_argnames=[
            "n_kq",
            "n_v",
            "d_k",
            "d_v",
            "kernel_size",
            "num_spec_tokens",
        ],
    )
    common_static = dict(
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=A_log,
        dt_bias=dt_bias,
        n_kq=n_kq,
        n_v=n_v,
        d_k=kq_head_dim,
        d_v=v_head_dim,
        kernel_size=kernel_size,
    )

    # Single-shot reference over all 64 tokens from a zero state.
    (_, _), output_ref = run_jitted(
        qkv=mixed_qkv_full,
        b=b,
        a=a,
        states=(conv_state_zero, recurrent_state_zero),
        query_start_loc=jnp.array([0, full]),
        state_indices=jnp.array([read_slot]),
        read_state_indices=jnp.array([read_slot]),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([full], dtype=jnp.int32),
        **common_static,
    )

    # Step A: first half from a zero state, checkpointing into read_slot.
    (conv_after_a, rec_after_a), _ = run_jitted(
        qkv=mixed_qkv_full[:half],
        b=b[:half],
        a=a[:half],
        states=(conv_state_zero, recurrent_state_zero),
        query_start_loc=jnp.array([0, half]),
        state_indices=jnp.array([read_slot]),
        read_state_indices=jnp.array([read_slot]),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([half], dtype=jnp.int32),
        **common_static,
    )

    # Step B: second half, resuming from read_slot but checkpointing into
    # write_slot — the block-boundary crossing that align mode performs.
    (conv_after_b, rec_after_b), output_b = run_jitted(
        qkv=mixed_qkv_full[half:],
        b=b[half:],
        a=a[half:],
        states=(conv_after_a, rec_after_a),
        query_start_loc=jnp.array([0, half]),
        state_indices=jnp.array([write_slot]),
        read_state_indices=jnp.array([read_slot]),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([full], dtype=jnp.int32),
        **common_static,
    )

    # Splitting the slots must not change the numerics.
    np.testing.assert_allclose(
        output_b, output_ref[half:], rtol=2e-2, atol=2e-2
    )

    # The slot that was read is the cached prefix state; leaving it intact
    # is what lets a later request hit it.
    np.testing.assert_array_equal(
        conv_after_b[read_slot], conv_after_a[read_slot]
    )
    np.testing.assert_array_equal(
        rec_after_b[read_slot], rec_after_a[read_slot]
    )

    # The new checkpoint landed in write_slot, which started out zeroed.
    self.assertTrue(
        np.any(np.asarray(rec_after_b[write_slot]) != 0.0),
        "write_slot should hold the step's final recurrent state",
    )

  def test_per_seq_rolls_read_offsets_with_start_seq(self):
    """PER_SEQ continuation behind a decode sequence honors read_offsets."""
    kq_head_dim = 128
    v_head_dim = 128
    n_kq = 2
    n_v = 8
    kernel_size = 4
    conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim

    # Seq 0: 1-token decode at slot 1 with read_offset=0.
    # Seq 1: 32-token continuation prefill with base state_indices=10,
    # read_offsets=2 (initial state lives at slot 12), writing final state to
    # base slot 10.
    num_blocks = 16
    rngs = iter(jax.random.split(jax.random.key(31), 10))
    qkv = jax.random.normal(next(rngs), (33, conv_dim))
    b = jax.random.normal(next(rngs), (33, n_v))
    a = jax.random.normal(next(rngs), (33, n_v))
    conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
    conv_bias = jax.random.normal(next(rngs), (conv_dim,))
    a_log = jax.random.normal(next(rngs), (n_v,))
    dt_bias = jax.random.normal(next(rngs), (n_v,))

    conv_state = jax.random.normal(
        next(rngs), (num_blocks, kernel_size - 1, conv_dim)
    )
    recurrent_state = jax.random.normal(
        next(rngs), (num_blocks, n_v, kq_head_dim, v_head_dim)
    )

    common_static = dict(
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        n_kq=n_kq,
        n_v=n_v,
        d_k=kq_head_dim,
        d_v=v_head_dim,
        kernel_size=kernel_size,
        # Same chunk schedule in both calls, so 1e-5 compares like for like.
        mixed_tile_size=32,
    )

    (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
        qkv=qkv,
        b=b,
        a=a,
        states=(jnp.array(conv_state), jnp.array(recurrent_state)),
        query_start_loc=jnp.array([0, 1, 33], dtype=jnp.int32),
        state_indices=jnp.array([1, 10], dtype=jnp.int32),
        read_state_indices=jnp.array([1, 10], dtype=jnp.int32),
        read_offsets=jnp.array([0, 2], dtype=jnp.int32),
        distribution=jnp.array([1, 2, 2], dtype=jnp.int32),
        seq_lens=jnp.array([10, 64], dtype=jnp.int32),
        **common_static,
    )

    # Reference: run Seq 1 directly reading from slot 12 (10 + 2) and writing
    # to slot 10 with read_offsets=0.
    (conv_ref, rec_ref), out_ref = wrapper.fused_conv1d_gdn(
        qkv=qkv[1:],
        b=b[1:],
        a=a[1:],
        states=(jnp.array(conv_state), jnp.array(recurrent_state)),
        query_start_loc=jnp.array([0, 32], dtype=jnp.int32),
        state_indices=jnp.array([10], dtype=jnp.int32),
        read_state_indices=jnp.array([12], dtype=jnp.int32),
        read_offsets=jnp.array([0], dtype=jnp.int32),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([64], dtype=jnp.int32),
        **common_static,
    )

    np.testing.assert_allclose(out[1:], out_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(conv_out[10], conv_ref[10], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rec_out[10], rec_ref[10], rtol=1e-5, atol=1e-5)

  def test_inner_kernel_explicit_p_id_matches_default(self):
    """Explicit p_id in inner_kernel overrides step.index[0]."""
    metadata = wrapper.metadata
    pl = wrapper.pl
    kq_head_dim = 128
    v_head_dim = 128
    n_kq = 2
    n_v = 8
    kernel_size = 4
    batch_size = 32
    dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim
    num_blocks = 4

    rngs = iter(jax.random.split(jax.random.key(41), 10))
    qkv = jax.random.normal(next(rngs), (batch_size, dim))
    b = jax.random.normal(next(rngs), (batch_size, n_v))
    a = jax.random.normal(next(rngs), (batch_size, n_v))
    conv_weight = jax.random.normal(next(rngs), (dim, 1, kernel_size))
    conv_bias = jax.random.normal(next(rngs), (dim,))
    a_log = jax.random.normal(next(rngs), (n_v,))
    dt_bias = jax.random.normal(next(rngs), (n_v,))
    conv_state = jax.random.normal(
        next(rngs), (num_blocks, kernel_size - 1, dim)
    )
    recurrent_state = jax.random.normal(
        next(rngs), (num_blocks, n_v, kq_head_dim, v_head_dim)
    )

    query_start_loc = jnp.array([0, batch_size], dtype=jnp.int32)
    state_indices = jnp.array([1], dtype=jnp.int32)
    distribution = jnp.array([0, 1, 1], dtype=jnp.int32)
    seq_lens = jnp.array([batch_size], dtype=jnp.int32)

    (conv_ref, rec_ref), out_ref = wrapper.fused_conv1d_gdn(
        qkv=qkv,
        b=b,
        a=a,
        states=(jnp.array(conv_state), jnp.array(recurrent_state)),
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        distribution=distribution,
        seq_lens=seq_lens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=kq_head_dim,
        d_v=v_head_dim,
        kernel_size=kernel_size,
        mixed_tile_size=batch_size,
    )

    num_lanes = pltpu.get_tpu_info().num_lanes
    aligned_num_v_heads = tiling.align_to(n_v, num_lanes)
    num_v_pad = aligned_num_v_heads - n_v
    qkv_3d = qkv.reshape(batch_size, 1, -1)
    b_3d = jnp.pad(b, ((0, 0), (0, num_v_pad))).reshape(batch_size, 1, -1)
    a_3d = jnp.pad(a, ((0, 0), (0, num_v_pad))).reshape(batch_size, 1, -1)
    in_conv = jnp.array(conv_state).reshape(-1, kernel_size - 1, 1, dim)
    in_rec = jnp.array(recurrent_state)
    weights = memory_ref.WeightRefs(
        conv=memory_ref.ConvWeightsRef(
            weight=conv_weight.swapaxes(0, 2).astype(jnp.float32),
            bias=conv_bias.astype(jnp.float32),
        ),
        gdn=memory_ref.GDNWeightsRef(a_log=a_log, dt_bias=dt_bias),
    )

    cfg = config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        batch_size=batch_size,
        kernel_size=kernel_size,
        tile_size=batch_size,
        window_size=1,
        dim_size=dim,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=kq_head_dim,
        v_head_dim=v_head_dim,
        dtypes=config.Dtypes(
            act_in=qkv.dtype,
            act_out=qkv.dtype,
            compute=jnp.float32.dtype,
            recurrent_state=in_rec.dtype,
            conv_state=in_conv.dtype,
        ),
    )
    dma_meta = metadata.compute_per_seq_metadata(
        cfg=cfg,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        start_seq=distribution[0],
        end_seq=distribution[-1],
        read_indices=state_indices,
        read_offsets=jnp.zeros_like(state_indices),
    )
    # Place the valid tile record at index 1 and zero out index 0 so a kernel
    # that ignores p_id=1 and reads step.index[0]==0 sees r_size=0.
    s = memory_ref.PackedPIdRecord.STRUCT_SIZE
    shifted_records = (
        jnp.zeros((2 * s,), dtype=dma_meta.records.dtype)
        .at[s : 2 * s]
        .set(dma_meta.records[:s])
    )
    inner_meta = dataclasses.replace(dma_meta, records=shifted_records)

    def custom_outer(
        dma_meta_ref,
        inner_meta_ref,
        qkv_ref,
        b_ref,
        a_ref,
        conv_state_ref,
        recurrent_state_ref,
        _,
        weights_ref,
        out_ref,
        conv_state_out_ref,
        recurrent_state_out_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
    ):
      allocs = memory_ref.create_allocs(
          metadata_ref=dma_meta_ref,
          qkv_ref=qkv_ref,
          b_ref=b_ref,
          a_ref=a_ref,
          out_ref=out_ref,
          cfg=cfg,
      )
      (
          qkv_a,
          b_a,
          a_a,
          conv_in_a,
          rec_in_a,
          out_a,
          conv_out_a,
          rec_out_a,
      ) = allocs
      pipeline_fn = pltpu.emit_pipeline(
          body=functools.partial(
              wrapper.inner_kernel, cfg=cfg, p_id=jnp.int32(1)
          ),
          grid=(dma_meta_ref.num_tiles[...],),
          in_specs=(
              qkv_a.spec,
              b_a.spec,
              a_a.spec,
              conv_in_a.spec,
              rec_in_a.spec,
          ),
          out_specs=(
              out_a.spec,
              conv_out_a.spec,
              rec_out_a.spec,
          ),
          _explicit_indices=True,
      )

      @pl.with_scoped(allocations=allocs)
      def _run(allocations):
        pipeline_fn(
            qkv_ref,
            b_ref,
            a_ref,
            conv_state_ref,
            recurrent_state_ref,
            out_ref,
            conv_state_out_ref,
            recurrent_state_out_ref,
            scratches=(
                inner_meta_ref,
                weights_ref,
                carry_conv_scratch_ref,
                carry_recurrent_scratch_ref,
            ),
            allocations=allocations,
        )

      _run()

    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    meta_spec = jax.tree.map(lambda _: smem_spec, dma_meta)
    weights_spec = jax.tree.map(lambda _: vmem_spec, weights)
    out_init = jnp.zeros_like(cfg.get_out_shape())
    n_meta = 2 * len(dma_meta)
    aliases = {n_meta + 3: 1, n_meta + 4: 2, n_meta + 5: 0}

    out_act, conv_out, rec_out = pl.pallas_call(
        custom_outer,
        out_shape=(out_init, in_conv, in_rec),
        in_specs=(
            meta_spec,
            meta_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            weights_spec,
        ),
        out_specs=(hbm_spec, hbm_spec, hbm_spec),
        scratch_shapes=cfg.get_scratch_shape_dict(),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(),
        ),
    )(
        dma_meta,
        inner_meta,
        qkv_3d,
        b_3d,
        a_3d,
        in_conv,
        in_rec,
        out_init,
        weights,
    )

    out_act = out_act.reshape(batch_size, -1)
    conv_out = conv_out.reshape(conv_state.shape)
    np.testing.assert_array_equal(out_act, out_ref)
    np.testing.assert_array_equal(conv_out[1], conv_ref[1])
    np.testing.assert_array_equal(rec_out[1], rec_ref[1])

  def test_state_pipeline_has_no_dma_race(self):
    """Pallas interpret-mode vector-clock detector finds zero DMA races."""
    n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
    dim = 2 * n_kq * d_k + n_v * d_v
    # 6 decode sequences, then 3 one-token prefill sequences (one PER_SEQ tile
    # each), so both kernels reuse a slot two steps later.
    num_decode = 6
    num_seqs = 9
    decode_tile = 2  # 3 pipeline steps: step 2 reuses step 0's slot.

    rngs = iter(jax.random.split(jax.random.key(0), 9))
    qkv = jax.random.normal(next(rngs), (num_seqs, dim), dtype=jnp.bfloat16)
    b = jax.random.normal(next(rngs), (num_seqs, n_v), dtype=jnp.bfloat16)
    a = jax.random.normal(next(rngs), (num_seqs, n_v), dtype=jnp.bfloat16)
    conv_w = jax.random.normal(
        next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
    )
    conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
    a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
    dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
    init_conv = jax.random.normal(
        next(rngs), (num_seqs, kernel_size - 1, dim), dtype=jnp.float32
    )
    init_rec = jax.random.normal(
        next(rngs), (num_seqs, n_v, d_k, d_v), dtype=jnp.float32
    )

    q_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    state_indices = jnp.arange(num_seqs, dtype=jnp.int32)
    distribution = jnp.array([num_decode, num_seqs, num_seqs], dtype=jnp.int32)
    seq_lens = jnp.full((num_seqs,), 11, dtype=jnp.int32)

    # OSS jax 0.11.x has no InterpretParams.on_race, so read the detector's
    # verdict before each pallas_call clears the shared state. Also resolve
    # granule_view's BitcastTransform and ReshapeTransform in CPU interpret
    # mode, which otherwise assumes NDIndexer-only DMA transforms. Delete the
    # shim once JAX interpret mode resolves bitcast and reshape refs.
    mosaic_interpret = sys.modules[
        pltpu.reset_tpu_interpret_mode_state.__module__
    ]
    interpret_utils = mosaic_interpret.interpret_utils
    indexing = interpret_utils.indexing
    state_types = interpret_utils.state_types
    shared_memory = sys.modules[f"{mosaic_interpret.__package__}.shared_memory"]
    races_per_call: list[bool] = []
    orig_clear = getattr(mosaic_interpret, "_clear_shared_memory")
    orig_store = shared_memory.SharedMemory.store_buffer_content

    def _record_and_clear():
      races = getattr(mosaic_interpret, "races", None)
      if races is not None:
        races_per_call.append(bool(races.races_found))
      orig_clear()

    # granule_view = ref.bitcast(uint32).reshape(*lead, -1, 1, 128) over the
    # 3 state dims. Resolve ref ranges on the lead axes only: drop the state
    # dims at the first view and the granule dims after it, requiring a
    # full-state block; Buffer._normalize_range re-expands the state dims.
    def _resolve_to_range(transforms):
      ret, viewed = (), False
      for t in transforms:
        if isinstance(t, indexing.NDIndexer):
          idx = tuple(
              interpret_utils._transform_slice_or_index(i) for i in t.indices
          )
          if viewed:
            full = tuple(slice(0, d, 1) for d in t.shape[-3:])
            assert idx[-3:] == full, f"partial-state ref: {idx}"
            idx = idx[:-3]
          ret = interpret_utils._compose_slice_or_index(ret, idx)
        elif isinstance(
            t, (state_types.BitcastTransform, state_types.ReshapeTransform)
        ):
          if not viewed:
            ret, viewed = ret[:-3], True
        else:
          raise NotImplementedError(f"unsupported ref transform: {t}")
      return ret

    def _store_buffer_content(buf_self, key, rnge, value, *args, **kwargs):
      # Bitcast DMAs move raw bits between equal-width dtypes only.
      buff_dtype = buf_self.mem[key].dtype
      assert value.itemsize == buff_dtype.itemsize, (value.dtype, buff_dtype)
      return orig_store(
          buf_self, key, rnge, value.view(buff_dtype), *args, **kwargs
      )

    pltpu.reset_tpu_interpret_mode_state()
    setattr(mosaic_interpret, "_clear_shared_memory", _record_and_clear)
    try:
      with (
          mock.patch.object(interpret_utils, "to_range", _resolve_to_range),
          mock.patch.object(
              shared_memory.SharedMemory,
              "store_buffer_content",
              _store_buffer_content,
          ),
          pltpu.force_tpu_interpret_mode(
              pltpu.InterpretParams(
                  detect_races=True,
                  dma_execution_mode="eager",
                  skip_floating_point_ops=False,
                  vector_clock_size=128,
              )
          ),
      ):
        (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
            qkv=qkv,
            b=b,
            a=a,
            states=(init_conv, init_rec),
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            decode_tile_size=decode_tile,
            # CPU interpret mode does not support ref.reshape on the C > 1
            # chunked prefill path; each 1-token prefill is one tile at C = 1.
            mixed_tile_size=1,
        )
        jax.block_until_ready((conv_out, rec_out, out))
      self.assertTrue(races_per_call)
      self.assertFalse(
          any(races_per_call),
          f"DMA race detected across pallas_call phases: {races_per_call}",
      )
    finally:
      setattr(mosaic_interpret, "_clear_shared_memory", orig_clear)
      pltpu.reset_tpu_interpret_mode_state()

  def _run_batched_decode_initial_state_parity(self, state_dtype: jnp.dtype):
    """Multi-tile batched decode preserves per-sequence initial states."""
    n_kq, n_v, d_k, d_v, kernel_size = 16, 64, 128, 128, 4
    dim = 2 * n_kq * d_k + n_v * d_v
    num_seqs = 256
    if _DECODE_TILE.value > 0:
      decode_tile = _DECODE_TILE.value
    else:
      decode_tile, _ = tiling.get_tile_sizes(
          batch_size=num_seqs,
          num_seqs=num_seqs,
          padded_batch_size=num_seqs,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
          conv_state_dim_size=dim,
          act_out_dtype=jnp.dtype(jnp.bfloat16),
          recurrent_state_dtype=state_dtype,
          num_lanes=pltpu.get_tpu_info().num_lanes,
          decode_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(1),
          mixed_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(),
      )
    steps = num_seqs // decode_tile
    self.assertGreaterEqual(steps, 4)

    block_ids = jnp.arange(1, num_seqs + 1, dtype=jnp.float32)
    init_conv = jnp.broadcast_to(
        block_ids[:, None, None] * jnp.float32(1e-2),
        (num_seqs, kernel_size - 1, dim),
    ).astype(jnp.float32)
    init_rec = jnp.broadcast_to(
        block_ids[:, None, None, None] * jnp.float32(1e-2),
        (num_seqs, n_v, d_k, d_v),
    ).astype(state_dtype)

    qkv = jnp.zeros((num_seqs, dim), dtype=jnp.bfloat16)
    b = jnp.full((num_seqs, n_v), -20.0, dtype=jnp.bfloat16)
    a = jnp.full((num_seqs, n_v), -20.0, dtype=jnp.bfloat16)
    conv_weight = jnp.zeros((dim, 1, kernel_size), dtype=jnp.bfloat16)
    conv_bias = jnp.zeros((dim,), dtype=jnp.bfloat16)
    a_log = jnp.full((n_v,), -20.0, dtype=jnp.float32)
    dt_bias = jnp.full((n_v,), -20.0, dtype=jnp.float32)

    q_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    state_indices = jnp.arange(num_seqs, dtype=jnp.int32)
    distribution = jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
    seq_lens = jnp.full((num_seqs,), 11, dtype=jnp.int32)

    (conv_ref, rec_ref), out_ref = gdn_attention_ref(
        qkv=qkv,
        b=b,
        a=a,
        conv_state=init_conv,
        recurrent_state=init_rec,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=q_loc,
        state_indices=state_indices,
        distribution=distribution,
        seq_lens=seq_lens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
    )

    for rep in range(_RACE_REPEATS.value):
      (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
          qkv=qkv,
          b=b,
          a=a,
          states=(init_conv.copy(), init_rec.copy()),
          conv_weight=conv_weight,
          conv_bias=conv_bias,
          a_log=a_log,
          dt_bias=dt_bias,
          query_start_loc=q_loc,
          state_indices=state_indices,
          distribution=distribution,
          seq_lens=seq_lens,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
          decode_tile_size=decode_tile,
      )
      block_err = jnp.max(
          jnp.abs(rec_out.astype(jnp.float32) - rec_ref.astype(jnp.float32)),
          axis=(1, 2, 3),
      )
      bad_blocks = np.where(np.asarray(block_err) > 1e-5)[0]
      if bad_blocks.size > 0:
        blk = int(bad_blocks[0])
        src_blk = blk + 2 * decode_tile
        rec_blk = np.asarray(rec_out[blk], dtype=np.float32)
        ref_blk = np.asarray(rec_ref[blk], dtype=np.float32)
        corrupted_mask = np.abs(rec_blk - ref_blk) > 1e-5
        if src_blk < num_seqs and np.any(corrupted_mask):
          hit = float(
              np.mean(
                  rec_blk[corrupted_mask]
                  == np.asarray(init_rec[src_blk], np.float32)[corrupted_mask]
              )
          )
        else:
          hit = 0.0
        self.fail(
            f"rep={rep} state_dtype={state_dtype} tile={decode_tile}: "
            f"{bad_blocks.size}/{num_seqs} blocks corrupted "
            f"(blocks={bad_blocks.tolist()}); block {blk} matches "
            f"init_rec[{src_blk}] on {hit:.1%} of corrupted elements "
            f"({int(np.sum(corrupted_mask))} elements)."
        )
      np.testing.assert_allclose(conv_out, conv_ref, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(out, out_ref, rtol=1e-5, atol=1e-5)

  def test_batched_decode_initial_state_parity_fp32(self):
    self._run_batched_decode_initial_state_parity(jnp.dtype(jnp.float32))

  def test_batched_decode_initial_state_parity_bf16(self):
    self._run_batched_decode_initial_state_parity(jnp.dtype(jnp.bfloat16))

  def test_spec_window_checkpoints_multi_tile(self):
    """Multi-tile spec verify (W=4) matches reference across repeats."""
    n_kq, n_v, d_k, d_v, kernel_size = 4, 8, 128, 128, 4
    dim = 2 * n_kq * d_k + n_v * d_v
    window = 4
    num_seqs = 12
    batch_size = num_seqs * window
    num_blocks = num_seqs * window + 8

    decode_tile, _ = tiling.get_tile_sizes(
        batch_size=batch_size,
        num_seqs=num_seqs,
        padded_batch_size=batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        conv_state_dim_size=dim,
        act_out_dtype=jnp.dtype(jnp.bfloat16),
        recurrent_state_dtype=jnp.dtype(jnp.float32),
        num_lanes=pltpu.get_tpu_info().num_lanes,
        decode_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(window),
        mixed_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(),
        window_size=window,
    )
    self.assertGreaterEqual(decode_tile, 2)
    self.assertGreaterEqual((num_seqs + decode_tile - 1) // decode_tile, 3)

    rngs = iter(jax.random.split(jax.random.key(314), 10))
    qkv = jax.random.normal(next(rngs), (batch_size, dim), dtype=jnp.bfloat16)
    b = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
    a = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
    conv_w = jax.random.normal(
        next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
    )
    conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
    a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
    dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
    init_conv = jax.random.normal(
        next(rngs), (num_blocks, kernel_size - 1, dim), dtype=jnp.float32
    )
    init_rec = jax.random.normal(
        next(rngs), (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
    )

    q_loc = jnp.arange(0, batch_size + 1, window, dtype=jnp.int32)
    state_indices = jnp.arange(num_seqs, dtype=jnp.int32) * window
    read_offsets = jnp.array(
        [s % window for s in range(num_seqs)], dtype=jnp.int32
    )
    distribution = jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
    seq_lens = jnp.full((num_seqs,), window + 10, dtype=jnp.int32)

    (conv_ref, rec_ref), out_ref = gdn_attention_spec_ref(
        qkv=qkv,
        b=b,
        a=a,
        conv_state=init_conv,
        recurrent_state=init_rec,
        conv_weight=conv_w,
        conv_bias=conv_b,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=q_loc,
        state_indices=state_indices,
        read_offsets=read_offsets,
        num_spec_seqs=num_seqs,
        seq_lens=seq_lens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
    )

    for _ in range(3):
      (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
          qkv=qkv,
          b=b,
          a=a,
          states=(init_conv.copy(), init_rec.copy()),
          conv_weight=conv_w,
          conv_bias=conv_b,
          a_log=a_log,
          dt_bias=dt_bias,
          query_start_loc=q_loc,
          state_indices=state_indices,
          distribution=distribution,
          seq_lens=seq_lens,
          read_offsets=read_offsets,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
          num_spec_tokens=window - 1,
      )
      np.testing.assert_allclose(out, out_ref, rtol=1e-2, atol=1e-2)
      for s in range(num_seqs):
        base = int(state_indices[s])
        np.testing.assert_allclose(
            conv_out[base : base + window],
            conv_ref[base : base + window],
            rtol=1e-2,
            atol=1e-2,
        )
        np.testing.assert_allclose(
            rec_out[base : base + window],
            rec_ref[base : base + window],
            rtol=1e-2,
            atol=1e-2,
        )

  def test_per_seq_boundary_read_after_write(self):
    """PER_SEQ multi-tile sequences preserve initial state and writeback."""
    n_kq, n_v, d_k, d_v, kernel_size = 4, 8, 128, 128, 4
    dim = 2 * n_kq * d_k + n_v * d_v
    # One-tile sequences between two-tile ones put a store at tile p and a
    # load at tile p + 2 on the same slot of the old shared ring.
    lengths = [64, 32, 64, 32, 64, 32]
    num_seqs = len(lengths)
    batch_size = sum(lengths)

    rngs = iter(jax.random.split(jax.random.key(2718), 10))
    qkv = jax.random.normal(next(rngs), (batch_size, dim), dtype=jnp.bfloat16)
    b = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
    a = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
    conv_w = jax.random.normal(
        next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
    )
    conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
    a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
    dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
    init_conv = jax.random.normal(
        next(rngs), (num_seqs, kernel_size - 1, dim), dtype=jnp.float32
    )
    init_rec = jax.random.normal(
        next(rngs), (num_seqs, n_v, d_k, d_v), dtype=jnp.float32
    )

    q_loc = jnp.array([0, *np.cumsum(lengths)], dtype=jnp.int32)
    state_indices = jnp.arange(num_seqs, dtype=jnp.int32)
    distribution = jnp.array([0, num_seqs, num_seqs], dtype=jnp.int32)
    seq_lens = jnp.array(lengths, dtype=jnp.int32) + 10

    (conv_ref, rec_ref), out_ref = gdn_attention_ref(
        qkv=qkv,
        b=b,
        a=a,
        conv_state=init_conv,
        recurrent_state=init_rec,
        conv_weight=conv_w,
        conv_bias=conv_b,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=q_loc,
        state_indices=state_indices,
        distribution=distribution,
        seq_lens=seq_lens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
    )

    for _ in range(3):
      (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
          qkv=qkv,
          b=b,
          a=a,
          states=(init_conv.copy(), init_rec.copy()),
          conv_weight=conv_w,
          conv_bias=conv_b,
          a_log=a_log,
          dt_bias=dt_bias,
          query_start_loc=q_loc,
          state_indices=state_indices,
          distribution=distribution,
          seq_lens=seq_lens,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
          mixed_tile_size=32,
      )
      np.testing.assert_allclose(out, out_ref, rtol=1e-2, atol=1e-2)
      np.testing.assert_allclose(conv_out, conv_ref, rtol=1e-2, atol=1e-2)
      np.testing.assert_allclose(rec_out, rec_ref, rtol=1e-2, atol=1e-2)

  def test_qwen3_5_397b_parallelism_tile_selection(self):
    """Selects optimal (decode_tile, mixed_tile) across Qwen3.5-397B."""
    d_k, d_v, kernel_size = 128, 128, 4
    f32 = jnp.dtype(jnp.float32)
    bf16 = jnp.dtype(jnp.bfloat16)
    # Use the 64 MiB TPU v7x VMEM budget (0.8 default, 0.9 windowed)
    # so the expected tile table is identical across TPU test targets.
    vmem_64m = 64 * 1024 * 1024
    limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
        1, vmem_capacity_bytes=vmem_64m
    )
    limit_w4 = config.GDNConfig.get_vmem_limit_bytes(
        4, vmem_capacity_bytes=vmem_64m
    )

    # (label, n_kq, n_v, batch_size, num_seqs, window_size, dtype, expected)
    cases = [
        # TP8 + DCP=4 (n_kq=2, n_v=8, W=4 for MTP=3): warmup & verify buckets
        ("tp8_dcp4_c16_b4", 2, 8, 4, 16, 4, f32, (2, 4)),
        ("tp8_dcp4_c16_b8", 2, 8, 8, 16, 4, f32, (4, 8)),
        ("tp8_dcp4_c16_b16", 2, 8, 16, 16, 4, f32, (4, 16)),
        ("tp8_dcp4_c16_b32", 2, 8, 32, 16, 4, f32, (4, 32)),
        ("tp8_dcp4_c16_b64", 2, 8, 64, 16, 4, f32, (4, 64)),
        ("tp8_dcp4_c32_b128", 2, 8, 128, 32, 4, f32, (8, 128)),
        ("tp8_dcp4_c64_b256", 2, 8, 256, 64, 4, f32, (8, 128)),
        # TP8 + DCP=1 (n_kq=2, n_v=8, W=1 and W=4) and padded slot table
        ("tp8_dcp1_c8_mtp3_b32", 2, 8, 32, 8, 4, f32, (4, 32)),
        ("tp8_dcp1_c32_b16", 2, 8, 16, 32, 1, f32, (4, 16)),
        ("tp8_dcp1_c64_b64", 2, 8, 64, 64, 1, f32, (8, 64)),
        ("tp8_padded_n512_b64", 2, 8, 64, 512, 1, bf16, (8, 64)),
        # PCP8 + TP1 disagg prefill (n_kq=2, n_v=8, W=1)
        ("pcp8_prefill_b4096", 2, 8, 4096, 16, 1, f32, (4, 128)),
        # DP4 + TP2 + EP8 (n_kq=8, n_v=32, W=1 and W=4)
        ("dp4tp2_c64_b8", 8, 32, 8, 32, 1, f32, (2, 8)),
        ("dp4tp2_c64_b32", 8, 32, 32, 32, 1, f32, (4, 32)),
        ("dp4tp2_c64_b2048", 8, 32, 2048, 32, 1, f32, (4, 128)),
        ("dp4tp2_mtp3_c16_b64_f32", 8, 32, 64, 16, 4, f32, (2, 64)),
        ("dp4tp2_mtp3_c32_b128_f32", 8, 32, 128, 32, 4, f32, (2, 128)),
        ("dp4tp2_mtp3_c32_b128_bf16", 8, 32, 128, 32, 4, bf16, (4, 128)),
        # DP8 + TP1 + EP8 (n_kq=16, n_v=64, W=1 and W=4)
        ("dp8_c128_b8", 16, 64, 8, 16, 1, f32, (1, 8)),
        ("dp8_c128_b16", 16, 64, 16, 16, 1, f32, (2, 16)),
        ("dp8_c256_b32_f32", 16, 64, 32, 32, 1, f32, (2, 32)),
        ("dp8_c256_b32_bf16", 16, 64, 32, 32, 1, bf16, (2, 32)),
        ("dp8_c256_b320_f32", 16, 64, 320, 32, 1, f32, (2, 64)),
        ("dp8_mtp3_c32_b128_f32", 16, 64, 128, 32, 4, f32, (1, 64)),
        ("dp8_mtp3_c32_b128_bf16", 16, 64, 128, 32, 4, bf16, (2, 64)),
    ]
    for label, n_kq, n_v, b, n, w, state_dtype, expected in cases:
      with self.subTest(label=label):
        dim = 2 * n_kq * d_k + n_v * d_v
        got = tiling.get_tile_sizes(
            batch_size=b,
            num_seqs=n,
            padded_batch_size=b,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_state_dim_size=dim,
            act_out_dtype=bf16,
            recurrent_state_dtype=state_dtype,
            num_lanes=128,
            decode_vmem_limit_bytes=limit_w4 if w > 1 else limit_w1,
            mixed_vmem_limit_bytes=limit_w1,
            window_size=w,
        )
        self.assertEqual(got, expected, msg=label)

  def test_qwen3_5_397b_parallelism_execution(self):
    """Executes default-tiled GDN across Qwen3.5-397B head splits and DCP=4."""
    d_k, d_v, kernel_size = 128, 128, 4
    rng = jax.random.key(42)

    for n_kq, n_v, num_seqs, num_spec_tokens, prefill_len, num_decodes in [
        (2, 8, 16, 3, 16, 0),  # TP8 DCP=4 c=16 MTP=3: 16-tok prefill in B=16
        (2, 8, 16, 3, 0, 16),  # TP8 DCP=4 c=16 MTP=3 warmup: 16 decodes, B=16
        (8, 32, 16, 0, 12, 4),  # DP4TP2: 4 decodes + 12-tok prefill in B=16
        (16, 64, 16, 0, 12, 4),  # DP8: 4 decodes + 12-tok prefill in B=16
    ]:
      with self.subTest(
          n_kq=n_kq,
          n_v=n_v,
          num_spec_tokens=num_spec_tokens,
          prefill_len=prefill_len,
          num_decodes=num_decodes,
      ):
        dim = 2 * n_kq * d_k + n_v * d_v
        window = num_spec_tokens + 1
        batch_size = num_decodes + prefill_len
        num_blocks = num_seqs * window + 4
        k1, k2, k3, k4, k5, k6, k7, k8, k9, rng = jax.random.split(rng, 10)
        init_conv = jax.random.normal(
            k8, (num_blocks, kernel_size - 1, dim), dtype=jnp.float32
        )
        init_rec = jax.random.normal(
            k9, (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
        )
        active_seqs = num_decodes + (1 if prefill_len > 0 else 0)
        state_indices = jnp.arange(num_seqs, dtype=jnp.int32) * window
        common_kwargs = dict(
            qkv=jax.random.normal(k1, (batch_size, dim), dtype=jnp.bfloat16),
            b=jax.random.normal(k2, (batch_size, n_v), dtype=jnp.bfloat16),
            a=jax.random.normal(k3, (batch_size, n_v), dtype=jnp.bfloat16),
            conv_weight=jax.random.normal(
                k4, (dim, 1, kernel_size), dtype=jnp.bfloat16
            ),
            conv_bias=jax.random.normal(k5, (dim,), dtype=jnp.bfloat16),
            a_log=jax.random.normal(k6, (n_v,), dtype=jnp.float32),
            dt_bias=jax.random.normal(k7, (n_v,), dtype=jnp.float32),
            query_start_loc=jnp.array(
                list(range(num_decodes + 1))
                + [batch_size] * (num_seqs - num_decodes),
                dtype=jnp.int32,
            ),
            state_indices=state_indices,
            distribution=jnp.array(
                [num_decodes, num_decodes, active_seqs], dtype=jnp.int32
            ),
            seq_lens=jnp.array(
                [10] * num_decodes
                + ([prefill_len + 10] if prefill_len > 0 else [])
                + [0] * (num_seqs - active_seqs),
                dtype=jnp.int32,
            ),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        (conv_ref, rec_ref), out_ref = gdn_attention_ref(
            conv_state=init_conv,
            recurrent_state=init_rec,
            **common_kwargs,
        )
        (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
            states=(init_conv.copy(), init_rec.copy()),
            read_offsets=(
                jnp.zeros((num_seqs,), dtype=jnp.int32)
                if num_spec_tokens > 0
                else None
            ),
            num_spec_tokens=num_spec_tokens,
            **common_kwargs,
        )
        np.testing.assert_allclose(out, out_ref, rtol=2e-2, atol=2e-2)
        for s in range(active_seqs):
          slot = int(state_indices[s])
          np.testing.assert_allclose(
              conv_out[slot], conv_ref[slot], rtol=2e-2, atol=2e-2
          )
          np.testing.assert_allclose(
              rec_out[slot], rec_ref[slot], rtol=3e-2, atol=3e-2
          )

  def test_gdn_vmem_declared_bytes_matches_create_allocs(self):
    """Declared VMEM window bytes match memory_ref.create_allocs to 0 B."""
    num_lanes = pltpu.get_tpu_info().num_lanes
    d_k = d_v = 128
    kernel_size = 4
    dummy_arr_dt: Any = jnp.dtype(jnp.float32)
    dummy_out_dt: Any = jnp.dtype(jnp.bfloat16)
    for n_kq, n_v, tile_sz, is_decode, w_sz, rec_dt in (
        (2, 8, 8, True, 1, jnp.float32),
        (2, 8, 8, True, 4, jnp.float32),
        (8, 32, 4, True, 1, jnp.float32),
        (16, 64, 2, True, 1, jnp.float32),
        (2, 8, 128, False, 1, jnp.float32),
        (8, 32, 64, False, 1, jnp.float32),
        (16, 64, 32, False, 1, jnp.float32),
    ):
      dim = 2 * n_kq * d_k + n_v * d_v
      aligned_dim = tiling.align_to(dim, num_lanes)
      cfg = config.GDNConfig(
          mode=config.GDNMode.BATCHED if is_decode else config.GDNMode.PER_SEQ,
          dtypes=config.Dtypes(
              act_in=jnp.dtype(jnp.float32),
              act_out=jnp.dtype(jnp.bfloat16),
              compute=jnp.dtype(jnp.float32),
              recurrent_state=jnp.dtype(rec_dt),
              conv_state=jnp.dtype(jnp.float32),
          ),
          batch_size=tile_sz,
          dim_size=aligned_dim,
          kernel_size=kernel_size,
          tile_size=tile_sz,
          num_kq_heads=n_kq,
          num_v_heads=n_v,
          kq_head_dim=d_k,
          v_head_dim=d_v,
          num_buffers=2,
          window_size=w_sz,
      )
      dummy_meta = memory_ref.MetadataRef(
          num_tiles=None,
          records=None,
          s_idx_has_initial_state=None,
          s_idx_to_state_indices=None,
          s_idx_to_read_offset=None,
          s_idx_to_read_indices=None,
          s_idx_to_ckpt_indices=None,
          shape=(1, cfg.seq_tile_size),
      )
      allocs = memory_ref.create_allocs(
          metadata_ref=dummy_meta,
          qkv_ref=dummy_arr_dt,
          b_ref=dummy_arr_dt,
          a_ref=dummy_arr_dt,
          out_ref=dummy_out_dt,
          cfg=cfg,
      )
      declared_allocs_bytes = sum(
          int(np.prod(a.window_ref.shape))
          * jnp.dtype(a.window_ref.dtype).itemsize
          for a in allocs
          if a.window_ref is not None
      )
      scratch_shapes = cfg.get_scratch_shape_dict()
      declared_scratch_bytes = sum(
          int(np.prod(s.shape)) * 4
          for s in scratch_shapes.values()
          if s is not None
      )
      weights_bytes = (kernel_size + 1) * aligned_dim * 4 + (
          tiling.align_to(n_v, num_lanes) + tiling.align_to(n_v, num_lanes)
      ) * 4
      total_declared = (
          declared_allocs_bytes + declared_scratch_bytes + weights_bytes
      )

      tile_b = cfg.seq_tile_size
      chunk_sz = cfg.chunk_size
      vmem_declared = tiling.get_vmem_declared_bytes(
          tile_b=tile_b,
          chunk_sz=chunk_sz,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
          act_out_bytes=2,
          rec_state_bytes=jnp.dtype(rec_dt).itemsize,
          num_lanes=num_lanes,
          conv_state_dim_size=aligned_dim,
          is_decode=is_decode,
          window_size=w_sz,
          attention_mode=config.AttentionMode.GDN,
      )
      self.assertEqual(vmem_declared, total_declared)

  def test_vmem_estimate_aligns_chunk_sz_to_num_lanes(self):
    d_k, d_v, num_lanes = 128, 128, 128
    limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
        1, vmem_capacity_bytes=64 * 1024 * 1024
    )
    # KDA does not tile value heads, so 48-head KDA with float32 state crosses
    # the 51.2 MiB limit once [chunk_sz, chunk_sz] scratch pads to num_lanes
    # (52.5 MiB vs. 48.8 MiB unaligned) and steps down from chunk=64 to 32.
    kda_heads = 48
    kda_conv_dim = 2 * kda_heads * d_k + kda_heads * d_v
    est_kda_c64 = tiling.get_vmem_estimate_bytes(
        tile_b=1,
        chunk_sz=64,
        n_kq=kda_heads,
        n_v=kda_heads,
        d_k=d_k,
        d_v=d_v,
        kernel_size=4,
        act_out_bytes=2,
        rec_state_bytes=4,
        num_lanes=num_lanes,
        conv_state_dim_size=kda_conv_dim,
        attention_mode=config.AttentionMode.KDA,
        is_2d_bf16=True,
    )
    self.assertGreater(est_kda_c64, limit_w1)
    tile_kda = tiling.calculate_mixed_tile_size(
        seq_len=64,
        n_kq=kda_heads,
        n_v=kda_heads,
        d_k=d_k,
        d_v=d_v,
        conv_state_dim_size=kda_conv_dim,
        act_out_dtype=jnp.dtype(jnp.bfloat16),
        recurrent_state_dtype=jnp.dtype(jnp.float32),
        num_lanes=num_lanes,
        vmem_capacity_limit_bytes=limit_w1,
        attention_mode=config.AttentionMode.KDA,
        is_2d_bf16=True,
    )
    self.assertEqual(tile_kda, 32)

    # 2D GDN prefill tiles value heads in 32-head groups for both float32 and
    # 2D bfloat16 inputs, so 64-head float32-state shapes keep chunk=64 on
    # 64 MiB VMEM instead of dropping to chunk=32.
    n_kq, n_v = 16, 64
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    for act_dtype, rec_dtype, is_2d_bf16 in (
        (jnp.float32, jnp.float32, False),
        (jnp.bfloat16, jnp.bfloat16, False),
        (jnp.bfloat16, jnp.float32, True),
    ):
      with self.subTest(
          act_dtype=act_dtype, rec_dtype=rec_dtype, is_2d_bf16=is_2d_bf16
      ):
        tile = tiling.calculate_mixed_tile_size(
            seq_len=4096,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            conv_state_dim_size=conv_dim,
            act_out_dtype=jnp.dtype(act_dtype),
            recurrent_state_dtype=jnp.dtype(rec_dtype),
            num_lanes=num_lanes,
            vmem_capacity_limit_bytes=limit_w1,
            is_2d_bf16=is_2d_bf16,
        )
        self.assertEqual(tile, 64)

    self.assertTrue(
        tiling.uses_2d_prefill_conv(
            is_decode=False,
            window_size=1,
            chunk_sz=8,
            d_k=d_k,
            d_v=d_v,
            is_2d_bf16=False,
            num_sublanes=8,
            num_lanes=num_lanes,
        )
    )
    self.assertFalse(
        tiling.uses_2d_prefill_conv(
            is_decode=False,
            window_size=1,
            chunk_sz=8,
            d_k=d_k,
            d_v=d_v,
            is_2d_bf16=True,
            num_sublanes=8,
            num_lanes=num_lanes,
        )
    )
    self.assertEqual(
        tiling.get_head_tile_size(
            n_kq=1, n_v=64, act_out_bytes=2, num_sublanes=8
        ),
        64,
    )
    self.assertEqual(
        tiling.get_head_tile_size(
            n_kq=12, n_v=48, act_out_bytes=2, num_sublanes=8
        ),
        48,
    )

  def test_mixed_tile_size_power_of_two_and_max_cap(self):
    """Verifies power-of-two triangular_block_size and max_mixed_tile_size."""
    d_k = d_v = 128
    vmem_64m = 64 * 1024 * 1024
    limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
        1, vmem_capacity_bytes=vmem_64m
    )
    for n_v, expected_b in (
        (8, 16),
        (16, 8),
        (24, 4),
        (32, 4),
        (40, 2),
        (64, 2),
    ):
      cfg = config.GDNConfig(
          mode=config.GDNMode.PER_SEQ,
          dtypes=config.Dtypes(
              act_in=jnp.dtype(jnp.float32),
              act_out=jnp.dtype(jnp.bfloat16),
              compute=jnp.dtype(jnp.float32),
              recurrent_state=jnp.dtype(jnp.float32),
              conv_state=jnp.dtype(jnp.float32),
          ),
          batch_size=64,
          dim_size=2048,
          kernel_size=4,
          tile_size=64,
          num_kq_heads=8,
          num_v_heads=n_v,
          kq_head_dim=d_k,
          v_head_dim=d_v,
      )
      self.assertEqual(cfg.triangular_block_size, expected_b)
      self.assertEqual(64 % cfg.triangular_block_size, 0)

    _, capped = tiling.get_tile_sizes(
        batch_size=2048,
        num_seqs=16,
        padded_batch_size=2048,
        n_kq=2,
        n_v=8,
        d_k=d_k,
        d_v=d_v,
        kernel_size=4,
        conv_state_dim_size=2 * 2 * d_k + 8 * d_v,
        act_out_dtype=jnp.dtype(jnp.bfloat16),
        recurrent_state_dtype=jnp.dtype(jnp.float32),
        num_lanes=128,
        decode_vmem_limit_bytes=limit_w1,
        mixed_vmem_limit_bytes=limit_w1,
        max_mixed_tile_size=64,
    )
    self.assertEqual(capped, 64)
    with self.assertRaisesRegex(ValueError, "power of 2"):
      tiling.get_tile_sizes(
          batch_size=2048,
          num_seqs=16,
          padded_batch_size=2048,
          n_kq=2,
          n_v=8,
          d_k=d_k,
          d_v=d_v,
          kernel_size=4,
          conv_state_dim_size=2 * 2 * d_k + 8 * d_v,
          act_out_dtype=jnp.dtype(jnp.bfloat16),
          recurrent_state_dtype=jnp.dtype(jnp.float32),
          num_lanes=128,
          decode_vmem_limit_bytes=limit_w1,
          mixed_vmem_limit_bytes=limit_w1,
          mixed_tile_size=48,
      )

  def test_mixed_tile_target_caps_fragmented_mixed_steps(self):
    """Caps C at 64 on fragmented multi-sequence mixed batches."""
    # Exact 255 / 256 and active_num_seqs * window_size boundaries.
    target_cases = [
        ("threshold_255_caps", 270, 16, 1, 64),
        ("threshold_256_uncapped", 271, 16, 1, 128),
        ("decode_exact_w1", 16, 16, 1, 128),
        ("decode_plus_one_w1", 17, 16, 1, 64),
        ("verify_exact_w4", 64, 16, 4, 128),
        ("verify_plus_one_w4", 65, 16, 4, 64),
        ("ragged_b248_n16", 248, 16, 1, 64),
        ("mixed_b512_n280", 512, 280, 1, 64),
        ("verify_w4_b384_n64", 384, 64, 4, 64),
        ("verify_w4_b1024_n64", 1024, 64, 4, 128),
        ("mixed_b1024_n64", 1024, 64, 1, 128),
        ("mixed_b1024_n329", 1024, 329, 1, 128),
        ("mixed_b2048_n32", 2048, 32, 1, 128),
        ("lone_b256_n8_caps", 256, 8, 1, 64),
        ("lone_b384_n8_uncapped", 384, 8, 1, 128),
        ("lone_b768_n8_uncapped", 768, 8, 1, 128),
        ("single_b128", 128, 1, 1, 128),
        ("single_b256", 256, 1, 1, 128),
        ("single_b1024", 1024, 1, 1, 128),
        ("decode_b64_n64", 64, 64, 1, 128),
        ("verify_w4_b256_n64", 256, 64, 4, 128),
    ]
    for label, b, n, w, expected in target_cases:
      with self.subTest(label=label):
        self.assertEqual(tiling.mixed_tile_target(b, n, w), expected, msg=label)

    d_k, d_v, kernel_size = 128, 128, 4
    bf16 = jnp.dtype(jnp.bfloat16)
    f32 = jnp.dtype(jnp.float32)
    vmem_64m = 64 * 1024 * 1024
    limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
        1, vmem_capacity_bytes=vmem_64m
    )
    limit_w4 = config.GDNConfig.get_vmem_limit_bytes(
        4, vmem_capacity_bytes=vmem_64m
    )
    tpu7_mixed_limit = config.GDNConfig.get_vmem_limit_bytes(
        vmem_capacity_bytes=vmem_64m
    )

    # (label, n_kq, n_v, b, n, w, state_dtype, expected_mixed)
    cases = [
        ("tpu7_tp8_ragged_b248_n16", 2, 8, 248, 16, 1, bf16, 64),
        ("tpu7_tp8_mixed_b512_n280", 2, 8, 512, 280, 1, bf16, 64),
        ("tpu7_tp8_mixed_b1024_n64", 2, 8, 1024, 64, 1, bf16, 128),
        ("tpu7_tp8_single_b1024_n1", 2, 8, 1024, 1, 1, bf16, 128),
        ("tpu7_q38_tp4_mixed_b1024_n189", 4, 32, 1024, 189, 1, f32, 128),
        ("tpu7_q38_tp8_mixed_b1024_n329", 2, 16, 1024, 329, 1, f32, 128),
        ("tpu7_tp8_verify_w4_b384_n64", 2, 8, 384, 64, 4, bf16, 64),
        ("tpu7_q38_tp4_verify_w4_b384_n64", 4, 32, 384, 64, 4, f32, 64),
        ("tpu7_q38_tp4_verify_w4_b1024_n64", 4, 32, 1024, 64, 4, f32, 128),
        ("tpu7_q38_tp2_vmem_cap_b8192_n1", 8, 64, 8192, 1, 1, f32, 64),
    ]
    for label, n_kq, n_v, b, n, w, state_dtype, expected_mixed in cases:
      with self.subTest(label=label):
        _, got_mixed = tiling.get_tile_sizes(
            batch_size=b,
            num_seqs=n,
            padded_batch_size=b,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_state_dim_size=2 * n_kq * d_k + n_v * d_v,
            act_out_dtype=bf16,
            recurrent_state_dtype=state_dtype,
            num_lanes=128,
            decode_vmem_limit_bytes=limit_w4 if w > 1 else limit_w1,
            mixed_vmem_limit_bytes=tpu7_mixed_limit,
            window_size=w,
        )
        self.assertEqual(got_mixed, expected_mixed, msg=label)

    _, explicit_mixed = tiling.get_tile_sizes(
        batch_size=248,
        num_seqs=16,
        padded_batch_size=248,
        n_kq=2,
        n_v=8,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        conv_state_dim_size=2 * 2 * d_k + 8 * d_v,
        act_out_dtype=bf16,
        recurrent_state_dtype=f32,
        num_lanes=128,
        decode_vmem_limit_bytes=limit_w1,
        mixed_vmem_limit_bytes=tpu7_mixed_limit,
        window_size=1,
        mixed_tile_size=128,
    )
    self.assertEqual(explicit_mixed, 128)

    # 384 - 63 * 4 = 132 < 256, so GDN would cap to 64; KDA must stay uncapped.
    _, kda_mixed = tiling.get_tile_sizes(
        batch_size=384,
        num_seqs=64,
        padded_batch_size=384,
        n_kq=12,
        n_v=12,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        conv_state_dim_size=2 * 12 * d_k + 12 * d_v,
        act_out_dtype=bf16,
        recurrent_state_dtype=f32,
        num_lanes=128,
        decode_vmem_limit_bytes=limit_w4,
        mixed_vmem_limit_bytes=tpu7_mixed_limit,
        window_size=4,
        attention_mode=config.AttentionMode.KDA,
    )
    self.assertEqual(kda_mixed, 128)


# ----------------------------------------------------------------------------
# Host-side unified-pool state layout helpers and seam tests (ported from
# vllm-torchtpu PR #1620: gdn_pool_state_utils.py, test_gdn_pool_state_utils.py,
# and test_v3_pool_state_seam.py).
# ----------------------------------------------------------------------------

_GRANULE = 512
_WORDS_PER_GRANULE = _GRANULE // 4

_SEAM_N_KQ, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V = 2, 8, 128, 128
_SEAM_KERNEL_SIZE = 4
_SEAM_DIM = _SEAM_N_KQ * _SEAM_D_K * 2 + _SEAM_N_V * _SEAM_D_V  # 1536
_SEAM_SPLIT, _SEAM_KBS, _SEAM_LANES = 3, 256, 256
_SEAM_PAYLOAD = (1, 2)
_SEAM_TOK_BYTES = 2 * _SEAM_LANES * 2  # bf16 pool
_SEAM_CONV_GRANULES = (_SEAM_KERNEL_SIZE - 1) * _SEAM_DIM * 4 // _GRANULE  # 36
_SEAM_CONV_END_TOK = _SEAM_CONV_GRANULES * _GRANULE // _SEAM_TOK_BYTES  # 18
_SEAM_NUM_MGR = 5  # null block + 4 slots
_SEAM_STATE_SHAPES = dict(
    recurrent_shape=(_SEAM_N_V, _SEAM_D_K, _SEAM_D_V),
    conv_shape=(_SEAM_KERNEL_SIZE - 1, _SEAM_DIM),
)


def _on_cpu(fn, *args):
  """Run a pure bit-shuffle on CPU, then hand the result back to the TPU.

  TPU canonicalises NaN payloads whenever float bytes pass through a vector
  register, so bitcasting or transposing a bf16/fp8 pool on device silently
  rewrites about a percent of its words -- measured on v7/jax 0.10.2: 71 of
  4096 uint32 words through bfloat16, 77 through float8_e4m3fn, 0 through
  int8. The kernel never meets this, because its granule DMA moves the pool
  as uint32 and no float register ever sees it; a host-side harness that
  builds or reads the pool *through the pool's own dtype* does. CPU bitcasts
  are exact, so the byte layout these tests assert on is the real one.

  Args:
    fn: Pure bit-shuffle function to execute on CPU.
    *args: Arguments to pass to `fn`.

  Returns:
    Result of `fn(*args)` placed back on the default TPU device.
  """
  cpu = jax.devices("cpu")[0]
  with jax.default_device(cpu):
    out = jax.jit(fn)(*jax.device_put(args, cpu))
  return jax.device_put(out, jax.devices()[0])


def _state_words(pool, split):
  """The pool the way the kernel addresses it: one uint32 row per state.

  A ref's `bitcast(uint32)` packs along the *second-minor* (sublane) axis,
  which for a pool row `(..., packing, lanes)` means one word per lane, not
  one word per adjacent pair. Moving that axis minormost first is what makes
  the host view agree with the kernel's granule stream.

  Args:
    pool: Unified state pool tensor.
    split: Number of kernel blocks per manager block.

  Returns:
    A 2D uint32 view with one row per manager state block.
  """
  words = jnp.moveaxis(pool, -2, -1).view(jnp.uint32)
  return words.reshape(pool.shape[0] // split, -1)


def _words_to_pool(words, pool):
  """Inverse of `_state_words`, back to `pool`'s shape and dtype."""
  moved = words.reshape(*pool.shape[:-2], pool.shape[-1], 1).view(pool.dtype)
  return jnp.moveaxis(moved, -2, -1).reshape(pool.shape)


def _put_words(words, idx, granule0, payload):
  """Drop `payload`'s raw bytes at a granule offset of each named state."""
  body = payload.reshape(idx.shape[0], -1).view(jnp.uint32)
  start = granule0 * _WORDS_PER_GRANULE
  return words.at[idx, start : start + body.shape[1]].set(body)


def _take_words(words, idx, granule0, shape, dtype):
  """Read `shape`-shaped `dtype` values at a granule offset of each state."""
  nwords = math.prod(shape) * jnp.dtype(dtype).itemsize // 4
  start = granule0 * _WORDS_PER_GRANULE
  return (
      words[idx, start : start + nwords]
      .view(dtype)
      .reshape(idx.shape[0], *shape)
  )


def _pack_bf16_rows(values):
  """Packs bf16 [..., D_K, D_V] -> uint32 [..., D_K // 2, D_V]."""
  pairs = values.astype(jnp.bfloat16).reshape(
      *values.shape[:-2], values.shape[-2] // 2, 2, values.shape[-1]
  )
  return jax.lax.bitcast_convert_type(jnp.moveaxis(pairs, -2, -1), jnp.uint32)


def _unpack_bf16_rows(words):
  """Inverse of `_pack_bf16_rows`."""
  pairs = jax.lax.bitcast_convert_type(words, jnp.bfloat16)
  rows = jnp.moveaxis(pairs, -1, -2)
  return rows.reshape(*words.shape[:-2], words.shape[-2] * 2, words.shape[-1])


def _recurrent_granules(recurrent_shape, recurrent_dtype=jnp.float32) -> int:
  """Granules taken by one recurrent state, i.e. where the conv state starts."""
  nbytes = math.prod(recurrent_shape) * jnp.dtype(recurrent_dtype).itemsize
  assert nbytes % _GRANULE == 0, (recurrent_shape, recurrent_dtype)
  return nbytes // _GRANULE


def _recurrent_words(recurrent, recurrent_dtype):
  if jnp.dtype(recurrent_dtype) == jnp.bfloat16:
    return _pack_bf16_rows(recurrent)
  assert jnp.dtype(recurrent_dtype) == jnp.float32, recurrent_dtype
  return jnp.asarray(recurrent, jnp.float32).view(jnp.uint32)


def _write_pool_states(
    pool, ssm, conv, idx, *, split, recurrent_dtype=jnp.float32
):
  """Place recurrent and conv states of the states named by `idx`."""

  def build(pool, ssm, conv, idx):
    words = _state_words(pool, split)
    words = _put_words(words, idx, 0, _recurrent_words(ssm, recurrent_dtype))
    words = _put_words(
        words,
        idx,
        _recurrent_granules(ssm.shape[1:], recurrent_dtype),
        jnp.asarray(conv, jnp.float32),
    )
    return _words_to_pool(words, pool)

  return _on_cpu(build, pool, ssm, conv, idx)


def _read_pool_states(
    pool,
    idx,
    *,
    split,
    recurrent_shape,
    conv_shape,
    recurrent_dtype=jnp.float32,
):
  """Read back `(ssm, conv)` of the states named by `idx`."""

  def take(pool, idx):
    words = _state_words(pool, split)
    if jnp.dtype(recurrent_dtype) == jnp.bfloat16:
      num_v_heads, d_k, d_v = recurrent_shape
      packed = _take_words(
          words, idx, 0, (num_v_heads, d_k // 2, d_v), jnp.uint32
      )
      ssm = _unpack_bf16_rows(packed)
    else:
      ssm = _take_words(words, idx, 0, recurrent_shape, recurrent_dtype)
    conv = _take_words(
        words,
        idx,
        _recurrent_granules(recurrent_shape, recurrent_dtype),
        conv_shape,
        jnp.float32,
    )
    return ssm, conv

  return _on_cpu(take, pool, idx)


def _garbage_pool(seed, num_mgr: int = _SEAM_NUM_MGR):
  rng = np.random.default_rng(seed)
  shape = (num_mgr * _SEAM_SPLIT, _SEAM_KBS) + _SEAM_PAYLOAD + (_SEAM_LANES,)
  return jnp.asarray(rng.standard_normal(shape), dtype=jnp.bfloat16)


def _write_states(
    pool, ssm, conv, idx, split=_SEAM_SPLIT, ssm_dtype=jnp.float32
):
  return _write_pool_states(
      pool, ssm, conv, idx, split=split, recurrent_dtype=ssm_dtype
  )


def _read_states(pool, idx, split=_SEAM_SPLIT, ssm_dtype=jnp.float32):
  return _read_pool_states(
      pool, idx, split=split, recurrent_dtype=ssm_dtype, **_SEAM_STATE_SHAPES
  )


_write_states_bf16 = functools.partial(_write_states, ssm_dtype=jnp.bfloat16)
_read_states_bf16 = functools.partial(_read_states, ssm_dtype=jnp.bfloat16)


def _rand_inputs(seed, num_tokens):
  rngs = iter(jax.random.split(jax.random.key(seed), 8))
  return dict(
      qkv=jax.random.normal(next(rngs), (num_tokens, _SEAM_DIM)),
      b=jax.random.normal(next(rngs), (num_tokens, _SEAM_N_V)),
      a=jax.random.normal(next(rngs), (num_tokens, _SEAM_N_V)),
      conv_weight=jax.random.normal(
          next(rngs), (_SEAM_DIM, 1, _SEAM_KERNEL_SIZE)
      ),
      conv_bias=jax.random.normal(next(rngs), (_SEAM_DIM,)),
      a_log=jax.random.normal(next(rngs), (_SEAM_N_V,)),
      dt_bias=jax.random.normal(next(rngs), (_SEAM_N_V,)),
      n_kq=_SEAM_N_KQ,
      n_v=_SEAM_N_V,
      d_k=_SEAM_D_K,
      d_v=_SEAM_D_V,
      kernel_size=_SEAM_KERNEL_SIZE,
  )


def _run_roundtrip(pool, idx, kwargs):
  """The pre-seam pooled path (gather -> tuple kernel -> scatter)."""
  ssm, conv = _read_states(pool, idx)
  identity = jnp.arange(idx.shape[0], dtype=jnp.int32)
  (new_conv, new_ssm), out = wrapper.fused_conv1d_gdn(
      states=(conv, ssm), state_indices=identity, **kwargs
  )
  return _write_states(pool, new_ssm, new_conv, idx), out


def _merge(pool, split=_SEAM_SPLIT):
  """Kernel blocks -> manager blocks, as the pooled caller does."""
  return pool.reshape(
      pool.shape[0] // split, split * pool.shape[1], *pool.shape[2:]
  )


def _split(pool, shape):
  return pool.reshape(shape)


def _run_seam(pool, idx, kwargs, split=_SEAM_SPLIT):
  out_pool, out = wrapper.fused_conv1d_gdn(
      states=_merge(pool, split),
      state_indices=idx,
      conv_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      recurrent_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
      **kwargs,
  )
  return _split(out_pool, pool.shape), out


def _bits(x):
  return np.asarray(jax.lax.bitcast_convert_type(x, jnp.int16))


class GdnPoolStateUtilsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    try:
      if not pltpu.get_tpu_info().generation >= 6:
        self.skipTest("Pallas TPU kernel requires TPU v6 or newer.")
    except Exception:  # pylint: disable=broad-except
      self.skipTest("Failed to get TPU info.")

  @parameterized.product(
      num_v_heads=[1, 4, 8],
      recurrent_dtype=[jnp.float32, jnp.bfloat16],
  )
  def test_conv_offset_matches_kernel_config(
      self, num_v_heads, recurrent_dtype
  ):
    """The helper must place conv where the kernel reads it."""
    cfg = config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            act_in=jnp.bfloat16.dtype,
            act_out=jnp.bfloat16.dtype,
            compute=jnp.float32.dtype,
            recurrent_state=jnp.dtype(recurrent_dtype),
            conv_state=jnp.float32.dtype,
        ),
        batch_size=1,
        dim_size=(2 + num_v_heads) * 128,
        kernel_size=4,
        tile_size=64,
        num_kq_heads=1,
        num_v_heads=num_v_heads,
        kq_head_dim=128,
        v_head_dim=128,
        is_shared=True,
    )

    self.assertEqual(cfg.recurrent_hbm_offset, 0)
    self.assertEqual(
        cfg.conv_hbm_offset,
        _recurrent_granules((num_v_heads, 128, 128), recurrent_dtype),
    )

  @parameterized.product(
      pool_dtype=[jnp.float8_e4m3fn, jnp.bfloat16],
      recurrent_dtype=[jnp.float32, jnp.bfloat16],
  )
  def test_write_read_roundtrip_leaves_other_states(
      self, pool_dtype, recurrent_dtype
  ):
    split, block_tokens, lanes = 2, 256, 128
    packing = 4 // jnp.dtype(pool_dtype).itemsize
    num_states, num_v_heads, conv_shape = 4, 2, (3, 512)
    pool_shape = (num_states * split, block_tokens, 1, packing, lanes)
    rng = np.random.default_rng(0)
    pool_bytes = rng.integers(
        0,
        256,
        size=(*pool_shape[:-1], lanes * jnp.dtype(pool_dtype).itemsize),
        dtype=np.uint8,
    )
    pool = (
        np.asarray(pool_bytes).view(jnp.dtype(pool_dtype)).reshape(pool_shape)
    )
    idx = jnp.asarray([2, 1], dtype=jnp.int32)
    keys = jax.random.split(jax.random.key(0), 2)
    ssm = jax.random.normal(keys[0], (2, num_v_heads, 128, 128)).astype(
        recurrent_dtype
    )
    conv = jax.random.normal(keys[1], (2, *conv_shape), dtype=jnp.float32)

    new_pool = _write_pool_states(
        pool, ssm, conv, idx, split=split, recurrent_dtype=recurrent_dtype
    )
    got_ssm, got_conv = _read_pool_states(
        new_pool,
        idx,
        split=split,
        recurrent_shape=(num_v_heads, 128, 128),
        conv_shape=conv_shape,
        recurrent_dtype=recurrent_dtype,
    )

    np.testing.assert_array_equal(np.asarray(got_ssm), np.asarray(ssm))
    np.testing.assert_array_equal(np.asarray(got_conv), np.asarray(conv))
    new_bytes = np.asarray(jax.device_get(new_pool)).view(np.uint8)
    old_bytes = pool.view(np.uint8)
    for state in (0, 3):
      rows = slice(state * split, (state + 1) * split)
      np.testing.assert_array_equal(new_bytes[rows], old_bytes[rows])


class GdnSeamMatchesRoundTripTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    try:
      if not pltpu.get_tpu_info().generation >= 6:
        self.skipTest("Pallas TPU kernel requires TPU v6 or newer.")
    except Exception:  # pylint: disable=broad-except
      self.skipTest("Failed to get TPU info.")

  def _compare(self, pool, idx, kwargs):
    pool_rt, out_rt = _run_roundtrip(jnp.copy(pool), idx, kwargs)
    pool_seam, out_seam = _run_seam(jnp.copy(pool), idx, kwargs)

    tol = dict(rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(np.asarray(out_seam), np.asarray(out_rt), **tol)
    ssm_rt, conv_rt = _read_states(pool_rt, idx)
    ssm_seam, conv_seam = _read_states(pool_seam, idx)
    np.testing.assert_allclose(np.asarray(ssm_seam), np.asarray(ssm_rt), **tol)
    np.testing.assert_allclose(
        np.asarray(conv_seam, dtype=np.float32),
        np.asarray(conv_rt, dtype=np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    touched = set()
    for mgr in np.asarray(idx):
      touched.update(
          range(int(mgr) * _SEAM_SPLIT, int(mgr) * _SEAM_SPLIT + _SEAM_SPLIT)
      )
    for kb in range(pool_seam.shape[0]):
      if kb not in touched:
        self.assertTrue(
            bool(
                jnp.array_equal(
                    pool_seam[kb].view(jnp.int16), pool_rt[kb].view(jnp.int16)
                )
            ),
            msg=f"kb={kb}",
        )

  def test_decode_continuation(self):
    n = 4
    idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    keys = iter(jax.random.split(jax.random.key(10), 2))
    pool = _write_states(
        _garbage_pool(0),
        jax.random.normal(next(keys), (n, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V)),
        jax.random.normal(
            next(keys), (n, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM)
        ).astype(jnp.bfloat16),
        idx,
    )
    kwargs = _rand_inputs(1, n) | dict(
        query_start_loc=jnp.arange(n + 1),
        distribution=jnp.array([n, n, n], dtype=jnp.int32),
        seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
    )
    self._compare(pool, idx, kwargs)

  def test_per_ckpt_read_selects_the_named_block(self):
    """Rollback must resume from `ckpt_indices[s, read_offsets[s]]`."""
    n, num_spec = 2, 3
    window = num_spec + 1
    ckpt_blocks = jnp.asarray(
        np.array([[1, 3, 5, 7], [8, 6, 4, 2]], dtype=np.int32)
    )
    num_mgr = 9
    keys = iter(jax.random.split(jax.random.key(77), 2 * window))
    states = []
    pool = _garbage_pool(11, num_mgr)
    for t in range(window):
      ssm_t = jax.random.normal(
          next(keys), (n, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V)
      )
      conv_t = jax.random.normal(
          next(keys), (n, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM)
      ).astype(jnp.bfloat16)
      states.append((ssm_t, conv_t))
      pool = _write_states(pool, ssm_t, conv_t, ckpt_blocks[:, t])

    kwargs = _rand_inputs(12, n) | dict(
        query_start_loc=jnp.arange(n + 1),
        distribution=jnp.array([n, n, n], dtype=jnp.int32),
        seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
    )

    def _run(src, read_ckpt):
      return wrapper.fused_conv1d_gdn(
          states=_merge(jnp.copy(src)),
          state_indices=jnp.zeros((n,), dtype=jnp.int32),
          conv_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          recurrent_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          read_offsets=jnp.full((n,), read_ckpt, dtype=jnp.int32),
          ckpt_indices=ckpt_blocks,
          num_spec_tokens=num_spec,
          **kwargs,
      )[1]

    for r in range(window):
      ssm_r, conv_r = states[r]
      at_col0 = _write_states(
          _garbage_pool(11, num_mgr), ssm_r, conv_r, ckpt_blocks[:, 0]
      )
      np.testing.assert_allclose(
          np.asarray(_run(pool, r)),
          np.asarray(_run(at_col0, 0)),
          rtol=1e-6,
          atol=1e-6,
          err_msg=f"checkpoint {r}",
      )

  def test_per_ckpt_writes_only_touch_named_blocks(self):
    """Checkpoint `t` writes to `ckpt_indices[:, t]`; nothing else changes."""
    n, num_spec = 2, 3
    window = num_spec + 1
    ckpt_blocks = np.array([[1, 3, 5, 7], [8, 6, 4, 2]], dtype=np.int32)
    num_mgr = 9
    pool = _garbage_pool(13, num_mgr)
    kwargs = _rand_inputs(14, n * window) | dict(
        query_start_loc=jnp.arange(0, n * window + 1, window),
        distribution=jnp.array([n, n, n], dtype=jnp.int32),
        seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
    )
    before = np.asarray(pool.view(jnp.int16))
    out_pool, _ = wrapper.fused_conv1d_gdn(
        states=_merge(jnp.copy(pool)),
        state_indices=jnp.zeros((n,), dtype=jnp.int32),
        conv_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        recurrent_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        read_offsets=jnp.zeros((n,), dtype=jnp.int32),
        ckpt_indices=jnp.asarray(ckpt_blocks),
        num_spec_tokens=num_spec,
        **kwargs,
    )
    out_pool = _split(out_pool, pool.shape)

    named = set(int(m) for m in ckpt_blocks.reshape(-1))
    touched_kb = set()
    for m in named:
      touched_kb.update(range(m * _SEAM_SPLIT, m * _SEAM_SPLIT + _SEAM_SPLIT))
    after = np.asarray(out_pool.view(jnp.int16))
    changed = {
        kb
        for kb in range(after.shape[0])
        if not np.array_equal(after[kb], before[kb])
    }
    self.assertTrue(changed, "the run wrote no state at all")
    self.assertLessEqual(changed, touched_kb, msg=sorted(changed - touched_kb))

  def test_fresh_prefill_on_garbage_pool(self):
    idx = jnp.array([2, 4], dtype=jnp.int32)
    kwargs = _rand_inputs(2, 128) | dict(
        query_start_loc=jnp.array([0, 64, 128]),
        distribution=jnp.array([0, 2, 2], dtype=jnp.int32),
        seq_lens=jnp.array([64, 64], dtype=jnp.int32),
    )
    self._compare(_garbage_pool(3), idx, kwargs)

  def test_chunked_prefill_continuation(self):
    idx = jnp.array([1, 3], dtype=jnp.int32)
    keys = iter(jax.random.split(jax.random.key(11), 2))
    pool = _write_states(
        _garbage_pool(4),
        jax.random.normal(next(keys), (2, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V)),
        jax.random.normal(
            next(keys), (2, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM)
        ).astype(jnp.bfloat16),
        idx,
    )
    kwargs = _rand_inputs(5, 112) | dict(
        query_start_loc=jnp.array([0, 64, 112]),
        distribution=jnp.array([0, 2, 2], dtype=jnp.int32),
        seq_lens=jnp.array([96, 80], dtype=jnp.int32),
    )
    self._compare(pool, idx, kwargs)

  def test_mixed_decode_and_prefill(self):
    idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    keys = iter(jax.random.split(jax.random.key(12), 2))
    decode_idx = idx[:2]
    pool = _write_states(
        _garbage_pool(6),
        jax.random.normal(next(keys), (2, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V)),
        jax.random.normal(
            next(keys), (2, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM)
        ).astype(jnp.bfloat16),
        decode_idx,
    )
    kwargs = _rand_inputs(7, 130) | dict(
        query_start_loc=jnp.array([0, 1, 2, 66, 130]),
        distribution=jnp.array([2, 4, 4], dtype=jnp.int32),
        seq_lens=jnp.array([7, 9, 64, 64], dtype=jnp.int32),
    )
    self._compare(pool, idx, kwargs)


class GdnSeamSkipsInvalidSlotsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    try:
      if not pltpu.get_tpu_info().generation >= 6:
        self.skipTest("Pallas TPU kernel requires TPU v6 or newer.")
    except Exception:  # pylint: disable=broad-except
      self.skipTest("Failed to get TPU info.")

  def test_padded_slots_and_null_block_untouched(self):
    idx = jnp.array([2, 4, 0, 0], dtype=jnp.int32)
    keys = iter(jax.random.split(jax.random.key(13), 2))
    pool = _write_states(
        _garbage_pool(8),
        jax.random.normal(next(keys), (2, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V)),
        jax.random.normal(
            next(keys), (2, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM)
        ).astype(jnp.bfloat16),
        idx[:2],
    )
    before = jnp.copy(pool)
    kwargs = _rand_inputs(9, 2) | dict(
        query_start_loc=jnp.array([0, 1, 2, 2, 2]),
        distribution=jnp.array([2, 2, 2], dtype=jnp.int32),
        seq_lens=jnp.array([5, 5, 0, 0], dtype=jnp.int32),
    )
    after, _ = _run_seam(pool, idx, kwargs)

    def b16(x):
      return x.view(jnp.int16)

    for kb in (0, 1, 2, 3, 4, 5, 9, 10, 11):
      self.assertTrue(
          bool(jnp.array_equal(b16(after[kb]), b16(before[kb]))), msg=f"kb={kb}"
      )
    for mgr in (2, 4):
      self.assertFalse(
          bool(
              jnp.array_equal(
                  b16(after[mgr * _SEAM_SPLIT]), b16(before[mgr * _SEAM_SPLIT])
              )
          ),
          msg=f"mgr={mgr}",
      )
      conv_kb = mgr * _SEAM_SPLIT + 2
      self.assertTrue(
          bool(
              jnp.array_equal(
                  b16(after[conv_kb, _SEAM_CONV_END_TOK:]),
                  b16(before[conv_kb, _SEAM_CONV_END_TOK:]),
              )
          ),
          msg=f"mgr={mgr}",
      )


class GdnPooledSpecWindowsTest(parameterized.TestCase):
  """Speculative verify windows on the pooled path."""

  NUM_SPEC = 1
  WINDOW = NUM_SPEC + 1
  N = 3

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    try:
      if not pltpu.get_tpu_info().generation >= 6:
        self.skipTest("Pallas TPU kernel requires TPU v6 or newer.")
    except Exception:  # pylint: disable=broad-except
      self.skipTest("Failed to get TPU info.")

  def _pool(self, split):
    if split > 1:
      prefix = (_SEAM_NUM_MGR * self.WINDOW * split, _SEAM_KBS)
    else:
      prefix = (_SEAM_NUM_MGR * self.WINDOW, 1280)
    shape = prefix + _SEAM_PAYLOAD + (_SEAM_LANES,)
    rng = np.random.default_rng(20)
    return jnp.asarray(rng.standard_normal(shape), dtype=jnp.bfloat16)

  def _steps(self):
    n = self.N
    return [
        dict(
            num_tokens=5,
            query_start_loc=jnp.array([0, 2, 3, 5]),
            distribution=jnp.array([n, n, n], dtype=jnp.int32),
            seq_lens=jnp.array([10, 7, 9], dtype=jnp.int32),
            read_offsets=jnp.zeros((n,), dtype=jnp.int32),
        ),
        dict(
            num_tokens=5,
            query_start_loc=jnp.array([0, 2, 4, 5]),
            distribution=jnp.array([n, n, n], dtype=jnp.int32),
            seq_lens=jnp.array([12, 9, 10], dtype=jnp.int32),
            read_offsets=jnp.array([1, 0, 1], dtype=jnp.int32),
        ),
        dict(
            num_tokens=6,
            query_start_loc=jnp.array([0, 1, 6, 6]),
            distribution=jnp.array([1, 1, n], dtype=jnp.int32),
            seq_lens=jnp.array([14, 14, 0], dtype=jnp.int32),
            read_offsets=jnp.array([0, 1, 0], dtype=jnp.int32),
        ),
    ]

  @parameterized.named_parameters(
      dict(testcase_name="kernel_grained", split=6),
      dict(testcase_name="manager", split=1),
  )
  def test_pooled_spec_matches_dense(self, split):
    n, window = self.N, self.WINDOW
    pool = self._pool(split)
    pool_idx = jnp.array([4, 1, 3], dtype=jnp.int32)
    ckpt_indices = jnp.array([[4, 7], [1, 9], [3, 5]], dtype=jnp.int32)

    keys = iter(jax.random.split(jax.random.key(21), 2))
    ssm0 = jax.random.normal(next(keys), (n, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V))
    conv0 = jax.random.normal(next(keys), (n, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM))
    pool = _write_states(pool, ssm0, conv0, pool_idx, split=split)

    rng = np.random.default_rng(22)
    num_slots = 1 + n * window
    dense_base = jnp.array([1 + i * window for i in range(n)], dtype=jnp.int32)
    dense_conv = jnp.asarray(
        rng.standard_normal((num_slots, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM)),
        dtype=jnp.float32,
    )
    dense_rec = jnp.asarray(
        rng.standard_normal((num_slots, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V)),
        dtype=jnp.float32,
    )
    dense_conv = dense_conv.at[dense_base].set(conv0)
    dense_rec = dense_rec.at[dense_base].set(ssm0.astype(jnp.float32))

    for step_num, step in enumerate(self._steps()):
      kwargs = _rand_inputs(30 + step_num, step["num_tokens"]) | dict(
          query_start_loc=step["query_start_loc"],
          distribution=step["distribution"],
          seq_lens=step["seq_lens"],
          num_spec_tokens=self.NUM_SPEC,
          read_offsets=step["read_offsets"],
      )
      (dense_conv, dense_rec), out_dense = wrapper.fused_conv1d_gdn(
          states=(dense_conv, dense_rec), state_indices=dense_base, **kwargs
      )
      pool_shape = pool.shape
      pool, out_pooled = wrapper.fused_conv1d_gdn(
          states=_merge(pool, split),
          state_indices=pool_idx,
          ckpt_indices=ckpt_indices,
          conv_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          recurrent_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
          **kwargs,
      )
      pool = _split(pool, pool_shape)
      np.testing.assert_allclose(
          np.asarray(out_pooled),
          np.asarray(out_dense),
          rtol=2e-2,
          atol=2e-2,
          err_msg=f"step {step_num}",
      )


class GdnPooledBf16RecurrentTest(parameterized.TestCase):
  """bf16 recurrent state with an fp32 conv state."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    try:
      if not pltpu.get_tpu_info().generation >= 6:
        self.skipTest("Pallas TPU kernel requires TPU v6 or newer.")
    except Exception:  # pylint: disable=broad-except
      self.skipTest("Failed to get TPU info.")

  def _states(self, seed, n):
    keys = iter(jax.random.split(jax.random.key(seed), 2))
    ssm = jax.random.normal(
        next(keys), (n, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V)
    ).astype(jnp.bfloat16)
    conv = jax.random.normal(next(keys), (n, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM))
    return ssm, conv

  def _tuple(self, ssm, conv, kwargs):
    ident = jnp.arange(ssm.shape[0], dtype=jnp.int32)
    (new_conv, new_ssm), out = wrapper.fused_conv1d_gdn(
        states=(conv, ssm), state_indices=ident, **kwargs
    )
    return new_ssm, new_conv, out

  def _pooled(self, ssm, conv, idx, kwargs, write=_write_states_bf16):
    pool = write(_garbage_pool(0), ssm, conv, idx)
    out_pool, out = wrapper.fused_conv1d_gdn(
        states=_merge(pool),
        state_indices=idx,
        conv_dtype=jnp.float32,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        recurrent_dtype=jnp.bfloat16,  # pyrefly: ignore[bad-argument-type] # https://github.com/jax-ml/jax/pull/14688
        **kwargs,
    )
    new_ssm, new_conv = _read_states_bf16(_split(out_pool, pool.shape), idx)
    return new_ssm, new_conv, out

  def _assert_same(self, got, want, ssm_ulps=0):
    diff = np.abs(
        _bits(got[0]).astype(np.int32) - _bits(want[0]).astype(np.int32)
    )
    self.assertLessEqual(int(diff.max()), ssm_ulps)
    np.testing.assert_allclose(
        np.asarray(got[1]), np.asarray(want[1]), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(got[2]), np.asarray(want[2]), rtol=2e-2, atol=2e-2
    )

  def _mixed_kwargs(self, seed):
    return _rand_inputs(seed, 130) | dict(
        query_start_loc=jnp.array([0, 1, 2, 66, 130]),
        distribution=jnp.array([2, 4, 4], dtype=jnp.int32),
        seq_lens=jnp.array([7, 9, 96, 80], dtype=jnp.int32),
    )

  def test_pooled_bf16_recurrent_matches_tuple_path(self):
    idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    ssm, conv = self._states(40, 4)
    kwargs = self._mixed_kwargs(41)
    self._assert_same(
        self._pooled(ssm, conv, idx, kwargs),
        self._tuple(ssm, conv, kwargs),
        ssm_ulps=32,
    )

  def test_bf16_recurrent_matches_fp32_on_bf16_values(self):
    ssm, conv = self._states(42, 4)
    kwargs = self._mixed_kwargs(43)
    ssm32, conv32 = ssm.astype(jnp.float32), conv.copy()
    got = self._tuple(ssm, conv, kwargs)
    new_ssm, new_conv, out = self._tuple(ssm32, conv32, kwargs)
    self._assert_same(got, (new_ssm.astype(jnp.bfloat16), new_conv, out))

  def test_multi_tile_prefill_with_bf16_recurrent_keeps_fp32_carry(self):
    ssm, conv = self._states(44, 1)
    kwargs = _rand_inputs(45, 200) | dict(
        query_start_loc=jnp.array([0, 200]),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([230], dtype=jnp.int32),
    )
    ssm32, conv32 = ssm.astype(jnp.float32), conv.copy()
    got = self._tuple(ssm, conv, kwargs)
    new_ssm, new_conv, out = self._tuple(ssm32, conv32, kwargs)
    self._assert_same(got, (new_ssm.astype(jnp.bfloat16), new_conv, out))

  def test_spec_windows_with_bf16_recurrent_match_fp32_on_bf16_values(self):
    spec = GdnPooledSpecWindowsTest()
    n, window = spec.N, spec.WINDOW
    base = jnp.array([1 + i * window for i in range(n)], dtype=jnp.int32)
    rng = np.random.default_rng(46)
    num_slots = 1 + n * window
    conv = jnp.asarray(
        rng.standard_normal((num_slots, _SEAM_KERNEL_SIZE - 1, _SEAM_DIM)),
        jnp.float32,
    )
    rec = jnp.asarray(
        rng.standard_normal((num_slots, _SEAM_N_V, _SEAM_D_K, _SEAM_D_V)),
        jnp.bfloat16,
    )
    conv16, rec16 = conv, rec
    conv32, rec32 = conv.copy(), rec.astype(jnp.float32)
    for step_num, step in enumerate(spec._steps()):
      kwargs = _rand_inputs(47 + step_num, step["num_tokens"]) | dict(
          query_start_loc=step["query_start_loc"],
          distribution=step["distribution"],
          seq_lens=step["seq_lens"],
          num_spec_tokens=spec.NUM_SPEC,
          read_offsets=step["read_offsets"],
      )
      (conv16, rec16), out16 = wrapper.fused_conv1d_gdn(
          states=(conv16, rec16), state_indices=base, **kwargs
      )
      (conv32, rec32), out32 = wrapper.fused_conv1d_gdn(
          states=(conv32, rec32), state_indices=base, **kwargs
      )
      rec32 = rec32.astype(jnp.bfloat16)
      self._assert_same((rec16, conv16, out16), (rec32, conv32, out32))
      rec32 = rec32.astype(jnp.float32)

  def test_conv_first_pool_layout_is_detected(self):
    """Negative control: regions written in the other order must not match."""

    def write_conv_first(pool, ssm, conv, idx, split=_SEAM_SPLIT):
      def build(pool, ssm, conv, idx):
        words = _state_words(pool, split)
        words = _put_words(words, idx, 0, jnp.asarray(conv, jnp.float32))
        body = _pack_bf16_rows(ssm).reshape(idx.shape[0], -1)
        start = _SEAM_CONV_GRANULES * _WORDS_PER_GRANULE
        words = words.at[idx, start : start + body.shape[1]].set(body)
        return _words_to_pool(words, pool)

      return _on_cpu(build, pool, ssm, conv, idx)

    idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    ssm, conv = self._states(48, 4)
    kwargs = _rand_inputs(49, 4) | dict(
        query_start_loc=jnp.arange(5),
        distribution=jnp.array([4, 4, 4], dtype=jnp.int32),
        seq_lens=jnp.full((4,), 9, dtype=jnp.int32),
    )
    got = self._pooled(ssm, conv, idx, kwargs, write=write_conv_first)
    want = self._tuple(ssm, conv, kwargs)
    self.assertFalse(np.array_equal(np.asarray(got[2]), np.asarray(want[2])))

  def test_bf16_conv_state_is_rejected(self):
    ssm, conv = self._states(50, 1)
    kwargs = _rand_inputs(51, 1) | dict(
        query_start_loc=jnp.arange(2),
        distribution=jnp.array([1, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([3], dtype=jnp.int32),
    )
    with self.assertRaises(NotImplementedError):
      self._tuple(ssm, conv.astype(jnp.bfloat16), kwargs)


class GDNArgSpecsTest(absltest.TestCase):
  """Tests make_gdn_spec distribution and validation logic."""

  def test_make_gdn_spec_with_spec_warmup_prefill_routes_to_per_seq(self):
    """Routes warmup prefills > window to PER_SEQ in make_gdn_spec."""
    warmup = arg_specs.make_gdn_spec(
        project="qwen3_5_397b",
        name="warmup_16",
        lengths=[16],
        max_reqs=16,
        n_kq=2,
        n_v=8,
        num_spec_tokens=3,
    )
    np.testing.assert_array_equal(
        np.asarray(warmup.args["distribution"]), np.array([0, 1, 1])
    )
    mixed = arg_specs.make_gdn_spec(
        project="qwen3_5_397b",
        name="mixed_spec_and_prefill",
        lengths=[4, 2, 16],
        max_reqs=8,
        n_kq=2,
        n_v=8,
        num_spec_tokens=3,
    )
    np.testing.assert_array_equal(
        np.asarray(mixed.args["distribution"]), np.array([2, 3, 3])
    )
    verify = arg_specs.make_gdn_spec(
        project="qwen3_5_397b",
        name="pure_spec_verify",
        lengths=[4, 4],
        max_reqs=8,
        n_kq=2,
        n_v=8,
        num_spec_tokens=3,
    )
    np.testing.assert_array_equal(
        np.asarray(verify.args["distribution"]), np.array([2, 2, 2])
    )
    with self.assertRaises(ValueError):
      arg_specs.make_gdn_spec(
          project="qwen3_5_397b",
          name="invalid_batched_prefix",
          lengths=[16],
          max_reqs=16,
          n_kq=2,
          n_v=8,
          num_spec_tokens=3,
          distribution=[1, 1, 1],
      )

  def test_recurrent_gdn_batched_multi_token_window_with_ragged_masks(self):
    """Batched recurrent_gdn matches explicit per-sequence 2-dot reference across W=1, 4 and ragged real_sizes."""
    for w_sz in (1, 4):
      for comp_dt, tol in ((jnp.float32, 1e-4), (jnp.bfloat16, 2e-2)):
        cfg = config.GDNConfig(
            mode=config.GDNMode.BATCHED,
            dtypes=config.Dtypes(
                act_in=jnp.dtype(comp_dt),
                act_out=jnp.dtype(comp_dt),
                compute=jnp.dtype(comp_dt),
                recurrent_state=jnp.dtype(jnp.float32),
                conv_state=jnp.dtype(jnp.float32),
            ),
            batch_size=8 * w_sz,
            dim_size=1536,
            kernel_size=4,
            tile_size=8,
            num_kq_heads=2,
            num_v_heads=8,
            kq_head_dim=128,
            v_head_dim=128,
            num_buffers=2,
            window_size=w_sz,
            attention_mode=config.AttentionMode.GDN,
        )
        real_sizes = jnp.array(
            [w_sz, max(1, w_sz - 1), w_sz, 1, w_sz, w_sz, 0, w_sz],
            dtype=jnp.int32,
        )
        q_c = jax.random.normal(
            jax.random.key(42), (8, 2, w_sz, 1, 128), dtype=comp_dt
        )
        k_c = jax.random.normal(
            jax.random.key(43), (8, 2, w_sz, 1, 128), dtype=comp_dt
        )
        v_c = jax.random.normal(
            jax.random.key(44), (8, 8, w_sz, 1, 128), dtype=comp_dt
        )
        b_c = jax.random.normal(
            jax.random.key(45), (8, 1, w_sz, 1, 128), dtype=comp_dt
        )
        a_c = jax.random.normal(
            jax.random.key(46), (8, 1, w_sz, 1, 128), dtype=comp_dt
        )
        s_prev = jax.random.normal(
            jax.random.key(47), (8, 8, 128, 128), dtype=jnp.float32
        )
        a_log = jax.random.normal(jax.random.key(48), (128,), dtype=jnp.float32)
        dt_bias = jax.random.normal(
            jax.random.key(49), (128,), dtype=jnp.float32
        )

        with jax.default_matmul_precision("highest"):
          out, state = compute_gdn.recurrent_gdn(
              real_sizes, q_c, k_c, v_c, b_c, a_c, s_prev, a_log, dt_bias, cfg
          )
          # Build explicit per-sequence 2-dot reference across all 8 sequence slots.
          mask_dt = compute_gdn.get_mask_dtype(cfg.dtypes.compute)
          iota = jax.lax.broadcasted_iota(mask_dt, (8, 1, w_sz, 1, 1), 2)
          mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(mask_dt)
          q_m = compute_gdn.l2_norm(jnp.where(mask, q_c.astype(comp_dt), 0)) * (
              128**-0.5
          )
          k_m = compute_gdn.l2_norm(jnp.where(mask, k_c.astype(comp_dt), 0))
          k_t = compute_gdn.fused_transpose_broadcast(k_m, src_dim=4, dst_dim=3)
          v_m = jnp.where(mask, v_c.astype(comp_dt), 0)
          beta_m = compute_gdn.fused_transpose_broadcast(
              jnp.where(mask, jax.nn.sigmoid(b_c.astype(comp_dt)), 0),
              src_dim=4,
              dst_dim=1,
          )[:, :8]
          g_m = compute_gdn.fused_transpose_broadcast(
              jnp.exp(
                  jnp.where(
                      mask,
                      -jnp.exp(a_log.reshape(1, 1, 1, 1, -1).astype(comp_dt))
                      * jax.nn.softplus(
                          a_c.astype(comp_dt)
                          + dt_bias.reshape(1, 1, 1, 1, -1).astype(comp_dt)
                      ),
                      0,
                  )
              ),
              src_dim=4,
              dst_dim=1,
          )[:, :8]
          ref_outs, ref_states = [], []
          for s_i in range(8):
            st = s_prev[s_i]
            o_seq, s_seq = [], []
            for c_i in range(w_sz):
              qc = jnp.repeat(q_m[s_i, :, c_i], 4, axis=0)
              kc = jnp.repeat(k_m[s_i, :, c_i], 4, axis=0)
              kt = jnp.repeat(k_t[s_i, :, c_i], 4, axis=0)
              st_u = st * g_m[s_i, :, c_i]
              vu = jax.lax.dot(
                  kc,
                  st_u,
                  dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                  preferred_element_type=jnp.float32,
              ).astype(comp_dt)
              vn = beta_m[s_i, :, c_i] * (v_m[s_i, :, c_i] - vu)
              st = st_u + kt * vn
              ot = jax.lax.dot(
                  qc,
                  st,
                  dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                  preferred_element_type=jnp.float32,
              ).astype(comp_dt)
              o_seq.append(ot[:, 0, :])
              s_seq.append(st)
            ref_outs.append(jnp.stack(o_seq, axis=0))
            ref_states.append(jnp.stack(s_seq, axis=0))
          ref_out = jnp.stack(ref_outs, axis=0)
          ref_state = jnp.stack(ref_states, axis=0)

        np.testing.assert_allclose(
            np.asarray(out, np.float32),
            np.asarray(ref_out, np.float32),
            rtol=tol,
            atol=tol,
        )
        np.testing.assert_allclose(
            np.asarray(state, np.float32),
            np.asarray(ref_state, np.float32),
            rtol=tol,
            atol=tol,
        )
        np.testing.assert_allclose(
            np.asarray(out[6], np.float32), 0.0, atol=tol
        )
        if w_sz == 4:
          np.testing.assert_allclose(
              np.asarray(state[1, 3], np.float32),
              np.asarray(state[1, 2], np.float32),
              rtol=tol,
              atol=tol,
          )
          np.testing.assert_allclose(
              np.asarray(state[3, 3], np.float32),
              np.asarray(state[3, 0], np.float32),
              rtol=tol,
              atol=tol,
          )


class ChunkedGDNComputeTest(parameterized.TestCase):
  """Unit tests for precision, 2D bf16 VMEM, shift, and chunked GDN helpers."""

  @parameterized.named_parameters(
      dict(testcase_name="none", precision=None, expected_bf16=True),
      dict(testcase_name="default", precision="default", expected_bf16=True),
      dict(testcase_name="bfloat16", precision="bfloat16", expected_bf16=True),
      dict(
          testcase_name="bf16_bf16_f32",
          precision="BF16_BF16_F32",
          expected_bf16=True,
      ),
      dict(
          testcase_name="bf16_bf16_bf16",
          precision="BF16_BF16_BF16",
          expected_bf16=True,
      ),
      dict(testcase_name="highest", precision="highest", expected_bf16=False),
      dict(testcase_name="high", precision="high", expected_bf16=False),
      dict(
          testcase_name="tensorfloat32",
          precision="tensorfloat32",
          expected_bf16=False,
      ),
      dict(testcase_name="float32", precision="float32", expected_bf16=False),
      dict(
          testcase_name="bf16_bf16_f32_x3",
          precision="BF16_BF16_F32_X3",
          expected_bf16=False,
      ),
      dict(
          testcase_name="bf16_bf16_f32_x6",
          precision="BF16_BF16_F32_X6",
          expected_bf16=False,
      ),
      dict(
          testcase_name="bf16_bf16_f32_x9",
          precision="BF16_BF16_F32_X9",
          expected_bf16=False,
      ),
      dict(
          testcase_name="tf32_tf32_f32",
          precision="TF32_TF32_F32",
          expected_bf16=False,
      ),
      dict(
          testcase_name="f32_f32_f32",
          precision="F32_F32_F32",
          expected_bf16=False,
      ),
  )
  def test_mxu_operand_dtype_respects_matmul_precision(
      self, precision, expected_bf16
  ):
    f32 = jnp.dtype(jnp.float32)
    bf16 = jnp.dtype(jnp.bfloat16)
    expected = bf16 if expected_bf16 else f32
    with jax.default_matmul_precision(precision):
      self.assertEqual(compute_gdn._mxu_operand_dtype(f32), expected)
      self.assertEqual(compute_gdn._mxu_operand_dtype(bf16), bf16)

  @parameterized.named_parameters(
      dict(
          testcase_name="chunk_1_sublanes_8",
          chunk_size=1,
          num_sublanes=8,
          mxu_dtype=None,
          tol=1e-5,
      ),
      dict(
          testcase_name="chunk_16_sublanes_8",
          chunk_size=16,
          num_sublanes=8,
          mxu_dtype=None,
          tol=1e-4,
      ),
      dict(
          testcase_name="chunk_16_sublanes_16",
          chunk_size=16,
          num_sublanes=16,
          mxu_dtype=None,
          tol=1e-4,
      ),
      dict(
          testcase_name="chunk_32_sublanes_16",
          chunk_size=32,
          num_sublanes=16,
          mxu_dtype=None,
          tol=1e-4,
      ),
      dict(
          testcase_name="chunk_32_sublanes_16_bf16",
          chunk_size=32,
          num_sublanes=16,
          mxu_dtype=jnp.bfloat16,
          tol=2e-2,
      ),
  )
  def test_invert_triangular_matrix_doubling_matches_reference(
      self, chunk_size, num_sublanes, mxu_dtype, tol
  ):
    key = jax.random.key(77 + chunk_size + num_sublanes)
    raw = (
        jax.random.normal(key, (4, chunk_size, chunk_size), dtype=jnp.float32)
        * 0.1
    )
    tril_mask = jnp.tril(
        jnp.ones((1, chunk_size, chunk_size), dtype=jnp.bool_), k=-1
    )
    t = jnp.where(tril_mask, raw, 0.0)
    eye = np.broadcast_to(np.eye(chunk_size, dtype=np.float32), t.shape)
    t_inv_ref = np.linalg.inv(eye + np.asarray(t))
    with jax.default_matmul_precision("highest"):
      t_inv = compute_gdn.invert_triangular_matrix_doubling(
          t, mxu_dtype=mxu_dtype, num_sublanes=num_sublanes
      )
    np.testing.assert_allclose(
        np.asarray(t_inv, dtype=np.float32), t_inv_ref, rtol=tol, atol=tol
    )

  @parameterized.named_parameters(
      dict(testcase_name="chunk_3", chunk_size=3),
      dict(testcase_name="chunk_6", chunk_size=6),
      dict(testcase_name="chunk_12", chunk_size=12),
  )
  def test_invert_triangular_matrix_doubling_rejects_non_power_of_two(
      self, chunk_size
  ):
    t = jnp.zeros((2, chunk_size, chunk_size), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "must be a power of 2"):
      compute_gdn.invert_triangular_matrix_doubling(t)

  @parameterized.named_parameters(
      dict(testcase_name="chunk_4_sublanes_8", chunk_size=4, num_sublanes=8),
      dict(testcase_name="chunk_8_sublanes_8", chunk_size=8, num_sublanes=8),
      dict(testcase_name="chunk_8_sublanes_16", chunk_size=8, num_sublanes=16),
      dict(
          testcase_name="chunk_16_sublanes_16", chunk_size=16, num_sublanes=16
      ),
      dict(
          testcase_name="chunk_32_sublanes_16", chunk_size=32, num_sublanes=16
      ),
  )
  def test_cumsum_log2_matches_reference(self, chunk_size, num_sublanes):
    key = jax.random.key(177 + chunk_size + num_sublanes)
    gating_log = -jnp.abs(
        jax.random.normal(key, (1, chunk_size, 32), dtype=jnp.float32)
    )
    cumsum_ref = np.cumsum(np.asarray(gating_log), axis=1) * math.log2(math.e)
    cumsum_got = compute_gdn._cumsum_log2(
        gating_log, chunk_size=chunk_size, num_sublanes=num_sublanes
    )
    np.testing.assert_allclose(
        np.asarray(cumsum_got), cumsum_ref, rtol=1e-5, atol=1e-5
    )

  def test_shift_rows_up(self):
    num_rows = 64
    x = jnp.arange(num_rows * 4, dtype=jnp.float32).reshape(num_rows, 4)
    with mock.patch.object(
        pltpu, "roll", autospec=True, side_effect=jnp.roll
    ) as mock_roll:
      for head_pad in (0, 15, 16, 19, 31, 63):
        with self.subTest(head_pad=head_pad):
          mock_roll.reset_mock()
          got = vmem_ldst.shift_rows_up(x, jnp.int32(head_pad))
          expected = jnp.roll(x, -head_pad, axis=0)
          np.testing.assert_array_equal(got, expected)
          mock_roll.assert_called_once()
          _, shift_arg, axis_arg = mock_roll.call_args.args
          self.assertEqual(shift_arg.dtype, jnp.int32)
          self.assertGreaterEqual(int(shift_arg), 0)
          self.assertLess(int(shift_arg), num_rows)
          self.assertEqual(axis_arg, 0)


class HeadTiledGDNPrefillTest(parameterized.TestCase):
  """Tests for head-tiled 2D GDN prefill."""

  def setUp(self):
    super().setUp()
    test_base.skip_if_unsupported(self)

  @staticmethod
  def _make_base_inputs(batch_size: int, num_seqs: int):
    n_kq, n_v, d_k, d_v, kernel_size = 2, 8, 128, 128, 4
    dim = 2 * n_kq * d_k + n_v * d_v
    keys = jax.random.split(jax.random.key(321), 9)
    init_conv = jax.random.normal(
        keys[7], (num_seqs + 1, kernel_size - 1, dim), dtype=jnp.float32
    )
    init_rec = jax.random.normal(
        keys[8], (num_seqs + 1, n_v, d_k, d_v), dtype=jnp.float32
    )
    base_kwargs = dict(
        qkv=jax.random.normal(keys[0], (batch_size, dim), dtype=jnp.bfloat16),
        b=jax.random.normal(keys[1], (batch_size, n_v), dtype=jnp.bfloat16),
        a=jax.random.normal(keys[2], (batch_size, n_v), dtype=jnp.bfloat16),
        conv_weight=jax.random.normal(
            keys[3], (dim, 1, kernel_size), dtype=jnp.bfloat16
        ),
        conv_bias=jax.random.normal(keys[4], (dim,), dtype=jnp.bfloat16),
        a_log=jax.random.normal(keys[5], (n_v,), dtype=jnp.float32),
        dt_bias=jax.random.normal(keys[6], (n_v,), dtype=jnp.float32),
        state_indices=jnp.arange(1, num_seqs + 1, dtype=jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
    )
    return init_conv, init_rec, base_kwargs

  def test_nonzero_query_start_loc_zero_initializes_leading_rows(self):
    batch_size = 32
    num_seqs = 4
    init_conv, init_rec, base_kwargs = self._make_base_inputs(
        batch_size=batch_size, num_seqs=num_seqs
    )
    query_start_loc = jnp.array([8, 32, 32, 32, 32], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 1], dtype=jnp.int32)
    seq_lens = jnp.array([24, 0, 0, 0], dtype=jnp.int32)

    (conv_ref, rec_ref), out_ref = gdn_attention_ref(
        conv_state=init_conv,
        recurrent_state=init_rec,
        query_start_loc=query_start_loc,
        distribution=distribution,
        seq_lens=seq_lens,
        **base_kwargs,
    )
    (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
        states=(init_conv.copy(), init_rec.copy()),
        query_start_loc=query_start_loc,
        distribution=distribution,
        seq_lens=seq_lens,
        zero_initialize_out=True,
        **base_kwargs,
    )

    np.testing.assert_array_equal(out[:8], jnp.zeros_like(out[:8]))
    np.testing.assert_allclose(out[8:], out_ref[8:], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(conv_out[1], conv_ref[1], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(rec_out[1], rec_ref[1], rtol=3e-2, atol=3e-2)
    for slot in (0, 2, 3, 4):
      np.testing.assert_array_equal(conv_out[slot], init_conv[slot])
      np.testing.assert_array_equal(rec_out[slot], init_rec[slot])

  def test_gdn_vmem_declared_bytes_2d_bf16_matches_create_allocs(self):
    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    num_sublanes = tpu_info.num_sublanes
    d_k = d_v = 128
    kernel_size = 4

    for n_kq, n_v, tile_sz, is_decode, w_sz, is_2d_out in (
        (2, 8, 8, True, 1, False),
        (8, 32, 4, True, 1, False),
        (16, 64, 2, True, 1, False),
        (2, 8, 128, False, 1, True),
        (8, 32, 64, False, 1, True),
        (16, 64, 64, False, 1, True),
    ):
      with self.subTest(
          n_kq=n_kq,
          n_v=n_v,
          tile_sz=tile_sz,
          is_decode=is_decode,
          is_2d_out=is_2d_out,
      ):
        dim = 2 * n_kq * d_k + n_v * d_v
        aligned_dim = tiling.align_to(dim, num_lanes)
        cfg = config.GDNConfig(
            mode=(
                config.GDNMode.BATCHED if is_decode else config.GDNMode.PER_SEQ
            ),
            dtypes=config.Dtypes(
                act_in=jnp.dtype(jnp.bfloat16),
                act_out=jnp.dtype(jnp.bfloat16),
                compute=jnp.dtype(jnp.float32),
                recurrent_state=jnp.dtype(jnp.float32),
                conv_state=jnp.dtype(jnp.float32),
            ),
            batch_size=max(tile_sz, num_sublanes * 2),
            dim_size=aligned_dim,
            kernel_size=kernel_size,
            tile_size=tile_sz,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            num_buffers=2,
            window_size=w_sz,
        )
        dummy_meta = memory_ref.MetadataRef(
            num_tiles=None,
            records=None,
            s_idx_has_initial_state=None,
            s_idx_to_state_indices=None,
            s_idx_to_read_offset=None,
            s_idx_to_read_indices=None,
            s_idx_to_ckpt_indices=None,
            shape=(1, cfg.seq_tile_size),
        )
        qkv_ref: Any = jax.ShapeDtypeStruct((64, aligned_dim), jnp.bfloat16)
        b_ref: Any = jax.ShapeDtypeStruct(
            (64, tiling.align_to(n_v, num_lanes)), jnp.bfloat16
        )
        a_ref: Any = jax.ShapeDtypeStruct(
            (64, tiling.align_to(n_v, num_lanes)), jnp.bfloat16
        )
        out_ref: Any = (
            jax.ShapeDtypeStruct((64, n_v * d_v), jnp.bfloat16)
            if is_2d_out
            else jax.ShapeDtypeStruct((64, n_v, d_v), jnp.bfloat16)
        )
        allocs = memory_ref.create_allocs(
            metadata_ref=dummy_meta,
            qkv_ref=qkv_ref,
            b_ref=b_ref,
            a_ref=a_ref,
            out_ref=out_ref,
            cfg=cfg,
        )
        declared_allocs_bytes = sum(
            int(np.prod(a.window_ref.shape))
            * jnp.dtype(a.window_ref.dtype).itemsize
            for a in allocs
            if a.window_ref is not None
        )
        scratch_shapes = cfg.get_scratch_shape_dict()
        declared_scratch_bytes = sum(
            int(np.prod(s.shape)) * 4
            for s in scratch_shapes.values()
            if s is not None
        )
        weights_bytes = (kernel_size + 1) * aligned_dim * 4 + (
            tiling.align_to(n_v, num_lanes) * 2
        ) * 4
        total_declared = (
            declared_allocs_bytes + declared_scratch_bytes + weights_bytes
        )

        vmem_declared = tiling.get_vmem_declared_bytes(
            tile_b=cfg.seq_tile_size,
            chunk_sz=cfg.chunk_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            act_out_bytes=2,
            rec_state_bytes=4,
            num_lanes=num_lanes,
            conv_state_dim_size=aligned_dim,
            is_decode=is_decode,
            window_size=w_sz,
            attention_mode=config.AttentionMode.GDN,
            is_2d_bf16=True,
            is_2d_bf16_out=is_2d_out,
            num_sublanes=num_sublanes,
        )
        self.assertEqual(vmem_declared, total_declared)

    # 32 MiB TPU budget: verify 2D bf16 tile selection stays within VMEM limit.
    vmem_32m = 32 * 1024 * 1024
    limit_32m = config.GDNConfig.get_vmem_limit_bytes(
        1, vmem_capacity_bytes=vmem_32m
    )
    dim = 2 * 16 * d_k + 64 * d_v
    decode_tile, mixed_tile = tiling.get_tile_sizes(
        batch_size=256,
        num_seqs=64,
        padded_batch_size=256,
        n_kq=16,
        n_v=64,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        conv_state_dim_size=dim,
        act_out_dtype=jnp.dtype(jnp.bfloat16),
        recurrent_state_dtype=jnp.dtype(jnp.float32),
        num_lanes=num_lanes,
        decode_vmem_limit_bytes=limit_32m,
        mixed_vmem_limit_bytes=limit_32m,
        is_2d_bf16=True,
        num_sublanes=num_sublanes,
    )
    decode_est = tiling.get_vmem_estimate_bytes(
        tile_b=decode_tile,
        chunk_sz=1,
        n_kq=16,
        n_v=64,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        act_out_bytes=2,
        rec_state_bytes=4,
        num_lanes=num_lanes,
        conv_state_dim_size=dim,
        is_decode=True,
        is_2d_bf16=True,
        num_sublanes=num_sublanes,
    )
    mixed_est = tiling.get_vmem_estimate_bytes(
        tile_b=1,
        chunk_sz=mixed_tile,
        n_kq=16,
        n_v=64,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        act_out_bytes=2,
        rec_state_bytes=4,
        num_lanes=num_lanes,
        conv_state_dim_size=dim,
        is_decode=False,
        is_2d_bf16=True,
        num_sublanes=num_sublanes,
    )
    self.assertLessEqual(decode_est, limit_32m)
    self.assertLessEqual(mixed_est, limit_32m)

  @parameterized.named_parameters(
      dict(testcase_name="single_seq_256", lengths=(256,)),
      dict(testcase_name="middle_tiles_384", lengths=(384,)),
      dict(testcase_name="partial_last_chunk_195", lengths=(195,)),
      dict(testcase_name="short_tail_130", lengths=(130,)),
      dict(
          testcase_name="multi_seq_partial_and_short_tail", lengths=(195, 2)
      ),
  )
  def test_head_tiled_gdn_prefill_parity(self, lengths):
    n_kq, n_v, d_k, d_v, kernel_size = 16, 64, 128, 128, 4
    num_tokens = sum(lengths)
    num_seqs = len(lengths)
    dim = 2 * n_kq * d_k + n_v * d_v
    rng = jax.random.key(654 + num_tokens + num_seqs)
    k1, k2, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(rng, 9)
    qkv = jax.random.normal(k1, (num_tokens, dim), dtype=jnp.bfloat16)
    b = jax.random.normal(k2, (num_tokens, n_v), dtype=jnp.bfloat16)
    a = jax.random.normal(k3, (num_tokens, n_v), dtype=jnp.bfloat16)
    conv_weight = jax.random.normal(
        k4, (dim, 1, kernel_size), dtype=jnp.bfloat16
    )
    conv_bias = jax.random.normal(k5, (dim,), dtype=jnp.bfloat16)
    a_log = jax.random.normal(k6, (n_v,), dtype=jnp.float32)
    dt_bias = jax.random.normal(k7, (n_v,), dtype=jnp.float32)
    init_conv = jax.random.normal(
        k8, (num_seqs + 1, kernel_size - 1, dim), dtype=jnp.float32
    )
    init_rec = jax.random.normal(
        k9, (num_seqs + 1, n_v, d_k, d_v), dtype=jnp.bfloat16
    )
    q_loc = jnp.array(
        np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32
    )
    state_indices = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
    dist = jnp.array([0, num_seqs, num_seqs], dtype=jnp.int32)

    for has_init, extra_ctx in ((False, 0), (True, 128)):
      with self.subTest(has_initial_state=has_init):
        seq_lens = jnp.array(
            [length + extra_ctx for length in lengths], dtype=jnp.int32
        )
        (conv_ref, rec_ref), out_ref = gdn_attention_ref(
            qkv=qkv,
            b=b,
            a=a,
            conv_state=init_conv,
            recurrent_state=init_rec,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=dist,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
            qkv=qkv,
            b=b,
            a=a,
            states=(init_conv.copy(), init_rec.copy()),
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=dist,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        np.testing.assert_allclose(out, out_ref, rtol=2e-2, atol=2e-2)
        for seq_idx in range(num_seqs):
          slot = seq_idx + 1
          np.testing.assert_allclose(
              conv_out[slot], conv_ref[slot], rtol=2e-2, atol=2e-2
          )
          np.testing.assert_allclose(
              rec_out[slot], rec_ref[slot], rtol=3e-2, atol=3e-2
          )

  @staticmethod
  def _lower_and_record_prefill_traces(
      *,
      n_kq: int,
      n_v: int,
      num_seqs: int,
      act_dtype: jax.typing.DTypeLike,
      chunk_size: int,
  ) -> tuple[
      list[tuple[bool, list[tuple[int, int]]]],
      dict[bool, set[bool | None]],
      dict[bool, set[bool | None]],
  ]:
    """Lowers `fused_conv1d_gdn` and records traced GDN compute groups and alignment."""
    d_k, d_v, kernel_size, num_tokens = 128, 128, 4, 256
    dim = 2 * n_kq * d_k + n_v * d_v
    traced_kernels: list[tuple[bool, list[tuple[int, int]]]] = []
    aligned_flags_by_2d_out: dict[bool, set[bool | None]] = {}
    ba_aligned_by_2d_out: dict[bool, set[bool | None]] = {}
    active_kernel_stack: list[tuple[bool, list[tuple[int, int]]]] = []

    orig_inner = wrapper.inner_kernel
    inner_sig = inspect.signature(orig_inner)
    orig_ba = vmem_ldst.load_ba_as_large
    orig_strip = vmem_ldst.load_2d_bf16_strip
    orig_compute = compute_gdn.chunked_gdn_head_group_compute

    def _trace_inner(*args, cfg, **kwargs):
      if cfg.mode != config.GDNMode.PER_SEQ:
        return orig_inner(*args, cfg=cfg, **kwargs)
      out_slot_ref = inner_sig.bind(*args, cfg=cfg, **kwargs).arguments[
          "out_slot_ref"
      ]
      # 2D bfloat16 output uses a 3D buffer [seq, chunk, cols] instead of 4D.
      uses_2d_bf16_out = (
          out_slot_ref.ndim == 3 and out_slot_ref.dtype == jnp.bfloat16
      )
      record = (uses_2d_bf16_out, [])
      traced_kernels.append(record)
      active_kernel_stack.append(record)
      try:
        return orig_inner(*args, cfg=cfg, **kwargs)
      finally:
        active_kernel_stack.pop()

    in_ba_load = False

    def _record_ba_load(*args, aligned=None, **kwargs):
      nonlocal in_ba_load
      # Record only top-level calls from `inner_kernel`, not `load_ba_as_large`
      # recursing inside its own `aligned is None` branch.
      if active_kernel_stack and not in_ba_load:
        uses_2d_bf16_out = active_kernel_stack[-1][0]
        ba_aligned_by_2d_out.setdefault(uses_2d_bf16_out, set()).add(aligned)
      was_in_ba_load = in_ba_load
      in_ba_load = True
      try:
        return orig_ba(*args, aligned=aligned, **kwargs)
      finally:
        in_ba_load = was_in_ba_load

    def _record_strip_load(*args, aligned=None, **kwargs):
      if active_kernel_stack:
        uses_2d_bf16_out = active_kernel_stack[-1][0]
        aligned_flags_by_2d_out.setdefault(uses_2d_bf16_out, set()).add(aligned)
      return orig_strip(*args, aligned=aligned, **kwargs)

    def _record_group_compute(*args, **kwargs):
      if active_kernel_stack:
        active_kernel_stack[-1][1].append(
            (kwargs["head_start"], kwargs["head_end"])
        )
      return orig_compute(*args, **kwargs)

    jax.clear_caches()
    with (
        mock.patch.object(wrapper, "inner_kernel", _trace_inner),
        mock.patch.object(vmem_ldst, "load_ba_as_large", _record_ba_load),
        mock.patch.object(vmem_ldst, "load_2d_bf16_strip", _record_strip_load),
        mock.patch.object(
            compute_gdn,
            "chunked_gdn_head_group_compute",
            _record_group_compute,
        ),
    ):
      wrapper.fused_conv1d_gdn.lower(
          qkv=jax.ShapeDtypeStruct((num_tokens, dim), act_dtype),
          b=jax.ShapeDtypeStruct((num_tokens, n_v), act_dtype),
          a=jax.ShapeDtypeStruct((num_tokens, n_v), act_dtype),
          states=(
              jax.ShapeDtypeStruct(
                  (num_seqs + 1, kernel_size - 1, dim), jnp.float32
              ),
              jax.ShapeDtypeStruct((num_seqs + 1, n_v, d_k, d_v), jnp.bfloat16),
          ),
          conv_weight=jax.ShapeDtypeStruct((dim, 1, kernel_size), jnp.bfloat16),
          conv_bias=jax.ShapeDtypeStruct((dim,), jnp.bfloat16),
          a_log=jax.ShapeDtypeStruct((n_v,), jnp.float32),
          dt_bias=jax.ShapeDtypeStruct((n_v,), jnp.float32),
          query_start_loc=jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32),
          state_indices=jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
          distribution=jax.ShapeDtypeStruct((3,), jnp.int32),
          seq_lens=jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
          zero_initialize_out=False,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
          mixed_tile_size=chunk_size,
      )
    return traced_kernels, aligned_flags_by_2d_out, ba_aligned_by_2d_out

  def test_head_tiled_gdn_prefill_dispatches_two_groups(self):
    """Checks traced GDN compute counts so loops are not over-duplicated."""
    max_two_copy_head_tokens = (
        tiling.HEAD_TILE_SIZE * pltpu.get_tpu_info().num_lanes
    )
    cases = (
        (16, 64, 1, jnp.bfloat16, 128, [(0, 32), (32, 64)]),
        (16, 64, 2, jnp.bfloat16, 128, [(0, 32), (32, 64)]),
        (16, 64, 2, jnp.bfloat16, 64, [(0, 32), (32, 64)]),
        (16, 64, 2, jnp.float32, 64, [(0, 32), (32, 64)]),
        (8, 32, 1, jnp.bfloat16, 128, [(0, 32)]),
    )
    for n_kq, n_v, num_seqs, act_dtype, chunk_size, expected_groups in cases:
      with self.subTest(
          n_kq=n_kq,
          n_v=n_v,
          num_seqs=num_seqs,
          act_dtype=act_dtype,
          chunk_size=chunk_size,
      ):
        traced_kernels, aligned_flags_by_2d_out, ba_aligned_by_2d_out = (
            self._lower_and_record_prefill_traces(
                n_kq=n_kq,
                n_v=n_v,
                num_seqs=num_seqs,
                act_dtype=act_dtype,
                chunk_size=chunk_size,
            )
        )
        self.assertNotEmpty(traced_kernels)
        expected_2d_out_flags = (
            {False, True}
            if num_seqs == 1 and act_dtype == jnp.bfloat16
            else {False}
        )
        self.assertEqual({u for u, _ in traced_kernels}, expected_2d_out_flags)
        for uses_2d_bf16_out, traced_groups in traced_kernels:
          expects_two_copies = (
              act_dtype == jnp.bfloat16
              and not uses_2d_bf16_out
              and n_v * chunk_size <= max_two_copy_head_tokens
          )
          expected_copies = 2 if expects_two_copies else 1
          self.assertEqual(traced_groups, expected_groups * expected_copies)
        self.assertEqual(ba_aligned_by_2d_out.get(False), {None})
        if act_dtype == jnp.bfloat16:
          self.assertEqual(aligned_flags_by_2d_out.get(False), {True, False})
        if num_seqs == 1 and act_dtype == jnp.bfloat16:
          self.assertEqual(aligned_flags_by_2d_out.get(True), {True})
          self.assertEqual(ba_aligned_by_2d_out.get(True), {True})

  def _assert_head_tiled_64_head_prefill_matches_ref(
      self, *, act_dtype: jax.typing.DTypeLike, batch_size: int
  ):
    n_kq, n_v, d_k, d_v, kernel_size = 16, 64, 128, 128, 4
    dim = 2 * n_kq * d_k + n_v * d_v
    rng = jax.random.key(123)
    k1, k2, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(rng, 9)
    init_conv = jax.random.normal(
        k8, (2, kernel_size - 1, dim), dtype=jnp.float32
    )
    init_rec = jax.random.normal(k9, (2, n_v, d_k, d_v), dtype=jnp.float32)
    common = dict(
        qkv=jax.random.normal(k1, (batch_size, dim), dtype=act_dtype),
        b=jax.random.normal(k2, (batch_size, n_v), dtype=act_dtype),
        a=jax.random.normal(k3, (batch_size, n_v), dtype=act_dtype),
        conv_weight=jax.random.normal(
            k4, (dim, 1, kernel_size), dtype=act_dtype
        ),
        conv_bias=jax.random.normal(k5, (dim,), dtype=act_dtype),
        a_log=jax.random.normal(k6, (n_v,), dtype=jnp.float32),
        dt_bias=jax.random.normal(k7, (n_v,), dtype=jnp.float32),
        query_start_loc=jnp.array([0, batch_size], dtype=jnp.int32),
        state_indices=jnp.array([1], dtype=jnp.int32),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([batch_size], dtype=jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
    )
    (conv_ref, rec_ref), out_ref = gdn_attention_ref(
        conv_state=init_conv, recurrent_state=init_rec, **common
    )
    (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
        states=(init_conv.copy(), init_rec.copy()),
        **common,
    )
    self.assertEqual(out.dtype, act_dtype)
    np.testing.assert_allclose(out, out_ref, rtol=3e-2, atol=3e-2)
    np.testing.assert_allclose(conv_out[1], conv_ref[1], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(rec_out[1], rec_ref[1], rtol=3e-2, atol=3e-2)

  def test_head_tiled_gdn_with_2d_bf16_out(self):
    self._assert_head_tiled_64_head_prefill_matches_ref(
        act_dtype=jnp.bfloat16, batch_size=256
    )

  def test_head_tiled_gdn_float32_64_heads_fits_chunk_64(self):
    self._assert_head_tiled_64_head_prefill_matches_ref(
        act_dtype=jnp.float32, batch_size=64
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="single_chunk_start8_zero_init_true",
          batch_size=32,
          query_start_loc=(8, 32),
          distribution=(0, 0, 1),
          seq_lens=(24,),
          zero_initialize_out=True,
      ),
      dict(
          testcase_name="single_chunk_start8_zero_init_false",
          batch_size=32,
          query_start_loc=(8, 32),
          distribution=(0, 0, 1),
          seq_lens=(24,),
          zero_initialize_out=False,
      ),
      dict(
          testcase_name="single_chunk_start3_zero_init_true",
          batch_size=32,
          query_start_loc=(3, 27),
          distribution=(0, 0, 1),
          seq_lens=(24,),
          zero_initialize_out=True,
      ),
      dict(
          testcase_name="single_chunk_start3_zero_init_false",
          batch_size=32,
          query_start_loc=(3, 27),
          distribution=(0, 0, 1),
          seq_lens=(24,),
          zero_initialize_out=False,
      ),
      dict(
          testcase_name="multi_chunk_start3_zero_init_true",
          batch_size=272,
          query_start_loc=(3, 260),
          distribution=(0, 0, 1),
          seq_lens=(257,),
          zero_initialize_out=True,
      ),
      dict(
          testcase_name="multi_chunk_start3_zero_init_false",
          batch_size=272,
          query_start_loc=(3, 260),
          distribution=(0, 0, 1),
          seq_lens=(257,),
          zero_initialize_out=False,
      ),
      dict(
          testcase_name="aligned_start16_unaligned_tail_zero_init_true",
          batch_size=160,
          query_start_loc=(16, 146),
          distribution=(0, 0, 1),
          seq_lens=(130,),
          zero_initialize_out=True,
      ),
      dict(
          testcase_name="aligned_start16_unaligned_tail_zero_init_false",
          batch_size=160,
          query_start_loc=(16, 146),
          distribution=(0, 0, 1),
          seq_lens=(130,),
          zero_initialize_out=False,
      ),
      dict(
          testcase_name="single_seq_batched_start3_zero_init_true",
          batch_size=16,
          query_start_loc=(3, 4),
          distribution=(1, 1, 1),
          seq_lens=(10,),
          zero_initialize_out=True,
      ),
  )
  def test_2d_bf16_single_seq_unaligned_query_start_loc(
      self,
      batch_size,
      query_start_loc,
      distribution,
      seq_lens,
      zero_initialize_out,
  ):
    init_conv, init_rec, base_kwargs = self._make_base_inputs(
        batch_size=batch_size, num_seqs=1
    )
    query_start_loc_arr = jnp.array(query_start_loc, dtype=jnp.int32)
    distribution_arr = jnp.array(distribution, dtype=jnp.int32)
    seq_lens_arr = jnp.array(seq_lens, dtype=jnp.int32)

    (conv_ref, rec_ref), out_ref = gdn_attention_ref(
        conv_state=init_conv,
        recurrent_state=init_rec,
        query_start_loc=query_start_loc_arr,
        distribution=distribution_arr,
        seq_lens=seq_lens_arr,
        **base_kwargs,
    )
    (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
        states=(init_conv.copy(), init_rec.copy()),
        query_start_loc=query_start_loc_arr,
        distribution=distribution_arr,
        seq_lens=seq_lens_arr,
        zero_initialize_out=zero_initialize_out,
        **base_kwargs,
    )

    start, end = query_start_loc
    self.assertEqual(out.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        out[start:end], out_ref[start:end], rtol=2e-2, atol=2e-2
    )
    if zero_initialize_out:
      if start > 0:
        np.testing.assert_array_equal(
            out[:start], jnp.zeros_like(out[:start])
        )
      if end < batch_size:
        np.testing.assert_array_equal(out[end:], jnp.zeros_like(out[end:]))
    np.testing.assert_allclose(conv_out[1], conv_ref[1], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(rec_out[1], rec_ref[1], rtol=3e-2, atol=3e-2)
    np.testing.assert_array_equal(conv_out[0], init_conv[0])
    np.testing.assert_array_equal(rec_out[0], init_rec[0])

  @staticmethod
  def _record_pallas_call(observed, fn, *, out_shape, in_specs, **kwargs):
    del fn, kwargs
    observed.setdefault("pallas_calls", []).append(
        (out_shape[0].shape, in_specs[5] is not None)
    )
    return lambda *_args: (
        jnp.zeros(out_shape[0].shape, out_shape[0].dtype),
        out_shape[1],
    )

  @staticmethod
  def _record_cond(observed, pred, true_fun, false_fun, *operands):
    observed["cond_calls"] = observed.get("cond_calls", 0) + 1
    observed["cond_pred"] = bool(pred)
    return (true_fun if bool(pred) else false_fun)(*operands)

  @staticmethod
  def _forbid_switch(*_args, **_kwargs):
    raise AssertionError("jax.lax.switch should not be called")

  def test_2d_bf16_single_seq_dispatch_selects_expected_out_layout(self):
    sub_align = pltpu.get_tpu_info().num_sublanes * 2
    cases = (
        (
            "full_batch_zero_init_true",
            max(32, sub_align),
            (0, max(32, sub_align)),
            (0, 0, 1),
            (max(32, sub_align),),
            True,
            1,
            True,
            2,
            1,
            True,
        ),
        (
            "aligned_nonzero_zero_init_true",
            128 + sub_align + 16,
            (sub_align, 128 + sub_align + 2),
            (0, 0, 1),
            (130,),
            True,
            1,
            True,
            2,
            1,
            True,
        ),
        (
            "unaligned_zero_init_true",
            max(32, sub_align),
            (3, 27),
            (0, 0, 1),
            (24,),
            True,
            1,
            False,
            3,
            2,
            True,
        ),
        (
            "batched_unaligned_zero_init_true",
            max(32, sub_align),
            (3, 4),
            (1, 1, 1),
            (10,),
            True,
            1,
            False,
            3,
            2,
            True,
        ),
        (
            "batched_aligned_zero_init_true",
            max(32, sub_align),
            (0, 1),
            (1, 1, 1),
            (10,),
            True,
            1,
            False,
            3,
            2,
            True,
        ),
        (
            "aligned_nonzero_zero_init_false",
            128 + sub_align + 16,
            (sub_align, 128 + sub_align + 2),
            (0, 0, 1),
            (130,),
            False,
            1,
            True,
            2,
            1,
            False,
        ),
        (
            "unaligned_zero_init_false",
            max(32, sub_align),
            (3, 27),
            (0, 0, 1),
            (24,),
            False,
            1,
            False,
            3,
            2,
            False,
        ),
        (
            "multi_seq_no_cond_or_switch",
            max(32, sub_align),
            (0, 16, max(32, sub_align)),
            (0, 2, 2),
            (16, 16),
            True,
            0,
            None,
            3,
            2,
            True,
        ),
    )
    for (
        name,
        batch_size,
        query_start_loc,
        distribution,
        seq_lens,
        zero_initialize_out,
        expected_cond_calls,
        expected_pred,
        expected_out_ndim,
        expected_pallas_calls,
        expected_first_zero_init,
    ) in cases:
      with self.subTest(case=name):
        init_conv, init_rec, base_kwargs = self._make_base_inputs(
            batch_size=batch_size, num_seqs=len(seq_lens)
        )
        observed = {}
        fake_pallas = functools.partial(self._record_pallas_call, observed)
        fake_cond = functools.partial(self._record_cond, observed)

        with (
            jax.disable_jit(),
            mock.patch.object(wrapper.pl, "pallas_call", fake_pallas),
            mock.patch.object(jax.lax, "cond", fake_cond),
            mock.patch.object(jax.lax, "switch", self._forbid_switch),
        ):
          wrapper.fused_conv1d_gdn(
              states=(init_conv.copy(), init_rec.copy()),
              query_start_loc=jnp.array(query_start_loc, dtype=jnp.int32),
              distribution=jnp.array(distribution, dtype=jnp.int32),
              seq_lens=jnp.array(seq_lens, dtype=jnp.int32),
              zero_initialize_out=zero_initialize_out,
              **base_kwargs,
          )

        self.assertEqual(observed.get("cond_calls", 0), expected_cond_calls)
        self.assertEqual(observed.get("cond_pred"), expected_pred)
        pallas_calls = observed["pallas_calls"]
        self.assertLen(pallas_calls, expected_pallas_calls)
        for out_shape, _ in pallas_calls:
          self.assertLen(out_shape, expected_out_ndim)
        self.assertEqual(pallas_calls[0][1], expected_first_zero_init)

  def test_2d_bf16_hoists_metadata_outside_cond(self):
    sub_align = pltpu.get_tpu_info().num_sublanes * 2
    batch_size = max(32, sub_align)
    init_conv, init_rec, base_kwargs = self._make_base_inputs(
        batch_size=batch_size, num_seqs=1
    )
    events = []
    orig_batched = wrapper.metadata.compute_batched_seq_metadata
    orig_per_seq = wrapper.metadata.compute_per_seq_metadata

    def _trace_batched(*args, **kwargs):
      events.append("batched_meta")
      return orig_batched(*args, **kwargs)

    def _trace_per_seq(*args, **kwargs):
      events.append("per_seq_meta")
      return orig_per_seq(*args, **kwargs)

    def _trace_cond(pred, true_fun, false_fun, *operands):
      events.append("cond_enter")
      out = (true_fun if bool(pred) else false_fun)(*operands)
      events.append("cond_exit")
      return out

    observed = {}
    fake_pallas = functools.partial(self._record_pallas_call, observed)
    with (
        jax.disable_jit(),
        mock.patch.object(wrapper.pl, "pallas_call", fake_pallas),
        mock.patch.object(jax.lax, "cond", _trace_cond),
        mock.patch.object(
            wrapper.metadata, "compute_batched_seq_metadata", _trace_batched
        ),
        mock.patch.object(
            wrapper.metadata, "compute_per_seq_metadata", _trace_per_seq
        ),
    ):
      wrapper.fused_conv1d_gdn(
          states=(init_conv.copy(), init_rec.copy()),
          query_start_loc=jnp.array((0, batch_size), dtype=jnp.int32),
          distribution=jnp.array((0, 0, 1), dtype=jnp.int32),
          seq_lens=jnp.array((batch_size,), dtype=jnp.int32),
          **base_kwargs,
      )

    self.assertEqual(
        events, ["batched_meta", "per_seq_meta", "cond_enter", "cond_exit"]
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="pure_prefill_2d_out",
          batch_size=128,
          query_start_loc=(0, 128),
          distribution=(0, 1, 1),
          seq_lens=(128,),
      ),
      dict(
          testcase_name="multi_seq_prefill_unaligned_starts",
          batch_size=160,
          query_start_loc=(0, 19, 85, 160),
          distribution=(0, 3, 3),
          seq_lens=(19, 66, 75),
      ),
      dict(
          testcase_name="batched_decode_ge_16",
          batch_size=32,
          query_start_loc=tuple(range(21)),
          distribution=(20, 20, 20),
          seq_lens=(10,) * 20,
      ),
      dict(
          testcase_name="mixed_decode_and_prefill",
          batch_size=160,
          query_start_loc=(0, 1, 2, 3, 4, 37, 160),
          distribution=(4, 6, 6),
          seq_lens=(10, 10, 10, 10, 33, 123),
          mixed_tile_size=None,
      ),
      dict(
          testcase_name="prefill_2d_bf16_compact_chunk8",
          batch_size=32,
          query_start_loc=(0, 5, 32),
          distribution=(0, 2, 2),
          seq_lens=(5, 27),
          mixed_tile_size=8,
      ),
  )
  def test_2d_bf16_e2e_matrix(
      self,
      batch_size,
      query_start_loc,
      distribution,
      seq_lens,
      mixed_tile_size=None,
  ):
    tpu_info = pltpu.get_tpu_info()
    num_seqs = len(seq_lens)
    init_conv, init_rec, base_kwargs = self._make_base_inputs(
        batch_size=batch_size, num_seqs=num_seqs
    )
    self.assertTrue(
        tiling.can_use_2d_bf16(
            base_kwargs["qkv"].dtype,
            batch_size,
            base_kwargs["qkv"].shape[1],
            base_kwargs["d_k"],
            base_kwargs["d_v"],
            num_sublanes=tpu_info.num_sublanes,
            num_lanes=tpu_info.num_lanes,
        )
    )
    query_start_loc_arr = jnp.array(query_start_loc, dtype=jnp.int32)
    distribution_arr = jnp.array(distribution, dtype=jnp.int32)
    seq_lens_arr = jnp.array(seq_lens, dtype=jnp.int32)

    (conv_ref, rec_ref), out_ref = gdn_attention_ref(
        conv_state=init_conv,
        recurrent_state=init_rec,
        query_start_loc=query_start_loc_arr,
        distribution=distribution_arr,
        seq_lens=seq_lens_arr,
        **base_kwargs,
    )
    (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
        states=(init_conv.copy(), init_rec.copy()),
        query_start_loc=query_start_loc_arr,
        distribution=distribution_arr,
        seq_lens=seq_lens_arr,
        mixed_tile_size=mixed_tile_size,
        **base_kwargs,
    )
    num_active = distribution[2]
    active_tokens = query_start_loc[num_active]
    self.assertEqual(out.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        out[:active_tokens], out_ref[:active_tokens], rtol=2e-2, atol=2e-2
    )
    for seq_idx in range(num_active):
      slot = seq_idx + 1
      np.testing.assert_allclose(
          conv_out[slot], conv_ref[slot], rtol=2e-2, atol=2e-2
      )
      np.testing.assert_allclose(
          rec_out[slot], rec_ref[slot], rtol=3e-2, atol=3e-2
      )


if __name__ == "__main__":
  absltest.main()
