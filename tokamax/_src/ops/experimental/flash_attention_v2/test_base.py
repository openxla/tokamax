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
"""Shared correctness tests for varlen Flash Attention v2 implementations."""

from collections.abc import Sequence
import math

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np


def naive_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    lengths: Sequence[int],
    *,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    sm_scale: float | None = None,
    logits_soft_cap: float = 0.0,
    mask_value: float = -math.inf,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    attention_sink=None,
) -> np.ndarray:
  """Independent per-segment FP32 attention reference."""
  t_q, num_q_heads, head_dim = q.shape
  if t_q == 0:
    return np.zeros(q.shape, dtype=np.float32)

  scale = (head_dim**-0.5) if sm_scale is None else sm_scale
  repeats = num_q_heads // k.shape[1]
  pieces = []
  start = 0
  for length in lengths:
    stop = start + length
    if length == 0:
      continue
    qs = q[start:stop].astype(jnp.float32)
    ks = jnp.repeat(k[start:stop].astype(jnp.float32), repeats, axis=1)
    vs = jnp.repeat(v[start:stop].astype(jnp.float32), repeats, axis=1)
    scores = jnp.einsum(
        "qhd,khd->hqk", qs, ks, precision=jax.lax.Precision.HIGHEST
    )
    eff_scale = scale
    if q_scale is not None:
      eff_scale = eff_scale * jnp.asarray(q_scale, dtype=jnp.float32)
    if k_scale is not None:
      eff_scale = eff_scale * jnp.asarray(k_scale, dtype=jnp.float32)
    scores = scores * eff_scale
    if logits_soft_cap:
      scores = logits_soft_cap * jnp.tanh(scores / logits_soft_cap)
    qi = jnp.arange(length)[:, None]
    ki = jnp.arange(length)[None, :]
    valid = jnp.ones((length, length), dtype=jnp.bool_)
    if causal:
      valid &= ki <= qi
    if window_size[0] >= 0:
      valid &= ki >= qi - window_size[0]
    if window_size[1] >= 0:
      valid &= ki <= qi + window_size[1]
    scores = jnp.where(valid, scores, mask_value)
    if attention_sink is not None:
      sink = jnp.full((*scores.shape[:-1], 1), attention_sink, jnp.float32)
      probs = jax.nn.softmax(jnp.concatenate((scores, sink), axis=-1), axis=-1)[
          ..., :-1
      ]
    else:
      probs = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum(
        "hqk,khd->qhd", probs, vs, precision=jax.lax.Precision.HIGHEST
    )
    if v_scale is not None:
      out = out * jnp.asarray(v_scale, dtype=jnp.float32)
    pieces.append(np.asarray(out, dtype=np.float32))
    start = stop

  valid_out = (
      np.concatenate(pieces, axis=0)
      if pieces
      else np.zeros((0, num_q_heads, head_dim), dtype=np.float32)
  )
  if t_q > valid_out.shape[0]:
    pad = np.zeros(
        (t_q - valid_out.shape[0], num_q_heads, head_dim), dtype=np.float32
    )
    valid_out = np.concatenate([valid_out, pad], axis=0)
  return valid_out


def make_inputs(
    *,
    lengths: Sequence[int],
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: jnp.dtype = jnp.bfloat16,
    pad_tokens: int = 0,
    pad_cu_seqlens: int = 0,
    seed: int = 42,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Creates deterministic packed Q, K, V and cumulative length arrays."""
  valid_tokens = sum(lengths)
  total_tokens = valid_tokens + pad_tokens
  keys = jax.random.split(jax.random.key(seed), 3)
  q = jax.random.normal(keys[0], (total_tokens, num_q_heads, head_dim), dtype)
  k = jax.random.normal(keys[1], (total_tokens, num_kv_heads, head_dim), dtype)
  v = jax.random.normal(keys[2], (total_tokens, num_kv_heads, head_dim), dtype)
  boundaries = np.array([0, *np.cumsum(lengths)], dtype=np.int32)
  if pad_cu_seqlens > 0:
    boundaries = np.pad(boundaries, (0, pad_cu_seqlens), mode="edge")
  cu = jnp.asarray(boundaries, dtype=jnp.int32)
  return q, k, v, cu, cu


class FlashAttentionV2TestBase(parameterized.TestCase):
  """Shared correctness test cases for FlashAttentionV2 implementations."""

  def __init__(self, *args, attention_fn):
    super().__init__(*args)
    self._attention_fn = attention_fn

  @parameterized.named_parameters(
      dict(
          testcase_name="vit_d64_non_causal_padded",
          head_dim=64,
          num_q_heads=16,
          num_kv_heads=16,
          lengths=(63, 129, 257),
          pad_tokens=63,
          pad_cu_seqlens=4,
          options=dict(causal=False),
      ),
      dict(
          testcase_name="vit_d72_non_causal",
          head_dim=72,
          num_q_heads=16,
          num_kv_heads=16,
          lengths=(63, 257),
          pad_tokens=0,
          pad_cu_seqlens=2,
          options=dict(causal=False),
      ),
      dict(
          testcase_name="vit_d80_non_causal",
          head_dim=80,
          num_q_heads=16,
          num_kv_heads=16,
          lengths=(128, 256),
          pad_tokens=0,
          pad_cu_seqlens=0,
          options=dict(causal=False),
      ),
      dict(
          testcase_name="vit_d128_non_causal",
          head_dim=128,
          num_q_heads=12,
          num_kv_heads=12,
          lengths=(128, 384),
          pad_tokens=0,
          pad_cu_seqlens=0,
          options=dict(causal=False),
      ),
      dict(
          testcase_name="d192_folds2_scales_finite_mask",
          head_dim=192,
          num_q_heads=16,
          num_kv_heads=16,
          lengths=(129, 255),
          pad_tokens=0,
          pad_cu_seqlens=0,
          options=dict(
              causal=True,
              q_scale=0.9,
              k_scale=1.1,
              v_scale=0.85,
              mask_value=-1e4,
          ),
      ),
      dict(
          testcase_name="d256_causal",
          head_dim=256,
          num_q_heads=16,
          num_kv_heads=16,
          lengths=(512,),
          pad_tokens=0,
          pad_cu_seqlens=0,
          options=dict(causal=True),
      ),
      dict(
          testcase_name="gqa_window_softcap_sink",
          head_dim=128,
          num_q_heads=16,
          num_kv_heads=4,
          lengths=(63, 449),
          pad_tokens=0,
          pad_cu_seqlens=0,
          options=dict(
              causal=True,
              window_size=(127, 63),
              logits_soft_cap=30.0,
              attention_sink=0.3,
          ),
      ),
  )
  def test_matches_reference(
      self,
      *,
      head_dim: int,
      num_q_heads: int,
      num_kv_heads: int,
      lengths: Sequence[int],
      pad_tokens: int,
      pad_cu_seqlens: int,
      options: dict,
  ):
    q, k, v, cu_q, cu_kv = make_inputs(
        lengths=lengths,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        pad_tokens=pad_tokens,
        pad_cu_seqlens=pad_cu_seqlens,
    )
    actual = jax.jit(lambda q, k, v, cq, ck: self._attention_fn(
        q, k, v, cq, ck, **options
    ))(q, k, v, cu_q, cu_kv)
    expected = naive_reference(q, k, v, lengths, **options)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        expected,
        atol=0.015,
        rtol=0.015,
    )

  def test_empty_tokens(self):
    q = jnp.zeros((0, 16, 64), dtype=jnp.bfloat16)
    cu = jnp.zeros((2,), dtype=jnp.int32)
    out = jax.jit(self._attention_fn)(q, q, q, cu, cu)
    self.assertEqual(out.shape, q.shape)
    self.assertEqual(out.dtype, q.dtype)
