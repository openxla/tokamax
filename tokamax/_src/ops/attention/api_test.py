# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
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
import functools
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax import export
from jax.extend import backend
import jax.numpy as jnp
from tokamax._src import batching
from tokamax._src import gpu_utils
from tokamax._src import hlo_utils
from tokamax._src import jaxtyping
from tokamax._src import numerics
from tokamax._src import shape as shape_lib
from tokamax._src.ops.attention import api

try:
  from tokamax._src.ops.attention import pallas_mosaic_tpu  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]
except ImportError:
  pallas_mosaic_tpu = None

_CUDNN_CUSTOM_CALL_TARGET = 'custom_call_target="__cudnn'


class DotProductAttentionTest(parameterized.TestCase):
  IMPL = None

  def setUp(self):
    super().setUp()

  # Tests derived from JAX `nn_test`.
  # pylint: disable=invalid-name
  @parameterized.product(
      dtype=[jnp.bfloat16, jnp.float16],
      group_num=[1, 2, 4],
      use_vmap=[False, True],
  )
  def test_dot_product_attention(self, dtype, group_num, use_vmap):

    if jax.default_backend() == 'tpu' and self.IMPL == 'mosaic':
      if dtype == jnp.float16:
        self.skipTest(
            'FP16 precision is not supported on Mosaic TPU attention.'
        )

    B, S, T, N, H, G = 2, 128, 128, 4, 64, group_num
    q = jax.ShapeDtypeStruct((B, T, N, H), dtype)
    k = jax.ShapeDtypeStruct((B, S, N // G, H), dtype)
    v = jax.ShapeDtypeStruct((B, S, N // G, H), dtype)
    dout = jax.ShapeDtypeStruct((B, T, N, H), dtype)
    q, k, v, dout = numerics.random_initialize((q, k, v, dout))
    bias = None
    mask = None

    sdpa_ref = functools.partial(
        jax.nn.dot_product_attention, implementation='xla'
    )
    sdpa_ans = functools.partial(
        api.dot_product_attention, implementation=self.IMPL
    )
    if use_vmap:
      sdpa_ans = jax.vmap(sdpa_ans, in_axes=(0, 0, 0, None, None), out_axes=0)

    # For testing purposes, we call the non-GQA version without vmap in the
    # reference code
    with shape_lib.upcast_broadcast():
      k_ref = jnp.repeat(k, G, axis=2)
      v_ref = jnp.repeat(v, G, axis=2)

    out_ref, sdpa_vjp_ref = jax.vjp(sdpa_ref, q, k_ref, v_ref, bias, mask)
    out_ans, sdpa_vjp_ans = jax.vjp(sdpa_ans, q, k, v, bias, mask)

    dQ_ref, dK_ref, dV_ref = sdpa_vjp_ref(dout)[:3]
    dQ_ans, dK_ans, dV_ans = sdpa_vjp_ans(dout)[:3]
    dK_ref = dK_ref.reshape(B, S, N // G, G, H).sum(axis=3)
    dV_ref = dV_ref.reshape(B, S, N // G, G, H).sum(axis=3)

    chex.assert_trees_all_close(out_ans, out_ref, atol=0.01, rtol=0.01)
    chex.assert_trees_all_close(dQ_ans, dQ_ref, rtol=0.01, atol=0.01)
    chex.assert_trees_all_close(dK_ans, dK_ref, rtol=0.01, atol=0.01)
    chex.assert_trees_all_close(dV_ans, dV_ref, rtol=0.01, atol=0.01)

    args = hlo_utils.get_bound_args(sdpa_ans, q, k, v, bias, mask)
    self.assertLen(args, 1)

    if self.IMPL is not None:
      implementation = (
          self.IMPL + f'_{jax.default_backend()}'
          if self.IMPL == 'mosaic'
          else self.IMPL
      )
      impl = api.IMPLEMENTATIONS[implementation]
      self.assertIsInstance(args[0].op, impl.__class__)

    array_type = (
        batching.BatchedShapeDtype if use_vmap else jax.ShapeDtypeStruct
    )
    args = args[0].arguments
    self.assertIsInstance(args['q'], array_type)
    self.assertIsInstance(args['k'], array_type)
    self.assertIsInstance(args['v'], array_type)

  def test_symbolic_export(self):
    if self.IMPL != 'xla':
      self.skipTest('Symbolic export only supported for XLA.')

    x = jax.ShapeDtypeStruct((2, 16, 4, 64), jnp.bfloat16)
    batch, seq_len, num_heads, num_channels = x.shape
    bias = jax.ShapeDtypeStruct((batch, num_heads, 1, seq_len), jnp.bfloat16)
    x, bias = numerics.random_initialize((x, bias))

    @jax.jit
    def f(x, bias):
      return api.dot_product_attention(x, x, x, bias=bias, implementation='xla')

    out = f(x, bias)

    b_symbolic, seq_symbolic = export.symbolic_shape('b,s')

    x_shape = jax.ShapeDtypeStruct(
        (b_symbolic, seq_symbolic, num_heads, num_channels), x.dtype
    )
    b_shape = jax.ShapeDtypeStruct(
        (b_symbolic, num_heads, 1, seq_symbolic), bias.dtype
    )

    # Disable jaxtyping to due to
    # https://github.com/patrick-kidger/jaxtyping/issues/338
    with jaxtyping.disable_jaxtyping():
      exported = export.export(f)(x_shape, b_shape)

    serialized = exported.serialize()
    f_roundtrip = export.deserialize(serialized)
    out_roundtrip = jax.jit(f_roundtrip.call)(x, bias)
    chex.assert_trees_all_close(out, out_roundtrip)

  @parameterized.product(
      mask_mode=[
          'bias',
          'causal',
          'padding',
          'custom',
          ('causal', 'padding'),
          ('custom', 'padding'),
          ('bias', 'causal'),
          ('causal', 'sliding_window'),
          ('causal', 'custom'),
      ],
  )
  def testDotProductAttentionMask(self, mask_mode):
    if isinstance(mask_mode, str):
      mask_mode = (mask_mode,)

    if jax.default_backend() == 'tpu' and self.IMPL == 'mosaic':
      # TODO: Remove once bias is supported.
      if 'bias' in mask_mode:
        self.skipTest('Bias is not supported on Mosaic TPU attention.')
      # TODO: Remove once padding is supported.
      if 'padding' in mask_mode:
        self.skipTest('Padding is not supported on Mosaic TPU attention.')
      # TODO: Remove once sliding window is supported.
      if 'sliding_window' in mask_mode:
        self.skipTest(
            'Sliding window is not supported on Mosaic TPU attention.'
        )

    dtype = jnp.bfloat16
    cudnn_bias = self.IMPL == 'cudnn' and 'bias' in mask_mode
    B, S, T, N, H = (1 if cudnn_bias else 2), 256, 256, 4, 64

    q = jax.ShapeDtypeStruct((B, T, N, H), dtype)
    k = jax.ShapeDtypeStruct((B, S, N, H), dtype)
    v = jax.ShapeDtypeStruct((B, S, N, H), dtype)
    dout = jax.ShapeDtypeStruct((B, T, N, H), dtype)
    bias, mask = None, None
    q_seqlen, kv_seqlen = None, None
    window_size = None

    is_causal = 'causal' in mask_mode
    if 'padding' in mask_mode:
      q_seqlen = jnp.array([T // 2, T // 4], dtype=jnp.int32)
      kv_seqlen = jnp.array([S // 4, S // 2], dtype=jnp.int32)
    if 'custom' in mask_mode:
      # Use a checkerboard mask as the custom mask to ensure it differs from
      # a standard causal mask to test causal and custom together work.
      custom_mask = (jnp.arange(T)[:, None] + jnp.arange(S)[None, :]) % 2 == 0
      mask = jnp.broadcast_to(custom_mask[None, None, :, :], (B, 1, T, S))
    if 'bias' in mask_mode:
      bias = jax.ShapeDtypeStruct((1, N, T, S), dtype)
    if 'sliding_window' in mask_mode:
      window_size = (3, 2) if is_causal else (3, 0)

    sdpa_ref = functools.partial(
        jax.nn.dot_product_attention, is_causal=is_causal, implementation='xla'
    )
    sdpa_ans = functools.partial(
        api.dot_product_attention, is_causal=is_causal, implementation=self.IMPL
    )

    args = (q, k, v, bias, mask)
    args, dout = numerics.random_initialize((args, dout))

    # Convert the kargs to positional args for the jax.vjp.
    fn_ref = lambda q, k, v, b, m, qs, kvs: sdpa_ref(
        q,
        k,
        v,
        b,
        m,
        query_seq_lengths=qs,
        key_value_seq_lengths=kvs,
        local_window_size=window_size,
    )

    def fn_ans(q, k, v, b, m, qs, kvs):
      out = sdpa_ans(
          q,
          k,
          v,
          b,
          m,
          query_seq_lengths=qs,
          key_value_seq_lengths=kvs,
          local_window_size=window_size,
      )
      # The JAX implementation zeroes output rows in the padding region.
      if qs is not None:
        mask = jnp.arange(0, T)[None, :] < qs[:, None]
        out *= mask[:, :, None, None]
      return out

    out_ref, sdpa_vjp_ref = jax.vjp(fn_ref, *args, q_seqlen, kv_seqlen)
    out_ans, sdpa_vjp_ans = jax.vjp(fn_ans, *args, q_seqlen, kv_seqlen)
    dQ_ref, dK_ref, dV_ref, dbias_ref = sdpa_vjp_ref(dout)[:4]
    dQ_ans, dK_ans, dV_ans, dbias_ans = sdpa_vjp_ans(dout)[:4]

    chex.assert_trees_all_close(out_ans, out_ref, atol=0.01, rtol=0.01)
    chex.assert_trees_all_close(dQ_ans, dQ_ref, rtol=0.02, atol=0.02)
    chex.assert_trees_all_close(dK_ans, dK_ref, rtol=0.02, atol=0.02)
    chex.assert_trees_all_close(dV_ans, dV_ref, rtol=0.01, atol=0.015)
    chex.assert_trees_all_close(dbias_ans, dbias_ref, rtol=0.05, atol=0.05)

  @parameterized.product(batch_size=[1, 16], use_vmap=[False, True])
  def test_dot_product_attention_bias_gradient(self, batch_size, use_vmap):
    if jax.default_backend() == 'tpu' and self.IMPL == 'mosaic':
      # TODO: Remove once a learnable bias is supported on Mosaic
      # TPU attention.
      self.skipTest('Bias is not supported on Mosaic TPU attention.')

    dtype = jnp.bfloat16
    B, S, N, H = batch_size, 128, 4, 64
    x = jax.ShapeDtypeStruct((B, S, N, H), dtype)
    bias = jax.ShapeDtypeStruct((B, N, S, S), dtype=dtype)
    x, bias = numerics.random_initialize((x, bias))
    mask = jnp.ones((1, 1, S), dtype=jnp.bool_)

    def attention(impl, x, bias, mask):
      return impl(
          query=x,
          key=x,
          value=x,
          bias=bias,
          mask=mask,
          is_causal=False,
      )

    attn_ref = functools.partial(
        attention,
        functools.partial(jax.nn.dot_product_attention, implementation='xla'),
    )
    attn_ans = functools.partial(
        attention,
        functools.partial(api.dot_product_attention, implementation=self.IMPL),
    )
    if use_vmap:
      attn_batched_ref = jax.vmap(attn_ref, in_axes=(0, 0, None))
      attn_batched_ans = jax.vmap(attn_ans, in_axes=(0, 0, None))
    else:
      attn_batched_ref = attn_ref
      attn_batched_ans = attn_ans

    fwd_ref = jax.jit(attn_batched_ref)
    fwd_ans = jax.jit(attn_batched_ans)
    y_ref = fwd_ref(x, bias, mask)
    y_ans = fwd_ans(x, bias, mask)
    chex.assert_trees_all_close(y_ans, y_ref, atol=0.01, rtol=0.01)

    @jax.jit
    def bwd_ref(x, bias, mask):
      _, f_vjp = jax.vjp(attn_ref, x, bias, mask)
      return f_vjp(x)

    @jax.jit
    def bwd_ans(x, bias, mask):
      _, f_vjp = jax.vjp(attn_ans, x, bias, mask)
      return f_vjp(x)

    _, dbias_ref, _ = bwd_ref(x, bias, mask)
    _, dbias_ans, _ = bwd_ans(x, bias, mask)
    chex.assert_trees_all_close(dbias_ans, dbias_ref, rtol=0.25, atol=0.25)

  @parameterized.parameters('fwd', 'fwd_bwd')
  def test_memory_scaling(self, mode):
    if self.IMPL in (None, 'cudnn'):
      self.skipTest(
          'Memory scaling guarantees not made for this implementation'
      )
    # TODO: Fwd+bwd pass for mosaic TPU is O(N^2).
    if (
        jax.default_backend() == 'tpu'
        and self.IMPL == 'mosaic'
        and mode == 'fwd_bwd'
    ):
      self.skipTest(
          'Skip test. Memory scaling for fwd+bwd for mosaic TPU is O(N^2).'
      )

    seq_len = 1024
    scale = 4
    x = jnp.ones((1, seq_len, 16, 128), dtype=jnp.bfloat16)
    x_scale = jnp.ones((1, seq_len * scale, 16, 128), dtype=jnp.bfloat16)

    fwd_fn = lambda x: api.dot_product_attention(
        x, x, x, implementation=self.IMPL
    )
    bwd_fn = lambda x: jax.vjp(fwd_fn, x)[1](x)
    f = jax.jit(fwd_fn) if mode == 'fwd' else jax.jit(bwd_fn)

    assert (mem0 := f.lower(x).compile().memory_analysis()) is not None
    assert (mem1 := f.lower(x_scale).compile().memory_analysis()) is not None
    mem_increase = mem1.peak_memory_in_bytes / mem0.peak_memory_in_bytes

    if self.IMPL == 'xla':
      self.assertBetween(
          mem_increase, minv=(scale**2) * 0.5, maxv=(scale**2) * 1.5
      )
    else:
      self.assertBetween(mem_increase, minv=(scale * 0.25), maxv=(scale * 1.5))


# pylint: enable=invalid-name


class DotProductAttentionMosaicTest(DotProductAttentionTest):
  IMPL = 'mosaic'

  def setUp(self):
    super().setUp()
    match jax.default_backend():
      case 'gpu':
        pass
      case 'tpu':
        pass
      case _:
        self.skipTest(
            'Skip test. Mosaic implementation is not supported on this'
            ' platform.'
        )

  @parameterized.parameters('fwd', 'fwd_bwd')
  def test_sm80_seq_lengths_linear_memory_scaling(self, mode):
    if jax.default_backend() != 'gpu' or not gpu_utils.is_sm80():
      self.skipTest('SM80 sequence-length linear memory scaling test.')

    seq_len = 1024
    scale = 4
    x0 = jax.ShapeDtypeStruct((2, seq_len, 16, 128), jnp.bfloat16)
    x1 = jax.ShapeDtypeStruct((2, seq_len * scale, 16, 128), jnp.bfloat16)
    q_len = jax.ShapeDtypeStruct((2,), jnp.int32)
    kv_len = jax.ShapeDtypeStruct((2,), jnp.int32)

    def fwd_fn(x, ql, kvl):
      return api.dot_product_attention(
          x,
          x,
          x,
          is_causal=True,
          query_seq_lengths=ql,
          key_value_seq_lengths=kvl,
          implementation='mosaic',
      )

    bwd_fn = lambda x, ql, kvl: jax.vjp(fwd_fn, x, ql, kvl)[1](x)
    f = jax.jit(fwd_fn) if mode == 'fwd' else jax.jit(bwd_fn)

    assert (mem0 := f.lower(x0, q_len, kv_len).compile().memory_analysis())
    assert (mem1 := f.lower(x1, q_len, kv_len).compile().memory_analysis())
    mem_increase = mem1.peak_memory_in_bytes / mem0.peak_memory_in_bytes
    self.assertBetween(mem_increase, minv=(scale * 0.25), maxv=(scale * 1.5))


class DotProductAttentionTritonTest(DotProductAttentionTest):
  IMPL = 'triton'

  def setUp(self):
    super().setUp()
    if not gpu_utils.has_triton_support():
      self.skipTest('Triton not supported on this platform.')


class DotProductAttentionCudnnTest(DotProductAttentionTest):
  IMPL = 'cudnn'

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'gpu':
      self.skipTest(f'cuDNN only supported on GPU, not {jax.default_backend()}')
    if gpu_utils.is_sm100():
      # cuDNN deterministic algorithms are not supported on Blackwell below 9.18.0.
      xla_flags = os.environ.get('XLA_FLAGS', '')
      if '--xla_gpu_deterministic_ops' in xla_flags.split():
        self.skipTest(
            'Deterministic cuDNN SDPA not supported on Blackwell with current'
            ' cuDNN version.'
        )

  def test_impl_in_hlo(self):
    fn = functools.partial(api.dot_product_attention, implementation=self.IMPL)  # pyrefly: ignore[bad-argument-type]
    x = jax.ShapeDtypeStruct((2, 256, 4, 64), dtype=jnp.bfloat16)
    lowered = jax.jit(fn).lower(x, x, x)
    self.assertIsNotNone(hlo := lowered.compiler_ir('hlo'))
    self.assertIn(_CUDNN_CUSTOM_CALL_TARGET, hlo.as_hlo_text())


class DotProductAttentionXlaTest(DotProductAttentionTest):
  IMPL = 'xla'

  def test_precision(self):
    if jax.default_backend() == 'cpu':
      self.skipTest('XLA:CPU does not properly respect precision.')

    x = jax.ShapeDtypeStruct((1, 16, 2, 16), jnp.float32)
    x = numerics.random_initialize(x)

    @functools.partial(jax.jit, static_argnames=['precision'])
    def f(x, precision):
      return api.dot_product_attention(
          x, x, x, implementation='xla', precision=precision
      )

    out_1 = f(x, jax.lax.Precision.HIGHEST)
    out_2 = f(x, jax.lax.DotAlgorithmPreset.BF16_BF16_F32)
    equal = bool(jnp.array_equal(out_1, out_2))
    self.assertFalse(equal)

  def test_no_batch_dim(self):
    x = jax.ShapeDtypeStruct((1, 16, 2, 16), jnp.float32)
    bias = jax.ShapeDtypeStruct((1, 2, 16, 16), jnp.float32)
    mask = jax.ShapeDtypeStruct((1, 1, 16, 16), jnp.bool_)
    q, k, v, dout, bias, mask = numerics.random_initialize(
        (x, x, x, x, bias, mask)
    )
    q_seqlen = jnp.array([8])
    kv_seqlen = jnp.array([12])
    args = (q, k, v, bias, mask, q_seqlen, kv_seqlen)

    fn = lambda q, k, v, b, m, qs, kvs: api.dot_product_attention(
        q,
        k,
        v,
        bias=b,
        mask=m,
        query_seq_lengths=qs,
        key_value_seq_lengths=kvs,
        precision=jax.lax.Precision.HIGHEST,
        implementation='xla',
    )
    out_b, vjp_b = jax.vjp(fn, *args)
    grads_b = vjp_b(dout)[:4]

    squeeze = functools.partial(jnp.squeeze, axis=0)
    out, vjp = jax.vjp(fn, *map(squeeze, args))
    grads = vjp(squeeze(dout))[:4]

    chex.assert_trees_all_close(out, squeeze(out_b))
    chex.assert_trees_all_close(grads, tuple(map(squeeze, grads_b)))

  def test_multidimensional_batch_seq_lengths(self):
    batch_dim_0 = 2
    batch_dim_1 = 3
    seq_len = 16
    num_heads = 2
    head_dim = 32
    total_batch = batch_dim_0 * batch_dim_1
    shape_2d = (batch_dim_0, batch_dim_1, seq_len, num_heads, head_dim)
    shape_1d = (total_batch, seq_len, num_heads, head_dim)

    q_input = jax.random.normal(jax.random.key(10), shape_2d, dtype=jnp.float32)
    k_input = jax.random.normal(jax.random.key(11), shape_2d, dtype=jnp.float32)
    v_input = jax.random.normal(jax.random.key(12), shape_2d, dtype=jnp.float32)

    query_seq_lengths = jnp.array([[4, 8, 12], [6, 10, 16]], dtype=jnp.int32)
    kv_seq_lengths = jnp.array([[6, 10, 14], [8, 12, 16]], dtype=jnp.int32)

    q_flat = jnp.reshape(q_input, shape_1d)
    k_flat = jnp.reshape(k_input, shape_1d)
    v_flat = jnp.reshape(v_input, shape_1d)
    q_len_flat = jnp.reshape(query_seq_lengths, (total_batch,))
    kv_len_flat = jnp.reshape(kv_seq_lengths, (total_batch,))

    expected_out_flat = api.dot_product_attention(
        q_flat,
        k_flat,
        v_flat,
        query_seq_lengths=q_len_flat,
        key_value_seq_lengths=kv_len_flat,
        implementation='xla',
    )
    expected_out = jnp.reshape(expected_out_flat, shape_2d)

    actual_out = api.dot_product_attention(
        q_input,
        k_input,
        v_input,
        query_seq_lengths=query_seq_lengths,
        key_value_seq_lengths=kv_seq_lengths,
        implementation='xla',
    )
    self.assertTrue(
        jnp.allclose(actual_out, expected_out, atol=1e-3, rtol=1e-3)
    )

  @parameterized.parameters(
      ('xla', 4),
      ('xla_chunked', 2048),
  )
  def test_all_masked_query_row(
      self, implementation: api.Implementation, seq_k: int
  ):
    query = jax.random.normal(
        jax.random.key(0), (1, 4, 1, 32), dtype=jnp.float32
    )
    key_arr = jax.random.normal(
        jax.random.key(1), (1, seq_k, 1, 32), dtype=jnp.float32
    )
    val_arr = jax.random.normal(
        jax.random.key(2), (1, seq_k, 1, 32), dtype=jnp.float32
    )
    # Mask out row 1 entirely.
    mask = (
        jnp.ones((1, 1, 4, seq_k), dtype=jnp.bool_).at[:, :, 1, :].set(False)
    )

    sdpa_fn = functools.partial(
        api.dot_product_attention,
        mask=mask,
        implementation=implementation,
    )
    out, vjp_fn = jax.vjp(sdpa_fn, query, key_arr, val_arr)
    chex.assert_tree_all_finite(out)
    chex.assert_trees_all_close(
        out[:, 1, :, :], jnp.zeros_like(out[:, 1, :, :])
    )
    dquery, dkey, dvalue = vjp_fn(jnp.ones_like(out))
    chex.assert_tree_all_finite((dquery, dkey, dvalue))
    chex.assert_trees_all_close(
        dquery[:, 1, :, :], jnp.zeros_like(dquery[:, 1, :, :])
    )

  def test_combine_partial_results_all_masked(self):
    num_chunks = 2
    batch, seq_len, num_heads, head_dim = 1, 4, 1, 32
    out_partial = jnp.zeros(
        (num_chunks, batch, seq_len, num_heads, head_dim), dtype=jnp.float32
    )
    m_arr = jnp.zeros(
        (num_chunks, batch, num_heads, seq_len), dtype=jnp.float32
    ).at[:, :, :, 1].set(-float('inf'))
    l_arr = jnp.ones(
        (num_chunks, batch, num_heads, seq_len), dtype=jnp.float32
    ).at[:, :, :, 1].set(0.0)
    for normalize in (True, False):
      combined_out, (_, l_sum) = api.base.combine_partial_results(
          out_partial, (m_arr, l_arr), normalize_output=normalize
      )
      chex.assert_tree_all_finite(combined_out)
      chex.assert_trees_all_close(
          combined_out[:, 1, :, :], jnp.zeros_like(combined_out[:, 1, :, :])
      )
      chex.assert_tree_all_finite(l_sum)

  def test_softmax_unnormalized_all_masked(self):
    x_arr = jnp.array([[-float('inf'), -float('inf')]], dtype=jnp.float32)
    out, _ = api.base._softmax(x_arr, normalize=False)
    chex.assert_tree_all_finite(out)
    chex.assert_trees_all_close(out, jnp.zeros_like(out))
    (_, _), (x_dot, _) = api.base._softmax_jvp(
        False, (x_arr,), (jnp.ones_like(x_arr),)
    )
    chex.assert_tree_all_finite(x_dot)


class DotProductAttentionXlaChunkedTest(DotProductAttentionTest):
  IMPL = 'xla_chunked'


class DotProductAttentionVirtualTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if pallas_mosaic_tpu is None or 'mosaic_tpu' not in api.IMPLEMENTATIONS:
      self.skipTest('mosaic_tpu backend is not linked in this build.')

  @parameterized.parameters('mosaic', 'mosaic_tpu', None, 'callable')
  def test_virtual_tpu_lowering_on_cpu(self, impl_mode):
    assert pallas_mosaic_tpu is not None
    implementation = (
        pallas_mosaic_tpu.PallasMosaicTpuFlashAttention()
        if impl_mode == 'callable'
        else impl_mode
    )
    cpu_device = jax.devices('cpu')[0]
    tpu_v7 = jax.sharding.AbstractDevice(
        device_kind='TPU7x', num_cores=1, platform='tpu'
    )
    abstract_mesh = jax.sharding.AbstractMesh(
        (2,),
        ('x',),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=tpu_v7,
    )
    sharding = jax.sharding.NamedSharding(
        abstract_mesh, jax.sharding.PartitionSpec('x', None, None, None)
    )
    q_sds = jax.ShapeDtypeStruct(
        (2, 256, 4, 128), jnp.bfloat16, sharding=sharding
    )
    kv_sds = jax.ShapeDtypeStruct(
        (2, 256, 2, 128), jnp.bfloat16, sharding=sharding
    )

    def loss_fn(q, k, v):
      return jnp.sum(
          api.dot_product_attention(
              q,
              k,
              v,
              is_causal=True,
              implementation=implementation,
              q_sharding=sharding,
          )
      )

    with mock.patch.object(
        backend, 'get_default_device', return_value=cpu_device
    ):
      lowered = (
          jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2)))
          .trace(q_sds, kv_sds, kv_sds)
          .lower(lowering_platforms=('tpu',))
      )
      self.assertIn('tpu_custom_call', lowered.as_text())

  def test_virtual_tpu_abstract_mesh_num_cores_none_and_v4_fallback(self):
    cpu_device = jax.devices('cpu')[0]
    tpu_v7_none_cores = jax.sharding.AbstractDevice(
        device_kind='TPU7x', num_cores=None, platform='tpu'
    )
    mesh_v7 = jax.sharding.AbstractMesh(
        (2,),
        ('x',),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=tpu_v7_none_cores,
    )
    tpu_v4 = jax.sharding.AbstractDevice(
        device_kind='TPU v4', num_cores=2, platform='tpu'
    )
    mesh_v4 = jax.sharding.AbstractMesh(
        (2,),
        ('x',),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=tpu_v4,
    )
    q_sds = jax.ShapeDtypeStruct((2, 256, 4, 128), jnp.bfloat16)
    kv_sds = jax.ShapeDtypeStruct((2, 256, 2, 128), jnp.bfloat16)

    with mock.patch.object(
        backend, 'get_default_device', return_value=cpu_device
    ):
      with jax.sharding.use_abstract_mesh(mesh_v7):
        lowered_v7 = (
            jax.jit(
                jax.value_and_grad(
                    lambda q, k, v: jnp.sum(
                        api.dot_product_attention(
                            q, k, v, is_causal=True, implementation='mosaic'
                        )
                    ),
                    argnums=(0, 1, 2),
                )
            )
            .trace(q_sds, kv_sds, kv_sds)
            .lower(lowering_platforms=('tpu',))
        )
        self.assertIn('tpu_custom_call', lowered_v7.as_text())

      with jax.sharding.use_abstract_mesh(mesh_v4):
        with self.assertRaisesRegex(
            NotImplementedError, 'Not supported on TPU v4'
        ):
          jax.jit(
              lambda q, k, v: api.dot_product_attention(
                  q, k, v, is_causal=True, implementation='mosaic'
              )
          ).trace(q_sds, kv_sds, kv_sds)

        lowered_default = (
            jax.jit(
                lambda q, k, v: api.dot_product_attention(
                    q, k, v, is_causal=True, implementation=None
                )
            )
            .trace(q_sds, kv_sds, kv_sds)
            .lower(lowering_platforms=('tpu',))
        )
        self.assertNotIn('tpu_custom_call', lowered_default.as_text())

  def test_mosaic_missing_backend_falls_back_on_default_or_sequence(self):
    cpu_device = jax.devices('cpu')[0]
    with jax.default_device(cpu_device):
      q_arr = jnp.ones((1, 16, 2, 32), jnp.bfloat16)
    self.assertEqual(q_arr.devices(), {cpu_device})
    impls_without_tpu = {
        k: v for k, v in api.IMPLEMENTATIONS.items() if k != 'mosaic_tpu'
    }
    with (
        mock.patch.object(
            backend, 'get_default_device', return_value=cpu_device
        ),
        mock.patch.object(api, 'IMPLEMENTATIONS', impls_without_tpu),
    ):
      out_default = api.dot_product_attention(
          q_arr, q_arr, q_arr, implementation=None
      )
      self.assertEqual(out_default.shape, q_arr.shape)
      out_seq = api.dot_product_attention(
          q_arr, q_arr, q_arr, implementation=('mosaic', 'xla')
      )
      self.assertEqual(out_seq.shape, q_arr.shape)
      out_tpu_seq = api.dot_product_attention(
          q_arr, q_arr, q_arr, implementation=('mosaic_tpu', 'xla')
      )
      self.assertEqual(out_tpu_seq.shape, q_arr.shape)
      with self.assertRaises(ValueError):
        api.dot_product_attention(q_arr, q_arr, q_arr, implementation='mosaic')
      with self.assertRaises(ValueError):
        api.dot_product_attention(
            q_arr, q_arr, q_arr, implementation='mosaic_tpu'
        )
      with self.assertRaises((TypeError, ValueError)):
        api.dot_product_attention(
            q_arr,
            q_arr,
            q_arr,
            implementation=(  # pyrefly: ignore[bad-argument-type]
                'nonexistent',
                'xla',
            ),
        )

      # Mixed-device concrete inputs fall back to default_device instead of
      # failing `infer_device_kind_from_args`.
      fake_gpu = mock.Mock(
          spec=jax.Device, platform='gpu', device_kind='NVIDIA H100'
      )
      mixed_key = mock.Mock(
          spec=jax.Array,
          shape=q_arr.shape,
          dtype=q_arr.dtype,
          devices=mock.Mock(return_value={fake_gpu}),
      )
      with self.assertRaises(ValueError):
        api.op.infer_device_kind_from_args((q_arr, mixed_key))
      with mock.patch.object(
          api.op,
          'infer_device_kind_from_args',
          side_effect=ValueError('Multiple device kinds'),
      ):
        out_mixed = api.dot_product_attention(
            q_arr, q_arr, q_arr, implementation=None
        )
        self.assertEqual(out_mixed.shape, q_arr.shape)

    gpu_abs = jax.sharding.AbstractDevice(
        device_kind='NVIDIA H100 80GB HBM3', num_cores=None, platform='gpu'
    )
    gpu_mesh = jax.sharding.AbstractMesh(
        (2,),
        ('x',),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=gpu_abs,
    )
    q_sds = jax.ShapeDtypeStruct((1, 16, 2, 32), jnp.bfloat16)
    impls_without_gpu = {
        k: v for k, v in api.IMPLEMENTATIONS.items() if k != 'mosaic_gpu'
    }
    with mock.patch.object(api, 'IMPLEMENTATIONS', impls_without_gpu):
      with jax.sharding.use_abstract_mesh(gpu_mesh):
        lowered = jax.jit(
            lambda q, k, v: api.dot_product_attention(
                q, k, v, implementation=None
            )
        ).trace(q_sds, q_sds, q_sds)
        self.assertIsNotNone(lowered)
        lowered_gpu_seq = jax.jit(
            lambda q, k, v: api.dot_product_attention(
                q, k, v, implementation=('mosaic_gpu', 'xla')
            )
        ).trace(q_sds, q_sds, q_sds)
        self.assertIsNotNone(lowered_gpu_seq)
        with self.assertRaises(ValueError):
          jax.jit(
              lambda q, k, v: api.dot_product_attention(
                  q, k, v, implementation='mosaic_gpu'
              )
          ).trace(q_sds, q_sds, q_sds)


if __name__ == '__main__':
  absltest.main()
