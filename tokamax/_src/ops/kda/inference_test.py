# Copyright 2026 Ant Group. All Rights Reserved.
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
"""Native inference equivalence without a training residual tape."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from unittest import mock
from tokamax._src.ops.kda import inference, api
from tokamax._src.ops.kda import pallas_mosaic_tpu_fwd_fused_test as f

class NativeInferenceTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.enter_context(mock.patch.dict("os.environ", {"PALLAS_INTERPRET": "1"}))
      self.enter_context(jax.default_matmul_precision("highest"))

  @parameterized.named_parameters(
      ('64_64_False', (64, 64), False),
      ('64_64_True', (64, 64), True),
      ('17_79_False', (17, 79), False),
      ('17_79_True', (17, 79), True),
      ('1_62_2_False', (1, 62, 2), False),
      ('1_62_2_True', (1, 62, 2), True),
      ('0_0_False', (0, 0), False),
      ('0_0_True', (0, 0), True),
      ('1_1_1_1_1_1_1_1_1_False', (1, 1, 1, 1, 1, 1, 1, 1, 1), False),
      ('1_1_1_1_1_1_1_1_1_True', (1, 1, 1, 1, 1, 1, 1, 1, 1), True),
  )
  def test_inference(self, lengths, states):
    h, b, t, d = 2, 1, 128, 128
    keys = jax.random.split(jax.random.key(19), 6)
    q, k, v, g = [
        jax.random.normal(key, (b, t, h, d)).astype(jnp.bfloat16)
        for key in keys[:4]
    ]
    beta = jnp.full((b, t, h), 0.5, jnp.bfloat16)
    ids = np.zeros((b, t), np.int32)
    start = 0
    for i, length in enumerate(lengths):
      ids[:, start : start + length] = i + 1
      start += length
    ids = jnp.array(ids)
    n = len(lengths) + 1
    h0 = jax.random.normal(keys[4], (b, n, h, d, d)) * 0.1 if states else None
    alog = jnp.zeros((h,), jnp.float32)
    bias = jnp.full((h * d,), -2.0, jnp.float32)
    actual = inference.kimi_delta_attention_inference(
        q,
        k,
        v,
        g,
        beta,
        segment_ids=ids,
        a_log=alog,
        delta_time_bias=bias,
        initial_state=h0,
        output_final_state=states,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=-5.0,
        max_num_segments=n,
    )
    # Finish interpreter callbacks before starting the CPU reference; nested
    # CPU dispatch from both can otherwise deadlock the interpreter callback.
    jax.block_until_ready(actual)
    expected = api.kimi_delta_attention(
        *[x.transpose(2, 0, 1, 3) for x in (q, k, v, g)],
        beta.transpose(2, 0, 1),
        segment_ids=ids,
        a_log=alog,
        delta_time_bias=bias,
        initial_state=h0,
        output_final_state=states,
        use_qk_l2norm=True,
        use_gate_in_kernel=True,
        lower_bound=-5.0,
        max_num_segments=n,
        implementation="xla",
    )
    f._assert_close(
        (actual[0].transpose(2, 0, 1, 3), actual[1]), expected, tolerance=0.05
    )
    # A scale-relative check prevents the absolute BF16 tolerance from hiding
    # missing low-magnitude outputs (for example an omitted middle segment).
    for a, e in zip(
        jax.tree.leaves((actual[0].transpose(2, 0, 1, 3), actual[1])),
        jax.tree.leaves(expected),
        strict=True,
    ):
      a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
      assert np.linalg.norm(a - e) <= 0.02 * np.linalg.norm(e) + 1e-6
    np.testing.assert_array_equal(np.asarray(actual[0])[:, start:], 0)


  @parameterized.named_parameters(
      ('dtype', 'dtype'),
      ('normalization', 'normalization'),
      ('gate', 'gate'),
      ('bound', 'bound'),
      ('segments', 'segments'),
      ('state_dtype', 'state_dtype'),
  )
  def test_reject_unsupported_options(self, invalid):
    q = jnp.zeros((1, 64, 2, 128), jnp.bfloat16)
    beta = jnp.ones((1, 64, 2), jnp.bfloat16)
    kwargs = dict(
        segment_ids=jnp.ones((1, 64), jnp.int32),
        a_log=jnp.zeros((2,)),
        delta_time_bias=jnp.zeros((256,)),
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=-5.0,
        max_num_segments=1,
    )
    if invalid == "dtype":
      q = q.astype(jnp.float32)
    if invalid == "normalization":
      kwargs["use_qk_l2norm_in_kernel"] = False
    if invalid == "gate":
      kwargs["use_gate_in_kernel"] = False
    if invalid == "bound":
      kwargs["lower_bound"] = -6.0
    if invalid == "segments":
      kwargs["max_num_segments"] = 0
    if invalid == "state_dtype":
      kwargs["initial_state"] = jnp.zeros((1, 1, 2, 128, 128), jnp.bfloat16)
    with self.assertRaises(ValueError):
      inference.kimi_delta_attention_inference(q, q, q, q, beta, **kwargs)


  @parameterized.named_parameters(
      ('1', 1),
      ('3', 3),
  )
  def test_inference_shared_segment_map(self, batch):
    """A 1D [T] segment_ids must work for every batch size.

    Regression test: the wrapper used to expand [T] to [1, T], so B>1 inputs
    failed the shape check even though the native kernel broadcasts the map.
    """
    h, t, d = 2, 128, 128
    keys = jax.random.split(jax.random.key(53), 6)
    q, k, v, g = [
        jax.random.normal(key, (batch, t, h, d)).astype(jnp.bfloat16)
        for key in keys[:4]
    ]
    beta = jnp.full((batch, t, h), 0.5, jnp.bfloat16)
    lengths = (64, 64)
    ids_1d = np.zeros((t,), np.int32)
    start = 0
    for i, length in enumerate(lengths):
      ids_1d[start : start + length] = i + 1
      start += length
    n = len(lengths) + 1
    alog = jnp.zeros((h,), jnp.float32)
    bias = jnp.full((h * d,), -2.0, jnp.float32)
    actual = inference.kimi_delta_attention_inference(
        q,
        k,
        v,
        g,
        beta,
        segment_ids=jnp.array(ids_1d),
        a_log=alog,
        delta_time_bias=bias,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=-5.0,
        max_num_segments=n,
    )
    jax.block_until_ready(actual)
    expected = api.kimi_delta_attention(
        *[x.transpose(2, 0, 1, 3) for x in (q, k, v, g)],
        beta.transpose(2, 0, 1),
        # The XLA reference only accepts the documented [B, T] layout, so
        # broadcast the shared map here; the inference wrapper under test must
        # handle the raw 1D form.
        segment_ids=jnp.broadcast_to(ids_1d[None], (batch, t)),
        a_log=alog,
        delta_time_bias=bias,
        use_qk_l2norm=True,
        use_gate_in_kernel=True,
        lower_bound=-5.0,
        max_num_segments=n,
        implementation="xla",
    )
    f._assert_close(
        (actual[0].transpose(2, 0, 1, 3), actual[1]), expected, tolerance=0.05
    )


  @parameterized.named_parameters(
      ('False_holes', False, 'holes'),
      ('False_many', False, 'many'),
      ('False_leading', False, 'leading'),
      ('True_holes', True, 'holes'),
      ('True_many', True, 'many'),
      ('True_leading', True, 'leading'),
  )
  def test_inference_padding_and_many_fragments(self, states, pattern):
    h, b, t, d = (64 if pattern == "leading" else 16), 1, 128, 128
    rng = np.random.default_rng(619)
    q, k, v, g = [
        jnp.asarray(rng.normal(size=(b, t, h, d)) * 0.1, jnp.bfloat16)
        for _ in range(4)
    ]
    beta = jnp.full((b, t, h), 0.5, jnp.bfloat16)
    patterns = {
        "holes": [2] * 17 + [0] * 20 + [1] * 27 + [2] * 31 + [0] * 33,
        "many": list(range(1, 129)),
        "leading": [0] * 65 + [2] * 31 + [0] * 32,
    }
    ids = jnp.asarray([patterns[pattern]], jnp.int32)
    n = 129 if pattern == "many" else 3
    h0 = (
        jnp.asarray(rng.normal(size=(b, n, h, d, d)) * 0.01, jnp.float32)
        if states
        else None
    )
    options = dict(
        segment_ids=ids,
        a_log=jnp.zeros((h,), jnp.float32),
        delta_time_bias=jnp.full((h * d,), -2.0, jnp.float32),
        initial_state=h0,
        output_final_state=states,
        use_gate_in_kernel=True,
        lower_bound=-5.0,
        max_num_segments=n,
    )
    if pattern == "holes":
      with self.assertRaisesRegex(ValueError, "contiguous run"):
        inference.kimi_delta_attention_inference(
            q, k, v, g, beta, use_qk_l2norm_in_kernel=True, **options
        )
    actual = inference._compatible_inference(
        q, k, v, g, beta, use_qk_l2norm_in_kernel=True, **options
    )
    jax.block_until_ready(actual)
    expected = api.kimi_delta_attention(
        *[x.transpose(2, 0, 1, 3) for x in (q, k, v, g)],
        beta.transpose(2, 0, 1),
        use_qk_l2norm=True,
        implementation="xla",
        **options,
    )
    actual = (actual[0].transpose(2, 0, 1, 3), actual[1])
    f._assert_close(actual, expected, tolerance=0.05)
    for a, e in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
      a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
      assert np.linalg.norm(a - e) <= 0.02 * np.linalg.norm(e) + 1e-6


  @parameterized.named_parameters(
      ("rolling", False, False),
      ("return_slots", False, True),
      ("initial_slots", True, False),
      ("initial_and_final_slots", True, True),
  )
  def test_reused_label_configured_op_matches_xla(self, initial, final):
    from tokamax._src.ops.kda import pallas_mosaic_tpu as mosaic

    rng = np.random.default_rng(31)
    shape = (2, 1, 64, 128)
    q, k, v, g = [
        jnp.asarray(rng.normal(size=shape) * 0.1, jnp.bfloat16)
        for _ in range(4)
    ]
    beta = jnp.full(shape[:-1], 0.5, jnp.bfloat16)
    h0 = (
        jnp.asarray(rng.normal(size=(1, 2, 2, 128, 128)) * 0.01, jnp.float32)
        if initial else None
    )
    options = dict(
        segment_ids=jnp.array([[2, 1, 2] + [0] * 61], jnp.int32),
        initial_state=h0, output_final_state=final, max_num_segments=2,
        a_log=jnp.zeros(2), delta_time_bias=jnp.full((256,), -2.0),
        use_gate_in_kernel=True, use_qk_l2norm=True, lower_bound=-5.0,
    )
    op = mosaic.PallasMosaicTpuKimiDeltaAttention(
        config=mosaic.Config(native_inference=True), bypass_device_check=True
    )
    actual = jax.block_until_ready(op(q, k, v, g, beta, **options))
    expected = api.kimi_delta_attention(
        q, k, v, g, beta, implementation="xla", **options
    )
    f._assert_close(actual, expected, tolerance=0.05)
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
      a, e = np.asarray(a, np.float32), np.asarray(e, np.float32)
      self.assertLessEqual(np.linalg.norm(a - e), 0.02 * np.linalg.norm(e) + 1e-6)

  def test_grouped_layout_is_per_row_and_ignores_padding(self):
    valid = jnp.array([[2, 2, 1, 1], [2, 0, 2, 0]], jnp.int32)
    check = jax.jit(lambda ids: inference._grouped_layout(ids, 2))
    self.assertTrue(bool(check(valid)))
    for row in ([2, 1, 2, 0], [2, 0, 1, 2]):
      self.assertFalse(bool(check(valid.at[1].set(jnp.array(row)))))

  def test_compiled_standalone_rejects_interleaving(self):
    q = jnp.ones((1, 64, 2, 128), jnp.bfloat16)
    beta = jnp.ones(q.shape[:-1], q.dtype)
    ids = jnp.array([[2, 1, 2] + [0] * 61], jnp.int32)
    options = dict(max_num_segments=2, lower_bound=-5.0,
                   a_log=jnp.zeros(2), delta_time_bias=jnp.zeros(256),
                   use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True)
    def call(fn, ids):
      return fn(q, q, q, q, beta, segment_ids=ids, **options)
    checked = jax.jit(functools.partial(
        call, inference.checked_kimi_delta_attention_inference))
    err, _ = checked(ids)
    with self.assertRaisesRegex(Exception, "contiguous run"):
      err.throw()
    valid_ids = ids.at[0, 1].set(0)  # [2, 0, 2] is one logical run.
    err, (output, _) = checked(valid_ids)
    err.throw()
    prepared = inference.prepare_inference_segments(np.asarray(valid_ids), 2)
    strict = jax.jit(functools.partial(call, inference.kimi_delta_attention_inference))
    np.testing.assert_array_equal(strict(prepared)[0], output)
    with self.assertRaisesRegex(ValueError, "dynamic segment IDs"):
      strict(ids)

  def test_grouped_output_and_forward_only_dispatch(self):
    from tokamax._src.ops.kda import pallas_mosaic_tpu as mosaic
    op = mosaic.PallasMosaicTpuKimiDeltaAttention(
        config=mosaic.Config(native_inference=True, mini_batch=4),
        bypass_device_check=True,
    )
    q = jnp.full((32, 1, 64, 128), 0.125, jnp.bfloat16)
    beta = jnp.full(q.shape[:-1], 0.5, q.dtype)
    options = dict(segment_ids=jnp.ones((1, 64), jnp.int32), max_num_segments=6,
                   a_log=jnp.zeros(32), delta_time_bias=jnp.zeros(4096),
                   use_gate_in_kernel=True, use_qk_l2norm=True, lower_bound=-5.)
    actual = op(q, q, q, q, beta, **options)
    expected = api.kimi_delta_attention(q, q, q, q, beta, implementation="xla", **options)
    f._assert_close(actual, expected, tolerance=0.05)
    with self.assertRaises(NotImplementedError):
      jax.grad(lambda x: op(x, q, q, q, beta, **options)[0].astype(jnp.float32).sum())(q)


if __name__ == "__main__":
  absltest.main()
