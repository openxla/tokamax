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
"""Tests for the base causal depthwise 1D convolution op."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tokamax._src import jaxtyping
from tokamax._src.ops import op as op_lib
from tokamax._src.ops.experimental.causal_conv1d import arg_specs
from tokamax._src.ops.experimental.causal_conv1d import base
from tokamax._src.ops.experimental.causal_conv1d import test_base


class CausalConv1dBaseTest(parameterized.TestCase):

  @parameterized.product(
      activation=(None, "silu"),
      split_sizes=(None, (8, 8, 16)),
      with_mask=(False, True),
  )
  def test_matches_manual_causal_conv1d(
      self, activation, split_sizes, with_mask
  ):
    batch, seq_len, channels, k_size = 2, 12, 32, 4
    x, kernel, mask = test_base.make_inputs(
        batch=batch,
        seq_len=seq_len,
        channels=channels,
        kernel_size=k_size,
        x_dtype=jnp.float32,
        with_mask=with_mask,
        seed=7,
    )
    masked_splits = (False, True, True) if split_sizes is not None else None
    op = base.CausalConv1d()
    actual = op(
        x,
        kernel,
        activation=activation,
        split_sizes=split_sizes,
        mask=mask,
        masked_splits=masked_splits,
    )

    x_np = np.asarray(x, np.float64)
    w_np = np.asarray(kernel[:, 0, :], np.float64)
    conv = np.zeros_like(x_np)
    for t in range(seq_len):
      for lag in range(k_size):
        if t - lag >= 0:
          conv[:, t, :] += x_np[:, t - lag, :] * w_np[k_size - 1 - lag, :]
    if activation == "silu":
      expected = conv / (1.0 + np.exp(-conv))
    else:
      expected = conv
    if split_sizes is None:
      if mask is not None:
        expected = np.where(np.asarray(mask)[:, :, None], expected, 0.0)
      np.testing.assert_allclose(
          np.asarray(actual, np.float32), expected, rtol=1e-5, atol=1e-5
      )
    else:
      assert isinstance(actual, tuple)
      assert masked_splits is not None
      offsets = [0, 8, 16, 32]
      for i, part in enumerate(actual):
        exp_part = expected[:, :, offsets[i] : offsets[i + 1]]
        if mask is not None and masked_splits[i]:
          exp_part = np.where(np.asarray(mask)[:, :, None], exp_part, 0.0)
        np.testing.assert_allclose(
            np.asarray(part, np.float32), exp_part, rtol=1e-5, atol=1e-5
        )

  @parameterized.parameters(
      dict(x_dtype=jnp.bfloat16, w_dtype=jnp.bfloat16, dtype=None),
      dict(x_dtype=jnp.bfloat16, w_dtype=jnp.float32, dtype=jnp.bfloat16),
      dict(x_dtype=jnp.bfloat16, w_dtype=jnp.bfloat16, dtype=jnp.float32),
      dict(x_dtype=jnp.float32, w_dtype=jnp.bfloat16, dtype=jnp.float32),
  )
  def test_dtypes_and_mixed_precision(self, x_dtype, w_dtype, dtype):
    x, kernel, mask = test_base.make_inputs(
        batch=2,
        seq_len=10,
        channels=16,
        kernel_size=3,
        x_dtype=x_dtype,
        w_dtype=w_dtype,
        with_mask=True,
        seed=13,
    )
    op = base.CausalConv1d()
    out = op(x, kernel, activation="silu", mask=mask, dtype=dtype)
    assert isinstance(out, jax.Array)
    expected_dtype = jnp.dtype(x_dtype if dtype is None else dtype)
    self.assertEqual(out.dtype, expected_dtype)
    ref = op(
        x.astype(jnp.float32),
        kernel.astype(jnp.float32),
        activation="silu",
        mask=mask,
        dtype=jnp.float32,
    )
    tol = 2e-2 if expected_dtype == jnp.bfloat16 else 3e-2
    np.testing.assert_allclose(
        np.asarray(out, np.float32),
        np.asarray(ref, np.float32),
        atol=tol,
        rtol=tol,
    )

  @parameterized.parameters(jnp.int32, jnp.uint8)
  def test_integer_mask_and_default_masked_splits(self, mask_dtype):
    x, kernel, mask_bool = test_base.make_inputs(
        batch=2,
        seq_len=12,
        channels=24,
        kernel_size=4,
        x_dtype=jnp.float32,
        with_mask=True,
        seed=17,
    )
    assert mask_bool is not None
    mask_int = mask_bool.astype(mask_dtype) * 2
    op = base.CausalConv1d()
    # Passing mask with split_sizes and masked_splits=None defaults to all True.
    out_default = op(
        x, kernel, activation="silu", split_sizes=(8, 16), mask=mask_int
    )
    out_explicit = op(
        x,
        kernel,
        activation="silu",
        split_sizes=(8, 16),
        mask=mask_bool,
        masked_splits=(True, True),
    )
    assert isinstance(out_default, tuple)
    assert isinstance(out_explicit, tuple)
    for a, e in zip(out_default, out_explicit, strict=True):
      np.testing.assert_allclose(a, e, rtol=1e-6, atol=1e-6)

  @parameterized.parameters(
      dict(k_size=1, seq_len=6),
      dict(k_size=8, seq_len=4),
  )
  def test_kernel_size_edge_cases(self, k_size, seq_len):
    x, kernel, _ = test_base.make_inputs(
        batch=2,
        seq_len=seq_len,
        channels=16,
        kernel_size=k_size,
        x_dtype=jnp.float32,
        seed=23,
    )
    out = base.CausalConv1d()(x, kernel, activation=None)
    x_np = np.asarray(x, np.float64)
    w_np = np.asarray(kernel[:, 0, :], np.float64)
    expected = np.zeros_like(x_np)
    for t in range(seq_len):
      for lag in range(k_size):
        if t - lag >= 0:
          expected[:, t, :] += x_np[:, t - lag, :] * w_np[k_size - 1 - lag, :]
    np.testing.assert_allclose(
        np.asarray(out, np.float32), expected, rtol=1e-5, atol=1e-5
    )

  @parameterized.product(
      use_explicit_vjp=(False, True),
      bad_val=(jnp.nan, jnp.inf),
      activation=(None, "silu"),
  )
  def test_masked_nonfinite_cotangent_and_overflow_are_nan_safe(
      self, use_explicit_vjp, bad_val, activation
  ):
    batch, seq_len, channels = 2, 12, 24
    split_sizes = (8, 16)
    x, kernel, _ = test_base.make_inputs(
        batch=batch,
        seq_len=seq_len,
        channels=channels,
        kernel_size=4,
        x_dtype=jnp.bfloat16,
        seed=29,
    )
    mask = (jnp.arange(seq_len)[None, :] < 8).repeat(batch, axis=0)
    # Force bf16 conv_out overflow on masked tokens to test double-where.
    x = x.at[:, 8:, :].set(jnp.bfloat16(3e38))
    kernel = jnp.ones_like(kernel) * jnp.bfloat16(2.0)

    dout = tuple(
        jnp.where(
            mask[:, :, None],
            jnp.ones((batch, seq_len, s), jnp.bfloat16),
            bad_val,
        )
        for s in split_sizes
    )
    op = (
        base.CausalConv1d(vjp=base.CausalConv1dVjp())
        if use_explicit_vjp
        else base.CausalConv1d()
    )
    out, vj = jax.vjp(
        lambda xi, wi, mi: op(
            xi,
            wi,
            activation=activation,
            split_sizes=split_sizes,
            mask=mi,
            masked_splits=(True, True),
        ),
        x,
        kernel,
        mask,
    )
    for part in out:
      self.assertTrue(bool(jnp.all(jnp.isfinite(part))))
      self.assertTrue(bool(jnp.all(part[:, 8:, :] == 0.0)))
    dx, dw, dm = vj(dout)
    self.assertEqual(dm.dtype, jax.dtypes.float0)
    self.assertTrue(bool(jnp.all(jnp.isfinite(dx))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(dw))))
    self.assertTrue(bool(jnp.all(dx[:, 8:, :] == 0.0)))

  @parameterized.product(
      activation=(None, "silu"),
      split_sizes=(None, (8, 8, 16)),
      with_mask=(False, True),
  )
  def test_vjp_matches_autodiff_and_direct_vjp_call(
      self, activation, split_sizes, with_mask
  ):
    batch, seq_len, channels = 2, 16, 32
    masked_splits = (False, True, True) if split_sizes is not None else None
    x, kernel, mask = test_base.make_inputs(
        batch=batch,
        seq_len=seq_len,
        channels=channels,
        kernel_size=4,
        x_dtype=jnp.float32,
        with_mask=with_mask,
        seed=11,
    )
    dout = test_base.make_cotangents(
        batch=batch,
        seq_len=seq_len,
        channels=channels,
        split_sizes=split_sizes,
        dtype=jnp.float32,
    )

    op_auto = base.CausalConv1d()
    vjp_op = base.CausalConv1dVjp()
    op_vjp = base.CausalConv1d(vjp=vjp_op)

    def _call(op_inst, xi, wi, mi):
      return op_inst(
          xi,
          wi,
          activation=activation,
          split_sizes=split_sizes,
          mask=mi,
          masked_splits=masked_splits,
      )

    out, vj_auto = jax.vjp(
        lambda xi, wi, mi: _call(op_auto, xi, wi, mi), x, kernel, mask
    )
    _, vj_explicit = jax.vjp(
        lambda xi, wi, mi: _call(op_vjp, xi, wi, mi), x, kernel, mask
    )
    dx_a, dw_a, dm_a = vj_auto(dout)
    dx_e, dw_e, dm_e = vj_explicit(dout)
    if with_mask:
      self.assertEqual(dm_a.dtype, jax.dtypes.float0)
      self.assertEqual(dm_e.dtype, jax.dtypes.float0)
    np.testing.assert_allclose(dx_e, dx_a, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dw_e, dw_a, rtol=1e-5, atol=1e-5)

    # Direct VJP call with DTypeLike and masked_splits=None canonicalization.
    direct = vjp_op(
        None,
        out,
        dout,
        x,
        kernel,
        activation=activation,
        split_sizes=split_sizes,
        mask=mask,
        masked_splits=masked_splits,
        dtype=jnp.float32,
    )
    np.testing.assert_allclose(direct["x"], dx_a, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(direct["kernel"], dw_a, rtol=1e-5, atol=1e-5)

    with self.assertRaises(NotImplementedError):
      vjp_op(
          None,
          out,
          dout,
          x,
          kernel,
          activation=activation,
          split_sizes=split_sizes,
          mask=mask,
          masked_splits=masked_splits,
          dtype=jnp.float32,
          return_residuals=True,
      )

  def test_jit_vmap_and_shard_map(self):
    op = base.CausalConv1d()
    x, kernel, mask = test_base.make_inputs(
        batch=2,
        seq_len=12,
        channels=16,
        kernel_size=4,
        x_dtype=jnp.float32,
        with_mask=True,
        seed=31,
    )
    assert mask is not None
    out_jit = jax.jit(
        lambda xi, wi, mi: op(xi, wi, activation="silu", mask=mi)
    )(x, kernel, mask)
    out_eager = op(x, kernel, activation="silu", mask=mask)
    np.testing.assert_allclose(out_jit, out_eager, rtol=1e-5, atol=1e-5)

    x_v = jnp.stack([x, x * 0.5], axis=0)
    m_v = jnp.stack([mask, mask], axis=0)
    out_vmap = jax.vmap(
        lambda xi, mi: op(xi, kernel, activation="silu", mask=mi)
    )(x_v, m_v)
    np.testing.assert_allclose(out_vmap[0], out_eager, rtol=1e-5, atol=1e-5)

    mesh = Mesh(np.array([jax.devices()[0]]), ("dp",))

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("dp", None, None), P(None, None, None), P("dp", None)),
        out_specs=P("dp", None, None),
        check_vma=True,
    )
    def _sharded(xi, wi, mi):
      return op(xi, wi, activation="silu", mask=mi)

    np.testing.assert_allclose(
        _sharded(x, kernel, mask), out_eager, rtol=1e-5, atol=1e-5
    )

  def test_arg_specs_bind_and_serialize(self):
    op = base.CausalConv1d()
    for spec in arg_specs.ARG_SPECS:
      ba = op.bind(**spec.args)
      blob = op_lib.BOUND_ARGS_ADAPTER.dump_json(ba)
      restored = op_lib.BOUND_ARGS_ADAPTER.validate_json(blob)
      self.assertEqual(
          restored.arguments["split_sizes"], ba.arguments["split_sizes"]
      )

  def test_masked_splits_canonicalized_when_mask_is_none(self):
    op = base.CausalConv1d()
    x, kernel, _ = test_base.make_inputs(batch=1, seq_len=8, channels=16)
    ba1 = op.bind(
        x, kernel, split_sizes=(8, 8), mask=None, masked_splits=(True, False)
    )
    ba2 = op.bind(x, kernel, split_sizes=(8, 8), mask=None, masked_splits=None)
    self.assertIsNone(ba1.arguments["masked_splits"])
    self.assertEqual(ba1.autotuning_cache_key, ba2.autotuning_cache_key)

  def test_validation_errors(self):
    op = base.CausalConv1d()
    x = jnp.zeros((2, 16, 32), jnp.float32)
    w = jnp.zeros((4, 1, 32), jnp.float32)
    with self.assertRaisesRegex(ValueError, "sum\\(split_sizes\\)"):
      op.bind(x, w, split_sizes=(8, 8))
    with self.assertRaisesRegex(ValueError, "non-empty tuple"):
      op.bind(x, w, split_sizes=())
    with self.assertRaisesRegex(ValueError, "non-empty tuple"):
      op.bind(x, w, split_sizes=(0, 32))
    with self.assertRaisesRegex(ValueError, "masked_splits"):
      op.bind(x, w, masked_splits=(True,))
    with self.assertRaisesRegex(ValueError, "masked_splits length"):
      op.bind(x, w, split_sizes=(16, 16), masked_splits=(True,))
    with self.assertRaisesRegex(ValueError, "seq_len > 0"):
      op.bind(jnp.zeros((2, 0, 32), jnp.float32), w)
    with self.assertRaisesRegex(ValueError, "channels > 0"):
      op.bind(
          jnp.zeros((2, 16, 0), jnp.float32), jnp.zeros((4, 1, 0), jnp.float32)
      )
    with self.assertRaisesRegex(ValueError, "kernel_size >= 1"):
      op.bind(x, jnp.zeros((0, 1, 32), jnp.float32))
    with self.assertRaisesRegex(ValueError, "floating-point dtype"):
      op.bind(x, w, dtype=jnp.int32)
    with jaxtyping.disable_jaxtyping(True):
      with self.assertRaisesRegex(ValueError, "mask shape"):
        op.bind(x, w, mask=jnp.ones((2, 8), jnp.bool_))
      with self.assertRaisesRegex(ValueError, "boolean or integer mask"):
        op.bind(x, w, mask=jnp.ones((2, 16), jnp.float32))  # type: ignore[arg-type]
      with self.assertRaisesRegex(ValueError, "Unsupported activation"):
        op.bind(x, w, activation="relu")  # type: ignore[arg-type]


if __name__ == "__main__":
  absltest.main()
