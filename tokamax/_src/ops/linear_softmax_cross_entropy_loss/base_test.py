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

from typing import Any, Literal
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
from tokamax._src.ops.linear_softmax_cross_entropy_loss import base
from tokamax._src.ops.linear_softmax_cross_entropy_loss import reference
from tokamax._src.ops.linear_softmax_cross_entropy_loss import test_utils


def _make_inputs(
    seed: int,
    b_dim: int,
    h_dim: int,
    v_dim: int,
    x_dtype: jax.typing.DTypeLike = jnp.float32,
    w_dtype: jax.typing.DTypeLike = jnp.float32,
):
  x, labels, w = test_utils.generate_random_data(
      jax.random.key(seed), b_dim, h_dim, v_dim, dtype=jnp.float32
  )
  return x.astype(x_dtype), labels, (w / jnp.sqrt(h_dim)).astype(w_dtype)


def _reference_fwd_bwd(
    x: jax.Array,
    labels: jax.Array,
    w: jax.Array,
    dout: jax.Array,
    reduction: Literal["sum", "mean", "none"],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  x_f32, w_f32 = x.astype(jnp.float32), w.astype(jnp.float32)
  ref_loss, ref_lse = reference.linear_softmax_cross_entropy_loss_fwd_reference(
      x_f32, labels, w_f32, reduction=reduction
  )
  ref_dx, ref_dw = reference.linear_softmax_cross_entropy_loss_bwd_reference(
      dout, ref_lse, x_f32, labels, w_f32, reduction=reduction
  )
  return ref_loss, ref_lse, ref_dx, ref_dw


_ALL_MODES = ("unchunked", "batch_chunked", "chunked")


def _fwd(
    mode: Literal["chunked", "batch_chunked", "unchunked"],
    x: jax.Array,
    labels: jax.Array,
    w: jax.Array,
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    b_block_size: int = 64,
    v_block_size: int = 128,
) -> tuple[jax.Array, jax.Array]:
  if mode == "unchunked":
    b_block_size = x.shape[0] or 1
    v_block_size = w.shape[1] or 1
  elif mode == "batch_chunked":
    v_block_size = w.shape[1] or 1
  return base._linear_softmax_cross_entropy_loss_fwd_xla(
      x,
      labels,
      w,
      reduction=reduction,
      b_block_size=b_block_size,
      v_block_size=v_block_size,
  )


def _bwd(
    mode: Literal["chunked", "batch_chunked", "unchunked"],
    dout: jax.Array | float,
    lse: jax.Array,
    x: jax.Array,
    labels: jax.Array,
    w: jax.Array,
    *,
    reduction: Literal["sum", "mean", "none"] = "sum",
    b_block_size: int = 64,
    v_block_size: int = 128,
) -> tuple[jax.Array, jax.Array]:
  if mode == "unchunked":
    b_block_size = x.shape[0] or 1
    v_block_size = w.shape[1] or 1
  elif mode == "batch_chunked":
    v_block_size = w.shape[1] or 1
  return base._linear_softmax_cross_entropy_loss_bwd_xla(
      dout,
      lse,
      x,
      labels,
      w,
      reduction=reduction,
      b_block_size=b_block_size,
      v_block_size=v_block_size,
  )


def _default_dout(
    b_dim: int,
    reduction: Literal["sum", "mean", "none"],
    use_op: bool,
) -> jax.Array:
  if reduction != "none":
    return jnp.array(1.0, dtype=jnp.float32)
  if use_op:
    return jnp.ones((b_dim,), dtype=jnp.float32)
  return jax.random.normal(jax.random.key(123), (b_dim,), dtype=jnp.float32)


def _fake_device(
    platform: str,
    device_kind: str | None = None,
    *,
    stats: dict[str, int] | None = None,
    stats_error: Exception | None = None,
) -> mock.MagicMock:
  dev = mock.MagicMock(spec=jax.Device)
  dev.platform = platform
  dev.device_kind = device_kind or f"fake_{platform}"
  if stats_error is not None:
    dev.memory_stats.side_effect = stats_error
  else:
    dev.memory_stats.return_value = stats
  return dev


def _dot_general_eqns(jaxpr):
  dots = []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == "dot_general":
      dots.append(eqn)
    if "jaxpr" in eqn.params:
      dots.extend(_dot_general_eqns(eqn.params["jaxpr"].jaxpr))
  return dots


class LinearSoftmaxCrossEntropyLossBaseTest(parameterized.TestCase):

  def _assert_matches_reference(
      self,
      x: jax.Array,
      labels: jax.Array,
      w: jax.Array,
      reduction: Literal["sum", "mean", "none"],
      *,
      dout: jax.Array | None = None,
      use_op: bool = False,
      b_block_size: int | None = None,
      v_block_size: int | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    dout_in = (
        _default_dout(x.shape[0], reduction, use_op) if dout is None else dout
    )

    @jax.jit
    def _run():
      with jax.default_matmul_precision("highest"):
        if use_op:
          fn = base.LinearSoftmaxCrossEntropyLoss()
          loss, vjp_fn = jax.vjp(
              lambda a, b: fn(a, labels, b, reduction=reduction), x, w
          )
          dx, dw = vjp_fn(dout_in)
          lse = None
        else:
          loss, lse = base._linear_softmax_cross_entropy_loss_fwd_xla(
              x,
              labels,
              w,
              reduction=reduction,
              b_block_size=b_block_size,
              v_block_size=v_block_size,
          )
          dx, dw = base._linear_softmax_cross_entropy_loss_bwd_xla(
              dout_in,
              lse,
              x,
              labels,
              w,
              reduction=reduction,
              b_block_size=b_block_size,
              v_block_size=v_block_size,
          )
        ref_loss, ref_lse, ref_dx, ref_dw = _reference_fwd_bwd(
            x, labels, w, dout_in, reduction
        )
        return (loss, lse, dx, dw), (ref_loss, ref_lse, ref_dx, ref_dw)

    (loss, lse, dx, dw), (ref_loss, ref_lse, ref_dx, ref_dw) = _run()
    tol = 1e-3 if x.dtype == w.dtype == jnp.float32 else 5e-2
    self.assertEqual(loss.dtype, jnp.float32)
    self.assertEqual(dx.dtype, x.dtype)
    self.assertEqual(dw.dtype, w.dtype)
    if lse is None:
      chex.assert_trees_all_close(
          (loss, dx, dw), (ref_loss, ref_dx, ref_dw), atol=tol, rtol=tol
      )
    else:
      self.assertEqual(lse.dtype, jnp.float32)
      chex.assert_trees_all_close(
          (loss, lse, dx, dw),
          (ref_loss, ref_lse, ref_dx, ref_dw),
          atol=tol,
          rtol=tol,
      )
    return loss, dx, dw

  @parameterized.named_parameters(
      ("small_sum_f32", 1024, 512, 2048, "sum", jnp.float32, jnp.float32, 1.0),
      (
          "medium_sum_f32",
          4096,
          1024,
          4096,
          "sum",
          jnp.float32,
          jnp.float32,
          1.0,
      ),
      (
          "medium_sum_bf16",
          4096,
          1024,
          4096,
          "sum",
          jnp.bfloat16,
          jnp.bfloat16,
          1.0,
      ),
      (
          "unaligned_sum_bf16",
          500,
          64,
          1500,
          "sum",
          jnp.bfloat16,
          jnp.bfloat16,
          1.0,
      ),
      (
          "unaligned_none_bf16",
          1100,
          64,
          2100,
          "none",
          jnp.bfloat16,
          jnp.bfloat16,
          1.0,
      ),
      (
          "unaligned_mean_f32_bf16",
          1100,
          64,
          2100,
          "mean",
          jnp.float32,
          jnp.bfloat16,
          1.0,
      ),
      (
          "unchunked_sum_bf16_dout",
          64,
          16,
          128,
          "sum",
          jnp.bfloat16,
          jnp.bfloat16,
          2.5,
      ),
      (
          "unchunked_mean_bf16_dout",
          64,
          16,
          128,
          "mean",
          jnp.bfloat16,
          jnp.bfloat16,
          2.5,
      ),
      (
          "unchunked_mean_f32_dout",
          64,
          16,
          128,
          "mean",
          jnp.float32,
          jnp.float32,
          2.5,
      ),
      (
          "unchunked_none_f32_vec",
          64,
          16,
          128,
          "none",
          jnp.float32,
          jnp.float32,
          None,
      ),
      (
          "unchunked_mean_f16",
          64,
          16,
          128,
          "mean",
          jnp.float16,
          jnp.float16,
          1.0,
      ),
  )
  def test_op_fwd_bwd_matches_reference(
      self, b_dim, h_dim, v_dim, reduction, x_dtype, w_dtype, dout_val
  ):
    x, labels, w = _make_inputs(42, b_dim, h_dim, v_dim, x_dtype, w_dtype)
    if dout_val is None:
      dout = jax.random.normal(jax.random.key(99), (b_dim,), dtype=jnp.float32)
    elif reduction == "none":
      dout = jnp.full((b_dim,), dout_val, dtype=jnp.float32)
    else:
      dout = jnp.array(dout_val, dtype=jnp.float32)
    self._assert_matches_reference(
        x, labels, w, reduction, dout=dout, use_op=True
    )

  @parameterized.named_parameters(
      (
          "aligned_sum_f32",
          128,
          64,
          512,
          "sum",
          jnp.float32,
          jnp.float32,
          128,
          256,
          None,
      ),
      (
          "aligned_mean_bf16",
          64,
          16,
          256,
          "mean",
          jnp.bfloat16,
          jnp.bfloat16,
          64,
          128,
          None,
      ),
      (
          "aligned_none_bf16",
          64,
          16,
          256,
          "none",
          jnp.bfloat16,
          jnp.bfloat16,
          64,
          128,
          None,
      ),
      (
          "unaligned_v_mean_f32",
          128,
          64,
          300,
          "mean",
          jnp.float32,
          jnp.float32,
          128,
          256,
          None,
      ),
      (
          "unaligned_bv_sum_f32",
          200,
          64,
          300,
          "sum",
          jnp.float32,
          jnp.float32,
          128,
          256,
          None,
      ),
      (
          "unaligned_bv_none_f32",
          200,
          64,
          300,
          "none",
          jnp.float32,
          jnp.float32,
          128,
          256,
          None,
      ),
      (
          "smaller_than_block_none_f32",
          100,
          64,
          150,
          "none",
          jnp.float32,
          jnp.float32,
          128,
          256,
          None,
      ),
      (
          "one_block_plus_one_sum_f32",
          129,
          64,
          257,
          "sum",
          jnp.float32,
          jnp.float32,
          128,
          256,
          None,
      ),
      (
          "single_element_none_f32",
          1,
          64,
          1,
          "none",
          jnp.float32,
          jnp.float32,
          128,
          256,
          None,
      ),
      (
          "unaligned_bv_mean_bf16",
          200,
          64,
          300,
          "mean",
          jnp.bfloat16,
          jnp.bfloat16,
          128,
          256,
          None,
      ),
      (
          "one_block_plus_one_none_bf16",
          129,
          64,
          257,
          "none",
          jnp.bfloat16,
          jnp.bfloat16,
          128,
          256,
          None,
      ),
      (
          "unaligned_bv_sum_f16",
          200,
          64,
          300,
          "sum",
          jnp.float16,
          jnp.float16,
          128,
          256,
          None,
      ),
      (
          "unaligned_bv_none_f32_bf16",
          200,
          64,
          300,
          "none",
          jnp.float32,
          jnp.bfloat16,
          128,
          256,
          None,
      ),
      (
          "unaligned_bv_sum_bf16_f32",
          200,
          64,
          300,
          "sum",
          jnp.bfloat16,
          jnp.float32,
          128,
          256,
          None,
      ),
      (
          "scalar_dout_sum_bf16",
          200,
          64,
          300,
          "sum",
          jnp.bfloat16,
          jnp.bfloat16,
          128,
          256,
          2.5,
      ),
      (
          "scalar_dout_mean_bf16",
          200,
          64,
          300,
          "mean",
          jnp.bfloat16,
          jnp.bfloat16,
          128,
          256,
          2.5,
      ),
  )
  def test_chunked_matches_reference(
      self,
      b_dim,
      h_dim,
      v_dim,
      reduction,
      x_dtype,
      w_dtype,
      b_block_size,
      v_block_size,
      dout_val,
  ):
    x, labels, w = _make_inputs(42, b_dim, h_dim, v_dim, x_dtype, w_dtype)
    dout = None if dout_val is None else jnp.array(dout_val, dtype=jnp.float32)
    self._assert_matches_reference(
        x,
        labels,
        w,
        reduction,
        dout=dout,
        b_block_size=b_block_size,
        v_block_size=v_block_size,
    )

  @parameterized.parameters(*_ALL_MODES)
  def test_scalar_dout_with_none_reduction(self, mode):
    b_dim, h_dim, v_dim = 200, 64, 300
    x, labels, w = _make_inputs(11, b_dim, h_dim, v_dim)
    _, lse = _fwd(mode, x, labels, w, reduction="none")
    dx_scalar, dw_scalar = _bwd(mode, 2.5, lse, x, labels, w, reduction="none")
    dx_vec, dw_vec = _bwd(
        mode,
        jnp.full((b_dim,), 2.5, dtype=jnp.float32),
        lse,
        x,
        labels,
        w,
        reduction="none",
    )
    chex.assert_trees_all_close(
        (dx_scalar, dw_scalar), (dx_vec, dw_vec), atol=1e-5, rtol=1e-5
    )

  @parameterized.product(
      mode=_ALL_MODES,
      dtype=(jnp.float32, jnp.bfloat16),
  )
  def test_very_negative_logits_no_nan_grads(self, mode, dtype):
    b_dim, h_dim, v_dim = 128, 64, 300
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(123), b_dim, h_dim, v_dim, dtype=dtype
    )
    w = w - (1000.0 / jnp.sqrt(h_dim)).astype(dtype)

    loss, lse = _fwd(mode, x, labels, w)
    dx, dw = _bwd(mode, jnp.ones_like(loss), lse, x, labels, w)
    self.assertTrue(jnp.all(jnp.isfinite(loss)))
    self.assertTrue(jnp.all(jnp.isfinite(dx)))
    self.assertTrue(jnp.all(jnp.isfinite(dw)))
    if dtype == jnp.float32 and mode != "unchunked":
      ref_loss, _ = _fwd("unchunked", x, labels, w)
      chex.assert_trees_all_close(loss, ref_loss, atol=1e-2, rtol=1e-3)

  @parameterized.parameters(*_ALL_MODES)
  def test_nan_row_isolated(self, mode):
    b_dim, h_dim, v_dim = 150, 64, 300
    x, labels, w = _make_inputs(7, b_dim, h_dim, v_dim)
    nan_rows = jnp.array([0, 5, 42, 140])
    x = x.at[nan_rows].set(jnp.nan)
    dout = jax.random.normal(jax.random.key(8), (b_dim,))

    loss, lse = _fwd(mode, x, labels, w, reduction="none")
    dx, _ = _bwd(mode, dout, lse, x, labels, w, reduction="none")

    valid_rows = jnp.ones((b_dim,), dtype=bool).at[nan_rows].set(False)
    self.assertTrue(jnp.all(jnp.isnan(loss[nan_rows])))
    self.assertTrue(jnp.all(jnp.isfinite(loss[valid_rows])))
    self.assertTrue(jnp.all(jnp.isfinite(lse[valid_rows])))
    self.assertTrue(jnp.all(jnp.isfinite(dx[valid_rows])))

  @parameterized.product(
      mode=_ALL_MODES,
      label_dtype=(jnp.uint8, jnp.uint16, jnp.uint32),
  )
  def test_unsigned_labels_match_signed(self, mode, label_dtype):
    x, labels, w = _make_inputs(9, 64, 32, 200)
    labels_u = labels.astype(label_dtype)
    self.assertEqual(base._to_signed_labels(labels_u).dtype, jnp.int32)

    @jax.jit
    def _run():
      loss_i32, lse_i32 = _fwd(
          mode, x, labels, w, b_block_size=32, v_block_size=64
      )
      loss_u, lse_u = _fwd(
          mode, x, labels_u, w, b_block_size=32, v_block_size=64
      )
      dx_i32, dw_i32 = _bwd(
          mode, 1.0, lse_i32, x, labels, w, b_block_size=32, v_block_size=64
      )
      dx_u, dw_u = _bwd(
          mode, 1.0, lse_u, x, labels_u, w, b_block_size=32, v_block_size=64
      )
      return (loss_u, lse_u, dx_u, dw_u), (
          loss_i32,
          lse_i32,
          dx_i32,
          dw_i32,
      )

    u_res, i32_res = _run()
    chex.assert_trees_all_close(u_res, i32_res, atol=1e-5, rtol=1e-5)

  @parameterized.product(
      mode=_ALL_MODES,
      spec=(
          (256, jnp.uint8),
          (512, jnp.uint8),
          (256, jnp.int8),
          (300, jnp.int8),
          (300, jnp.int16),
          (512, jnp.int16),
      ),
  )
  def test_narrow_labels_large_vocab(self, mode, spec):
    v_dim, label_dtype = spec
    b_dim, h_dim = 64, 16
    x, _, w = _make_inputs(19, b_dim, h_dim, v_dim)
    max_label = min(v_dim, int(jnp.iinfo(label_dtype).max) + 1)
    labels_i32 = (
        jax.random.randint(
            jax.random.key(29), (b_dim,), 0, max_label, dtype=jnp.int32
        )
        .at[0]
        .set(max_label - 1)
    )
    labels_narrow = labels_i32.astype(label_dtype)
    self.assertEqual(base._to_signed_labels(labels_narrow).dtype, jnp.int32)

    @jax.jit
    def _run():
      loss_n, lse_n = _fwd(
          mode, x, labels_narrow, w, b_block_size=32, v_block_size=128
      )
      loss_i, lse_i = _fwd(
          mode, x, labels_i32, w, b_block_size=32, v_block_size=128
      )
      dx_n, dw_n = _bwd(
          mode,
          1.0,
          lse_n,
          x,
          labels_narrow,
          w,
          b_block_size=32,
          v_block_size=128,
      )
      dx_i, dw_i = _bwd(
          mode, 1.0, lse_i, x, labels_i32, w, b_block_size=32, v_block_size=128
      )
      return (loss_n, lse_n, dx_n, dw_n), (loss_i, lse_i, dx_i, dw_i)

    narrow_res, i32_res = _run()
    chex.assert_trees_all_close(narrow_res, i32_res, atol=1e-5, rtol=1e-5)

  @parameterized.product(mode=_ALL_MODES, reduction=("sum", "mean", "none"))
  def test_empty_vocab(self, mode, reduction):
    b_dim, h_dim = 8, 16
    x, _, _ = _make_inputs(5, b_dim, h_dim, 4)
    w = jnp.zeros((h_dim, 0), dtype=jnp.float32)
    labels = jnp.zeros((b_dim,), dtype=jnp.int32)
    loss, lse = _fwd(mode, x, labels, w, reduction=reduction, b_block_size=4)
    dout = jnp.ones((b_dim,), dtype=jnp.float32) if reduction == "none" else 1.0
    dx, dw = _bwd(
        mode,
        dout,
        lse,
        x,
        labels,
        w,
        reduction=reduction,
        b_block_size=4,
    )
    self.assertEqual(lse.shape, (b_dim,))
    self.assertEqual(dx.shape, (b_dim, h_dim))
    self.assertEqual(dw.shape, (h_dim, 0))
    self.assertTrue(jnp.all(jnp.isneginf(loss)))
    self.assertTrue(jnp.all(jnp.isneginf(lse)))
    self.assertTrue(jnp.all(dx == 0.0))
    if reduction == "none":
      self.assertEqual(loss.shape, (b_dim,))
    else:
      self.assertEqual(loss.shape, ())

  @parameterized.product(mode=_ALL_MODES, reduction=("sum", "mean", "none"))
  def test_empty_batch(self, mode, reduction):
    h_dim, v_dim = 16, 36
    x = jnp.zeros((0, h_dim), dtype=jnp.float32)
    labels = jnp.zeros((0,), dtype=jnp.int32)
    w = jnp.ones((h_dim, v_dim), dtype=jnp.float32)
    loss, lse = _fwd(
        mode,
        x,
        labels,
        w,
        reduction=reduction,
        b_block_size=4,
        v_block_size=16,
    )
    dout = jnp.ones((0,), dtype=jnp.float32) if reduction == "none" else 1.0
    dx, dw = _bwd(
        mode,
        dout,
        lse,
        x,
        labels,
        w,
        reduction=reduction,
        b_block_size=4,
        v_block_size=16,
    )
    self.assertEqual(lse.shape, (0,))
    self.assertEqual(dx.shape, (0, h_dim))
    self.assertEqual(dw.shape, (h_dim, v_dim))
    if reduction == "none":
      self.assertEqual(loss.shape, (0,))
      self.assertTrue(jnp.all(dw == 0.0))
    elif reduction == "mean":
      self.assertTrue(jnp.isnan(loss))
      self.assertTrue(jnp.all(jnp.isnan(dw)))
    else:
      self.assertEqual(float(loss), 0.0)
      self.assertTrue(jnp.all(dw == 0.0))

  @parameterized.product(mode=_ALL_MODES, reduction=("sum", "mean", "none"))
  def test_empty_hidden_dim(self, mode, reduction):
    b_dim, v_dim = 16, 36
    x = jnp.zeros((b_dim, 0), dtype=jnp.float32)
    labels = jnp.arange(b_dim, dtype=jnp.int32)
    w = jnp.zeros((0, v_dim), dtype=jnp.float32)
    loss, lse = _fwd(
        mode, x, labels, w, reduction=reduction, b_block_size=8, v_block_size=16
    )
    dout = jnp.ones((b_dim,), dtype=jnp.float32) if reduction == "none" else 1.0
    dx, dw = _bwd(
        mode,
        dout,
        lse,
        x,
        labels,
        w,
        reduction=reduction,
        b_block_size=8,
        v_block_size=16,
    )
    expected_lse = jnp.full((b_dim,), jnp.log(v_dim), dtype=jnp.float32)
    expected_loss = base._reduce_loss(expected_lse, reduction)
    chex.assert_trees_all_close(loss, expected_loss, atol=1e-5, rtol=1e-5)
    chex.assert_trees_all_close(lse, expected_lse, atol=1e-5, rtol=1e-5)
    self.assertEqual(dx.shape, (b_dim, 0))
    self.assertEqual(dw.shape, (0, v_dim))

  @parameterized.parameters(
      (0, None, "b_block_size"),
      (-1, None, "b_block_size"),
      (None, 0, "v_block_size"),
      (None, -1, "v_block_size"),
  )
  def test_non_positive_block_size_raises_value_error(
      self, b_block_size, v_block_size, expected_name
  ):
    x, labels, w = _make_inputs(0, 16, 8, 32)
    lse = jnp.zeros((16,), dtype=jnp.float32)
    with self.assertRaisesRegex(
        ValueError, f"{expected_name} must be positive"
    ):
      base._linear_softmax_cross_entropy_loss_fwd_xla(
          x,
          labels,
          w,
          b_block_size=b_block_size,
          v_block_size=v_block_size,
      )
    with self.assertRaisesRegex(
        ValueError, f"{expected_name} must be positive"
    ):
      base._linear_softmax_cross_entropy_loss_bwd_xla(
          1.0,
          lse,
          x,
          labels,
          w,
          b_block_size=b_block_size,
          v_block_size=v_block_size,
      )

  @parameterized.parameters(*_ALL_MODES)
  def test_unsupported_reduction_raises_value_error(self, mode):
    x, labels, w = _make_inputs(0, 16, 8, 32)
    lse = jnp.zeros((16,), dtype=jnp.float32)
    bad_reduction: Any = "invalid"
    with self.assertRaisesRegex(ValueError, "Unsupported reduction"):
      _fwd(mode, x, labels, w, reduction=bad_reduction)
    with self.assertRaisesRegex(ValueError, "Unsupported reduction"):
      _bwd(mode, 1.0, lse, x, labels, w, reduction=bad_reduction)

  @parameterized.named_parameters(
      ("unchunked", 64, 32, 128, None, False),
      ("batch_chunked", 640, 4, 256, 256 * 256 * 4, False),
      ("2d_chunked", 300, 16, 512, 32 * 128 * 4, True),
  )
  def test_vmap_value_and_grad(self, b_dim, h_dim, v_dim, max_bytes, expect_2d):
    fn = base.LinearSoftmaxCrossEntropyLoss()
    x0, labels0, w = _make_inputs(1, b_dim, h_dim, v_dim)
    x1, labels1, _ = _make_inputs(2, b_dim, h_dim, v_dim)
    vg = jax.value_and_grad(fn, argnums=(0, 2))
    xs, labels = jnp.stack([x0, x1]), jnp.stack([labels0, labels1])

    @jax.jit
    def _run():
      with jax.default_matmul_precision("highest"):
        losses, (dxs, dws) = jax.vmap(vg, in_axes=(0, 0, None))(xs, labels, w)
        refs = [vg(xi, li, w) for xi, li in [(x0, labels0), (x1, labels1)]]
        return losses, dxs, dws, refs

    if max_bytes is not None:
      with mock.patch.object(base, "_max_logits_bytes", return_value=max_bytes):
        b_block, v_block = base._resolve_block_sizes(x0, w, None, None)
        self.assertLess(b_block, b_dim)
        if expect_2d:
          self.assertLess(v_block, v_dim)
        else:
          self.assertEqual(v_block, v_dim)
        losses, dxs, dws, refs = _run()
    else:
      losses, dxs, dws, refs = _run()
    for i, (ref_loss, (ref_dx, ref_dw)) in enumerate(refs):
      chex.assert_trees_all_close(
          (losses[i], dxs[i], dws[i]),
          (ref_loss, ref_dx, ref_dw),
          atol=1e-5,
          rtol=1e-5,
      )

  def test_symbolic_shapes_raise_not_implemented(self):
    fn = base.LinearSoftmaxCrossEntropyLoss()
    (b_sym,) = jax.export.symbolic_shape("B")
    x = jax.ShapeDtypeStruct((b_sym, 32), jnp.float32)
    labels = jax.ShapeDtypeStruct((b_sym,), jnp.int32)
    w = jax.ShapeDtypeStruct((32, 64), jnp.float32)
    with self.assertRaisesRegex(NotImplementedError, "symbolic shapes"):
      jax.eval_shape(fn, x, labels, w)

  @parameterized.parameters(jnp.bfloat16, jnp.float16)
  def test_low_precision_vjp_grad_dtypes(self, dtype):
    x, labels, w = test_utils.generate_random_data(
        jax.random.key(0), b_dim=32, h_dim=16, v_dim=64
    )
    x = x.astype(dtype)
    w = w.astype(dtype)
    fn = base.LinearSoftmaxCrossEntropyLoss()
    _, (op_grad_x, op_grad_w) = jax.value_and_grad(fn, argnums=(0, 2))(
        x, labels, w
    )
    self.assertEqual(op_grad_x.dtype, dtype)
    self.assertEqual(op_grad_w.dtype, dtype)

  def test_unchunked_confident_target_precision_bf16(self):
    b_dim, h_dim, v_dim = 8, 16, 32
    x = jnp.ones((b_dim, h_dim), dtype=jnp.bfloat16)
    labels = jnp.arange(b_dim, dtype=jnp.int32)
    w = jnp.zeros((h_dim, v_dim), dtype=jnp.bfloat16).at[:, 0].set(0.5)
    _, dx, dw = self._assert_matches_reference(x, labels, w, "sum", use_op=True)
    self.assertTrue(jnp.any(dx != 0))
    self.assertTrue(jnp.any(dw != 0))

  @parameterized.named_parameters(
      ("unchunked", 4096, 16, 32, 8.0, 0.1, 0.3, True, None, None),
      ("batch_chunked", 2048, 8, 16, 140.0, 0.02, 0.05, False, 512, 16),
      ("2d_chunked", 2048, 8, 16, 140.0, 0.02, 0.05, False, 512, 8),
  )
  def test_f16_mean_no_overflow(
      self,
      b_dim,
      h_dim,
      v_dim,
      x_val,
      w_val,
      w0_val,
      use_op,
      b_block_size,
      v_block_size,
  ):
    x = jnp.full((b_dim, h_dim), x_val, dtype=jnp.float16)
    labels = jax.random.randint(jax.random.key(3), (b_dim,), 0, v_dim)
    w = jnp.full((h_dim, v_dim), w_val, dtype=jnp.float16).at[:, 0].set(w0_val)
    loss, dx, dw = self._assert_matches_reference(
        x,
        labels,
        w,
        "mean",
        use_op=use_op,
        b_block_size=b_block_size,
        v_block_size=v_block_size,
    )
    self.assertTrue(jnp.all(jnp.isfinite(loss)))
    self.assertTrue(jnp.all(jnp.isfinite(dx)))
    self.assertTrue(jnp.all(jnp.isfinite(dw)))

  @parameterized.parameters(*_ALL_MODES)
  def test_f16_none_small_dout_no_underflow(self, mode):
    b_dim, h_dim, v_dim = 2048, 16, 300
    x = jnp.full((b_dim, h_dim), 2.0, dtype=jnp.float16)
    labels = jnp.zeros((b_dim,), dtype=jnp.int32)
    w = (
        jnp.zeros((h_dim, v_dim), dtype=jnp.float16)
        .at[:, 0]
        .set(jnp.float16(0.3125))
    )
    dout = jnp.full((b_dim,), 1.0 / b_dim, dtype=jnp.float32)

    @jax.jit
    def _run():
      with jax.default_matmul_precision("highest"):
        loss, lse = _fwd(
            mode,
            x,
            labels,
            w,
            reduction="none",
            b_block_size=256,
            v_block_size=256,
        )
        dx, dw = _bwd(
            mode,
            dout,
            lse,
            x,
            labels,
            w,
            reduction="none",
            b_block_size=256,
            v_block_size=256,
        )
        ref_loss, ref_lse, ref_dx, ref_dw = _reference_fwd_bwd(
            x, labels, w, dout, "none"
        )
        return (loss, lse, dx, dw), (ref_loss, ref_lse, ref_dx, ref_dw)

    (loss, lse, dx, dw), (ref_loss, ref_lse, ref_dx, ref_dw) = _run()
    self.assertEqual(dx.dtype, jnp.float16)
    self.assertEqual(dw.dtype, jnp.float16)
    self.assertTrue(jnp.all(dw[:, 1:] > 0))
    chex.assert_trees_all_close(dw[:, 1:], ref_dw[:, 1:], atol=0.0, rtol=5e-2)
    chex.assert_trees_all_close(
        (loss, lse, dx, dw),
        (ref_loss, ref_lse, ref_dx, ref_dw),
        atol=5e-2,
        rtol=5e-2,
    )

  @parameterized.parameters(*_ALL_MODES)
  def test_f16_none_large_dout_no_overflow(self, mode):
    b_dim, h_dim, v_dim = 200, 16, 300
    x, labels, w = _make_inputs(
        42, b_dim, h_dim, v_dim, jnp.float16, jnp.float16
    )
    x = (x * 1e-2).astype(jnp.float16)
    w = (w * 1e-2).astype(jnp.float16)
    dout = jnp.full((b_dim,), 65536.0, dtype=jnp.float32)

    @jax.jit
    def _run():
      with jax.default_matmul_precision("highest"):
        loss, lse = _fwd(
            mode,
            x,
            labels,
            w,
            reduction="none",
            b_block_size=128,
            v_block_size=256,
        )
        dx, dw = _bwd(
            mode,
            dout,
            lse,
            x,
            labels,
            w,
            reduction="none",
            b_block_size=128,
            v_block_size=256,
        )
        ref_loss, ref_lse, ref_dx, ref_dw = _reference_fwd_bwd(
            x, labels, w, dout, "none"
        )
        return (loss, lse, dx, dw), (ref_loss, ref_lse, ref_dx, ref_dw)

    (loss, lse, dx, dw), (ref_loss, ref_lse, ref_dx, ref_dw) = _run()
    self.assertEqual(dx.dtype, jnp.float16)
    self.assertEqual(dw.dtype, jnp.float16)
    self.assertTrue(jnp.all(jnp.isfinite(dx)))
    self.assertTrue(jnp.all(jnp.isfinite(dw)))
    chex.assert_trees_all_close(
        (loss, lse, dx, dw),
        (ref_loss, ref_lse, ref_dx, ref_dw),
        atol=5e-2,
        rtol=5e-2,
    )

  @parameterized.named_parameters(
      ("small_b_large_v", 16, 8, 2500),
      ("large_b_small_v", 1500, 8, 32),
      ("batch_only_dispatch", 640, 8, 256),
  )
  def test_op_chunked_dispatch_and_block_budget(self, b_dim, h_dim, v_dim):
    x, labels, w = _make_inputs(31, b_dim, h_dim, v_dim)
    budget = 256 * 256 * 4 if b_dim == 640 else 1024
    with mock.patch.object(base, "_max_logits_bytes", return_value=budget):
      b_block, v_block = base._resolve_block_sizes(x, w, None, None)
      self.assertTrue(b_block < b_dim or v_block < v_dim)
      if b_dim == 640:
        self.assertLess(b_block, b_dim)
        self.assertEqual(v_block, v_dim)
      self._assert_matches_reference(x, labels, w, "sum", use_op=True)
      self.assertLessEqual(b_block, b_dim)
      self.assertLessEqual(v_block, v_dim)
      self.assertLessEqual(b_block * v_block * 4, budget)
      if v_block < v_dim:
        self.assertLessEqual(h_dim * v_block * 4, budget)

  def test_target_device_and_max_logits_bytes(self):
    for platform, want_gpu in (("cuda", True), ("rocm", True), ("tpu", False)):
      mesh = jax.sharding.AbstractMesh(
          (),
          (),
          abstract_device=jax.sharding.AbstractDevice(
              f"Abstract {platform}", 1, platform
          ),
      )
      with jax.sharding.use_abstract_mesh(mesh):
        self.assertEqual(
            base._target_device().platform in base._GPU_PLATFORMS, want_gpu
        )
        # AbstractDevice has no memory_stats -> safe 512 MiB fallback.
        self.assertEqual(base._max_logits_bytes(), 512 * 1024 * 1024)

    for platform, stats, want_budget in (
        ("cpu", None, 512 * 1024 * 1024),
        ("tpu", {"bytes_limit": 95 * 1024**3}, 512 * 1024 * 1024),
        ("gpu", None, 512 * 1024 * 1024),
        ("gpu", {"bytes_in_use": 0}, 512 * 1024 * 1024),
        ("gpu", {"bytes_limit": 16 * 1024**3}, 512 * 1024 * 1024),
        ("gpu", {"bytes_limit": 24 * 1024**3}, 512 * 1024 * 1024),
        ("gpu", {"bytes_limit": 60 * 1024**3}, 2 * 1024 * 1024 * 1024),
    ):
      fake_dev = _fake_device(platform, stats=stats)
      with mock.patch.object(
          base.backend, "get_default_device", return_value=fake_dev
      ):
        self.assertEqual(base._max_logits_bytes(), want_budget)

    # Matching concrete mesh device_kind keeps the 2 GiB GPU budget, while
    # JaxRuntimeError from memory_stats (e.g. non-PjRt) falls back to 512 MiB.
    h100_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice(
            "NVIDIA Abstract GPU", 1, "cuda"
        ),
    )
    h100_dev = _fake_device(
        "gpu", "NVIDIA Abstract GPU", stats={"bytes_limit": 60 * 1024**3}
    )
    with (
        mock.patch.object(
            base.backend, "get_default_device", return_value=h100_dev
        ),
        jax.sharding.use_abstract_mesh(h100_mesh),
    ):
      self.assertEqual(base._max_logits_bytes(), 2 * 1024 * 1024 * 1024)
    err_dev = _fake_device(
        "gpu",
        "NVIDIA Abstract GPU",
        stats_error=jax.errors.JaxRuntimeError("non-PjRt"),
    )
    with mock.patch.object(
        base.backend, "get_default_device", return_value=err_dev
    ):
      self.assertEqual(base._max_logits_bytes(), 512 * 1024 * 1024)
    # Unconfigured mock GPU devices (e.g. arg_specs tests) fall back cleanly.
    unconfigured_mock_gpu = mock.Mock(
        spec=jax.Device, platform="gpu", device_kind="NVIDIA H100 80GB HBM3"
    )
    with mock.patch.object(
        base.backend, "get_default_device", return_value=unconfigured_mock_gpu
    ):
      self.assertEqual(base._max_logits_bytes(), 512 * 1024 * 1024)

  def test_prepare_gpu_loop_operands(self):
    x_f32 = jnp.ones((4, 8), dtype=jnp.float32)
    w_bf16 = jnp.ones((8, 16), dtype=jnp.bfloat16)
    x_bf16 = jnp.ones((4, 8), dtype=jnp.bfloat16)
    x_f16 = jnp.ones((4, 8), dtype=jnp.float16)
    w_f32 = jnp.ones((8, 16), dtype=jnp.float32)
    tpu_dev = jax.sharding.AbstractDevice("TPU v6e", 1, "tpu")
    small_gpu_dev = _fake_device(
        "gpu", "NVIDIA Small GPU", stats={"bytes_limit": 16 * 1024**3}
    )
    large_gpu_dev = _fake_device(
        "gpu", "NVIDIA Large GPU", stats={"bytes_limit": 60 * 1024**3}
    )

    with mock.patch.object(base, "_target_device", return_value=tpu_dev):
      self.assertEqual(
          base._prepare_gpu_loop_operands(x_f32, w_bf16)[0].dtype, jnp.bfloat16
      )
      self.assertIsNone(base._prepare_gpu_loop_operands(x_bf16, w_f32)[1])
    with (
        mock.patch.object(base, "_target_device", return_value=large_gpu_dev),
        mock.patch.object(base, "_MAX_UNCHUNKED_LOGITS_BYTES", 511),
    ):
      # Large-VRAM GPU still hoists w even when w_bytes (512) > budget (511).
      w_dot, x_dt = base._prepare_gpu_loop_operands(x_f32, w_bf16)
      self.assertEqual(w_dot.dtype, jnp.float32)
      self.assertIsNone(x_dt)
      w_dot, x_dt = base._prepare_gpu_loop_operands(x_f16, w_bf16)
      self.assertEqual(w_dot.dtype, jnp.float32)
      self.assertEqual(x_dt, jnp.float32)
      w_dot, x_dt = base._prepare_gpu_loop_operands(x_bf16, w_bf16)
      self.assertEqual(w_dot.dtype, jnp.bfloat16)
      self.assertIsNone(x_dt)
      w_dot, x_dt = base._prepare_gpu_loop_operands(x_bf16, w_f32)
      self.assertEqual(w_dot.dtype, jnp.float32)
      self.assertEqual(x_dt, jnp.float32)
    # Small-VRAM GPU skips oversized w upcast without downcasting or casting x,
    # while still upcasting <= budget weights and casting x when w is f32.
    with (
        mock.patch.object(base, "_target_device", return_value=small_gpu_dev),
        mock.patch.object(base, "_MAX_UNCHUNKED_LOGITS_BYTES", 512),
    ):
      # w_bf16 -> f32 is 8 * 16 * 4 = 512 bytes <= 512 -> promotes w.
      w_dot, x_dt = base._prepare_gpu_loop_operands(x_f32, w_bf16)
      self.assertEqual(w_dot.dtype, jnp.float32)
      self.assertIsNone(x_dt)
    with (
        mock.patch.object(base, "_target_device", return_value=small_gpu_dev),
        mock.patch.object(base, "_MAX_UNCHUNKED_LOGITS_BYTES", 511),
    ):
      # 512 bytes > 511 -> skips w upcast and leaves x uncast for both f32/f16.
      w_dot, x_dt = base._prepare_gpu_loop_operands(x_f32, w_bf16)
      self.assertEqual(w_dot.dtype, jnp.bfloat16)
      self.assertIsNone(x_dt)
      w_dot, x_dt = base._prepare_gpu_loop_operands(x_f16, w_bf16)
      self.assertEqual(w_dot.dtype, jnp.bfloat16)
      self.assertIsNone(x_dt)
      # x_bf16, w_f32 needs 0 extra weight bytes -> still casts x chunks to f32.
      w_dot, x_dt = base._prepare_gpu_loop_operands(x_bf16, w_f32)
      self.assertEqual(w_dot.dtype, jnp.float32)
      self.assertEqual(x_dt, jnp.float32)

  def _assert_homogeneous_scan_jaxpr(self, jaxpr, x_shape, w_shape, w_dtype):
    scan_indices = [
        i for i, e in enumerate(jaxpr.eqns) if e.primitive.name == "scan"
    ]
    self.assertLen(scan_indices, 1)
    # Every dot_general (inside scan and in any tail) has homogeneous dtypes.
    dots = _dot_general_eqns(jaxpr)
    self.assertNotEmpty(dots)
    for dot in dots:
      lhs_aval, rhs_aval = dot.invars[0].aval, dot.invars[1].aval
      self.assertIsInstance(lhs_aval, jax.core.ShapedArray)
      self.assertIsInstance(rhs_aval, jax.core.ShapedArray)
      self.assertEqual(lhs_aval.dtype, rhs_aval.dtype)
    # Only w is promoted before scan; x stays in x_dtype until chunked inside.
    pre_scan_convert_shapes = [
        e.outvars[0].aval.shape
        for e in jaxpr.eqns[: scan_indices[0]]
        if e.primitive.name == "convert_element_type"
        and isinstance(e.outvars[0].aval, jax.core.ShapedArray)
    ]
    if w_dtype != jnp.float32:
      self.assertIn(w_shape, pre_scan_convert_shapes)
    self.assertNotIn(x_shape, pre_scan_convert_shapes)

  @parameterized.product(
      dtypes=(
          (jnp.float32, jnp.bfloat16),
          (jnp.bfloat16, jnp.float32),
          (jnp.float16, jnp.float32),
      ),
      b_dim=(512, 600),
  )
  def test_gpu_1d_scan_mixed_dtypes_hoists_w_and_preserves_grad_dtypes(
      self, dtypes, b_dim
  ):
    x_dtype, w_dtype = dtypes
    x, labels, w = _make_inputs(83, b_dim, 16, 128, x_dtype, w_dtype)
    lse = jnp.zeros((b_dim,), dtype=jnp.float32)
    large_gpu_dev = _fake_device(
        "gpu", "NVIDIA Large GPU", stats={"bytes_limit": 60 * 1024**3}
    )

    with mock.patch.object(base, "_target_device", return_value=large_gpu_dev):
      self._assert_matches_reference(
          x, labels, w, "mean", b_block_size=256, v_block_size=128
      )
      fwd_jaxpr = jax.make_jaxpr(
          lambda a, l, b: base._linear_softmax_cross_entropy_loss_fwd_xla(
              a, l, b, b_block_size=256, v_block_size=128
          )
      )(x, labels, w).jaxpr
      bwd_jaxpr = jax.make_jaxpr(
          lambda lse_in, a, l, b: (
              base._linear_softmax_cross_entropy_loss_bwd_xla(
                  1.0, lse_in, a, l, b, b_block_size=256, v_block_size=128
              )
          )
      )(lse, x, labels, w).jaxpr
      # Exact b_block_size == b_dim runs unchunked (0 scans) in both fwd & bwd.
      unchunked_fwd = jax.make_jaxpr(
          lambda a, l, b: base._linear_softmax_cross_entropy_loss_fwd_xla(
              a, l, b, b_block_size=b_dim, v_block_size=128
          )
      )(x, labels, w).jaxpr
      unchunked_bwd = jax.make_jaxpr(
          lambda lse_in, a, l, b: (
              base._linear_softmax_cross_entropy_loss_bwd_xla(
                  1.0, lse_in, a, l, b, b_block_size=b_dim, v_block_size=128
              )
          )
      )(lse, x, labels, w).jaxpr

    self.assertEmpty(
        [e for e in unchunked_fwd.eqns if e.primitive.name == "scan"]
    )
    self.assertEmpty(
        [e for e in unchunked_bwd.eqns if e.primitive.name == "scan"]
    )
    for jaxpr in (fwd_jaxpr, bwd_jaxpr):
      self._assert_homogeneous_scan_jaxpr(jaxpr, x.shape, w.shape, w_dtype)

  def test_resolve_block_sizes_boundary_and_mixed_dtypes(self):
    # Exact logit-budget boundary for bf16 (2B) vs mixed bf16/f32 (4B).
    b_at_budget = base._max_logits_bytes() // (262144 * 2)
    x_bf16 = jax.ShapeDtypeStruct((b_at_budget, 16), jnp.bfloat16)
    w_bf16 = jax.ShapeDtypeStruct((16, 262144), jnp.bfloat16)
    w_bf16_over = jax.ShapeDtypeStruct((16, 262145), jnp.bfloat16)
    w_f32 = jax.ShapeDtypeStruct((16, 262144), jnp.float32)
    x_f32 = jax.ShapeDtypeStruct((b_at_budget, 16), jnp.float32)
    is_tpu = base._target_device().platform == "tpu"
    expected_over = (
        (b_at_budget, 4096) if is_tpu else (b_at_budget // 2, 262145)
    )
    expected_mixed = (
        (b_at_budget, 4096) if is_tpu else (b_at_budget // 2, 262144)
    )
    self.assertEqual(
        base._resolve_block_sizes(x_bf16, w_bf16, None, None),
        (b_at_budget, 262144),
    )
    self.assertEqual(
        base._resolve_block_sizes(x_bf16, w_bf16_over, None, None),
        expected_over,
    )
    self.assertEqual(
        base._resolve_block_sizes(x_bf16, w_f32, None, None),
        expected_mixed,
    )
    self.assertEqual(
        base._resolve_block_sizes(x_f32, w_bf16, None, None),
        expected_mixed,
    )

  def test_resolve_block_sizes_routes_tpu_vs_gpu_devices(self):
    x = jax.ShapeDtypeStruct((16384, 256), jnp.float32)
    w = jax.ShapeDtypeStruct((256, 119548), jnp.bfloat16)
    tpu_dev = jax.sharding.AbstractDevice("TPU v6 lite", 1, "tpu")
    gpu_dev = jax.sharding.AbstractDevice("NVIDIA H100", 1, "cuda")
    with mock.patch.object(base, "_target_device", return_value=tpu_dev):
      self.assertEqual(
          base._resolve_block_sizes(x, w, None, None), (1024, 4096)
      )
    with mock.patch.object(base, "_target_device", return_value=gpu_dev):
      self.assertEqual(
          base._resolve_block_sizes(x, w, None, None), (1024, 119548)
      )

  @parameterized.named_parameters(
      ("unchunked_medium", 4096, 1024, 4096, 2, (4096, 4096)),
      (
          "unchunked_b1024_h512_v119548_f32",
          1024,
          512,
          119548,
          4,
          (1024, 119548),
      ),
      ("unchunked_gemma3_b1024_bf16", 1024, 3840, 262144, 2, (1024, 262144)),
      ("tpu_2d_b16384_h256_f32", 16384, 256, 119548, 4, (1024, 4096)),
      ("tpu_2d_b16384_h256_bf16", 16384, 256, 119548, 2, (2048, 4096)),
      ("tpu_2d_b4096_h512_f32", 4096, 512, 119548, 4, (1024, 4096)),
      ("tpu_2d_nonaligned_bf16", 3600, 200, 119548, 2, (1920, 4096)),
      ("tpu_2d_large_h5000_bf16", 5000, 5000, 119548, 2, (1792, 4096)),
      ("tpu_2d_large_h5000_f32", 5000, 5000, 119548, 4, (1024, 4096)),
      ("gemma3_4b_b131072_f32", 131072, 2560, 262144, 4, (1024, 4096)),
      ("gemma3_7b_b1024_f32", 1024, 3840, 262144, 4, (1024, 4096)),
      ("gemma3_7b_b32768_f32", 32768, 3840, 262144, 4, (1024, 4096)),
      ("gemma3_7b_b4096_bf16", 4096, 3840, 262144, 2, (2048, 4096)),
      ("deepseek_v3_b32768_f32", 32768, 7168, 128256, 4, (1024, 4096)),
      ("dw_v_cap_h12288_f32", 4096, 12288, 128256, 4, (2048, 2048)),
      ("zero_hidden_dim", 16384, 0, 119548, 4, (1024, 4096)),
      ("huge_hidden_dim", 128, 200_000_000, 256, 2, (128, 1)),
  )
  def test_choose_block_sizes_tpu_regimes(
      self, b_dim, h_dim, v_dim, elem_bytes, expected
  ):
    b_block, v_block = base._choose_block_sizes(
        b_dim, h_dim, v_dim, elem_bytes, is_tpu=True
    )
    self.assertEqual((b_block, v_block), expected)
    if v_block < v_dim:
      self.assertLessEqual(
          b_block * v_block * elem_bytes, base._TPU_2D_TILE_BYTES
      )
      if h_dim > 0 and v_block > 1:
        self.assertLessEqual(h_dim * v_block * 4, base._TPU_2D_MAX_DW_V_BYTES)

  @parameterized.product(
      b_dim=(64, 50),
      v_case=((256, 128), (300, 128), (192, 64)),
      reduction=("sum", "mean", "none"),
  )
  def test_2d_single_batch_block_fast_path_and_dw_alignment(
      self, b_dim, v_case, reduction
  ):
    v_dim, v_block_size = v_case
    x, labels, w = _make_inputs(91, b_dim, 16, v_dim, jnp.float32, jnp.bfloat16)
    self._assert_matches_reference(
        x, labels, w, reduction, b_block_size=64, v_block_size=v_block_size
    )
    fwd_jaxpr = jax.make_jaxpr(
        lambda a, l, b: base._linear_softmax_cross_entropy_loss_fwd_xla(
            a,
            l,
            b,
            reduction=reduction,
            b_block_size=64,
            v_block_size=v_block_size,
        )
    )(x, labels, w).jaxpr
    bwd_jaxpr = jax.make_jaxpr(
        lambda lse_in, a, l, b: base._linear_softmax_cross_entropy_loss_bwd_xla(
            _default_dout(b_dim, reduction, False),
            lse_in,
            a,
            l,
            b,
            reduction=reduction,
            b_block_size=64,
            v_block_size=v_block_size,
        )
    )(jnp.zeros((b_dim,), dtype=jnp.float32), x, labels, w).jaxpr
    # Outer vocab loop should not contain an inner batch loop.
    for jaxpr in (fwd_jaxpr, bwd_jaxpr):
      loop_eqns = [
          e for e in jaxpr.eqns if e.primitive.name in ("scan", "while")
      ]
      self.assertLen(loop_eqns, 1)
      sub = (
          loop_eqns[0].params.get("jaxpr") or loop_eqns[0].params["body_jaxpr"]
      )
      body_jaxpr = sub.jaxpr
      self.assertEmpty(
          [e for e in body_jaxpr.eqns if e.primitive.name in ("scan", "while")]
      )
    # Backward dw carry is padded up to _BLOCK_ALIGN (128) along vocab dim.
    bwd_loop = [
        e for e in bwd_jaxpr.eqns if e.primitive.name in ("scan", "while")
    ][0]
    dw_carry_shapes = [
        v.aval.shape
        for v in bwd_loop.outvars
        if isinstance(v.aval, jax.core.ShapedArray) and v.aval.ndim == 2
    ]
    self.assertIn((16, base._align_up(v_dim)), dw_carry_shapes)

  def test_choose_block_sizes_regimes(self):
    # Fits unchunked (b=1024, h=512, v=128256, bf16 = 250.5 MiB <= 512 MiB).
    self.assertEqual(
        base._choose_block_sizes(1024, 512, 128256, 2), (1024, 128256)
    )
    # 1D batch-only chunking splits evenly (including aligned_even < max).
    self.assertEqual(
        base._choose_block_sizes(4096, 512, 128256, 2), (2048, 128256)
    )
    self.assertEqual(
        base._choose_block_sizes(16384, 512, 128256, 2), (2048, 128256)
    )
    self.assertEqual(
        base._choose_block_sizes(4096, 512, 151936, 2), (1408, 151936)
    )
    # Exact 4 GiB dw_fits boundary (<= stays 1D, > falls back to 2D).
    self.assertEqual(
        base._choose_block_sizes(4096, 4096, 262144, 2), (1024, 262144)
    )
    self.assertEqual(
        base._choose_block_sizes(4096, 4096, 262145, 2), (256, 32768)
    )
    # Exact max_b == _MIN_B_BLOCK_SIZE (256) boundary (1D vs 2D).
    self.assertEqual(
        base._choose_block_sizes(1024, 512, 1_048_576, 2), (256, 1_048_576)
    )
    self.assertEqual(
        base._choose_block_sizes(1024, 512, 1_048_577, 2), (256, 65536)
    )
    # Oversized f32[H, V] dw carry forces 2D fallback even when logits fit.
    self.assertEqual(
        base._choose_block_sizes(50, 4096, 5_000_000, 2), (50, 32768)
    )
    self.assertEqual(
        base._choose_block_sizes(1024, 4096, 1_000_000, 2), (256, 32768)
    )
    # 2D fallback caps v_block_size by both _MAX_V_BLOCK_SIZE and h_dim dw_v.
    for b_dim, v_dim in ((1024, 2_000_000), (64, 5_000_000)):
      b_block, v_block = base._choose_block_sizes(b_dim, 512, v_dim, 2)
      self.assertEqual(b_block, min(b_dim, base._MIN_B_BLOCK_SIZE))
      self.assertEqual(v_block, base._MAX_V_BLOCK_SIZE)
      b_block, v_block = base._choose_block_sizes(b_dim, 4096, v_dim, 2)
      self.assertEqual(b_block, min(b_dim, base._MIN_B_BLOCK_SIZE))
      self.assertEqual(v_block, 32768)
      self.assertLessEqual(
          b_block * v_block * 2, base._MAX_UNCHUNKED_LOGITS_BYTES
      )
      self.assertLessEqual(4096 * v_block * 4, base._MAX_UNCHUNKED_LOGITS_BYTES)
    # _align_down preserves small positive values (< 128) and clamps 0 to 1.
    self.assertEqual(
        base._choose_block_sizes(128, 4_000_000, 512, 2), (128, 33)
    )
    self.assertEqual(
        base._choose_block_sizes(128, 200_000_000, 256, 2), (128, 1)
    )
    # Zero dimensions.
    self.assertEqual(base._choose_block_sizes(0, 64, 128, 2), (1, 128))
    self.assertEqual(base._choose_block_sizes(128, 64, 0, 2), (128, 1))
    self.assertEqual(base._choose_block_sizes(128, 0, 256, 2), (128, 256))
    self.assertEqual(
        base._choose_block_sizes(1024, 0, 2_000_000, 2), (256, 65536)
    )
    # Exact 2 GiB GPU unchunked vs 1D boundary and 512 MiB 2D dw_v cap.
    gpu_budget = 2 * 1024 * 1024 * 1024
    self.assertEqual(
        base._choose_block_sizes(
            4096, 16, 262144, 2, max_logits_bytes=gpu_budget
        ),
        (4096, 262144),
    )
    self.assertEqual(
        base._choose_block_sizes(
            4096, 16, 262145, 2, max_logits_bytes=gpu_budget
        ),
        (2048, 262145),
    )
    self.assertEqual(
        base._choose_block_sizes(
            1024, 4096, 5_000_000, 2, max_logits_bytes=gpu_budget
        ),
        (256, 32768),
    )
    # Small max_logits_bytes binds dw_v_budget when h_dim * 4 > b * elem_bytes.
    self.assertEqual(
        base._choose_block_sizes(16, 64, 256, 2, max_logits_bytes=1024),
        (16, 4),
    )
    # _even_aligned_block rounds up when even % 128 == 1 (1025 -> 1152, 129 ->
    # 256), ensuring num_chunks * block >= dim.
    self.assertEqual(base._even_aligned_block(2050, 1536), 1152)
    self.assertEqual(base._even_aligned_block(257, 256), 256)

  def test_resolve_block_sizes_partial_and_empty_dims(self):
    x = jax.ShapeDtypeStruct((256, 16), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((16, 512), jnp.bfloat16)
    self.assertEqual(base._resolve_block_sizes(x, w, 64, None), (64, 512))
    self.assertEqual(base._resolve_block_sizes(x, w, None, 128), (256, 128))
    self.assertEqual(base._resolve_block_sizes(x, w, 1024, None), (256, 512))
    self.assertEqual(base._resolve_block_sizes(x, w, None, 1024), (256, 512))
    # Empty dims keep >= 1 via auto-sizing and partial overrides.
    x_empty = jax.ShapeDtypeStruct((0, 16), jnp.bfloat16)
    w_empty = jax.ShapeDtypeStruct((16, 0), jnp.bfloat16)
    self.assertEqual(
        base._resolve_block_sizes(x_empty, w, None, None), (1, 512)
    )
    self.assertEqual(base._resolve_block_sizes(x_empty, w, None, 16), (1, 16))
    self.assertEqual(
        base._resolve_block_sizes(x, w_empty, None, None), (256, 1)
    )
    self.assertEqual(base._resolve_block_sizes(x, w_empty, 16, None), (16, 1))

  @parameterized.parameters(*_ALL_MODES)
  def test_uint64_labels_under_x64(self, mode):
    with jax.enable_x64():
      x, labels_signed, w = _make_inputs(23, 16, 8, 36)
      labels_u64 = (
          labels_signed.astype(jnp.uint64).at[0].set(jnp.uint64(1 << 32))
      )
      expected_labels = labels_signed.at[0].set(-1)
      self.assertEqual(base._to_signed_labels(labels_u64).dtype, jnp.int64)
      loss_u64, lse_u64 = _fwd(
          mode,
          x,
          labels_u64,
          w,
          reduction="none",
          b_block_size=8,
          v_block_size=16,
      )
      dx_u64, dw_u64 = _bwd(
          mode,
          jnp.ones_like(loss_u64),
          lse_u64,
          x,
          labels_u64,
          w,
          reduction="none",
          b_block_size=8,
          v_block_size=16,
      )
      loss_ref, lse_ref = _fwd(
          mode,
          x,
          expected_labels,
          w,
          reduction="none",
          b_block_size=8,
          v_block_size=16,
      )
      dx_ref, dw_ref = _bwd(
          mode,
          jnp.ones_like(loss_ref),
          lse_ref,
          x,
          expected_labels,
          w,
          reduction="none",
          b_block_size=8,
          v_block_size=16,
      )
      chex.assert_trees_all_close(
          (loss_u64, lse_u64, dx_u64, dw_u64),
          (loss_ref, lse_ref, dx_ref, dw_ref),
          atol=1e-5,
          rtol=1e-5,
      )

  @parameterized.product(
      reduction=("sum", "mean", "none"),
      b_dim=(512, 600),
      dtypes=(
          (jnp.float32, jnp.float32),
          (jnp.bfloat16, jnp.bfloat16),
          (jnp.float32, jnp.bfloat16),
          (jnp.bfloat16, jnp.float32),
          (jnp.float16, jnp.float16),
      ),
  )
  def test_batch_only_chunked_matches_reference(self, reduction, b_dim, dtypes):
    x_dtype, w_dtype = dtypes
    x, labels, w = _make_inputs(77, b_dim, 16, 128, x_dtype, w_dtype)
    dout = None if reduction == "none" else jnp.array(2.5, dtype=jnp.float32)
    self._assert_matches_reference(
        x,
        labels,
        w,
        reduction,
        dout=dout,
        b_block_size=256,
        v_block_size=128,
    )

  def test_out_of_range_labels_match_chunked(self):
    b_dim, h_dim, v_dim = 16, 8, 20
    x, _, w = _make_inputs(41, b_dim, h_dim, v_dim)
    labels = (
        jnp.arange(b_dim, dtype=jnp.int32)
        .at[0]
        .set(-1)
        .at[1]
        .set(v_dim)
        .at[2]
        .set(v_dim + 7)
        .at[3]
        .set(v_dim + 16)
        .at[4]
        .set(16)
        .at[5]
        .set(v_dim - 1)
    )

    @jax.jit
    def _run():
      with jax.default_matmul_precision("highest"):
        loss_u, lse_u = _fwd("unchunked", x, labels, w, reduction="none")
        dout = jnp.ones_like(loss_u)
        dx_u, dw_u = _bwd(
            "unchunked", dout, lse_u, x, labels, w, reduction="none"
        )
        loss_b, lse_b = _fwd(
            "batch_chunked", x, labels, w, reduction="none", b_block_size=8
        )
        dx_b, dw_b = _bwd(
            "batch_chunked",
            dout,
            lse_b,
            x,
            labels,
            w,
            reduction="none",
            b_block_size=8,
        )
        loss_c, lse_c = _fwd(
            "chunked",
            x,
            labels,
            w,
            reduction="none",
            b_block_size=8,
            v_block_size=16,
        )
        dx_c, dw_c = _bwd(
            "chunked",
            dout,
            lse_c,
            x,
            labels,
            w,
            reduction="none",
            b_block_size=8,
            v_block_size=16,
        )
        dx_ad, dw_ad = jax.grad(
            lambda x_in, w_in: jnp.sum(
                _fwd("unchunked", x_in, labels, w_in, reduction="none")[0]
            ),
            argnums=(0, 1),
        )(x, w)
        return (
            (loss_u, lse_u, dx_u, dw_u),
            (loss_b, lse_b, dx_b, dw_b),
            (loss_c, lse_c, dx_c, dw_c),
            (dx_ad, dw_ad),
        )

    unchunked, batch_chunked, chunked, autodiff = _run()
    chex.assert_trees_all_close(unchunked, batch_chunked, atol=1e-3, rtol=1e-3)
    chex.assert_trees_all_close(unchunked, chunked, atol=1e-3, rtol=1e-3)
    chex.assert_trees_all_close(unchunked[2:], autodiff, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
  absltest.main()
