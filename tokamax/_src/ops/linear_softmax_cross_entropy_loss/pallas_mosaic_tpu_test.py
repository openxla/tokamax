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

import dataclasses
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src.ops import op
from tokamax._src.ops.linear_softmax_cross_entropy_loss import base
from tokamax._src.ops.linear_softmax_cross_entropy_loss import pallas_mosaic_tpu
from tokamax._src.ops.linear_softmax_cross_entropy_loss import test_utils

generate_random_data = test_utils.generate_random_data
PallasMosaicTpuLinearSoftmaxCrossEntropyLoss = (
    pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLoss
)
LinearSoftmaxCrossEntropyLoss = base.LinearSoftmaxCrossEntropyLoss


def setUpModule() -> None:
  # Initialize the default backend so that every test shard touches the
  # accelerator, including shards that only run the host-side
  # TpuLaneAndSublaneAlignmentTest cases.
  jax.devices()


class FlashLcePallasMosaicTpuTest(parameterized.TestCase):

  def setUp(self):
    if jax.default_backend() != "tpu":
      self.skipTest("Only supported on TPUs.")
    super().setUp()

  @parameterized.named_parameters(
      dict(
          testcase_name="op_wrapper_fwd_bwd_small_size_sum_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="sum",
      ),
      dict(
          testcase_name="op_wrapper_fwd_bwd_medium_size_sum_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="sum",
      ),
      dict(
          testcase_name="op_wrapper_fwd_bwd_large_size_sum_reduction_test",
          b_dim=16384,
          h_dim=4096,
          v_dim=16384,
          reduction="sum",
      ),
      dict(
          testcase_name="op_wrapper_fwd_bwd_small_size_mean_reduction_test",
          b_dim=1024,
          h_dim=512,
          v_dim=2048,
          reduction="mean",
      ),
      dict(
          testcase_name="op_wrapper_fwd_bwd_medium_size_mean_reduction_test",
          b_dim=4096,
          h_dim=1024,
          v_dim=4096,
          reduction="mean",
      ),
      dict(
          testcase_name="op_wrapper_fwd_bwd_large_size_mean_reduction_test",
          b_dim=16384,
          h_dim=4096,
          v_dim=16384,
          reduction="mean",
      ),
  )
  def test_op_wrapper_fwd_bwd(self, b_dim, h_dim, v_dim, reduction):
    x, labels, w = generate_random_data(jax.random.key(42), b_dim, h_dim, v_dim)

    fn_pallas = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    fn_reference = LinearSoftmaxCrossEntropyLoss()

    kernel_loss, (kernel_grad_x, kernel_grad_w) = jax.value_and_grad(
        fn_pallas, argnums=(0, 2)
    )(x, labels, w, reduction=reduction)
    ref_loss, (ref_grad_x, ref_grad_w) = jax.value_and_grad(
        fn_reference, argnums=(0, 2)
    )(x, labels, w, reduction=reduction)

    self.assertTrue(jnp.allclose(ref_loss, kernel_loss, atol=3e-2, rtol=3e-2))
    self.assertTrue(
        jnp.allclose(ref_grad_x, kernel_grad_x, atol=3e-2, rtol=3e-2)
    )
    self.assertTrue(
        jnp.allclose(ref_grad_w, kernel_grad_w, atol=3e-2, rtol=3e-2)
    )

  @parameterized.named_parameters(
      dict(testcase_name="padded_sum_h256", h_dim=256, reduction="sum"),
      dict(testcase_name="padded_mean_h256", h_dim=256, reduction="mean"),
      dict(testcase_name="padded_none_h256", h_dim=256, reduction="none"),
      dict(testcase_name="padded_sum_h512", h_dim=512, reduction="sum"),
      dict(testcase_name="padded_none_h512", h_dim=512, reduction="none"),
  )
  def test_op_wrapper_padded_batch_and_non_finite_dout(
      self, h_dim: int, reduction: str
  ) -> None:
    """Verifies padded batch rows (rem_b != 0) and non-finite dout safety."""
    b_dim, v_dim = 1104, 2664  # rem_b = 80 for b_block_size=1024
    x, labels, w = generate_random_data(jax.random.key(7), b_dim, h_dim, v_dim)
    fn_pallas = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    fn_reference = LinearSoftmaxCrossEntropyLoss()
    self.assertEqual(
        fn_pallas.get_heuristic_fwd_config(b_dim, h_dim, v_dim).b_block_size,
        1024,
    )
    self.assertEqual(
        fn_pallas.get_heuristic_bwd_config(b_dim, h_dim, v_dim).b_block_size,
        1024,
    )
    self.assertEqual(
        fn_pallas.get_heuristic_bwd_config(b_dim, h_dim, 1024).b_block_size,
        1024,
    )

    pallas_loss, pallas_vjp = jax.vjp(
        lambda x_, w_: fn_pallas(x_, labels, w_, reduction=reduction), x, w
    )
    ref_loss, ref_vjp = jax.vjp(
        lambda x_, w_: fn_reference(x_, labels, w_, reduction=reduction), x, w
    )
    cotangent = (
        jnp.ones((b_dim,), dtype=jnp.float32)
        if reduction == "none"
        else jnp.asarray(1.0, dtype=jnp.float32)
    )
    kernel_grad_x, kernel_grad_w = pallas_vjp(cotangent)
    ref_grad_x, ref_grad_w = ref_vjp(cotangent)

    self.assertTrue(jnp.allclose(ref_loss, pallas_loss, atol=3e-2, rtol=3e-2))
    self.assertTrue(
        jnp.allclose(ref_grad_x, kernel_grad_x, atol=3e-2, rtol=3e-2)
    )
    self.assertTrue(
        jnp.allclose(ref_grad_w, kernel_grad_w, atol=3e-2, rtol=3e-2)
    )

    # Non-finite upstream cotangent (e.g. inf under loss scaling) must not leak
    # NaNs from out-of-bounds batch rows into w_grad.
    x_ones = jnp.ones((b_dim, h_dim), dtype=jnp.float32)
    w_zeros = jnp.zeros((h_dim, 1024), dtype=jnp.float32)
    zero_labels = jnp.zeros((b_dim,), dtype=jnp.int32)
    _, inf_vjp = jax.vjp(
        lambda x_, w_: fn_pallas(x_, zero_labels, w_, reduction=reduction),
        x_ones,
        w_zeros,
    )
    inf_dout = (
        jnp.full((b_dim,), jnp.inf, dtype=jnp.float32)
        if reduction == "none"
        else jnp.asarray(jnp.inf, dtype=jnp.float32)
    )
    _, inf_grad_w = inf_vjp(inf_dout)
    self.assertFalse(bool(jnp.any(jnp.isnan(inf_grad_w))))
    self.assertTrue(bool(jnp.all(inf_grad_w[:, 0] == -jnp.inf)))
    self.assertTrue(bool(jnp.all(inf_grad_w[:, 1:] == jnp.inf)))

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_default",
          dtype=jnp.bfloat16,
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
          tol=3e-2,
      ),
      dict(
          testcase_name="bf16_x3",
          dtype=jnp.bfloat16,
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          tol=1e-2,
      ),
      dict(
          testcase_name="bf16_highest",
          dtype=jnp.bfloat16,
          precision=jax.lax.Precision.HIGHEST,
          tol=1e-2,
      ),
      dict(
          testcase_name="f32_high",
          dtype=jnp.float32,
          precision=jax.lax.Precision.HIGH,
          tol=1e-3,
      ),
      dict(
          testcase_name="f32_highest",
          dtype=jnp.float32,
          precision=jax.lax.Precision.HIGHEST,
          tol=1e-4,
      ),
  )
  def test_op_wrapper_precision(self, dtype, precision, tol):
    x, labels, w = generate_random_data(
        jax.random.key(42), 1024, 512, 2048, dtype=dtype
    )
    fn_pallas = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    fn_reference = LinearSoftmaxCrossEntropyLoss()

    kernel_loss, (kernel_dx, kernel_dw) = jax.value_and_grad(
        fn_pallas, argnums=(0, 2)
    )(x, labels, w, reduction="mean", precision=precision)
    ref_loss, (ref_dx, ref_dw) = jax.value_and_grad(
        fn_reference, argnums=(0, 2)
    )(x, labels, w, reduction="mean", precision=precision)

    self.assertTrue(jnp.allclose(ref_loss, kernel_loss, atol=tol, rtol=tol))
    self.assertTrue(jnp.allclose(ref_dx, kernel_dx, atol=tol, rtol=tol))
    self.assertTrue(jnp.allclose(ref_dw, kernel_dw, atol=tol, rtol=tol))

  def test_op_wrapper_unsupported_precision_raises(self):
    x, labels, w = generate_random_data(jax.random.key(42), 1024, 512, 2048)
    fn_pallas = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    with self.assertRaisesRegex(NotImplementedError, "is not supported"):
      fn_pallas(
          x, labels, w, precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9
      )

  @parameterized.named_parameters(
      ("zero_mean", 0, "mean"),
      ("partial_none", 300, "none"),
      ("straddle_sum", 1500, "sum"),
      ("full_mean", 2048, "mean"),
      ("above_b_mean", 4096, "mean"),
  )
  def test_op_wrapper_num_valid_rows_matches_xla(self, nv, reduction):
    b_dim, h_dim, v_dim = 2048, 512, 2048
    x, labels, w = generate_random_data(
        jax.random.key(42), b_dim, h_dim, v_dim, dtype=jnp.float32
    )
    clamped_nv = max(0, min(nv, b_dim))
    x_poisoned = x.at[clamped_nv:].set(jnp.nan)
    labels_poisoned = labels.at[clamped_nv:].set(-1)
    nv_arg = jnp.array([nv], dtype=jnp.int32) if nv % 2 == 0 else jnp.int32(nv)

    fn_pallas = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    fn_xla = LinearSoftmaxCrossEntropyLoss()

    def run_vjp(op_fn):
      loss, vjp_fn = jax.vjp(
          lambda xi, wi: op_fn(
              xi,
              labels_poisoned,
              wi,
              reduction=reduction,
              num_valid_rows=nv_arg,
          ),
          x_poisoned,
          w,
      )
      if reduction == "none":
        dout = jnp.linspace(0.5, 1.5, b_dim, dtype=jnp.float32)
        dout = dout.at[clamped_nv:].set(jnp.nan)
      else:
        dout = jnp.array(1.0, dtype=jnp.float32)
      dx, dw = vjp_fn(dout)
      return loss, dx, dw

    loss, dx, dw = run_vjp(fn_pallas)
    ref_loss, ref_dx, ref_dw = run_vjp(fn_xla)
    self.assertTrue(jnp.all(dx[clamped_nv:] == 0.0))
    if reduction == "none":
      self.assertTrue(jnp.all(loss[clamped_nv:] == 0.0))
    self.assertTrue(jnp.allclose(loss, ref_loss, atol=5e-2, rtol=5e-2))
    self.assertTrue(jnp.allclose(dx, ref_dx, atol=5e-2, rtol=5e-2))
    self.assertTrue(jnp.allclose(dw, ref_dw, atol=5e-2, rtol=5e-2))


def _mock_tpu_info(**overrides: int) -> pallas_mosaic_tpu.pltpu.TpuInfo:
  """Returns a hermetic TpuInfo based on TPU v6e with the given overrides."""
  base_info = pallas_mosaic_tpu.pltpu.get_tpu_info_for_chip(
      pallas_mosaic_tpu.pltpu.ChipVersion.TPU_V6E, 1
  )
  overrides.setdefault("vmem_capacity_bytes", 128 * 1024 * 1024)
  return dataclasses.replace(base_info, **overrides)


class TpuLaneAndSublaneAlignmentTest(parameterized.TestCase):
  """Tests op-level config generation on TPUs with non-default lane counts."""

  def _bind_ops(self, b_dim: int, h_dim: int, v_dim: int) -> tuple[
      PallasMosaicTpuLinearSoftmaxCrossEntropyLoss,
      op.BoundArguments,
      pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp,
      op.BoundArguments,
  ]:
    x = jax.ShapeDtypeStruct((b_dim, h_dim), jnp.float32)
    labels = jax.ShapeDtypeStruct((b_dim,), jnp.int32)
    w = jax.ShapeDtypeStruct((h_dim, v_dim), jnp.float32)
    lse = jax.ShapeDtypeStruct((b_dim,), jnp.float32)
    scalar = jax.ShapeDtypeStruct((), jnp.float32)

    fwd_op = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    bwd_op = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp()
    fwd_ba = fwd_op.bind(x, labels, w)
    bwd_ba = bwd_op.bind((lse,), scalar, scalar, x, labels, w)
    return fwd_op, fwd_ba, bwd_op, bwd_ba

  def _assert_lane_aligned(
      self,
      cfg: pallas_mosaic_tpu.Config,
      tpu_info: pallas_mosaic_tpu.pltpu.TpuInfo,
      name: str,
  ) -> None:
    num_lanes = tpu_info.num_lanes
    self.assertGreaterEqual(
        cfg.b_block_size, tpu_info.num_sublanes * num_lanes, f"{name}: {cfg}"
    )
    for field, value in (
        ("b_block_size", cfg.b_block_size),
        ("h_block_size", cfg.h_block_size),
        ("v_block_size", cfg.v_block_size),
    ):
      self.assertGreater(value, 0, f"{name} {field}: {cfg}")
      self.assertEqual(
          value % num_lanes,
          0,
          f"{name} {field} {value} not multiple of {num_lanes}",
      )

  @parameterized.named_parameters(
      dict(testcase_name="normal", b_dim=8192, h_dim=512, v_dim=2048),
      dict(testcase_name="small", b_dim=512, h_dim=128, v_dim=128),
      dict(testcase_name="small_h_only", b_dim=8192, h_dim=128, v_dim=2048),
  )
  def test_autotuning_configs_respect_custom_tpu_lane_count(
      self, b_dim: int, h_dim: int, v_dim: int
  ) -> None:
    """Autotuning configs are non-empty and lane-aligned for 256 lanes."""
    mock_tpu_info = _mock_tpu_info(num_lanes=256, num_sublanes=16)
    fwd_op, fwd_ba, bwd_op, bwd_ba = self._bind_ops(b_dim, h_dim, v_dim)

    with mock.patch.object(
        pallas_mosaic_tpu.pltpu,
        "get_tpu_info",
        autospec=True,
        return_value=mock_tpu_info,
    ):
      b_range, h_range, v_range = (
          pallas_mosaic_tpu._get_autotuning_block_size_ranges(
              b_dim, h_dim, v_dim
          )
      )
      fwd_configs = fwd_op._get_autotuning_configs(fwd_ba)
      bwd_configs = bwd_op._get_autotuning_configs(bwd_ba)

    self.assertNotEmpty(b_range)
    self.assertNotEmpty(h_range)
    self.assertNotEmpty(v_range)
    self.assertNotEmpty(fwd_configs)
    self.assertNotEmpty(bwd_configs)
    min_b_block_size = mock_tpu_info.num_sublanes * mock_tpu_info.num_lanes
    if b_dim > min_b_block_size and v_dim > mock_tpu_info.num_lanes:
      self.assertGreater(len(fwd_configs), 1)
      self.assertGreater(len(bwd_configs), 1)
    for cfg in fwd_configs:
      self._assert_lane_aligned(cfg, mock_tpu_info, "fwd autotuning")
    for cfg in bwd_configs:
      self._assert_lane_aligned(cfg, mock_tpu_info, "bwd autotuning")

  @parameterized.named_parameters(
      dict(testcase_name="normal", b_dim=8192, h_dim=512, v_dim=2048),
      dict(testcase_name="small", b_dim=512, h_dim=128, v_dim=128),
  )
  def test_heuristics_config_respects_custom_tpu_lane_count(
      self, b_dim: int, h_dim: int, v_dim: int
  ) -> None:
    """Op-level heuristic configs are lane-aligned for 256 lanes."""
    mock_tpu_info = _mock_tpu_info(num_lanes=256, num_sublanes=16)
    fwd_op, fwd_ba, bwd_op, bwd_ba = self._bind_ops(b_dim, h_dim, v_dim)

    with mock.patch.object(
        pallas_mosaic_tpu.pltpu,
        "get_tpu_info",
        autospec=True,
        return_value=mock_tpu_info,
    ):
      fwd_cfg = fwd_op._get_heuristics_config(fwd_ba)
      bwd_cfg = bwd_op._get_heuristics_config(bwd_ba)

    self._assert_lane_aligned(fwd_cfg, mock_tpu_info, "fwd heuristic")
    self._assert_lane_aligned(bwd_cfg, mock_tpu_info, "bwd heuristic")


def _mock_chip_tpu_info(
    chip_version: pallas_mosaic_tpu.pltpu.ChipVersion,
    num_cores: int,
) -> pallas_mosaic_tpu.pltpu.TpuInfo:
  """Returns a hermetic TpuInfo for `chip_version` with `num_cores` cores."""
  pltpu = pallas_mosaic_tpu.pltpu
  base_cores = (
      2 if chip_version == pltpu.ChipVersion.TPU_V5P and num_cores == 2 else 1
  )
  info = pltpu.get_tpu_info_for_chip(chip_version, base_cores)
  if info.num_cores != num_cores:
    info = dataclasses.replace(info, num_cores=num_cores)
  return info


class OpLargeVocabHeuristicTest(parameterized.TestCase):
  """Hermetic Op-wrapper heuristic tests for VMEM caps and buffer_count."""

  def _bind_ops(
      self,
      b_dim: int,
      h_dim: int,
      v_dim: int,
      dtype: jax.typing.DTypeLike,
      w_dtype: jax.typing.DTypeLike | None = None,
  ) -> tuple[
      PallasMosaicTpuLinearSoftmaxCrossEntropyLoss,
      op.BoundArguments,
      pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp,
      op.BoundArguments,
  ]:
    x = jax.ShapeDtypeStruct((b_dim, h_dim), dtype)
    labels = jax.ShapeDtypeStruct((b_dim,), jnp.int32)
    w = jax.ShapeDtypeStruct(
        (h_dim, v_dim), dtype if w_dtype is None else w_dtype
    )
    lse = jax.ShapeDtypeStruct((b_dim,), jnp.float32)
    scalar = jax.ShapeDtypeStruct((), jnp.float32)

    fwd_op = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()
    bwd_op = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp()
    return (
        fwd_op,
        fwd_op.bind(x, labels, w),
        bwd_op,
        bwd_op.bind((lse,), scalar, scalar, x, labels, w),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu_v5p_2c",
          chip_version=pallas_mosaic_tpu.pltpu.ChipVersion.TPU_V5P,
          num_cores=2,
      ),
      dict(
          testcase_name="tpu_v6e_1c",
          chip_version=pallas_mosaic_tpu.pltpu.ChipVersion.TPU_V6E,
          num_cores=1,
      ),
      dict(
          testcase_name="tpu_7_1c",
          chip_version=pallas_mosaic_tpu.pltpu.ChipVersion.TPU_7,
          num_cores=1,
      ),
      dict(
          testcase_name="tpu_7x_2c",
          chip_version=pallas_mosaic_tpu.pltpu.ChipVersion.TPU_7X,
          num_cores=2,
      ),
      dict(
          testcase_name="tpu_8i_2c",
          chip_version=pallas_mosaic_tpu.pltpu.ChipVersion.TPU_8I,
          num_cores=2,
      ),
  )
  def test_op_heuristics_fit_vmem_and_fallback_on_64mib_tpu(
      self,
      chip_version: pallas_mosaic_tpu.pltpu.ChipVersion,
      num_cores: int,
  ) -> None:
    kernel = pallas_mosaic_tpu.kernel
    fwd_cls = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss
    bwd_cls = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp
    tpu_info = _mock_chip_tpu_info(chip_version, num_cores)
    shapes = (
        (1024, 512, 119548),
        (4096, 256, 119548),
        (4096, 512, 119548),
        (4096, 4096, 128256),
    )
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_info
    ):
      vmem_cap = kernel._get_vmem_limit_bytes(fraction=0.95)
      for dtype in (jnp.float16, jnp.bfloat16, jnp.float32):
        # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
        dt = jnp.dtype(dtype)
        for b_dim, h_dim, v_dim in shapes:
          with self.subTest(dtype=dt.name, b=b_dim, h=h_dim, v=v_dim):
            fwd_op, fwd_ba, bwd_op, bwd_ba = self._bind_ops(
                b_dim, h_dim, v_dim, dt
            )
            fwd_cfg = fwd_op._get_heuristics_config(fwd_ba)
            bwd_cfg = bwd_op._get_heuristics_config(bwd_ba)
            self.assertEqual(
                fwd_cfg,
                fwd_cls.get_heuristic_fwd_config(
                    b_dim,
                    h_dim,
                    v_dim,
                    dtype=dt,  # pyrefly: ignore[bad-argument-type]
                ),
            )
            self.assertEqual(
                bwd_cfg,
                bwd_cls.get_heuristic_bwd_config(
                    b_dim,
                    h_dim,
                    v_dim,
                    dtype=dt,  # pyrefly: ignore[bad-argument-type]
                ),
            )
            self.assertLessEqual(
                kernel._calculate_fwd_vmem_bytes(
                    fwd_cfg.b_block_size,
                    fwd_cfg.h_block_size,
                    fwd_cfg.v_block_size,
                    dtype=dt,  # pyrefly: ignore[bad-argument-type]
                ),
                vmem_cap,
            )
            self.assertNotEqual(math.ceil(h_dim / bwd_cfg.h_block_size), 2)
            self.assertLessEqual(
                kernel._calculate_bwd_vmem_bytes(
                    bwd_cfg.b_block_size,
                    bwd_cfg.h_block_size,
                    bwd_cfg.v_block_size,
                    dtype=dt,  # pyrefly: ignore[bad-argument-type]
                    buffer_count=bwd_cfg.buffer_count,
                    single_w_h1=kernel._is_single_w_h1(
                        h_dim, bwd_cfg.h_block_size, tpu_info.generation
                    ),
                ),
                vmem_cap,
            )

    # Single-core 64 MiB TPU_7 falls back safely when effective fwd blocks OOM.
    tpu_7_1c = _mock_chip_tpu_info(pallas_mosaic_tpu.pltpu.ChipVersion.TPU_7, 1)
    dt_f32 = jnp.dtype(jnp.float32)
    with (
        mock.patch.object(
            kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_7_1c
        ),
        mock.patch.object(
            kernel,
            "_select_effective_fwd_blocks",
            autospec=True,
            return_value=(1024, 512, 3072),
        ),
    ):
      fallback_cfg = fwd_cls.get_heuristic_fwd_config(
          1024,
          512,
          119548,
          dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
      )
      self.assertLess(fallback_cfg.v_block_size, 3072)
      self.assertLessEqual(
          kernel._calculate_fwd_vmem_bytes(
              fallback_cfg.b_block_size,
              fallback_cfg.h_block_size,
              fallback_cfg.v_block_size,
              dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
          ),
          kernel._get_vmem_limit_bytes(fraction=0.95),
      )

  @parameterized.named_parameters(
      dict(testcase_name="int_1", buffer_count=1),
      dict(testcase_name="tuple_1_1", buffer_count=(1, 1)),
      dict(testcase_name="int_2", buffer_count=2),
      dict(testcase_name="tuple_2_2", buffer_count=(2, 2)),
      dict(testcase_name="tuple_3_2", buffer_count=(3, 2)),
      dict(testcase_name="tuple_2_3", buffer_count=(2, 3)),
      dict(testcase_name="tuple_3_3", buffer_count=(3, 3)),
  )
  def test_op_bwd_heuristic_preserves_buffer_count_and_single_w_h1_cap(
      self, buffer_count: tuple[int, int] | int
  ) -> None:
    kernel = pallas_mosaic_tpu.kernel
    pltpu = pallas_mosaic_tpu.pltpu
    bwd_cls = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp
    # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
    dt_bf16 = jnp.dtype(jnp.bfloat16)
    for chip_version in (
        pltpu.ChipVersion.TPU_V5P,
        pltpu.ChipVersion.TPU_7X,
        pltpu.ChipVersion.TPU_8I,
    ):
      tpu_info = _mock_chip_tpu_info(chip_version, 2)
      with mock.patch.object(
          kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_info
      ):
        for b_dim, h_dim, v_dim in (
            (4096, 256, 119548),
            (4096, 4096, 128256),
        ):
          cfg = bwd_cls.get_heuristic_bwd_config(
              b_dim,
              h_dim,
              v_dim,
              dtype=dt_bf16,  # pyrefly: ignore[bad-argument-type]
              buffer_count=buffer_count,
          )
          self.assertEqual(cfg.buffer_count, buffer_count)
          self.assertLessEqual(
              kernel._calculate_bwd_vmem_bytes(
                  cfg.b_block_size,
                  cfg.h_block_size,
                  cfg.v_block_size,
                  dtype=dt_bf16,  # pyrefly: ignore[bad-argument-type]
                  buffer_count=cfg.buffer_count,
                  single_w_h1=kernel._is_single_w_h1(
                      h_dim, cfg.h_block_size, tpu_info.generation
                  ),
              ),
              kernel._get_vmem_limit_bytes(fraction=0.95),
          )

  def test_op_heuristics_normalize_float16_to_float32_on_64mib_tpu(
      self,
  ) -> None:
    """Verifies float16 heuristics match upcasted float32 VMEM-safe tiles."""
    kernel = pallas_mosaic_tpu.kernel
    fwd_cls = PallasMosaicTpuLinearSoftmaxCrossEntropyLoss
    bwd_cls = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLossVjp
    tpu_info = _mock_chip_tpu_info(
        pallas_mosaic_tpu.pltpu.ChipVersion.TPU_V5P, 2
    )
    b_dim, h_dim, v_dim = 4096, 256, 119548
    # TODO: jnp.dtype(...) returns DType vs jnp.dtype param.
    dt_f16 = jnp.dtype(jnp.float16)
    dt_f32 = jnp.dtype(jnp.float32)

    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_info
    ):
      vmem_cap = kernel._get_vmem_limit_bytes(fraction=0.95)
      fwd_op, fwd_ba_f16, bwd_op, bwd_ba_f16 = self._bind_ops(
          b_dim, h_dim, v_dim, dt_f16
      )
      fwd_cfg_f16 = fwd_cls.get_heuristic_fwd_config(
          b_dim,
          h_dim,
          v_dim,
          dtype=dt_f16,  # pyrefly: ignore[bad-argument-type]
      )
      fwd_cfg_f32 = fwd_cls.get_heuristic_fwd_config(
          b_dim,
          h_dim,
          v_dim,
          dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
      )
      bwd_cfg_f16 = bwd_cls.get_heuristic_bwd_config(
          b_dim,
          h_dim,
          v_dim,
          dtype=dt_f16,  # pyrefly: ignore[bad-argument-type]
      )
      bwd_cfg_f32 = bwd_cls.get_heuristic_bwd_config(
          b_dim,
          h_dim,
          v_dim,
          dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
      )

      self.assertEqual(fwd_cfg_f16, fwd_cfg_f32)
      self.assertEqual(fwd_op._get_heuristics_config(fwd_ba_f16), fwd_cfg_f32)
      self.assertEqual(bwd_cfg_f16, bwd_cfg_f32)
      self.assertEqual(bwd_op._get_heuristics_config(bwd_ba_f16), bwd_cfg_f32)
      self.assertLessEqual(
          kernel._calculate_fwd_vmem_bytes(
              fwd_cfg_f16.b_block_size,
              fwd_cfg_f16.h_block_size,
              fwd_cfg_f16.v_block_size,
              dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
          ),
          vmem_cap,
      )
      self.assertLessEqual(
          kernel._calculate_bwd_vmem_bytes(
              bwd_cfg_f16.b_block_size,
              bwd_cfg_f16.h_block_size,
              bwd_cfg_f16.v_block_size,
              dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
              buffer_count=bwd_cfg_f16.buffer_count,
              single_w_h1=kernel._is_single_w_h1(
                  h_dim, bwd_cfg_f16.h_block_size, tpu_info.generation
              ),
          ),
          vmem_cap,
      )
      self.assertEqual(
          kernel._calculate_fwd_vmem_bytes(
              fwd_cfg_f16.b_block_size,
              fwd_cfg_f16.h_block_size,
              fwd_cfg_f16.v_block_size,
              dtype=dt_f16,  # pyrefly: ignore[bad-argument-type]
          ),
          kernel._calculate_fwd_vmem_bytes(
              fwd_cfg_f16.b_block_size,
              fwd_cfg_f16.h_block_size,
              fwd_cfg_f16.v_block_size,
              dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
          ),
      )
      self.assertEqual(
          kernel._calculate_bwd_vmem_bytes(
              bwd_cfg_f16.b_block_size,
              bwd_cfg_f16.h_block_size,
              bwd_cfg_f16.v_block_size,
              dtype=dt_f16,  # pyrefly: ignore[bad-argument-type]
              buffer_count=bwd_cfg_f16.buffer_count,
              single_w_h1=kernel._is_single_w_h1(
                  h_dim, bwd_cfg_f16.h_block_size, tpu_info.generation
              ),
          ),
          kernel._calculate_bwd_vmem_bytes(
              bwd_cfg_f16.b_block_size,
              bwd_cfg_f16.h_block_size,
              bwd_cfg_f16.v_block_size,
              dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
              buffer_count=bwd_cfg_f16.buffer_count,
              single_w_h1=kernel._is_single_w_h1(
                  h_dim, bwd_cfg_f16.h_block_size, tpu_info.generation
              ),
          ),
      )

  def test_mixed_dtype_heuristics_and_autotuning_sync_on_tpu7x(self) -> None:
    """Verifies mixed-dtype VMEM fit, single_w_h1 autotuning, and odd fwd V."""
    kernel = pallas_mosaic_tpu.kernel
    tpu_7x = _mock_chip_tpu_info(pallas_mosaic_tpu.pltpu.ChipVersion.TPU_7X, 2)
    shapes = (
        (4096, 512, 119548),
        (2048, 2048, 128256),
        (4096, 4096, 128256),
    )
    with mock.patch.object(
        kernel.pltpu, "get_tpu_info", autospec=True, return_value=tpu_7x
    ):
      vmem_cap = kernel._get_vmem_limit_bytes(fraction=0.95)
      for x_dt, w_dt in (
          (jnp.bfloat16, jnp.float32),
          (jnp.float32, jnp.bfloat16),
      ):
        x_dtype = jnp.dtype(x_dt)
        w_dtype = jnp.dtype(w_dt)
        for b_dim, h_dim, v_dim in shapes:
          with self.subTest(
              x_dtype=x_dtype.name,
              w_dtype=w_dtype.name,
              b=b_dim,
              h=h_dim,
              v=v_dim,
          ):
            fwd_op, fwd_ba, bwd_op, bwd_ba = self._bind_ops(
                b_dim, h_dim, v_dim, x_dtype, w_dtype=w_dtype
            )
            fwd_cfg = fwd_op._get_heuristics_config(fwd_ba)
            bwd_cfg = bwd_op._get_heuristics_config(bwd_ba)
            self.assertLessEqual(
                kernel._calculate_fwd_vmem_bytes(
                    fwd_cfg.b_block_size,
                    fwd_cfg.h_block_size,
                    fwd_cfg.v_block_size,
                    dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
                    w_dtype=w_dtype,
                ),
                vmem_cap,
            )
            self.assertLessEqual(
                kernel._calculate_bwd_vmem_bytes(
                    bwd_cfg.b_block_size,
                    bwd_cfg.h_block_size,
                    bwd_cfg.v_block_size,
                    dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
                    w_dtype=w_dtype,
                    buffer_count=bwd_cfg.buffer_count,
                    single_w_h1=kernel._is_single_w_h1(
                        h_dim, bwd_cfg.h_block_size, tpu_7x.generation
                    ),
                ),
                vmem_cap,
            )
            for cfg in fwd_op._get_autotuning_configs(fwd_ba):
              self.assertLessEqual(
                  kernel._calculate_fwd_vmem_bytes(
                      cfg.b_block_size,
                      cfg.h_block_size,
                      cfg.v_block_size,
                      dtype=x_dtype,  # pyrefly: ignore[bad-argument-type]
                      w_dtype=w_dtype,
                  ),
                  vmem_cap,
              )

      # Forward autotuning accepts odd num_v_blocks >= max_cores.
      fwd_op, fwd_ba, bwd_op, bwd_ba = self._bind_ops(
          1024, 512, 384, jnp.bfloat16
      )
      fwd_configs = fwd_op._get_autotuning_configs(fwd_ba)
      self.assertTrue(
          any(
              math.ceil(384 / cfg.v_block_size) >= 2
              and math.ceil(384 / cfg.v_block_size) % 2 == 1
              for cfg in fwd_configs
          )
      )

      # Backward autotuning retains Gen7+ single_w_h1 configs exceeding unfused.
      _, _, bwd_op, bwd_ba = self._bind_ops(4096, 512, 119548, jnp.float32)
      bwd_configs = bwd_op._get_autotuning_configs(bwd_ba)
      dt_f32 = jnp.dtype(jnp.float32)
      self.assertTrue(
          any(
              kernel._is_single_w_h1(512, cfg.h_block_size, tpu_7x.generation)
              and kernel._calculate_bwd_vmem_bytes(
                  cfg.b_block_size,
                  cfg.h_block_size,
                  cfg.v_block_size,
                  dtype=dt_f32,  # pyrefly: ignore[bad-argument-type]
                  buffer_count=cfg.buffer_count,
                  single_w_h1=False,
              )
              > vmem_cap
              for cfg in bwd_configs
          )
      )

      # Empty-config fallback leaves vmem_limit_bytes=None so large-vocab
      # heuristics are not bypassed.
      fwd_op, fwd_ba, bwd_op, bwd_ba = self._bind_ops(
          4096, 512, 119548, jnp.bfloat16
      )
      with mock.patch.object(
          pallas_mosaic_tpu,
          "_get_autotuning_block_size_ranges",
          autospec=True,
          return_value=(set(), set(), set()),
      ):
        self.assertEqual(
            fwd_op._get_autotuning_configs(fwd_ba),
            {fwd_op._get_heuristics_config(fwd_ba)},
        )
        self.assertEqual(
            bwd_op._get_autotuning_configs(bwd_ba),
            {bwd_op._get_heuristics_config(bwd_ba)},
        )


if __name__ == "__main__":
  absltest.main()
