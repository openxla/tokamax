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
from typing import Any, ClassVar
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import fuser
from jax.extend import backend
import jax.numpy as jnp
import numpy as np
from tokamax._src import batching
from tokamax._src import benchmarking
from tokamax._src import config as config_lib
from tokamax._src import device_context
from tokamax._src import hlo_utils
from tokamax._src import utils
from tokamax._src.autotuning import api as autotuning_api
from tokamax._src.autotuning import autotuner
from tokamax._src.autotuning import cache as cache_lib
from tokamax._src.ops import fuser_adapter
from tokamax._src.ops import op as op_lib
from tokamax._src.ops.attention import arg_specs as attn_arg_specs
from tokamax._src.ops.attention import base as attn_base
from tokamax._src.ops.gated_linear_unit import arg_specs as glu_arg_specs
from tokamax._src.ops.gated_linear_unit import base as glu_base
from tokamax._src.ops.normalization import arg_specs as norm_arg_specs
from tokamax._src.ops.normalization import base as norm_base
from tokamax._src.ops.ragged_dot import api
from tokamax._src.ops.ragged_dot import arg_specs as ragged_dot_arg_specs
from tokamax._src.ops.ragged_dot import base as ragged_dot_base
from tokamax.ops import op_fusion

try:
  from tokamax._src.ops.attention import triton as triton_attn  # pylint: disable=g-import-not-at-top
except ImportError:
  triton_attn = None

try:
  from tokamax._src.ops.ragged_dot import triton as triton_ragged_dot  # pylint: disable=g-import-not-at-top
except ImportError:
  triton_ragged_dot = None

ragged_dot = api.ragged_dot

_ATTN_ARG_SPECS = attn_arg_specs.ARG_SPECS
_GLU_ARG_SPECS = glu_arg_specs.ARG_SPECS
_NORM_ARG_SPECS = norm_arg_specs.ARG_SPECS
_RAGGED_DOT_ARG_SPECS = ragged_dot_arg_specs.ARG_SPECS


def _bsd(shape, dtype, vmap_axes):
  shape = list(shape)
  vmap_axes = tuple(None if a is None else (a, shape.pop(a)) for a in vmap_axes)
  return batching.BatchedShapeDtype(tuple(shape), dtype, vmap_axes)


def _eval_shape(spec):
  if not callable(spec):
    return spec

  other: list[Any] = [None]
  merge: list[Any] = [None]
  out_tree: list[Any] = [None]

  def f():
    out = spec()
    out_flat, out_tree[0] = jax.tree.flatten(out)
    is_array = lambda x: isinstance(x, jax.Array)
    arrays, other[0], merge[0] = utils.split_merge(is_array, out_flat)
    return arrays

  shapes = jax.eval_shape(f)
  assert out_tree[0] is not None and merge[0] is not None
  return out_tree[0].unflatten(merge[0](shapes, other[0]))


@dataclasses.dataclass(frozen=True)
class _FakeOpConfig:
  blah: int


_HEURISTICS_CONFIG = _FakeOpConfig(1)
_AUTOTUNE_CONFIG = _FakeOpConfig(2)


class _FakeOp(op_lib.Op[Any, jax.Array, None, _FakeOpConfig, Any]):
  config_cls: ClassVar[type[_FakeOpConfig]] = _FakeOpConfig

  def _fwd(self, x: jax.Array, y: jax.Array, *, return_residuals: bool, config):
    assert not return_residuals
    assert x.shape == y.shape, f"{x.shape} != {y.shape}"
    return x + y, None

  def _get_heuristics_config(self, ba: op_lib.BoundArguments):
    del ba  # Unused.
    return _HEURISTICS_CONFIG

  def _get_autotuning_configs(self, ba: op_lib.BoundArguments):
    del ba  # Unused.
    return {_AUTOTUNE_CONFIG}


class _DeviceRestrictedOp(_FakeOp):

  def supported_on(self, device: jax.Device) -> bool:
    del device
    return False


class _DeviceRestrictedVjpOp(_DeviceRestrictedOp):

  def _fwd(
      self,
      x: jax.Array,
      y: jax.Array,
      *,
      return_residuals: bool,
      config: _FakeOpConfig,
  ) -> tuple[jax.Array, None]:
    del return_residuals, config
    return _DeviceRestrictedOp()(x, y), None


class _TpuGen5Vjp(
    op_lib.Op[Any, tuple[jax.Array, jax.Array], None, _FakeOpConfig, Any]
):
  config_cls: ClassVar[type[_FakeOpConfig]] = _FakeOpConfig

  def _fwd(
      self,
      residuals: jax.Array,
      out: jax.Array,
      dout: jax.Array,
      x: jax.Array,
      y: jax.Array,
      *,
      return_residuals: bool,
      config,
  ):
    del residuals, out, x, y, return_residuals, config
    abstract_device = jax.sharding.get_abstract_mesh().abstract_device
    assert abstract_device is not None
    assert abstract_device.device_kind == "TPU7x"
    assert isinstance(abstract_device.num_cores, int) or (
        jax.sharding.AxisType.Explicit
        in jax.sharding.get_abstract_mesh().axis_types
    )
    grad = dout + jnp.zeros(dout.shape, dout.dtype)
    return (grad, grad), None

  def _get_heuristics_config(self, ba: op_lib.BoundArguments):
    del ba
    return _HEURISTICS_CONFIG

  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "tpu" and device.device_kind == "TPU7x"


class _TpuGen5Op(op_lib.Op[Any, jax.Array, jax.Array, _FakeOpConfig, Any]):
  config_cls: ClassVar[type[_FakeOpConfig]] = _FakeOpConfig
  fusible_argnames: ClassVar[tuple[str, ...]] = ("x",)

  def _fwd(self, x: jax.Array, y: jax.Array, *, return_residuals: bool, config):
    del config
    abstract_device = jax.sharding.get_abstract_mesh().abstract_device
    assert abstract_device is not None
    assert abstract_device.device_kind == "TPU7x"
    assert isinstance(abstract_device.num_cores, int) or (
        jax.sharding.AxisType.Explicit
        in jax.sharding.get_abstract_mesh().axis_types
    )
    out = x + y + jnp.zeros(x.shape, x.dtype)
    return out, (out if return_residuals else None)

  def _fusible_fwd(self, x_f, y, *, out_fusions=None, config):
    assert config == _HEURISTICS_CONFIG
    abstract_device = jax.sharding.get_abstract_mesh().abstract_device
    assert abstract_device is not None
    assert abstract_device.device_kind == "TPU7x"
    assert isinstance(abstract_device.num_cores, int)
    out = x_f() + y
    return out if out_fusions is None else out_fusions(out)

  def _get_heuristics_config(self, ba: op_lib.BoundArguments):
    del ba
    return _HEURISTICS_CONFIG

  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "tpu" and device.device_kind == "TPU7x"


class _GpuSm100Op(_FakeOp):

  def supported_on(self, device: jax.Device) -> bool:
    return (
        device.platform == "gpu"
        and getattr(device, "compute_capability", None) == "10.0"
    )


class _CpuMeshOnlyOp(_FakeOp):

  def supported_on(self, device: jax.Device) -> bool:
    return device.platform == "cpu"


class NonFusibleOp(op_lib.Op[Any, jax.Array, None, _FakeOpConfig, Any]):
  config_cls: ClassVar[type[_FakeOpConfig]] = _FakeOpConfig

  def _fwd(self, x: jax.Array, y: jax.Array, *, return_residuals: bool, config):
    del config
    assert not return_residuals
    assert x.shape == y.shape, f"{x.shape} != {y.shape}"
    return x + y, None

  def _get_heuristics_config(self, ba: op_lib.BoundArguments):
    del ba  # Unused.
    return _HEURISTICS_CONFIG


class FusibleOp(op_lib.Op[Any, jax.Array, None, _FakeOpConfig, Any]):
  config_cls: ClassVar[type[_FakeOpConfig]] = _FakeOpConfig
  fusible_argnames: ClassVar[tuple[str, ...]] = ("x",)

  def _fwd(
      self,
      x: jax.Array,
      y: jax.Array | ragged_dot_base.GroupSizes,
      *,
      return_residuals: bool,
      config,
  ):
    del config
    assert not return_residuals
    y_arr = jnp.asarray(y)
    assert x.shape == y_arr.shape, f"{x.shape} != {y_arr.shape}"
    return x + y_arr, None

  def _get_heuristics_config(self, ba: op_lib.BoundArguments):
    del ba  # Unused.
    return _HEURISTICS_CONFIG

  def _fusible_fwd(self, x_f, y, *, out_fusions=None, config):
    assert isinstance(x_f, fuser.Fusion)
    assert isinstance(y, jax.Array)
    assert config == _HEURISTICS_CONFIG
    out = x_f() + y
    return out if out_fusions is None else out_fusions(out)


class OpTest(parameterized.TestCase):

  def test_bind(self):
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    self.assertEqual(_FakeOp().bind(x, y).args, (x, y))

  def test_snake_case_name(self):
    self.assertEqual(
        op_lib.snake_case_name(norm_base.Normalization()), "normalization"
    )
    self.assertEqual(
        op_lib.snake_case_name(ragged_dot_base.RaggedDot()), "ragged_dot"
    )
    if triton_ragged_dot is not None:
      self.assertEqual(
          op_lib.snake_case_name(triton_ragged_dot.TritonRaggedDot()),
          "triton_ragged_dot",
      )
    self.assertEqual(op_lib.snake_case_name(_FakeOp()), "__fake_op")

  def test_device_restriction_raises_on_unsupported_device(self):
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    with self.assertRaisesRegex(NotImplementedError, "Not supported on"):
      _DeviceRestrictedOp()(x, y)

  def test_bypass_device_check_bypasses_device_restriction(self):
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    out = _DeviceRestrictedOp().replace(bypass_device_check=True)(x, y)
    self.assertTrue(jnp.array_equal(out, x + y))

  def test_bypass_device_check_propagates_to_nested_fwd_and_vjp(self):
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    inner_vjp_op = _DeviceRestrictedOp()

    def vjp(residuals, out, dout, x, y):
      del residuals, out, x, y
      self.assertFalse(config_lib.cross_compile.value)
      self.assertTrue(op_lib.is_bypass_device_check_enabled())
      g = inner_vjp_op(dout, jnp.zeros_like(dout))
      return g, g

    self.assertFalse(op_lib.is_bypass_device_check_enabled())
    # Negative check: without bypass_device_check, differentiating fails.
    with self.assertRaises(NotImplementedError):
      jax.grad(
          lambda a, b: jnp.sum(_DeviceRestrictedVjpOp(vjp=vjp)(a, b)),
          argnums=(0, 1),
      )(x, y)

    op_custom = _DeviceRestrictedVjpOp(vjp=vjp).replace(
        bypass_device_check=True
    )
    gx, gy = jax.grad(lambda a, b: jnp.sum(op_custom(a, b)), argnums=(0, 1))(
        x, y
    )
    self.assertTrue(jnp.array_equal(gx, jnp.ones_like(x)))
    self.assertTrue(jnp.array_equal(gy, jnp.ones_like(y)))
    self.assertFalse(op_lib.is_bypass_device_check_enabled())

    # Also verify automatic differentiation (vjp=None) propagates bypass to
    # nested ops in both forward and backward.
    op_auto = _DeviceRestrictedVjpOp().replace(bypass_device_check=True)
    gx_auto, gy_auto = jax.grad(
        lambda a, b: jnp.sum(op_auto(a, b)), argnums=(0, 1)
    )(x, y)
    self.assertTrue(jnp.array_equal(gx_auto, jnp.ones_like(x)))
    self.assertTrue(jnp.array_equal(gy_auto, jnp.ones_like(y)))
    self.assertFalse(config_lib.cross_compile.value)
    self.assertFalse(op_lib.is_bypass_device_check_enabled())

    # Verify context resets cleanly and does not leak to subsequent calls or
    # across exceptions.
    with self.assertRaises(NotImplementedError):
      _DeviceRestrictedOp()(x, y)
    enabled_inside = False
    with self.assertRaises(RuntimeError):
      with op_lib.bypass_device_check_context():
        enabled_inside = op_lib.is_bypass_device_check_enabled()
        raise RuntimeError("boom")
    self.assertTrue(enabled_inside)
    self.assertFalse(op_lib.is_bypass_device_check_enabled())

  def test_bypass_device_check_transitive_nested_and_deferred_vjp(self):
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    leaf_op = _DeviceRestrictedOp()

    def inner_vjp(residuals, out, dout, x, y):
      del residuals, out, x, y
      g = leaf_op(dout, jnp.zeros_like(dout))
      return g, g

    inner_op = _DeviceRestrictedVjpOp(vjp=inner_vjp)

    class _OuterNoCaptureOp(_DeviceRestrictedOp):
      supports_batched_args_capture = False

      def _fwd(
          self,
          x: jax.Array,
          y: jax.Array,
          *,
          return_residuals: bool,
          config: _FakeOpConfig,
      ) -> tuple[jax.Array, None]:
        del return_residuals, config
        return inner_op(x, y), None

    # Transitive: outer has bypass=True & no custom_vjp; inner has bypass=False
    # & a custom vjp calling a device-restricted leaf op.
    outer_op = _OuterNoCaptureOp().replace(bypass_device_check=True)
    gx, gy = jax.grad(lambda a, b: jnp.sum(outer_op(a, b)), argnums=(0, 1))(
        x, y
    )
    self.assertTrue(jnp.array_equal(gx, jnp.ones_like(x)))
    self.assertTrue(jnp.array_equal(gy, jnp.ones_like(y)))

    # Deferred jax.vjp: vjp_fn runs AFTER bypass_device_check_context exits.
    with op_lib.bypass_device_check_context():
      out, vjp_fn = jax.vjp(inner_op, x, y)
    self.assertFalse(op_lib.is_bypass_device_check_enabled())
    dgx, dgy = vjp_fn(jnp.ones_like(out))
    self.assertTrue(jnp.array_equal(dgx, jnp.ones_like(x)))
    self.assertTrue(jnp.array_equal(dgy, jnp.ones_like(y)))
    self.assertFalse(op_lib.is_bypass_device_check_enabled())

  def test_bypass_device_check_propagates_inside_op_fusion(self):
    x = jnp.array([[1.0, 2.0]])
    y = jnp.array([[3.0, 4.0]])

    class _DeviceRestrictedFusibleOp(_DeviceRestrictedOp):

      def _fusible_fwd(self, x_f, y_f, *, out_fusions=None, config):
        del config
        assert op_lib.is_bypass_device_check_enabled()
        out = _DeviceRestrictedOp()(x_f(), y_f())
        return out if out_fusions is None else out_fusions(out)

    fused_op = _DeviceRestrictedFusibleOp().replace(bypass_device_check=True)

    @fuser_adapter.fuse
    def fused_fn(a, b):
      return fused_op(a * 2.0, b) - 1.0

    expected = (x * 2.0 + y) - 1.0
    self.assertTrue(jnp.array_equal(fused_fn(x, y), expected))
    self.assertTrue(jnp.array_equal(jax.jit(fused_fn)(x, y), expected))
    self.assertFalse(op_lib.is_bypass_device_check_enabled())

  def test_cross_compile_config_bypasses_device_restriction(self):
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    with config_lib.cross_compile(True):
      out = _DeviceRestrictedOp()(x, y)
    self.assertTrue(jnp.array_equal(out, x + y))

  def test_fuser_unsupported_op_raises(self):
    x = jnp.ones((2, 2))
    y = jnp.ones((2, 2))
    op = NonFusibleOp()

    @fuser_adapter.fuse
    def fused(x, y):
      return op(x * 2, y)

    with self.assertRaisesRegex(
        NotImplementedError, "does not support kernel fusion"
    ):
      fused(x, y)

  def test_fuser_fusible_op(self):
    self.assertIs(op_fusion.fuse, fuser_adapter.fuse)
    x = jnp.arange(4, dtype=jnp.float32).reshape((2, 2))
    y = jnp.ones((2, 2), dtype=jnp.float32)
    op = FusibleOp()
    self.assertTrue(jnp.array_equal(op(x, y), x + y))

    @op_fusion.fuse
    def fused(x, y):
      return op(x * 2.0, y) - 1.0

    self.assertTrue(jnp.array_equal(fused(x, y), (x * 2.0 + y) - 1.0))

  def test_fuser_fusible_argnames_materializes_non_fusible_args(self):
    x = jnp.arange(4, dtype=jnp.float32).reshape((2, 2))
    y = jnp.ones((2, 2), dtype=jnp.float32)
    op = FusibleOp()

    @fuser_adapter.fuse
    def fused(x, y):
      return op(x * 2.0, y + 3.0) - 1.0

    self.assertTrue(jnp.array_equal(fused(x, y), (x * 2.0 + (y + 3.0)) - 1.0))

  def test_fuser_fusible_op_unwraps_group_sizes(self):
    x = jnp.array([1, 2], dtype=jnp.int32)
    y = jnp.array([10, 20], dtype=jnp.int32)
    op = FusibleOp()

    @fuser_adapter.fuse
    def fused(x, y):
      gs = ragged_dot_base.GroupSizes(y, (1, 1))
      return op(x * 2, gs)

    self.assertTrue(jnp.array_equal(fused(x, y), x * 2 + y))

  def test_fuser_adapter_materialize(self):
    arr = jnp.array([1.0, 2.0], dtype=jnp.float32)
    fusion_leaf = fuser.Fusion(
        func=lambda: arr * 3.0,
        in_type=((), {}),
        out_type=jax.ShapeDtypeStruct(arr.shape, arr.dtype),
    )
    out = fuser_adapter.materialize({"f": fusion_leaf, "a": arr, "n": None})
    self.assertTrue(jnp.array_equal(out["f"], arr * 3.0))
    self.assertTrue(jnp.array_equal(out["a"], arr))
    self.assertIsNone(out["n"])

  def test_fuser_adapter_push_pull_block_spec(self):
    raw_type = jax.ShapeDtypeStruct((32, 32), jnp.float32)

    def capture_out_fusion(epilogue):
      captured = {}

      def body(x_f, out_fusions=None):
        captured["out"] = fuser_adapter.unpack_output_fusion(
            out_fusions, raw_type
        )
        out = x_f()
        return out if out_fusions is None else out_fusions(out)

      fusible_fn = fuser.fusible(body, output_fusion_prefix=True)
      fuser.fuse(lambda x: epilogue(fusible_fn(x)))(
          jnp.ones((32, 32), jnp.float32)
      )
      return captured["out"]

    # Layout-changing epilogue pushes transposed block_shape.
    blocked_spec = pl.BlockSpec((16, 32), lambda i, j: (i, j))
    out_fn, _, out_vals_type, _ = capture_out_fusion(lambda out: out.mT)
    assert out_fn is not None and out_vals_type is not None
    _, val_specs, [final_spec] = fuser_adapter.push_pull_block_spec(
        out_fn, blocked_spec, out_vals_type, raw_type, grid_len=2
    )
    self.assertEqual(val_specs, ())
    self.assertEqual(final_spec.block_shape, (32, 16))

    with self.subTest(
        "multi_output_epilogue_unpacks_and_pulls_mixed_dtypes_and_captured_bias"
    ):
      bias = jnp.ones((1, 32), jnp.float32)
      out_dtype = jnp.bfloat16
      # f(out) = (out + bias, out.astype(bf16))
      raw_multi_function = lambda out: (out + bias, out.astype(out_dtype))

      multi_fn, multi_vals, multi_vals_type, out_inits = capture_out_fusion(
          raw_multi_function
      )
      assert multi_fn is not None
      assert multi_vals is not None and multi_vals_type is not None
      self.assertLen(out_inits, 2)
      self.assertEqual(out_inits[1].dtype, out_dtype)
      pulled_multi_fn, multi_val_specs, multi_specs = (
          fuser_adapter.push_pull_block_spec(
              multi_fn, blocked_spec, multi_vals_type, raw_type, grid_len=2
          )
      )
      # 1 pulled input spec for `bias`, and 2 pushed output specs for the two
      # epilogue outputs.
      self.assertLen(multi_val_specs, 1)
      self.assertLen(multi_specs, 2)
      multi_tile = jnp.full((16, 32), 2.0, dtype=jnp.float32)
      out0, out1 = pulled_multi_fn((0, 0), (), multi_vals, multi_tile)
      # out0 assertion
      self.assertTrue(jnp.allclose(out0, multi_tile + 1.0))

      # out1 assertion
      self.assertEqual(out1.dtype, jnp.bfloat16)
      self.assertTrue(jnp.allclose(out1, multi_tile))

    with self.subTest("empty_output_epilogue_raises_value_error"):

      def empty_epilogue(_: jax.Array, /) -> tuple[jax.Array, ...]:
        return ()

      empty_fusion = fuser.Fusion(empty_epilogue, ((raw_type,), {}), ())
      with self.assertRaisesRegex(ValueError, "at least one output"):
        fuser_adapter.unpack_output_fusion(empty_fusion, raw_type)

    # Reconvergent RMSNorm epilogue with BoundedSlice succeeds and matches ref.
    bounded_spec = pl.BlockSpec(
        (pl.BoundedSlice(16), 32), lambda i, j: (pl.ds(i * 16, 16), j)
    )
    w = jnp.arange(32, dtype=jnp.float32).reshape((1, 32))
    rms_fn = lambda out: (
        out
        * jax.lax.rsqrt(jnp.mean(jnp.square(out), axis=-1, keepdims=True) + 1.0)
        * w
    )
    out_fn, out_vals, out_vals_type, _ = capture_out_fusion(rms_fn)
    assert out_fn is not None
    assert out_vals is not None and out_vals_type is not None
    pulled_fn, val_specs, [final_spec] = fuser_adapter.push_pull_block_spec(
        out_fn, bounded_spec, out_vals_type, raw_type, grid_len=2
    )
    self.assertLen(val_specs, 1)
    self.assertEqual(final_spec.block_shape, (pl.BoundedSlice(16), 32))
    tile = jnp.full((16, 32), 2.0, dtype=jnp.float32)
    self.assertTrue(
        jnp.allclose(pulled_fn((0, 0), (), out_vals, tile)[0], rms_fn(tile))
    )

    # Simulate pre-0.12.1 JAX rejecting unreduced full-axis strict DAG pulls.
    orig_pull = fuser.pull_block_spec

    def legacy_pull(fn, out_block_specs, *, strict_mode=True, **kwargs):
      first_spec = (
          out_block_specs[0]
          if isinstance(out_block_specs, tuple)
          else out_block_specs
      )
      if strict_mode and first_spec in (bounded_spec, spec_3d):
        raise ValueError("Fusion contains a DAG, cannot uniquely pull")
      return orig_pull(fn, out_block_specs, strict_mode=strict_mode, **kwargs)

    raw_3d = jax.ShapeDtypeStruct((16, 32, 32), jnp.float32)
    spec_3d = pl.BlockSpec((16, 16, 16), lambda i, j, k: (i, j, k))
    captured_3d = {}

    def body_3d(x_f, out_fusions=None):
      captured_3d["out"] = fuser_adapter.unpack_output_fusion(
          out_fusions, raw_3d
      )
      out = x_f()
      return out if out_fusions is None else out_fusions(out)

    fusible_3d = fuser.fusible(body_3d, output_fusion_prefix=True)
    fuser.fuse(lambda x: (lambda y: y + jnp.swapaxes(y, 1, 2))(fusible_3d(x)))(
        jnp.ones((16, 32, 32), jnp.float32)
    )
    swap_out_fn, _, swap_vals_type, _ = captured_3d["out"]
    assert swap_out_fn is not None and swap_vals_type is not None

    with mock.patch.object(fuser, "pull_block_spec", side_effect=legacy_pull):
      fb_fn, fb_val_specs, [fb_spec] = fuser_adapter.push_pull_block_spec(
          out_fn, bounded_spec, out_vals_type, raw_type, grid_len=2
      )
      self.assertLen(fb_val_specs, 1)
      self.assertEqual(fb_spec.block_shape, (pl.BoundedSlice(16), 32))
      self.assertTrue(
          jnp.allclose(fb_fn((0, 0), (), out_vals, tile)[0], rms_fn(tile))
      )

      with self.assertRaises(ValueError):
        fuser_adapter.push_pull_block_spec(
            swap_out_fn, spec_3d, swap_vals_type, raw_3d, grid_len=3
        )

    # Unsound same-shape epilogues raise ValueError rather than falling back.
    v_type = (jax.ShapeDtypeStruct((16, 16), jnp.float32),)
    sub_spec = pl.BlockSpec((16, 16), lambda i, j: (i, j))
    dus_out_fn = lambda vals, out: (
        jax.lax.dynamic_update_slice(out, vals[0], (0, 0)),
    )
    with self.assertRaisesRegex(ValueError, "Inconsistent block specs"):
      fuser_adapter.push_pull_block_spec(
          dus_out_fn, sub_spec, v_type, raw_type, grid_len=2
      )

    bad_out_fn, _, bad_vals_type, _ = capture_out_fusion(
        lambda out: out + out.T
    )
    assert bad_out_fn is not None and bad_vals_type is not None
    with self.assertRaises(ValueError):
      fuser_adapter.push_pull_block_spec(
          bad_out_fn, sub_spec, bad_vals_type, raw_type, grid_len=2
      )

  def test_op_fusion_context_nested_and_inner_unfused_op(self):
    x = jnp.arange(4, dtype=jnp.float32).reshape((2, 2))
    y = jnp.ones((2, 2), dtype=jnp.float32)

    class CompositeFusibleOp(
        op_lib.Op[Any, jax.Array, None, _FakeOpConfig, Any]
    ):
      config_cls: ClassVar[type[_FakeOpConfig]] = _FakeOpConfig

      def _fwd(
          self, x: jax.Array, y: jax.Array, *, return_residuals: bool, config
      ):
        del config
        assert not return_residuals
        assert x.shape == y.shape, f"{x.shape} != {y.shape}"
        return x + y, None

      def _get_heuristics_config(self, ba: op_lib.BoundArguments):
        del ba  # Unused.
        return _HEURISTICS_CONFIG

      def _fusible_fwd(self, x_f, y_f, *, out_fusions=None, config):
        del config
        assert not fuser_adapter.in_op_fusion_context()
        assert isinstance(x_f, fuser.Fusion)
        assert isinstance(y_f, fuser.Fusion)
        # Calling an unfused helper `Op` inside `_fusible_fwd` must run its
        # normal `_fwd` path rather than treating it as a nested fusible.
        out = NonFusibleOp()(x_f(), y_f())
        return out if out_fusions is None else out_fusions(out)

    op = CompositeFusibleOp()
    self.assertFalse(fuser_adapter.in_op_fusion_context())

    @fuser_adapter.fuse(static_argnames=("scale",))
    def inner_fused(x, y, *, scale: float):
      self.assertTrue(fuser_adapter.in_op_fusion_context())
      return op(x * scale, y)

    @fuser_adapter.fuse
    def outer_fused(x, y):
      self.assertTrue(fuser_adapter.in_op_fusion_context())
      out = inner_fused(x, y, scale=2.0) - 1.0
      self.assertTrue(fuser_adapter.in_op_fusion_context())
      return out

    self.assertTrue(
        jnp.array_equal(outer_fused(x, y), (x * 2.0 + y) - 1.0)
    )
    self.assertTrue(
        jnp.array_equal(jax.jit(outer_fused)(x, y), (x * 2.0 + y) - 1.0)
    )
    self.assertFalse(fuser_adapter.in_op_fusion_context())


class BoundArgumentsTest(parameterized.TestCase):

  def test_get_config(self):
    cache = _FakeOp().get_autotuning_cache()
    cache.clear()
    ba = _FakeOp().bind(jnp.zeros((1, 2)), jnp.ones((1, 2)))
    self.assertIs(ba.get_config(), _HEURISTICS_CONFIG)
    self.assertEmpty(cache)
    config = ba.get_config(
        autotune_configs=op_lib.AUTO, cache_autotuning_results=False
    )
    self.assertIn(config, ba.autotuning_configs)
    self.assertEmpty(cache)
    tune_config = _FakeOpConfig(3)
    config = ba.get_config(
        autotune_configs={tune_config}, cache_autotuning_results=False
    )
    self.assertIs(config, tune_config)
    self.assertEmpty(cache)
    self.assertIs(ba.get_config(autotune_configs={tune_config}), tune_config)
    self.assertNotEmpty(cache)
    config = ba.get_config(check_autotuning_cache=False)
    self.assertIs(config, _HEURISTICS_CONFIG)
    self.assertIs(ba.get_config(), tune_config)
    self.assertTrue(_FakeOp().supported_on(jax.devices()[0]))

  def test_default_config(self):
    cache = _FakeOp().get_autotuning_cache()
    cache.clear()
    ba = _FakeOp().bind(jnp.zeros((1, 2)), jnp.ones((1, 2)))
    with config_lib.autotuning_cache_miss_fallback("autotune"):
      self.assertIn(ba.default_config, ba.autotuning_configs)
    cache.clear()
    with config_lib.autotuning_cache_miss_fallback("heuristics"):
      self.assertIs(ba.default_config, _HEURISTICS_CONFIG)
    with config_lib.autotuning_cache_miss_fallback("error"):
      with self.assertRaisesRegex(ValueError, "No config found"):
        _ = ba.default_config

  def test_per_op_autotuning_cache_miss_fallback(self):
    cache = _FakeOp().get_autotuning_cache()
    cache.clear()
    self.addCleanup(cache.clear)
    x = jnp.zeros((1, 2), dtype=jnp.float32)
    y = jnp.ones((1, 2), dtype=jnp.float32)
    ba = _FakeOp().bind(x, y)
    expected_key = repr(ba.autotuning_cache_key)

    # Per-op 'error' overrides global 'heuristics'.
    strict_op = _FakeOp(autotuning_cache_miss_fallback="error")
    with config_lib.autotuning_cache_miss_fallback("heuristics"):
      with self.assertRaisesRegex(ValueError, "No config found"):
        strict_op(x, y)

    # Explicit manual config and NullConfig ops bypass cache-miss errors.
    manual_config = _FakeOpConfig(7)
    manual_op = _FakeOp(
        config=manual_config, autotuning_cache_miss_fallback="error"
    )
    self.assertIs(manual_op.bind(x, y).default_config, manual_config)

    class _NullConfigOp(
        op_lib.Op[Any, jax.Array, None, op_lib.NullConfig, Any]
    ):

      def _fwd(self, a: jax.Array, b: jax.Array, *, return_residuals, config):
        del return_residuals, config
        return a + b, None

    self.assertTrue(
        jnp.array_equal(
            _NullConfigOp(autotuning_cache_miss_fallback="error")(x, y), x + y
        )
    )

    # Default None and 'heuristics' (including empty cache entries) warn with
    # the key needed to match.
    for fallback, global_fb in ((None, "heuristics"), ("heuristics", "error")):
      op = _FakeOp(autotuning_cache_miss_fallback=fallback)
      with config_lib.autotuning_cache_miss_fallback(global_fb):
        with self.assertLogs(level="WARNING") as logs:
          self.assertIs(op.bind(x, y).default_config, _HEURISTICS_CONFIG)
      msg = "\n".join(logs.output)
      self.assertIn(expected_key, msg)
      self.assertIn("heuristics", msg)

    cache[ba.autotuning_cache_key] = op_lib.AutotuningData({})
    with self.assertLogs(level="WARNING") as logs:
      self.assertIs(ba.default_config, _HEURISTICS_CONFIG)
    self.assertIn(expected_key, "\n".join(logs.output))
    cache.clear()

    # Per-op 'autotune' overrides global 'error', warns against production use
    # with key + selected config, and populates the shared cache.
    autotune_op = _FakeOp(autotuning_cache_miss_fallback="autotune")
    with config_lib.autotuning_cache_miss_fallback("error"):
      with self.assertLogs(level="WARNING") as logs:
        tuned_cfg = autotune_op.bind(x, y).default_config
    self.assertIn(tuned_cfg, ba.autotuning_configs)
    msg = "\n".join(logs.output)
    for token in (
        "experimentation",
        "not in production",
        "start-up time",
        "not persisted",
        expected_key,
        str(tuned_cfg),
    ):
      self.assertIn(token, msg)

    # Once cached, strict op hits the shared cache without warnings.
    with self.assertNoLogs(level="WARNING"):
      self.assertEqual(strict_op.bind(x, y).default_config, tuned_cfg)

    # Invalid value raises ValueError; BOUND_ARGS_ADAPTER roundtrips the field.
    invalid_op = _FakeOp(autotuning_cache_miss_fallback="invalid")  # type: ignore[arg-type]
    with self.assertRaisesRegex(
        ValueError, "Invalid `autotuning_cache_miss_fallback`"
    ):
      _ = invalid_op.bind(x, y).default_config

    ba_rt = op_lib.BOUND_ARGS_ADAPTER.validate_json(
        op_lib.BOUND_ARGS_ADAPTER.dump_json(strict_op.bind(x, y))
    )
    self.assertEqual(ba_rt.op.autotuning_cache_miss_fallback, "error")

  def test_per_op_autotuning_cache_miss_fallback_vjp_and_fusion(self):
    class _VjpOp(_FakeOp):

      def _fwd(self, x: jax.Array, y: jax.Array, *, return_residuals, config):
        del return_residuals, config
        return x + y, None

    fwd_cache = _VjpOp().get_autotuning_cache()
    sub_cache = _FakeOp().get_autotuning_cache()
    fusible_cache = FusibleOp().get_autotuning_cache()
    for c in (fwd_cache, sub_cache, fusible_cache):
      c.clear()
      self.addCleanup(c.clear)

    x = jnp.zeros((2, 2), dtype=jnp.float32)
    y = jnp.ones((2, 2), dtype=jnp.float32)

    # Pre-bound VJP closure propagates `.replace(...)` fallback to sub-ops.
    vjp = lambda _r, _o, dy, a, b: (_FakeOp()(dy, a), _FakeOp()(dy, b))
    base_op = _VjpOp(vjp=vjp)
    base_op.bind(x, y, return_residuals=True).autotune({_AUTOTUNE_CONFIG})

    strict_op = base_op.replace(autotuning_cache_miss_fallback="error")
    with self.assertRaisesRegex(ValueError, "No config found"):
      jax.jit(jax.grad(lambda a, b: strict_op(a, b).sum(), (0, 1)))(x, y)

    _FakeOp().bind(x, x).autotune({_AUTOTUNE_CONFIG})
    dx, dy = jax.jit(jax.grad(lambda a, b: strict_op(a, b).sum(), (0, 1)))(x, y)
    self.assertEqual((dx.shape, dy.shape), (x.shape, y.shape))

    # Fusible op enforces per-op fallback inside `@op_fusion.fuse`.
    strict_fusible = FusibleOp(autotuning_cache_miss_fallback="error")
    fused = op_fusion.fuse(lambda a, b: strict_fusible(a * 2.0, b))
    with self.assertRaisesRegex(ValueError, "No config found"):
      fused(x, y)
    FusibleOp().bind(x, y).autotune({_HEURISTICS_CONFIG})
    self.assertTrue(jnp.array_equal(fused(x, y), x * 2.0 + y))

  def test_cached_autotuning_data_cross_compile(self):
    op = _FakeOp()
    data = op_lib.AutotuningData({})
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    ba = op.bind(x, y)
    target_device = "mock_tpu"
    op.get_autotuning_cache(target_device)[ba.autotuning_cache_key] = data

    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice(target_device, 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):

      def traced_fn(x, y):
        ba_traced = op.bind(x, y)
        self.assertEqual(op_lib.infer_device_kind(ba_traced), target_device)
        self.assertIs(ba_traced.cached_autotuning_data, data)
        return x + y

      jax.jit(traced_fn)(x, y)

  def test_use_abstract_mesh_overrides_outer_set_mesh_outside_jit(self):
    op = _FakeOp()
    tpu_data = op_lib.AutotuningData({})
    x_sds = jax.ShapeDtypeStruct((2, 4), jnp.float32)
    ba = op.bind(x_sds, x_sds)
    target_device = "TPU7x"
    cache = op.get_autotuning_cache(target_device)
    cache[ba.autotuning_cache_key] = tpu_data
    try:
      cpu_dev = jax.devices("cpu")[0]
      cpu_mesh = jax.sharding.Mesh(np.array([cpu_dev]), ("x",))
      empty_dev_mesh = jax.sharding.AbstractMesh(
          (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,)
      )
      tpu_abs_mesh = jax.sharding.AbstractMesh(
          (1,),
          ("x",),
          axis_types=(jax.sharding.AxisType.Auto,),
          abstract_device=jax.sharding.AbstractDevice(target_device, 1, "tpu"),
      )
      with jax.set_mesh(cpu_mesh):
        self.assertEqual(
            op_lib.infer_device_kind(op.bind(x_sds, x_sds)),
            cpu_dev.device_kind,
        )
        with jax.sharding.use_abstract_mesh(empty_dev_mesh):
          self.assertEqual(
              op_lib.infer_device_kind(op.bind(x_sds, x_sds)),
              cpu_dev.device_kind,
          )
        with jax.sharding.use_abstract_mesh(tpu_abs_mesh):
          ba_ctx = op.bind(x_sds, x_sds)
          self.assertEqual(op_lib.infer_device_kind(ba_ctx), target_device)
          self.assertIs(ba_ctx.cached_autotuning_data, tpu_data)
    finally:
      cache.pop(ba.autotuning_cache_key, None)

  def test_heuristics_config(self):
    ba = _FakeOp().bind(jnp.zeros((1, 2)), jnp.ones((1, 2)))
    self.assertIs(ba.heuristics_config, _HEURISTICS_CONFIG)

  def test_autotuning_configs(self):
    ba = _FakeOp().bind(jnp.zeros((1, 2)), jnp.ones((1, 2)))
    expected = {_AUTOTUNE_CONFIG, _HEURISTICS_CONFIG}
    self.assertEqual(ba.autotuning_configs, expected)

  def test_autotune(self):
    cache = _FakeOp().get_autotuning_cache()
    cache.clear()
    config = _FakeOpConfig(3)
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    results = _FakeOp().bind(x, y).autotune({config}, cache_results=False)
    self.assertIs(results.fastest_config, config)
    self.assertEmpty(cache)
    results = _FakeOp().bind(x, y).autotune({config})
    self.assertIs(results.fastest_config, config)
    self.assertNotEmpty(cache)

  def test_autotune_with_timeout(self):
    config = _FakeOpConfig(3)
    x = jnp.zeros((1, 2))
    y = jnp.ones((1, 2))
    results = (
        _FakeOp()
        .bind(x, y)
        .autotune({config}, cache_results=False, timeout=120.0)
    )
    self.assertIs(results.fastest_config, config)

  @parameterized.parameters(
      ((1,), (None,)), ((0, 0), (0, None)), ((1, 0), (None, 0))
  )
  def test_autotune_vmap(self, x_vmap_axes, y_vmap_axes):
    config = _FakeOpConfig(4)
    x = _bsd((1, 3, 2), jnp.int8, vmap_axes=x_vmap_axes)
    y = _bsd((1, 2), jnp.int8, vmap_axes=y_vmap_axes)
    results = _FakeOp().bind(x, y).autotune({config})
    self.assertIs(results.fastest_config, config)

  def test_equals(self):
    x = _bsd((1, 3, 2), jnp.int8, vmap_axes=(0, 1))
    y = _bsd((1, 2, 3), jnp.int8, vmap_axes=(0, 1))
    y2 = _bsd((1, 2, 3), jnp.int8, vmap_axes=(1, 0))
    self.assertEqual(_FakeOp().bind(x, y), _FakeOp().bind(x, y))
    self.assertNotEqual(_FakeOp().bind(x, y), _FakeOp().bind(x, y2))

  def test_hash(self):
    x = _bsd((1, 3, 2), jnp.int8, vmap_axes=(0, 1))
    y = _bsd((1, 2, 3), jnp.int8, vmap_axes=(0, 1))
    self.assertEqual(hash(_FakeOp().bind(x, y)), hash(_FakeOp().bind(x, y)))

  @parameterized.named_parameters(
      ("attention", attn_base.DotProductAttention(), _ATTN_ARG_SPECS),
      *(
          ()
          if triton_attn is None
          else (
              (
                  "triton_attn",
                  triton_attn.TritonFlashAttention(),
                  _ATTN_ARG_SPECS,
              ),
              (
                  "triton_attn_stable_softmax",
                  triton_attn.TritonFlashAttention(use_stable_softmax=True),
                  _ATTN_ARG_SPECS,
              ),
          )
      ),
      ("glu", glu_base.GatedLinearUnit(), _GLU_ARG_SPECS),
      ("normalization", norm_base.Normalization(), _NORM_ARG_SPECS),
      ("ragged_dot", ragged_dot_base.RaggedDot(), _RAGGED_DOT_ARG_SPECS),
      *(
          ()
          if triton_ragged_dot is None
          else (
              (
                  "triton_ragged_dot",
                  triton_ragged_dot.TritonRaggedDot(),
                  _RAGGED_DOT_ARG_SPECS,
              ),
              (
                  "triton_ragged_dot_split_k_intermediate_dtype",
                  triton_ragged_dot.TritonRaggedDot(
                      split_k_intermediate_dtype=jnp.float32
                  ),
                  _RAGGED_DOT_ARG_SPECS,
              ),
          )
      ),
  )
  def test_roundtrip(self, op, arg_specs):
    op = op.replace(vjp=None)
    adapter = op_lib.BOUND_ARGS_ADAPTER
    for arg_spec in arg_specs:
      spec = arg_spec.args
      with self.subTest(arg_spec.full_name):
        ba = op.bind(**_eval_shape(spec))
        abstract_args = op_lib._abstractify(dict(ba.arguments))
        ba = op_lib.BoundArguments(op, abstract_args)
        ba2 = adapter.validate_python(adapter.dump_python(ba))
        self.assertEqual(ba, ba2.replace(op=ba2.op.replace(vjp=None)))
        ba3 = adapter.validate_json(adapter.dump_json(ba))
        self.assertEqual(ba, ba3.replace(op=ba3.op.replace(vjp=None)))

  def test_ignore_cache_overlay(self):
    if "H100" not in backend.get_default_device().device_kind:
      self.skipTest("Only test on H100 GPU.")
    # Use a real op so that we have a real autotuning cache.
    # Read in the autotuning cache and then with the overlay it should be None.
    ba = norm_base.Normalization().bind(
        x=jax.ShapeDtypeStruct((2, 2), jnp.bfloat16),
        scale=None,
        offset=None,
        axis=-1,
        epsilon=1e-6,
        scale_offset=0.0,
        subtract_mean=False,
        return_residuals=False,
    )
    self.assertIsNotNone(ba.cached_autotuning_data)

    with config_lib.ignore_autotuning_cache(True):
      self.assertIsNone(ba.cached_autotuning_data)

    with config_lib.ignore_autotuning_cache(False):
      self.assertIsNotNone(ba.cached_autotuning_data)

  @parameterized.parameters(False, True)
  def test_virtual_tpu_abstract_device_lowering(self, custom_vjp_op):
    op = _TpuGen5Op(vjp=_TpuGen5Vjp() if custom_vjp_op else None)
    cpu_device = jax.devices("cpu")[0]
    tpu_v7 = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    abstract_mesh = jax.sharding.AbstractMesh(
        (2,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=tpu_v7,
    )
    sharding = jax.sharding.NamedSharding(
        abstract_mesh, jax.sharding.PartitionSpec("x", None)
    )
    x_sds = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=sharding)
    y_sds = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=sharding)

    loss_fn = lambda x, y: jnp.sum(op(x, y))

    with mock.patch.object(
        backend, "get_default_device", return_value=cpu_device
    ):
      # Lowering via sharded ShapeDtypeStruct without an active mesh context.
      lowered = (
          jax.jit(jax.value_and_grad(loss_fn))
          .trace(x_sds, y_sds)
          .lower(lowering_platforms=("tpu",))
      )
      self.assertIn("add", lowered.as_text())

      # Fused `@op_fusion.fuse` lowering without an active mesh context.
      @op_fusion.fuse
      def fused_fn(x, y):
        return op(x * 2.0, y) - 1.0

      lowered_fused = (
          jax.jit(fused_fn)
          .trace(x_sds, y_sds)
          .lower(lowering_platforms=("tpu",))
      )
      self.assertIn("subtract", lowered_fused.as_text())

      # Lowering via active `use_abstract_mesh` with unsharded ShapeDtypeStruct,
      # including when `num_cores=None` on `AbstractDevice`.
      unsharded = jax.ShapeDtypeStruct((4, 4), jnp.float32)
      tpu_v7_none_cores = jax.sharding.AbstractDevice(
          device_kind="TPU7x", num_cores=None, platform="tpu"
      )
      mesh_none_cores = jax.sharding.AbstractMesh(
          (2,),
          ("x",),
          axis_types=(jax.sharding.AxisType.Auto,),
          abstract_device=tpu_v7_none_cores,
      )
      for mesh_ctx in (abstract_mesh, mesh_none_cores):
        with jax.sharding.use_abstract_mesh(mesh_ctx):
          lowered_ctx = (
              jax.jit(jax.value_and_grad(loss_fn))
              .trace(unsharded, unsharded)
              .lower(lowering_platforms=("tpu",))
          )
          self.assertIn("add", lowered_ctx.as_text())
          lowered_fused_ctx = (
              jax.jit(fused_fn)
              .trace(unsharded, unsharded)
              .lower(lowering_platforms=("tpu",))
          )
          self.assertIn("subtract", lowered_fused_ctx.as_text())

      # Closed-over host-CPU constants must not shadow virtual/abstract TPU
      # meshes.
      with jax.default_device(cpu_device):
        host_const = jnp.ones((4, 4), jnp.float32)
      self.assertEqual(host_const.devices(), {cpu_device})

      def mixed_fn(x):
        return op(x, host_const)

      lowered_sharded_mixed = (
          jax.jit(mixed_fn).trace(x_sds).lower(lowering_platforms=("tpu",))
      )
      self.assertIn("add", lowered_sharded_mixed.as_text())
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        lowered_mixed = (
            jax.jit(mixed_fn)
            .trace(unsharded)
            .lower(lowering_platforms=("tpu",))
        )
        self.assertIn("add", lowered_mixed.as_text())
      # Outside jit with no abstract/traced args, concrete CPU constants still
      # report CPU and fail closed.
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        with self.assertRaisesRegex(NotImplementedError, "Not supported on"):
          op(host_const, host_const)

  def test_virtual_tpu_negative_controls(self):
    op = _TpuGen5Op()
    cpu_device = jax.devices("cpu")[0]
    unsharded = jax.ShapeDtypeStruct((4, 4), jnp.float32)
    tpu_v4 = jax.sharding.AbstractDevice(
        device_kind="TPU v4", num_cores=2, platform="tpu"
    )
    mesh_v4 = jax.sharding.AbstractMesh(
        (2,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=tpu_v4,
    )
    with mock.patch.object(
        backend, "get_default_device", return_value=cpu_device
    ):
      with self.assertRaisesRegex(NotImplementedError, "Not supported on"):
        jax.jit(op).lower(unsharded, unsharded)
      with jax.sharding.use_abstract_mesh(mesh_v4):
        with self.assertRaisesRegex(
            NotImplementedError, "Not supported on TPU v4"
        ):
          jax.jit(op).trace(unsharded, unsharded)

  @parameterized.parameters(None, 1)
  def test_explicit_sharding_abstract_mesh_preserves_mesh(self, num_cores):
    cpu_device = jax.devices("cpu")[0]
    tpu_v7 = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=num_cores, platform="tpu"
    )
    # Default axis_types is AxisType.Explicit.
    explicit_mesh = jax.sharding.AbstractMesh(
        (2,), ("x",), abstract_device=tpu_v7
    )
    sharding = jax.sharding.NamedSharding(
        explicit_mesh, jax.sharding.PartitionSpec("x", None)
    )
    x_sds = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=sharding)
    y_sds = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=sharding)
    op = _TpuGen5Op(vjp=_TpuGen5Vjp())

    def loss_fn(x, y):
      out = op(x, y)
      self.assertIs(jax.sharding.get_abstract_mesh(), explicit_mesh)
      return jnp.sum(out)

    with (
        mock.patch.object(
            backend, "get_default_device", return_value=cpu_device
        ),
        jax.sharding.use_abstract_mesh(explicit_mesh),
    ):
      lowered = (
          jax.jit(jax.value_and_grad(loss_fn))
          .trace(x_sds, y_sds)
          .lower(lowering_platforms=("tpu",))
      )
      self.assertIn("add", lowered.as_text())

  def test_explicit_sharding_supported_on_gets_concrete_device_context(self):
    cpu_device = jax.devices("cpu")[0]
    saw_supported_on = []

    class _CapCheckOp(_TpuGen5Op):

      def supported_on(self, device: jax.Device) -> bool:
        abstract_device = jax.sharding.get_abstract_mesh().abstract_device
        saw_supported_on.append(abstract_device)
        return (
            abstract_device is not None
            and abstract_device.platform == "tpu"
            and abstract_device.device_kind == "TPU7x"
            and isinstance(abstract_device.num_cores, int)
        )

    tpu_v7_none_cores = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=None, platform="tpu"
    )
    explicit_v7_none_cores = jax.sharding.AbstractMesh(
        (2,), ("x",), abstract_device=tpu_v7_none_cores
    )
    sharding = jax.sharding.NamedSharding(
        explicit_v7_none_cores, jax.sharding.PartitionSpec("x", None)
    )
    x_sds = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=sharding)
    y_sds = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=sharding)
    op = _CapCheckOp(vjp=_TpuGen5Vjp())

    def loss_fn(x, y):
      out = op(x, y)
      self.assertIs(jax.sharding.get_abstract_mesh(), explicit_v7_none_cores)
      return jnp.sum(out)

    with (
        mock.patch.object(
            backend, "get_default_device", return_value=cpu_device
        ),
        jax.sharding.use_abstract_mesh(explicit_v7_none_cores),
    ):
      lowered = (
          jax.jit(jax.value_and_grad(loss_fn))
          .trace(x_sds, y_sds)
          .lower(lowering_platforms=("tpu",))
      )
      self.assertIn("add", lowered.as_text())
    self.assertNotEmpty(saw_supported_on)
    self.assertTrue(all(d.num_cores == 1 for d in saw_supported_on))

    # Active Explicit mesh with abstract_device=None alongside virtual-TPU
    # NamedSharding metadata still gives supported_on the TPU7x context while
    # preserving explicit_none_mesh in _fwd.
    @dataclasses.dataclass(frozen=True)
    class _FakeVirtualTpu:
      platform: str = "tpu"
      device_kind: str = "TPU7x"
      num_cores: int = 1

    saw_none_fwd_meshes = []

    class _NoneMeshCapCheckOp(_TpuGen5Op):

      def _fwd(
          self,
          x: jax.Array,
          y: jax.Array,
          *,
          return_residuals: bool,
          config: _FakeOpConfig,
      ):
        del y, return_residuals, config
        saw_none_fwd_meshes.append(jax.sharding.get_abstract_mesh())
        return x, None

      def supported_on(self, device: jax.Device) -> bool:
        del device
        abstract_device = jax.sharding.get_abstract_mesh().abstract_device
        return (
            abstract_device is not None
            and abstract_device.platform == "tpu"
            and abstract_device.device_kind == "TPU7x"
            and abstract_device.num_cores == 1
        )

    explicit_none_mesh = jax.sharding.AbstractMesh((1,), ("x",))
    tpu_mesh = jax.sharding.Mesh(np.array([_FakeVirtualTpu()]), ("x",))
    tpu_sharding = jax.sharding.NamedSharding(
        tpu_mesh, jax.sharding.PartitionSpec("x", None)
    )
    x_tpu_sds = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=tpu_sharding)
    none_op = _NoneMeshCapCheckOp()

    def inner_explicit_none(x, y):
      with jax.sharding.use_abstract_mesh(explicit_none_mesh):
        return none_op(x, y)

    with mock.patch.object(
        backend, "get_default_device", return_value=cpu_device
    ):
      lowered_none = jax.jit(inner_explicit_none).trace(x_tpu_sds, x_tpu_sds)
      self.assertIsNotNone(lowered_none)
    self.assertEqual(saw_none_fwd_meshes, [explicit_none_mesh])

  def test_mixed_concrete_sharding_and_traced_args(self):
    @dataclasses.dataclass(frozen=True)
    class _FakeVirtualTpuDevice:
      platform: str = "tpu"
      device_kind: str = "TPU7x"
      num_cores: int = 1

    @dataclasses.dataclass(frozen=True)
    class _FakeGpuDevice:
      platform: str = "gpu"
      device_kind: str = "NVIDIA B200"
      core_count: int = 148
      compute_capability: str = "10.0"

    cpu_device = jax.devices("cpu")[0]
    tpu_dev = _FakeVirtualTpuDevice()
    tpu_mesh = jax.sharding.Mesh(np.array([tpu_dev]), ("x",))
    tpu_sharding = jax.sharding.NamedSharding(
        tpu_mesh, jax.sharding.PartitionSpec("x", None)
    )
    tpu_abs_none = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=None, platform="tpu"
    )
    tpu_abs_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=tpu_abs_none,
    )
    tpu_abs_one = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    tpu_abs_one_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=tpu_abs_one,
    )
    x_sds = jax.ShapeDtypeStruct((4, 4), jnp.float32)

    # Concrete NamedSharding + traced AbstractDevice(num_cores=None) resolves
    # to the concrete virtual device without falling back to empty context.
    with (
        mock.patch.object(
            backend, "get_default_device", return_value=cpu_device
        ),
        jax.sharding.use_abstract_mesh(tpu_abs_mesh),
    ):

      def check_mixed_tpu(x, y):
        ba = op_lib.BoundArguments(
            _FakeOp(), dict(x=x, y=y, sharding=tpu_sharding)
        )
        targets = op_lib._resolve_target_devices(ba)
        self.assertEqual(targets, {tpu_dev})
        self.assertEqual(
            op_lib.infer_device_kind_from_args((x, tpu_sharding)), "TPU7x"
        )
        with device_context.abstract_device_context(targets):
          active = jax.sharding.get_abstract_mesh().abstract_device
          self.assertIsNotNone(active)
          self.assertEqual(active.device_kind, "TPU7x")
          self.assertEqual(active.num_cores, 1)
        return x + y

      jax.jit(check_mixed_tpu).trace(x_sds, x_sds)

    # AbstractDevices with num_cores=None and num_cores=1 on the same chip
    # collapse to num_cores=1 in abstract_device_context.
    with (
        mock.patch.object(
            backend, "get_default_device", return_value=cpu_device
        ),
        device_context.abstract_device_context({tpu_abs_none, tpu_abs_one}),
    ):
      collapsed = jax.sharding.get_abstract_mesh().abstract_device
      self.assertIsNotNone(collapsed)
      self.assertEqual(collapsed.device_kind, "TPU7x")
      self.assertEqual(collapsed.num_cores, 1)

    sharding_one = jax.sharding.NamedSharding(
        tpu_abs_one_mesh, jax.sharding.PartitionSpec("x", None)
    )
    sharding_none = jax.sharding.NamedSharding(
        tpu_abs_mesh, jax.sharding.PartitionSpec("x", None)
    )
    with mock.patch.object(
        backend, "get_default_device", return_value=cpu_device
    ):

      def check_collapsed_sharding(x, y):
        ba = op_lib.BoundArguments(_FakeOp(), dict(x=x, y=y))
        targets = op_lib._resolve_target_devices(ba)
        self.assertEqual(set(targets), {tpu_abs_none, tpu_abs_one})
        with device_context.abstract_device_context(targets):
          active = jax.sharding.get_abstract_mesh().abstract_device
          self.assertIsNotNone(active)
          self.assertEqual(active.num_cores, 1)
        return x + y

      jax.jit(check_collapsed_sharding).trace(
          jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=sharding_none),
          jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=sharding_one),
      )

    # Concrete GPU NamedSharding takes precedence over traced AbstractDevice,
    # keeping concrete `.compute_capability` intact without CPU fallback.
    gpu_dev = _FakeGpuDevice()
    gpu_mesh = jax.sharding.Mesh(np.array([gpu_dev]), ("x",))
    gpu_sharding = jax.sharding.NamedSharding(
        gpu_mesh, jax.sharding.PartitionSpec("x", None)
    )
    gpu_abs = jax.sharding.AbstractDevice(
        device_kind="NVIDIA B200", num_cores=None, platform="gpu"
    )
    gpu_abs_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=gpu_abs,
    )
    gpu_abs_sharding = jax.sharding.NamedSharding(
        gpu_abs_mesh, jax.sharding.PartitionSpec("x", None)
    )
    sm100_op = _GpuSm100Op()
    with mock.patch.object(
        backend, "get_default_device", return_value=cpu_device
    ):

      def check_mixed_gpu(x, y):
        ba = op_lib.BoundArguments(
            sm100_op, dict(x=x, y=y, sharding=gpu_sharding)
        )
        targets = op_lib._resolve_target_devices(ba)
        self.assertEqual(targets, {gpu_dev})
        self.assertTrue(
            all(
                not isinstance(d, jax.sharding.AbstractDevice)
                and sm100_op.supported_on(d)
                for d in targets
            )
        )
        return x + y

      jax.jit(check_mixed_gpu).trace(
          jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=gpu_abs_sharding),
          x_sds,
      )

  def test_nested_mesh_context_precedence(self):
    unsharded = jax.ShapeDtypeStruct((4, 4), jnp.float32)
    fake_gpu = mock.Mock(
        spec=jax.Device,
        platform="gpu",
        device_kind="NVIDIA H100",
        num_cores=None,
    )
    cpu_mesh = jax.sharding.Mesh(np.array(jax.devices("cpu")[:1]), ("x",))
    cpu_op = _CpuMeshOnlyOp()
    with mock.patch.object(
        backend, "get_default_device", return_value=fake_gpu
    ):
      with self.assertRaisesRegex(
          NotImplementedError, "Not supported on NVIDIA H100"
      ):
        jax.jit(cpu_op).lower(unsharded, unsharded)
      with jax.set_mesh(cpu_mesh):
        lowered_mesh = jax.jit(cpu_op).lower(unsharded, unsharded)
        traced_ba = _FakeOp().bind(unsharded, unsharded)
        self.assertEmpty(op_lib.infer_devices(traced_ba))
      self.assertIn("add", lowered_mesh.as_text())

    # Nested `jax.set_mesh` / `use_abstract_mesh` inside and outside `jax.jit`:
    # the inner mesh takes precedence.
    tpu_abs = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    tpu_abs_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=tpu_abs,
    )
    cpu_abs = jax.sharding.AbstractDevice(
        device_kind="cpu", num_cores=None, platform="cpu"
    )
    cpu_abs_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=cpu_abs,
    )
    tpu_op = _TpuGen5Op()

    @dataclasses.dataclass(frozen=True)
    class _FakeVirtualTpu:
      platform: str = "tpu"
      device_kind: str = "TPU7x"
      num_cores: int = 1

    tpu_mesh = jax.sharding.Mesh(np.array([_FakeVirtualTpu()]), ("x",))

    with jax.set_mesh(cpu_mesh):
      with jax.set_mesh(tpu_mesh):
        jax.jit(tpu_op).trace(unsharded, unsharded)
        with self.assertRaisesRegex(
            NotImplementedError, "Not supported on TPU7x"
        ):
          jax.jit(cpu_op).trace(unsharded, unsharded)
      with jax.sharding.use_abstract_mesh(tpu_abs_mesh):
        lowered_abs_tpu = (
            jax.jit(tpu_op)
            .trace(unsharded, unsharded)
            .lower(lowering_platforms=("tpu",))
        )
        self.assertIn("add", lowered_abs_tpu.as_text())
        with self.assertRaisesRegex(
            NotImplementedError, "Not supported on TPU7x"
        ):
          jax.jit(cpu_op).trace(unsharded, unsharded)

    with jax.set_mesh(tpu_mesh):
      with jax.set_mesh(cpu_mesh):
        lowered_set_cpu = jax.jit(cpu_op).lower(unsharded, unsharded)
        self.assertIn("add", lowered_set_cpu.as_text())
        with self.assertRaisesRegex(NotImplementedError, "Not supported on"):
          jax.jit(tpu_op).trace(unsharded, unsharded)

      def inner_abs_cpu(x, y):
        with jax.sharding.use_abstract_mesh(cpu_abs_mesh):
          return cpu_op(x, y)

      jax.jit(inner_abs_cpu).trace(unsharded, unsharded)

      def inner_abs_tpu_check(x, y):
        with jax.sharding.use_abstract_mesh(cpu_abs_mesh):
          return tpu_op(x, y)

      with self.assertRaisesRegex(NotImplementedError, "Not supported on cpu"):
        jax.jit(inner_abs_tpu_check).trace(unsharded, unsharded)

    with jax.sharding.use_abstract_mesh(cpu_abs_mesh):
      with jax.sharding.use_abstract_mesh(tpu_abs_mesh):
        lowered_nested_tpu = (
            jax.jit(tpu_op)
            .trace(unsharded, unsharded)
            .lower(lowering_platforms=("tpu",))
        )
        self.assertIn("add", lowered_nested_tpu.as_text())
        with self.assertRaisesRegex(
            NotImplementedError, "Not supported on TPU7x"
        ):
          jax.jit(cpu_op).trace(unsharded, unsharded)

    with jax.sharding.use_abstract_mesh(tpu_abs_mesh):
      with jax.sharding.use_abstract_mesh(cpu_abs_mesh):
        lowered_nested_cpu = jax.jit(cpu_op).lower(unsharded, unsharded)
        self.assertIn("add", lowered_nested_cpu.as_text())
        with self.assertRaisesRegex(
            NotImplementedError, "Not supported on cpu"
        ):
          jax.jit(tpu_op).trace(unsharded, unsharded)

  def test_abstract_device_inherits_default_gpu_attributes(self):
    @dataclasses.dataclass(frozen=True)
    class _FakeGpuDevice:
      """Fake GPU device exposing `.core_count` like real JAX GPU devices."""

      platform: str = "gpu"
      device_kind: str = "NVIDIA B200"
      core_count: int = 148
      compute_capability: str = "10.0"

    unsharded = jax.ShapeDtypeStruct((4, 4), jnp.float32)
    b200_dev = _FakeGpuDevice()
    b200_abs = jax.sharding.AbstractDevice(
        device_kind="NVIDIA B200", num_cores=148, platform="gpu"
    )
    b200_mesh = jax.sharding.AbstractMesh(
        (2,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=b200_abs,
    )
    sm100_op = _GpuSm100Op()
    with mock.patch.object(
        backend, "get_default_device", return_value=b200_dev
    ):
      with jax.sharding.use_abstract_mesh(b200_mesh):
        lowered_gpu = (
            jax.jit(sm100_op)
            .trace(unsharded, unsharded)
            .lower(lowering_platforms=("cpu",))
        )
      self.assertIn("add", lowered_gpu.as_text())

  def test_vjp_arg_spec_preserves_batched_shape_dtype(self):
    vjp_op = attn_base.DotProductAttentionVjp()
    attn_op = attn_base.DotProductAttention(vjp=vjp_op)
    q = _bsd((4, 16, 4, 32), jnp.bfloat16, vmap_axes=(0,))
    derived_vjp_spec = attn_op.bind(q, q, q).vjp_arg_spec

    f, x = op_lib.benchmarking.standardize_function(
        attn_op, q, q, q, mode="forward_and_vjp", seed=None
    )
    bound_args = hlo_utils.get_bound_args(jax.jit(f).lower(x))
    [actual_vjp_ba] = [ba for ba in bound_args if ba.op == vjp_op]
    self.assertEqual(derived_vjp_spec, dict(actual_vjp_ba.arguments))

  def test_residual_checkpoint_name(self):
    base_op = attn_base.DotProductAttention(
        vjp=attn_base.DotProductAttentionVjp()
    )
    op_named = base_op.replace(residual_checkpoint_name="context")
    self.assertEqual(op_named._cache_key_op(), base_op._cache_key_op())
    self.assertNotEqual(op_named, base_op)

    q = jnp.ones((2, 16, 4, 8), jnp.float32)
    k = jnp.ones((2, 16, 4, 8), jnp.float32)
    v = jnp.ones((2, 16, 4, 8), jnp.float32)
    remat_saved = jax.checkpoint(
        op_named,
        policy=jax.checkpoint_policies.save_only_these_names("context"),
    )
    remat_other = jax.checkpoint(
        op_named,
        policy=jax.checkpoint_policies.save_only_these_names("other"),
    )

    saved_shapes = [
        x.shape
        for x in jax.tree.leaves(jax.vjp(remat_saved, q, k, v)[1])
        if isinstance(x, jax.Array)
    ]
    other_shapes = [
        x.shape
        for x in jax.tree.leaves(jax.vjp(remat_other, q, k, v)[1])
        if isinstance(x, jax.Array)
    ]
    self.assertIn((2, 4, 16), saved_shapes)
    self.assertNotIn((2, 4, 16), other_shapes)
    self.assertGreater(len(saved_shapes), len(other_shapes))
    self.assertGreater(saved_shapes.count(q.shape), other_shapes.count(q.shape))

    grads = jax.grad(
        lambda q, k, v: jnp.sum(remat_saved(q, k, v)), argnums=(0, 1, 2)
    )(q, k, v)
    ref_grads = jax.grad(
        lambda q, k, v: jnp.sum(base_op(q, k, v)), argnums=(0, 1, 2)
    )(q, k, v)
    chex.assert_trees_all_close(grads, ref_grads, atol=1e-5)

    with self.assertRaisesRegex(
        NotImplementedError, "`residual_checkpoint_name` requires `vjp`"
    ):
      _FakeOp(residual_checkpoint_name="context")(
          jnp.ones((2, 2)), jnp.ones((2, 2))
      )

    # HLO metadata strips `vjp=None` and must also clear
    # `residual_checkpoint_name` so deserialized ops remain callable.
    bound_args = hlo_utils.get_bound_args(jax.jit(op_named).lower(q, k, v))
    [deserialized_ba] = [
        ba for ba in bound_args if isinstance(ba.op, type(op_named))
    ]
    self.assertIsNone(deserialized_ba.op.residual_checkpoint_name)

  def test_mesh_abstractify_matches_abstract_mesh_cache_key(self):
    class _MeshOp(op_lib.Op[Any, jax.Array, None, _FakeOpConfig, Any]):
      config_cls: ClassVar[type[_FakeOpConfig]] = _FakeOpConfig

      def _fwd(
          self,
          x: jax.Array,
          *,
          mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
          return_residuals: bool = False,
          config: _FakeOpConfig,
      ) -> tuple[jax.Array, None]:
        del mesh, return_residuals, config
        return x, None

      def _get_heuristics_config(self, ba: op_lib.BoundArguments):
        del ba
        return _HEURISTICS_CONFIG

    mesh = jax.sharding.Mesh(jax.devices()[:1], ("d",))
    bare_abstract_mesh = jax.sharding.AbstractMesh(
        (1,), ("d",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    tagged_abstract_mesh = mesh.abstract_mesh
    sharding = jax.sharding.NamedSharding(
        bare_abstract_mesh, jax.sharding.PartitionSpec("d")
    )
    x_abs = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=sharding)
    x_val = jnp.zeros((4, 8), jnp.float32)

    op = _MeshOp()
    ba_abs = op.bind(x=x_abs, mesh=bare_abstract_mesh)
    ba_tagged = op.bind(x=x_abs, mesh=tagged_abstract_mesh)
    ba_concrete = op.bind(x=x_val, mesh=mesh)
    self.assertEqual(
        ba_abs.autotuning_cache_key, ba_tagged.autotuning_cache_key
    )
    self.assertEqual(
        ba_abs.autotuning_cache_key, ba_concrete.autotuning_cache_key
    )
    self.assertEqual(ba_tagged.autotuning_cache_key["mesh"], bare_abstract_mesh)
    self.assertEqual(
        ba_concrete.autotuning_cache_key["mesh"], bare_abstract_mesh
    )
    self.assertIsNone(ba_abs.autotuning_cache_key["x"].sharding)

    benchmark_data = benchmarking.BenchmarkData(
        compile_time_ms=1.0,
        lower_time_ms=0.5,
        evaluation_times_ms=(0.1,),
        metadata={},
    )
    result = autotuning_api.AutotuningResult(
        device_kind="test_device",
        data=(
            (
                ba_abs,
                autotuner.AutotuningData({_AUTOTUNE_CONFIG: benchmark_data}),
            ),
        ),
    )
    loaded_cache = cache_lib._get_cache_adapter(op).validate_json(
        result.dump_cache_str()
    )
    self.assertIn(ba_concrete.autotuning_cache_key, loaded_cache)
    self.assertEqual(
        loaded_cache[ba_concrete.autotuning_cache_key].fastest_config,
        _AUTOTUNE_CONFIG,
    )

    self.assertEqual(
        op_lib.infer_devices(op.bind(x=x_abs, mesh=mesh)),
        set(mesh.devices.flat),
    )
    mock_abstract_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("d",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice("mock_tpu", 1, "tpu"),
    )
    self.assertEqual(
        op_lib.infer_device_kind(op.bind(x=x_abs, mesh=mock_abstract_mesh)),
        "mock_tpu",
    )

    x_batched = batching.BatchedShapeDtype(
        (4, 8), jnp.float32, vmap_axes=((0, 2),)
    )
    abstract_batched = op_lib._abstractify(x_batched)
    self.assertIsInstance(abstract_batched, batching.BatchedShapeDtype)
    self.assertEqual(abstract_batched, x_batched)
    self.assertEqual(abstract_batched.vmap_axes, ((0, 2),))


if __name__ == "__main__":
  absltest.main()
