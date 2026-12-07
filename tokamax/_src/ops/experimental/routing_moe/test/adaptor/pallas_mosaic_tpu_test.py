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
"""Tests for the Pallas Mosaic TPU implementation of the Routing MoE op."""

import dataclasses
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax.experimental import multihost_utils
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
import pydantic
from tokamax._src import numerics
from tokamax._src.ops.experimental.routing_moe.adaptor import api
from tokamax._src.ops.experimental.routing_moe.adaptor import arg_specs
from tokamax._src.ops.experimental.routing_moe.adaptor import pallas_mosaic_tpu
from tokamax._src.ops.experimental.routing_moe.adaptor import reference
from tokamax._src.ops.experimental.routing_moe.common import extended_tpu_info
from tokamax._src.ops.experimental.routing_moe.common import out_format
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib

_EP = 8
_AXIS = "d"
_FP8 = jnp.float8_e4m3fn


def _quantize_per_channel(
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes `[E, K, N]` weights to FP8 with one `[E, 1, 1, N]` scale."""
  amax = jnp.max(jnp.abs(weights), axis=1)
  scale = (amax / float(jnp.finfo(_FP8).max)).astype(jnp.float32)
  return (weights / scale[:, None, :]).astype(_FP8), scale[:, None, None, :]


def _interleave_gate_up(weights: jax.Array, n_shards: int) -> jax.Array:
  """Reorders `[.., gate | up]` columns so each TP shard gets both halves."""
  gate, up = jnp.split(weights, 2, axis=-1)
  shards = weights.shape[:-1] + (n_shards, -1)
  interleaved = jnp.concat([gate.reshape(shards), up.reshape(shards)], axis=-1)
  return interleaved.reshape(weights.shape)


def _deinterleave_gate_up(w_interleaved: jax.Array, n_shards: int) -> jax.Array:
  """Restores global `[.., gate | up]` layout from TP-interleaved weights."""
  shards = w_interleaved.reshape(w_interleaved.shape[:-1] + (n_shards, 2, -1))
  gate = shards[..., 0, :].reshape(w_interleaved.shape[:-1] + (-1,))
  up = shards[..., 1, :].reshape(w_interleaved.shape[:-1] + (-1,))
  return jnp.concat([gate, up], axis=-1)


def _skip_unless_supported(
    test_case: absltest.TestCase,
    *,
    min_devices: int = 1,
    w_dtypes: tuple[jnp.dtype, ...] = (),
) -> None:
  """Skips `test_case` unless TPU backend, arch, and device count match."""
  if jax.default_backend() != "tpu":
    test_case.skipTest("Routing MoE requires TPU.")
  tpu_info = extended_tpu_info.get_extended_tpu_info()
  for dt in w_dtypes:
    if not tpu_info.is_dtype_supported(dt):
      test_case.skipTest(
          f"{dt} weights are not supported on {tpu_info.chip_version}."
      )
  if jax.device_count() < min_devices:
    test_case.skipTest(
        f"Requires at least {min_devices} devices for the expert-parallel"
        f" mesh (found {jax.device_count()})."
    )


def _to_numpy(
    arr: jax.Array, dtype: np.dtype | type[np.floating] = np.float64
) -> np.ndarray | None:
  """Converts a possibly multi-host `jax.Array` to a NumPy array."""
  if arr.is_fully_addressable:
    return np.asarray(arr, dtype=dtype)
  if arr.addressable_shards:
    return np.asarray(
        multihost_utils.process_allgather(arr, tiled=True), dtype=dtype
    )
  return None


def _concretize_spec_leaf(leaf, concrete_mesh: Mesh):
  """Replaces `AbstractMesh` on spec leaves with `concrete_mesh`."""
  if isinstance(leaf, jax.sharding.AbstractMesh):
    return concrete_mesh
  if isinstance(leaf, numerics.ArrayInitializer) and isinstance(
      leaf.sharding, jax.NamedSharding
  ):
    return leaf.with_sharding(NamedSharding(concrete_mesh, leaf.sharding.spec))
  if isinstance(leaf, jax.ShapeDtypeStruct) and isinstance(
      leaf.sharding, jax.NamedSharding
  ):
    return leaf.update(
        sharding=NamedSharding(concrete_mesh, leaf.sharding.spec)
    )
  return leaf


class PallasMosaicTpuRoutingMoeTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_supported(self)

  def _assert_rel_l2_close(
      self, actual: jax.Array, expected: jax.Array, tol: float
  ) -> None:
    np_actual = _to_numpy(actual)
    np_expected = _to_numpy(expected)
    if np_actual is None or np_expected is None:
      return
    rel_l2 = float(
        np.linalg.norm(np_actual - np_expected) / np.linalg.norm(np_expected)
    )
    self.assertLess(rel_l2, tol)

  def _make_mesh(self, num_devices: int) -> Mesh:
    _skip_unless_supported(self, min_devices=num_devices)
    return Mesh(np.asarray(jax.devices()[:num_devices]), axis_names=(_AXIS,))

  def _inputs(self, *, mesh, tokens, hidden, inter, experts, quantized):
    k_x, k_w1, k_w2, k_logits = jax.random.split(jax.random.PRNGKey(42), 4)
    inputs = jax.random.normal(k_x, (tokens, hidden), jnp.float32) / 10
    w1 = jax.random.normal(k_w1, (experts, hidden, 2 * inter), jnp.float32)
    w2 = jax.random.normal(k_w2, (experts, inter, hidden), jnp.float32)
    w1, w2 = w1 / 10, w2 / 10
    router_logits = jax.random.normal(k_logits, (tokens, experts), jnp.float32)

    scores = jax.nn.softmax(router_logits, axis=-1)
    topk_weights, topk_indices = lax.top_k(scores, k=4)
    topk_weights = topk_weights / topk_weights.sum(axis=-1, keepdims=True)

    args = dict(
        hidden_states=inputs.astype(jnp.bfloat16),
        topk_weights=topk_weights.astype(jnp.float32),
        topk_indices=topk_indices.astype(jnp.int32),
    )
    if quantized:
      args["w1"], args["w1_scale"] = _quantize_per_channel(w1)
      args["w2"], args["w2_scale"] = _quantize_per_channel(w2)
    else:
      args["w1"], args["w2"] = (
          w1.astype(jnp.bfloat16),
          w2.astype(jnp.bfloat16),
      )

    shard_act = NamedSharding(mesh, P(_AXIS))
    shard_w = NamedSharding(mesh, P(_AXIS, None, None))
    shard_scale = NamedSharding(mesh, P(_AXIS, None, None, None))
    sharded = {}
    for key, val in args.items():
      if key in ("hidden_states", "topk_weights", "topk_indices"):
        sharded[key] = jax.device_put(val, shard_act)
      elif key in ("w1", "w2"):
        sharded[key] = jax.device_put(val, shard_w)
      elif key in ("w1_scale", "w2_scale"):
        sharded[key] = jax.device_put(val, shard_scale)
      else:
        sharded[key] = val
    return sharded

  @parameterized.product(
      ep=(1, _EP),
      quantized=(False, True),
      remote_scatter=(False, True),
      use_sp=(True, False),
  )
  def test_matches_reference(self, ep, quantized, remote_scatter, use_sp):
    if ep == 1 and remote_scatter:
      self.skipTest("remote_scatter requires ep > 1.")
    w_dtypes = (jnp.dtype(_FP8),) if quantized else ()
    _skip_unless_supported(self, min_devices=ep, w_dtypes=w_dtypes)
    mesh = Mesh(np.asarray(jax.devices()[:ep]), axis_names=(_AXIS,))
    args = self._inputs(
        mesh=mesh,
        tokens=256,
        hidden=512,
        inter=256,
        experts=64,
        quantized=quantized,
    )
    if not use_sp:
      shard_repl = NamedSharding(mesh, P(None))
      for key in ("hidden_states", "topk_weights", "topk_indices"):
        args[key] = jax.device_put(args[key], shard_repl)
    config = pallas_mosaic_tpu.Config(remote_scatter=remote_scatter)
    moe_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(config=config)
    out = moe_op(
        **args,
        activation="silu",
        mesh=mesh,
        ep_axis=_AXIS,
        use_sp=use_sp,
    )
    ref = reference.routing_moe_reference(
        **args,
        activation="silu",
    )

    self.assertEqual(out.shape, ref.shape)
    self._assert_rel_l2_close(out, ref, 0.06 if quantized else 0.02)

  def test_bias_matches_reference(self):
    mesh = self._make_mesh(1)
    args = self._inputs(
        mesh=mesh,
        tokens=64,
        hidden=256,
        inter=256,
        experts=16,
        quantized=False,
    )
    k_b1, k_b2 = jax.random.split(jax.random.PRNGKey(99), 2)
    w1_bias = jax.random.normal(k_b1, (16, 1, 512), jnp.bfloat16) / 10
    w2_bias = jax.random.normal(k_b2, (16, 1, 256), jnp.bfloat16) / 10
    out = api.routing_moe(
        **args,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        mesh=mesh,
        ep_axis=_AXIS,
        use_sp=True,
        implementation="mosaic_tpu",
    )
    ref = reference.routing_moe_reference(
        **args,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    )
    self._assert_rel_l2_close(out, ref, 0.02)

  def test_fp8_dispatch(self):
    mesh = self._make_mesh(1)
    args = self._inputs(
        mesh=mesh,
        tokens=128,
        hidden=512,
        inter=256,
        experts=16,
        quantized=True,
    )
    ref = reference.routing_moe_reference(**args, activation="silu")
    out_mosaic = api.routing_moe(
        **args,
        mesh=mesh,
        ep_axis=_AXIS,
        use_sp=True,
        implementation="mosaic_tpu",
    )
    out_default = api.routing_moe(
        **args,
        mesh=mesh,
        ep_axis=_AXIS,
        use_sp=True,
        implementation=None,
    )
    np_mosaic = _to_numpy(out_mosaic, dtype=np.float32)
    np_default = _to_numpy(out_default, dtype=np.float32)
    if np_mosaic is not None and np_default is not None:
      np.testing.assert_allclose(
          np_mosaic,
          np_default,
          rtol=1e-4,
          atol=1e-4,
      )
    self._assert_rel_l2_close(out_default, ref, 0.06)

  @parameterized.parameters(False, True)
  def test_ep_shard_idx_matches_reference(self, remote_scatter: bool):
    ep = 4
    mesh = self._make_mesh(ep)
    args = self._inputs(
        mesh=mesh,
        tokens=128,
        hidden=512,
        inter=256,
        experts=32,
        quantized=False,
    )
    shard_w = NamedSharding(mesh, P(_AXIS, None, None))
    moe_args = dict(args)
    # Reversing shard indices alongside weight blocks (valid under use_sp=True,
    # where topk_weights is already sharded per device) proves ep_shard_idx
    # drives group_offset instead of falling back to lax.axis_index.
    shard_order = jnp.arange(ep - 1, -1, -1, dtype=jnp.int32)
    for key in ("w1", "w2"):
      w = args[key]
      reordered = w.reshape(ep, -1, *w.shape[1:])[shard_order].reshape(w.shape)
      moe_args[key] = jax.device_put(reordered, shard_w)
    ep_shard_idx = jax.device_put(shard_order, NamedSharding(mesh, P(_AXIS)))
    moe_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(
        config=pallas_mosaic_tpu.Config(remote_scatter=remote_scatter)
    )
    out = moe_op(
        **moe_args,
        activation="silu",
        mesh=mesh,
        ep_axis=_AXIS,
        use_sp=True,
        ep_shard_idx=ep_shard_idx,
    )
    ref = reference.routing_moe_reference(
        **args,
        activation="silu",
    )
    self.assertEqual(out.shape, ref.shape)
    self._assert_rel_l2_close(out, ref, 0.02)

  def test_config_plan_overrides_match_reference(self):
    mesh = self._make_mesh(1)
    args = self._inputs(
        mesh=mesh,
        tokens=128,
        hidden=512,
        inter=256,
        experts=16,
        quantized=False,
    )
    config = pallas_mosaic_tpu.Config(
        gather_dtype=jnp.bfloat16,
        scatter_dtype=jnp.bfloat16,
        fuse_up_and_down=False,
        live_group_walk=True,
    )
    moe_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(config=config)
    out = moe_op(
        **args,
        activation="silu",
        mesh=mesh,
        ep_axis=_AXIS,
        use_sp=True,
    )
    ref = reference.routing_moe_reference(**args, activation="silu")
    self._assert_rel_l2_close(out, ref, 0.02)

  @parameterized.parameters((2, 2), (4, 2))
  def test_2d_mesh_ep_tp(self, ep_size, tp_size):
    num_devices = ep_size * tp_size
    _skip_unless_supported(self, min_devices=num_devices)
    self.assertGreaterEqual(jax.device_count(), num_devices)
    devices_2d = np.asarray(jax.devices()[:num_devices]).reshape(
        ep_size, tp_size
    )
    mesh_2d = Mesh(devices_2d, axis_names=("ep", "tp"))
    # Global inter=512 with tp=2 gives local inter=256 (kernel requires % 256).
    tokens, hidden, inter, experts = 256, 512, 512, 64

    k_x, k_w1, k_w2, k_logits = jax.random.split(jax.random.PRNGKey(42), 4)
    inputs = jax.random.normal(k_x, (tokens, hidden), jnp.float32) / 10
    w1 = jax.random.normal(k_w1, (experts, hidden, 2 * inter), jnp.float32) / 10
    w2 = jax.random.normal(k_w2, (experts, inter, hidden), jnp.float32) / 10
    router_logits = jax.random.normal(k_logits, (tokens, experts), jnp.float32)

    scores = jax.nn.softmax(router_logits, axis=-1)
    topk_weights, topk_indices = lax.top_k(scores, k=4)
    topk_weights = topk_weights / topk_weights.sum(axis=-1, keepdims=True)

    w1_interleaved = _interleave_gate_up(w1.astype(jnp.bfloat16), tp_size)
    args = dict(
        hidden_states=jax.device_put(
            inputs.astype(jnp.bfloat16),
            NamedSharding(mesh_2d, P(("ep", "tp"))),
        ),
        topk_weights=jax.device_put(
            topk_weights.astype(jnp.float32),
            NamedSharding(mesh_2d, P(("ep", "tp"))),
        ),
        topk_indices=jax.device_put(
            topk_indices.astype(jnp.int32),
            NamedSharding(mesh_2d, P(("ep", "tp"))),
        ),
        w1=jax.device_put(
            w1_interleaved,
            NamedSharding(mesh_2d, P("ep", None, "tp")),
        ),
        w2=jax.device_put(
            w2.astype(jnp.bfloat16),
            NamedSharding(mesh_2d, P("ep", "tp", None)),
        ),
    )

    config = pallas_mosaic_tpu.Config(remote_scatter=False)
    moe_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(config=config)
    lowered = jax.jit(
        lambda kwargs: moe_op(
            **kwargs,
            mesh=mesh_2d,
            activation="silu",
            ep_axis="ep",
            tp_axis="tp",
            use_sp=True,
        )
    ).lower(args)
    self.assertIn("tpu_custom_call", lowered.as_text())

    out = api.routing_moe(
        **args,
        mesh=mesh_2d,
        activation="silu",
        ep_axis="ep",
        tp_axis="tp",
        use_sp=True,
        implementation="mosaic_tpu",
    )
    with self.assertRaises(NotImplementedError):
      api.routing_moe(
          **args,
          mesh=mesh_2d,
          activation="silu",
          ep_axis="ep",
          tp_axis="tp",
          use_sp=True,
          implementation="xla",
      )

    w1_ref = _deinterleave_gate_up(w1_interleaved, tp_size)
    ref = reference.routing_moe_reference(
        hidden_states=inputs.astype(jnp.bfloat16),
        topk_weights=topk_weights.astype(jnp.float32),
        topk_indices=topk_indices.astype(jnp.int32),
        w1=w1_ref,
        w2=w2.astype(jnp.bfloat16),
        activation="silu",
    )

    self.assertEqual(out.shape, ref.shape)
    self._assert_rel_l2_close(out, ref, 0.02)

  @parameterized.named_parameters(
      ("qwen3_5_397b_decode_32", "qwen3.5_397b", "decode_32"),
      ("qwen3_8_flash_next_decode_8", "qwen3.8_flash_next", "decode_8"),
      ("glm_5_3_decode_8", "glm_5_3", "decode_8"),
      ("dsv4_1_flash_decode_8", "dsv4.1_flash", "decode_8"),
  )
  def test_arg_spec_matches_reference(self, project: str, spec_name: str):
    spec = next(
        s
        for s in arg_specs.ARG_SPECS
        if s.project == project and s.name == spec_name
    )
    spec_args = dict(spec.args)
    abstract_mesh = spec_args["mesh"]
    ep = abstract_mesh.size
    w_dtypes = tuple(jnp.dtype(spec_args[key].dtype) for key in ("w1", "w2"))
    has_sub_bf16 = any(dt.itemsize == 1 for dt in w_dtypes)
    has_fp4 = any(dt == jnp.dtype(jnp.float4_e2m1fn) for dt in w_dtypes)
    _skip_unless_supported(self, min_devices=ep, w_dtypes=w_dtypes)

    concrete_mesh = Mesh(
        np.asarray(jax.devices()[:ep]),
        axis_names=abstract_mesh.axis_names,
    )
    concrete_args = jax.tree.map(
        lambda leaf: _concretize_spec_leaf(leaf, concrete_mesh),
        spec_args,
        is_leaf=lambda x: isinstance(
            x,
            (
                jax.sharding.AbstractMesh,
                jax.ShapeDtypeStruct,
                numerics.ArrayInitializer,
            ),
        ),
    )
    concrete_args = numerics.random_initialize(concrete_args)

    out = api.routing_moe(**concrete_args, implementation="mosaic_tpu")
    ref = reference.routing_moe_reference(**concrete_args)

    self.assertEqual(out.shape, ref.shape)
    tol = 0.15 if has_fp4 else (0.06 if has_sub_bf16 else 0.02)
    self._assert_rel_l2_close(out, ref, tol)


class HostTest(parameterized.TestCase):
  """Host-only tests for the routing MoE op."""

  def test_rejects_missing_mesh(self):
    tokens, hidden, inter, experts = 8, 16, 8, 4
    moe_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(
        bypass_device_check=True
    )
    with self.assertRaisesRegex(NotImplementedError, "mesh"):
      moe_op(
          hidden_states=jnp.zeros((tokens, hidden), jnp.bfloat16),
          topk_weights=jnp.zeros((tokens, 2), jnp.float32),
          topk_indices=jnp.zeros((tokens, 2), jnp.int32),
          w1=jnp.zeros((experts, hidden, 2 * inter), jnp.bfloat16),
          w2=jnp.zeros((experts, inter, hidden), jnp.bfloat16),
      )

  @parameterized.named_parameters(
      ("none", None),
      ("empty_tuple", ()),
  )
  def test_rejects_ep_shard_idx_without_ep_axis(self, ep_axis):
    tokens, hidden, inter, experts = 8, 16, 8, 4
    moe_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(
        bypass_device_check=True
    )
    mesh = Mesh(np.asarray(jax.devices()[:1]), axis_names=(_AXIS,))
    with self.assertRaisesRegex(ValueError, "ep_shard_idx requires ep_axis"):
      moe_op(
          hidden_states=jnp.zeros((tokens, hidden), jnp.bfloat16),
          topk_weights=jnp.zeros((tokens, 2), jnp.float32),
          topk_indices=jnp.zeros((tokens, 2), jnp.int32),
          w1=jnp.zeros((experts, hidden, 2 * inter), jnp.bfloat16),
          w2=jnp.zeros((experts, inter, hidden), jnp.bfloat16),
          mesh=mesh,
          ep_axis=ep_axis,
          ep_shard_idx=jnp.zeros((1,), jnp.int32),
      )

  def test_not_supported_off_tpu(self):
    device = jax.devices()[0]
    if device.platform == "tpu":
      self.skipTest("Checks non-TPU devices.")
    self.assertFalse(
        pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe().supported_on(device)
    )

  def test_config_json_roundtrip_and_plan_mapping(self):
    cfg = pallas_mosaic_tpu.Config(
        remote_scatter=True,
        gather_dtype=jnp.float8_e4m3fn,
        scatter_dtype="bfloat16",
        quant_gather_min_global_tokens=0,
        tile_m=64,
        tile_k=256,
        tile_k2=128,
        tile_n=256,
        bucket_base=32,
        num_xo_buffers=3,
        num_w_buffers=2,
        num_stash_buffers=2,
        acc_dtype=jnp.float32,
        matmul_dtype="float8_e4m3fn",
        w2_matmul_dtype=jnp.bfloat16,
        x_quant_block_size=256,
        stash_dtype="bfloat16",
        fuse_up_and_down=False,
        vmem_limit_bytes=16 * 1024 * 1024,
        live_group_walk=True,
        smem_indices=False,
        weight_lookahead=True,
        prefetched_x=False,
        vmem_usage_fraction=0.8,
        max_num_w_buffers=4,
        max_num_xo_buffers=8,
        max_tile_m=128,
        max_num_buckets=2,
        dma_floor_divisor=16,
    )
    adapter = pydantic.TypeAdapter(pallas_mosaic_tpu.Config)
    roundtripped = adapter.validate_json(adapter.dump_json(cfg))
    self.assertEqual(roundtripped, cfg)
    self.assertEqual(hash(roundtripped), hash(cfg))
    self.assertEqual(
        pallas_mosaic_tpu.Config(matmul_dtype=jnp.float8_e4m3fn),
        pallas_mosaic_tpu.Config(matmul_dtype="float8_e4m3fn"),
    )

    plan = pallas_mosaic_tpu._build_moe_plan(cfg)
    self.assertEqual(
        plan,
        moe_plan_lib.RoutingMoEPlan(
            remote_scatter=True,
            gather_format=out_format.ActivationFormat(
                dtype=jnp.dtype(jnp.float8_e4m3fn),
                quant=out_format.auto_quant,
            ),
            scatter_format=out_format.ActivationFormat(
                dtype=jnp.dtype(jnp.bfloat16),
                quant=None,
            ),
            quant_gather_min_global_tokens=0,
            gmm_plan=gmm_plan_lib.RoutingGmmPlan(
                tile_m=64,
                tile_k=256,
                tile_k2=128,
                tile_n=256,
                bucket_base=32,
                num_xo_buffers=3,
                num_w_buffers=2,
                num_stash_buffers=2,
                acc_dtype="float32",
                matmul_dtype="float8_e4m3fn",
                w2_matmul_dtype="bfloat16",
                x_quant_block_size=256,
                stash_dtype="bfloat16",
                fuse_up_and_down=False,
                vmem_limit_bytes=16 * 1024 * 1024,
                live_group_walk=True,
                smem_indices=False,
                weight_lookahead=True,
                prefetched_x=False,
                vmem_usage_fraction=0.8,
                max_num_w_buffers=4,
                max_num_xo_buffers=8,
                max_tile_m=128,
                max_num_buckets=2,
                dma_floor_divisor=16,
            ),
        ),
    )

    config_fields = {
        f.name for f in dataclasses.fields(pallas_mosaic_tpu.Config)
    }
    gmm_fields = {
        f.name for f in dataclasses.fields(gmm_plan_lib.RoutingGmmPlan)
    }
    self.assertContainsSubset(gmm_fields, config_fields)

    default_plan = pallas_mosaic_tpu._build_moe_plan(pallas_mosaic_tpu.Config())
    self.assertIsNone(default_plan.gather_format)
    self.assertIsNone(default_plan.scatter_format)

    with self.assertRaisesRegex(pydantic.ValidationError, "Invalid dtype"):
      pallas_mosaic_tpu.Config(matmul_dtype="not_a_dtype")
    with self.assertRaisesRegex(
        pydantic.ValidationError, "quant_gather_min_global_tokens"
    ):
      pallas_mosaic_tpu.Config(quant_gather_min_global_tokens=-1)
    with self.assertRaisesRegex(pydantic.ValidationError, "tile_k2"):
      pallas_mosaic_tpu.Config(tile_k2=0)
    with self.assertRaisesRegex(
        pydantic.ValidationError, "vmem_usage_fraction"
    ):
      pallas_mosaic_tpu.Config(vmem_usage_fraction=0.0)
    with self.assertRaisesRegex(
        pydantic.ValidationError, "vmem_usage_fraction"
    ):
      pallas_mosaic_tpu.Config(vmem_usage_fraction=1.5)

  def test_get_partition_specs(self):
    mesh_1d = jax.sharding.AbstractMesh((4,), ("ep",))
    specs_ep = pallas_mosaic_tpu.get_partition_specs(
        mesh=mesh_1d,
        ep_axis="ep",
        use_sp=True,
        reduce_output=True,
        scale_ndim=4,
    )
    self.assertEqual(specs_ep.hidden_states, P(("ep",)))
    self.assertEqual(specs_ep.topk_weights, P(("ep",)))
    self.assertEqual(specs_ep.topk_indices, P(("ep",)))
    self.assertEqual(specs_ep.w1, P("ep", None, None))
    self.assertEqual(specs_ep.w2, P("ep", None, None))
    self.assertEqual(specs_ep.w1_scale, P("ep", None, None, None))
    self.assertEqual(specs_ep.w2_scale, P("ep", None, None, None))
    self.assertEqual(specs_ep.w1_bias, P("ep", None, None))
    self.assertEqual(specs_ep.w2_bias, P("ep", None, None))
    self.assertEqual(specs_ep.ep_shard_idx, P("ep"))
    self.assertEqual(specs_ep.output, P(("ep",)))
    self.assertEqual(
        specs_ep.input_specs,
        (
            P(("ep",)),
            P(("ep",)),
            P(("ep",)),
            P("ep", None, None),
            P("ep", None, None),
            P("ep", None, None, None),
            P("ep", None, None, None),
            P("ep", None, None),
            P("ep", None, None),
            P("ep"),
        ),
    )
    self.assertEqual(specs_ep.output_specs, (P(("ep",)),))

    mesh_2d = jax.sharding.AbstractMesh((2, 2), ("ep", "tp"))
    specs_4d_tp = pallas_mosaic_tpu.get_partition_specs(
        mesh=mesh_2d,
        ep_axis="ep",
        tp_axis="tp",
        use_sp=False,
        reduce_output=False,
        scale_ndim=4,
    )
    self.assertEqual(specs_4d_tp.hidden_states, P(None))
    self.assertEqual(specs_4d_tp.w1, P("ep", None, "tp"))
    self.assertEqual(specs_4d_tp.w2, P("ep", "tp", None))
    self.assertEqual(specs_4d_tp.w1_scale, P("ep", None, None, "tp"))
    self.assertEqual(specs_4d_tp.w2_scale, P("ep", "tp", None, None))
    self.assertEqual(specs_4d_tp.w1_bias, P("ep", None, "tp"))
    self.assertEqual(specs_4d_tp.w2_bias, P("ep", None, None))
    self.assertEqual(specs_4d_tp.output, P(("ep", "tp")))

    specs_unquant = pallas_mosaic_tpu.get_partition_specs(
        mesh=mesh_2d, ep_axis="ep", tp_axis="tp", scale_ndim=None
    )
    self.assertEqual(specs_unquant.w1_scale, P("ep", None, None, "tp"))
    self.assertEqual(specs_unquant.w2_scale, P("ep", None, None, None))

    specs_4d_per_channel = pallas_mosaic_tpu.get_partition_specs(
        mesh=mesh_2d,
        ep_axis="ep",
        tp_axis="tp",
        scale_ndim=4,
        w2_scale_per_channel=True,
    )
    self.assertEqual(specs_4d_per_channel.w2_scale, P("ep", None, None, None))

    specs_3d = pallas_mosaic_tpu.get_partition_specs(
        mesh=mesh_2d,
        ep_axis="ep",
        tp_axis="tp",
        scale_ndim=3,
    )
    self.assertEqual(specs_3d.w1_scale, P("ep", None, "tp"))
    self.assertEqual(specs_3d.w2_scale, P("ep", "tp", None))

    with self.assertRaisesRegex(ValueError, "scale_ndim"):
      pallas_mosaic_tpu.get_partition_specs(mesh=mesh_1d, scale_ndim=2)
    with self.assertRaisesRegex(ValueError, "w2_scale_per_channel"):
      pallas_mosaic_tpu.get_partition_specs(
          mesh=mesh_1d, scale_ndim=3, w2_scale_per_channel=True
      )
    with self.assertRaisesRegex(ValueError, "w2_scale_per_channel"):
      pallas_mosaic_tpu.get_partition_specs(
          mesh=mesh_1d, scale_ndim=None, w2_scale_per_channel=True
      )

  def test_eval_shape_accepts_abstract_mesh(self):
    tpu7x = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    mesh = jax.sharding.AbstractMesh((4,), ("ep",), abstract_device=tpu7x)
    specs = pallas_mosaic_tpu.get_partition_specs(
        mesh=mesh, ep_axis="ep", use_sp=True
    )
    moe_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(
        bypass_device_check=True
    )
    out = jax.eval_shape(
        lambda x, tw, ti, w1, w2: moe_op(
            hidden_states=x,
            topk_weights=tw,
            topk_indices=ti,
            w1=w1,
            w2=w2,
            mesh=mesh,
            ep_axis="ep",
            use_sp=True,
        ),
        jax.ShapeDtypeStruct(
            (256, 512),
            jnp.bfloat16,
            sharding=NamedSharding(mesh, specs.hidden_states),
        ),
        jax.ShapeDtypeStruct(
            (256, 4),
            jnp.float32,
            sharding=NamedSharding(mesh, specs.topk_weights),
        ),
        jax.ShapeDtypeStruct(
            (256, 4),
            jnp.int32,
            sharding=NamedSharding(mesh, specs.topk_indices),
        ),
        jax.ShapeDtypeStruct(
            (64, 512, 512),
            jnp.bfloat16,
            sharding=NamedSharding(mesh, specs.w1),
        ),
        jax.ShapeDtypeStruct(
            (64, 256, 512),
            jnp.bfloat16,
            sharding=NamedSharding(mesh, specs.w2),
        ),
    )
    self.assertEqual(out.shape, (256, 512))
    self.assertEqual(out.dtype, jnp.bfloat16)


class AutotuningConfigsTest(absltest.TestCase):
  """Tests for autotuning config binding."""

  def test_all_specs_bind_and_produce_autotuning_configs(self):
    mosaic_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe()
    self.assertNotEmpty(arg_specs.ARG_SPECS)
    projects = {spec.project for spec in arg_specs.ARG_SPECS}
    self.assertContainsSubset(
        {"qwen3.8_max", "qwen3.8_flash_next", "glm_5_3", "dsv4.1_flash"},
        projects,
    )
    qwen_flash_spec = next(
        spec
        for spec in arg_specs.ARG_SPECS
        if spec.project == "qwen3.8_flash_next" and spec.name == "decode_8"
    )
    self.assertEqual(qwen_flash_spec.args["w1"].shape, (512, 2560, 1280))
    self.assertEqual(qwen_flash_spec.args["w2"].shape, (512, 640, 2560))
    glm_spec = next(
        spec
        for spec in arg_specs.ARG_SPECS
        if spec.project == "glm_5_3" and spec.name == "decode_8"
    )
    self.assertEqual(glm_spec.args["w1_scale"].shape, (256, 12, 1, 4096))
    self.assertEqual(glm_spec.args["w2_scale"].shape, (256, 4, 1, 6144))
    dsv4_1_spec = next(
        spec
        for spec in arg_specs.ARG_SPECS
        if spec.project == "dsv4.1_flash" and spec.name == "decode_8"
    )
    self.assertEqual(dsv4_1_spec.args["w1"].dtype, jnp.float4_e2m1fn)
    self.assertEqual(dsv4_1_spec.args["w1_scale"].shape, (384, 20, 1, 4608))
    self.assertEqual(dsv4_1_spec.args["w2_scale"].shape, (384, 9, 1, 5120))
    self.assertEqual(dsv4_1_spec.args["activation"], "silu_and_mul_with_clamp")
    for spec in arg_specs.ARG_SPECS:
      with self.subTest(spec.full_name):
        bound = mosaic_op.bind(**spec.args)
        configs = mosaic_op._get_autotuning_configs(bound)
        self.assertNotEmpty(configs)
        self.assertLessEqual(len(configs), 32)
        self.assertEqual(
            {config.remote_scatter for config in configs}, {False, True}
        )

  def test_autotuning_configs_filter_remote_scatter(self):
    mosaic_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe()
    tokens, hidden, inter, experts = 8, 16, 8, 4
    hidden_states = jnp.zeros((tokens, hidden), jnp.bfloat16)
    topk_weights = jnp.zeros((tokens, 2), jnp.float32)
    topk_indices = jnp.zeros((tokens, 2), jnp.int32)
    w1 = jnp.zeros((experts, hidden, 2 * inter), jnp.bfloat16)
    w2 = jnp.zeros((experts, inter, hidden), jnp.bfloat16)

    cases = (
        (
            "missing_ep_axis",
            mosaic_op.bind(
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_indices=topk_indices,
                w1=w1,
                w2=w2,
                ep_axis=None,
                tp_axis=None,
                reduce_output=True,
            ),
        ),
        (
            "with_tp_axis",
            mosaic_op.bind(
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_indices=topk_indices,
                w1=w1,
                w2=w2,
                ep_axis="ep",
                tp_axis="tp",
                reduce_output=True,
            ),
        ),
        (
            "reduce_output_false",
            mosaic_op.bind(
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_indices=topk_indices,
                w1=w1,
                w2=w2,
                ep_axis="ep",
                tp_axis=None,
                reduce_output=False,
            ),
        ),
    )

    for case_name, bound in cases:
      with self.subTest(case_name):
        configs = mosaic_op._get_autotuning_configs(bound)
        self.assertNotEmpty(configs)
        self.assertEqual({config.remote_scatter for config in configs}, {False})

    bound_allowed = mosaic_op.bind(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_indices=topk_indices,
        w1=w1,
        w2=w2,
        ep_axis="ep",
        tp_axis=None,
        reduce_output=True,
    )
    allowed_configs = mosaic_op._get_autotuning_configs(bound_allowed)
    self.assertEqual(
        {config.remote_scatter for config in allowed_configs}, {False, True}
    )


if __name__ == "__main__":
  absltest.main()
