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
"""Tests for Pallas Mosaic TPU Routing MoE PyTorch builder."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from tokamax._src.ops.experimental.routing_moe.adaptor import pallas_mosaic_tpu as jax_pallas_mosaic_tpu
from tokamax.experimental.torch_tpu.ops import torch_test_utils
from tokamax.experimental.torch_tpu.ops.routing_moe import torch_base
from tokamax.experimental.torch_tpu.ops.routing_moe import torch_pallas_mosaic_tpu
import torch
import torch_tpu  # pylint: disable=unused-import


@dataclasses.dataclass(frozen=True)
class _MockDevice:
  id: int
  device_kind: str
  platform: str = "tpu"
  num_cores: int = 1


def _quantize_fp8_per_channel(
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  amax = weights.abs().amax(dim=1).clamp(min=1e-6)
  fp8_max = torch.finfo(torch.float8_e4m3fn).max
  scale = (amax / fp8_max).to(torch.float32)
  quantized = (weights / scale[:, None, :]).to(torch.float8_e4m3fn)
  return quantized, scale[:, None, None, :]


def _make_inputs(
    *,
    device: str = "tpu",
    tokens: int = 128,
    hidden: int = 512,
    inter: int = 256,
    experts: int = 16,
    topk: int = 4,
    quantized: bool = False,
    with_bias: bool = False,
):
  torch.manual_seed(42)
  x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) / 10
  w1_f32 = (
      torch.randn(
          (experts, hidden, 2 * inter), dtype=torch.float32, device=device
      )
      / 10
  )
  w2_f32 = (
      torch.randn((experts, inter, hidden), dtype=torch.float32, device=device)
      / 10
  )
  logits = torch.randn((tokens, experts), dtype=torch.float32, device=device)
  scores = torch.softmax(logits, dim=-1)
  topk_weights, topk_indices = torch.topk(scores, k=topk, dim=-1)
  topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
  topk_indices = topk_indices.to(torch.int32)
  if quantized:
    w1, w1_scale = _quantize_fp8_per_channel(w1_f32)
    w2, w2_scale = _quantize_fp8_per_channel(w2_f32)
  else:
    w1, w2 = w1_f32.to(torch.bfloat16), w2_f32.to(torch.bfloat16)
    w1_scale = w2_scale = None
  w1_bias = w2_bias = None
  if with_bias:
    w1_bias = (
        torch.randn(
            (experts, 1, 2 * inter), dtype=torch.bfloat16, device=device
        )
        / 10
    )
    w2_bias = (
        torch.randn((experts, 1, hidden), dtype=torch.bfloat16, device=device)
        / 10
    )
  return (
      x,
      topk_weights,
      topk_indices,
      w1,
      w2,
      w1_scale,
      w2_scale,
      w1_bias,
      w2_bias,
  )


class PallasMosaicTpuRoutingMoeTest(parameterized.TestCase):

  def _single_device_mesh(self) -> Mesh:
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")
    return Mesh(np.asarray(jax.devices()[:1]), axis_names=("ep",))

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16",
          quantized=False,
          with_bias=False,
          ep_axis="ep",
          scalar_ep_shard_idx=False,
          reduce_output=True,
      ),
      dict(
          testcase_name="bf16_with_bias_scalar_idx",
          quantized=False,
          with_bias=True,
          ep_axis="ep",
          scalar_ep_shard_idx=True,
          reduce_output=True,
      ),
      dict(
          testcase_name="bf16_unsharded_ep_none",
          quantized=False,
          with_bias=False,
          ep_axis=None,
          scalar_ep_shard_idx=False,
          reduce_output=True,
      ),
      dict(
          testcase_name="bf16_unreduced",
          quantized=False,
          with_bias=False,
          ep_axis="ep",
          scalar_ep_shard_idx=False,
          reduce_output=False,
      ),
      dict(
          testcase_name="fp8_per_channel",
          quantized=True,
          with_bias=False,
          ep_axis="ep",
          scalar_ep_shard_idx=False,
          reduce_output=True,
      ),
      dict(
          testcase_name="bf16_no_sp",
          quantized=False,
          with_bias=False,
          ep_axis="ep",
          scalar_ep_shard_idx=False,
          reduce_output=True,
          use_sp=False,
      ),
      dict(
          testcase_name="bf16_ep_tp",
          quantized=False,
          with_bias=False,
          ep_axis="ep",
          scalar_ep_shard_idx=False,
          reduce_output=True,
          tp_axis="tp",
      ),
  )
  def test_pallas_matches_jax_op_and_reference(
      self,
      quantized: bool,
      with_bias: bool,
      ep_axis: str | None,
      scalar_ep_shard_idx: bool,
      reduce_output: bool,
      use_sp: bool = True,
      tp_axis: str | None = None,
  ):
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")
    devices = np.asarray(jax.devices()[:1])
    mesh = (
        Mesh(devices.reshape(1, 1), axis_names=("ep", "tp"))
        if tp_axis is not None
        else Mesh(devices, axis_names=("ep",))
    )
    x, tw, ti, w1, w2, w1_scale, w2_scale, w1_bias, w2_bias = _make_inputs(
        quantized=quantized, with_bias=with_bias
    )
    if ep_axis is None:
      ep_shard_idx = None
    elif scalar_ep_shard_idx:
      ep_shard_idx = torch.tensor(0, dtype=torch.int32, device="tpu")
    else:
      ep_shard_idx = torch.tensor([0], dtype=torch.int32, device="tpu")

    config = (
        None
        if reduce_output
        else torch_pallas_mosaic_tpu.Config(remote_scatter=False)
    )
    moe = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        activation="silu",
        use_sp=use_sp,
        reduce_output=reduce_output,
        scale_ndim=4 if quantized else None,
        config=config,
    )
    pallas_out = moe(
        hidden_states=x,
        topk_weights=tw,
        topk_indices=ti,
        w1=w1,
        w2=w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        ep_shard_idx=ep_shard_idx,
    )

    jax_dtype = jnp.float8_e4m3fn if quantized else jnp.bfloat16
    jax_out, _ = jax_pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(
        config=config
    )._fwd(
        hidden_states=torch_test_utils.torch_to_jax(x),
        topk_weights=torch_test_utils.torch_to_jax(tw),
        topk_indices=torch_test_utils.torch_to_jax(ti),
        w1=jnp.array(
            w1.detach().cpu().to(torch.float32).numpy(), dtype=jax_dtype
        ),
        w2=jnp.array(
            w2.detach().cpu().to(torch.float32).numpy(), dtype=jax_dtype
        ),
        w1_scale=(
            None
            if w1_scale is None
            else torch_test_utils.torch_to_jax(w1_scale)
        ),
        w2_scale=(
            None
            if w2_scale is None
            else torch_test_utils.torch_to_jax(w2_scale)
        ),
        w1_bias=(
            None if w1_bias is None else torch_test_utils.torch_to_jax(w1_bias)
        ),
        w2_bias=(
            None if w2_bias is None else torch_test_utils.torch_to_jax(w2_bias)
        ),
        mesh=mesh,
        activation="silu",
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        use_sp=use_sp,
        reduce_output=reduce_output,
        ep_shard_idx=(
            None if ep_axis is None else jnp.array([0], dtype=jnp.int32)
        ),
        config=config,
    )

    self.assertEqual(pallas_out.shape, jax_out.shape)
    jax_out_as_torch = torch_test_utils.jax_to_torch(jax_out, device="tpu")
    torch.testing.assert_close(
        pallas_out, jax_out_as_torch, atol=2e-2, rtol=2e-2
    )

    ref_out = torch_base.RoutingMoe(
        hidden_states=x,
        topk_weights=tw,
        topk_indices=ti,
        w1=w1,
        w2=w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        activation="silu",
    )
    np_out = pallas_out.detach().cpu().to(torch.float64).numpy()
    np_ref = ref_out.detach().cpu().to(torch.float64).numpy()
    rel_l2 = float(np.linalg.norm(np_out - np_ref) / np.linalg.norm(np_ref))
    self.assertLess(rel_l2, 0.06 if quantized else 0.02)

  def test_torch_compile_with_custom_config(self):
    mesh = self._single_device_mesh()
    x, tw, ti, w1, w2, _, _, _, _ = _make_inputs(quantized=False)
    ep_shard_idx = torch.tensor([0], dtype=torch.int32, device="tpu")
    config = torch_pallas_mosaic_tpu.Config(
        fuse_up_and_down=False,
        live_group_walk=True,
    )
    moe = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh,
        ep_axis="ep",
        use_sp=True,
        config=config,
    )

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_fn(x_t, tw_t, ti_t, w1_t, w2_t, shard_idx_t):
      return moe(
          hidden_states=x_t + 0.1,
          topk_weights=tw_t,
          topk_indices=ti_t,
          w1=w1_t,
          w2=w2_t,
          ep_shard_idx=shard_idx_t,
      )

    out_compiled = compiled_fn(x, tw, ti, w1, w2, ep_shard_idx)
    out_eager = moe(
        hidden_states=x + 0.1,
        topk_weights=tw,
        topk_indices=ti,
        w1=w1,
        w2=w2,
        ep_shard_idx=ep_shard_idx,
    )
    torch.testing.assert_close(out_compiled, out_eager, rtol=1e-2, atol=1e-2)

  def test_input_validation(self):
    mesh = jax.sharding.AbstractMesh((2, 2), ("ep", "tp"))
    x = torch.ones((16, 64), dtype=torch.bfloat16)
    tw = torch.ones((16, 2), dtype=torch.float32)
    ti = torch.zeros((16, 2), dtype=torch.int32)
    w1 = torch.ones((4, 64, 64), dtype=torch.bfloat16)
    w2 = torch.ones((4, 32, 64), dtype=torch.bfloat16)
    idx_ok = torch.zeros((1,), dtype=torch.int32)
    idx_bad = torch.zeros((2,), dtype=torch.int32)
    s4_sub = torch.ones((4, 2, 1, 64), dtype=torch.float32)
    s4_pc = torch.ones((4, 1, 1, 64), dtype=torch.float32)
    s3 = torch.ones((4, 2, 64), dtype=torch.float32)

    moe_unquant = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh, ep_axis="ep", tp_axis="tp", use_sp=True
    )
    with self.assertRaisesRegex(ValueError, "ep_shard_idx is required"):
      moe_unquant(x, tw, ti, w1, w2)
    with self.assertRaisesRegex(ValueError, "local scalar or shape"):
      moe_unquant(x, tw, ti, w1, w2, ep_shard_idx=idx_bad)

    moe_no_ep = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh, ep_axis=None, tp_axis="tp"
    )
    with self.assertRaisesRegex(
        ValueError, "ep_shard_idx requires ep_axis to be set"
    ):
      moe_no_ep(x, tw, ti, w1, w2, ep_shard_idx=idx_ok)
    with self.assertRaisesRegex(ValueError, "scale_ndim=None"):
      moe_unquant(
          x,
          tw,
          ti,
          w1,
          w2,
          w1_scale=s4_sub,
          w2_scale=s4_sub,
          ep_shard_idx=idx_ok,
      )

    moe_4d_sub = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh, ep_axis="ep", tp_axis="tp", scale_ndim=4
    )
    with self.assertRaisesRegex(ValueError, "both w1_scale and w2_scale"):
      moe_4d_sub(x, tw, ti, w1, w2, ep_shard_idx=idx_ok)
    with self.assertRaisesRegex(ValueError, "Expected 4D"):
      moe_4d_sub(
          x, tw, ti, w1, w2, w1_scale=s3, w2_scale=s3, ep_shard_idx=idx_ok
      )
    # 1 local block per TP shard (`global num_blocks == tp_size`) is valid.
    torch_pallas_mosaic_tpu._validate_scales(
        s4_sub, s4_pc, scale_ndim=4, tp_axis="tp", w2_scale_per_channel=False
    )

    moe_4d_pc = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh,
        ep_axis="ep",
        tp_axis="tp",
        scale_ndim=4,
        w2_scale_per_channel=True,
    )
    with self.assertRaisesRegex(ValueError, "w2_scale_per_channel"):
      moe_4d_pc(
          x,
          tw,
          ti,
          w1,
          w2,
          w1_scale=s4_sub,
          w2_scale=s4_sub,
          ep_shard_idx=idx_ok,
      )

    moe_3d = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh, ep_axis="ep", tp_axis="tp", scale_ndim=3
    )
    with self.assertRaisesRegex(ValueError, "Expected 3D"):
      moe_3d(
          x,
          tw,
          ti,
          w1,
          w2,
          w1_scale=s4_sub,
          w2_scale=s4_sub,
          ep_shard_idx=idx_ok,
      )

  def test_build_routing_moe_caches_and_isolates_names(self):
    mesh = jax.sharding.AbstractMesh((2,), ("ep",))
    op_a1 = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh, ep_axis="ep", use_sp=True
    )
    op_a2 = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh,
        ep_axis="ep",
        use_sp=True,
        config=torch_pallas_mosaic_tpu.Config(),
    )
    op_b = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh,
        ep_axis="ep",
        use_sp=True,
        config=torch_pallas_mosaic_tpu.Config(fuse_up_and_down=False),
    )
    self.assertIs(op_a1, op_a2)
    self.assertNotEqual(op_a1.jax_op_name, op_b.jax_op_name)

  @parameterized.parameters(torch.float32, torch.bool)
  def test_rejects_non_integer_ep_shard_idx(self, dtype: torch.dtype):
    mesh = jax.sharding.AbstractMesh((2,), ("ep",))
    moe = torch_pallas_mosaic_tpu.build_routing_moe(mesh=mesh, ep_axis="ep")
    x = torch.ones((16, 64), dtype=torch.bfloat16)
    tw = torch.ones((16, 2), dtype=torch.float32)
    ti = torch.zeros((16, 2), dtype=torch.int32)
    w1 = torch.ones((4, 64, 64), dtype=torch.bfloat16)
    w2 = torch.ones((4, 32, 64), dtype=torch.bfloat16)
    bad_idx = torch.zeros((1,), dtype=dtype)
    with self.assertRaisesRegex(ValueError, "integer dtype"):
      moe(x, tw, ti, w1, w2, ep_shard_idx=bad_idx)

  def test_build_routing_moe_deduplicates_equal_meshes(self):
    mesh1 = jax.sharding.AbstractMesh((4,), ("ep",))
    op1 = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh1, ep_axis="ep", use_sp=True
    )
    torch_pallas_mosaic_tpu._build_routing_moe_cached.cache_clear()
    mesh2 = jax.sharding.AbstractMesh((4,), ("ep",))
    op2 = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh2, ep_axis="ep", use_sp=True
    )
    self.assertIs(op1, op2)

  def test_build_routing_moe_isolates_concrete_mesh_device_kinds(self):
    mesh_v5e = Mesh(
        np.asarray(
            [_MockDevice(id=i, device_kind="TPU v5 lite") for i in range(2)]
        ),
        axis_names=("ep",),
    )
    mesh_v6e = Mesh(
        np.asarray(
            [_MockDevice(id=i, device_kind="TPU v6 lite") for i in range(2)]
        ),
        axis_names=("ep",),
    )
    op_v5e = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh_v5e, ep_axis="ep", use_sp=True
    )
    op_v6e = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh_v6e, ep_axis="ep", use_sp=True
    )
    self.assertIsNot(op_v5e, op_v6e)
    self.assertNotEqual(op_v5e.jax_op_name, op_v6e.jax_op_name)

  @parameterized.named_parameters(
      dict(
          testcase_name="reduced",
          mesh_shape=(2,),
          mesh_axes=("ep",),
          tp_axis=None,
          use_sp=True,
          reduce_output=True,
          expected_mult=1,
      ),
      dict(
          testcase_name="unreduced_sp_ep",
          mesh_shape=(2,),
          mesh_axes=("ep",),
          tp_axis=None,
          use_sp=True,
          reduce_output=False,
          expected_mult=2,
      ),
      dict(
          testcase_name="unreduced_sp_ep_tp",
          mesh_shape=(2, 2),
          mesh_axes=("ep", "tp"),
          tp_axis="tp",
          use_sp=True,
          reduce_output=False,
          expected_mult=4,
      ),
      dict(
          testcase_name="unreduced_no_sp",
          mesh_shape=(2,),
          mesh_axes=("ep",),
          tp_axis=None,
          use_sp=False,
          reduce_output=False,
          expected_mult=1,
      ),
      dict(
          testcase_name="float32_input_returns_bf16",
          mesh_shape=(2,),
          mesh_axes=("ep",),
          tp_axis=None,
          use_sp=True,
          reduce_output=True,
          expected_mult=1,
          input_dtype=torch.float32,
      ),
  )
  def test_fake_impl_symbolic_shapes(
      self,
      mesh_shape: tuple[int, ...],
      mesh_axes: tuple[str, ...],
      tp_axis: str | None,
      use_sp: bool,
      reduce_output: bool,
      expected_mult: int,
      input_dtype: torch.dtype = torch.bfloat16,
  ):
    mesh = jax.sharding.AbstractMesh(mesh_shape, mesh_axes)
    moe = torch_pallas_mosaic_tpu.build_routing_moe(
        mesh=mesh,
        ep_axis="ep",
        tp_axis=tp_axis,
        use_sp=use_sp,
        reduce_output=reduce_output,
        config=torch_pallas_mosaic_tpu.Config(remote_scatter=False),
    )

    class _Module(torch.nn.Module):

      def forward(
          self,
          x: torch.Tensor,
          tw: torch.Tensor,
          ti: torch.Tensor,
          w1: torch.Tensor,
          w2: torch.Tensor,
          ep_shard_idx: torch.Tensor,
      ) -> torch.Tensor:
        return moe(
            hidden_states=x,
            topk_weights=tw,
            topk_indices=ti,
            w1=w1,
            w2=w2,
            ep_shard_idx=ep_shard_idx,
        )

    num_tokens = torch.export.Dim("num_tokens", min=1, max=1024)
    x = torch.ones((128, 512), dtype=input_dtype)
    tw = torch.ones((128, 4), dtype=torch.float32)
    ti = torch.zeros((128, 4), dtype=torch.int32)
    w1 = torch.ones((16, 512, 512), dtype=torch.bfloat16)
    w2 = torch.ones((16, 256, 512), dtype=torch.bfloat16)
    ep_shard_idx = torch.zeros((1,), dtype=torch.int32)
    exported = torch.export.export(
        _Module(),
        (x, tw, ti, w1, w2, ep_shard_idx),
        dynamic_shapes=(
            {0: num_tokens},
            {0: num_tokens},
            {0: num_tokens},
            None,
            None,
            None,
        ),
    )
    op_suffix = moe.jax_op_name.split("::", 1)[1]
    op_nodes = [
        node
        for node in exported.graph.nodes
        if node.op == "call_function" and op_suffix in str(node.target)
    ]
    self.assertLen(op_nodes, 1)
    x_placeholder = next(
        node for node in exported.graph.nodes if node.op == "placeholder"
    )
    in_sym_tokens = x_placeholder.meta["val"].shape[0]
    meta = op_nodes[0].meta["val"]
    self.assertIsInstance(meta.shape[0], torch.SymInt)
    self.assertEqual(str(meta.shape[0]), str(in_sym_tokens * expected_mult))
    self.assertEqual(meta.shape[1], 512)
    self.assertEqual(meta.dtype, torch.bfloat16)


if __name__ == "__main__":
  absltest.main()
