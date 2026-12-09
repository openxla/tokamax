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
"""Tests for Pallas Mosaic TPU Fused MoE."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from tokamax._src.ops.experimental.fused_moe import kernel as jax_kernel
from tokamax._src.ops.experimental.fused_moe import pallas_mosaic_tpu as jax_pallas_mosaic_tpu
from tokamax.experimental.torch_tpu.ops import torch_utils
from tokamax.experimental.torch_tpu.ops.fused_moe import torch_base
from tokamax.experimental.torch_tpu.ops.fused_moe import torch_pallas_mosaic_tpu
import torch
import torch_tpu  # pylint: disable=unused-import


class PallasMosaicTpuFusedMoeTest(parameterized.TestCase):

  def _generate_inputs(
      self,
      tokens: int = 256,
      hidden: int = 512,
      inter: int = 256,
      experts: int = 32,
  ):
    device = "tpu"
    torch.manual_seed(42)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    w1 = torch.randn(
        (experts, hidden, 2 * inter), dtype=torch.bfloat16, device=device
    )
    w2 = torch.randn(
        (experts, inter, hidden), dtype=torch.bfloat16, device=device
    )
    gating = torch.randn((tokens, experts), dtype=torch.float32, device=device)
    return x, w1, w2, gating

  @parameterized.named_parameters(
      dict(
          testcase_name="renormalize_true",
          topk=4,
          renormalize=True,
      ),
      dict(
          testcase_name="renormalize_false",
          topk=4,
          renormalize=False,
      ),
  )
  def test_pallas_matches_jax_op_and_reference(self, topk, renormalize):
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")

    device = "tpu"
    x, w1, w2, gating = self._generate_inputs()

    jax_x = jnp.array(
        x.detach().cpu().to(torch.float32).numpy(), dtype=jnp.bfloat16
    )
    jax_w1 = jnp.array(
        w1.detach().cpu().to(torch.float32).numpy(), dtype=jnp.bfloat16
    )
    jax_w2 = jnp.array(
        w2.detach().cpu().to(torch.float32).numpy(), dtype=jnp.bfloat16
    )
    jax_gating = jnp.array(gating.detach().cpu().numpy(), dtype=jnp.float32)

    mesh = Mesh(np.asarray(jax.devices()[:1]), axis_names=(jax_kernel.AXIS,))
    op_jax_kernel = jax_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe()
    jax_out, _ = op_jax_kernel._fwd(
        x=jax_x,
        w1=jax_w1,
        w2=jax_w2,
        gating=jax_gating,
        topk=topk,
        renormalize=renormalize,
        act_fn="silu",
        mesh=mesh,
    )

    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe
    pallas_out = op_pallas(
        x=x,
        w1=w1,
        w2=w2,
        gating=gating,
        topk=topk,
        renormalize=renormalize,
        act_fn="silu",
    )

    self.assertEqual(pallas_out.shape, jax_out.shape)
    jax_out_as_torch = torch.as_tensor(
        np.asarray(jax_out, dtype=np.float32),
        device=device,
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(
        pallas_out, jax_out_as_torch, atol=1e-2, rtol=1e-2
    )

    base_out = torch_base.FusedMoe(
        x=x,
        w1=w1,
        w2=w2,
        gating=gating,
        topk=topk,
        renormalize=renormalize,
        act_fn="silu",
    )
    np_out = pallas_out.detach().cpu().to(torch.float64).numpy()
    np_ref = base_out.detach().cpu().to(torch.float64).numpy()
    rel_l2 = float(np.linalg.norm(np_out - np_ref) / np.linalg.norm(np_ref))
    self.assertLess(rel_l2, 0.01)

  def test_call_without_config_uses_heuristics_config(self):
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")

    x, w1, w2, gating = self._generate_inputs()
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe
    expected_config, _ = torch_utils.get_configs(
        op_pallas,
        x,
        w1,
        w2,
        gating,
        topk=4,
        renormalize=True,
        act_fn="silu",
        from_autotuning_cache=False,
    )

    out = op_pallas(
        x=x,
        w1=w1,
        w2=w2,
        gating=gating,
        topk=4,
        renormalize=True,
        act_fn="silu",
    )
    expected_out = op_pallas(
        x=x,
        w1=w1,
        w2=w2,
        gating=gating,
        topk=4,
        renormalize=True,
        act_fn="silu",
        config=expected_config,
    )
    torch.testing.assert_close(out, expected_out)

  def test_torch_compile_call_without_config_uses_heuristics_config(self):
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")

    x, w1, w2, gating = self._generate_inputs()
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe
    expected_config, _ = torch_utils.get_configs(
        op_pallas,
        x,
        w1,
        w2,
        gating,
        topk=4,
        renormalize=True,
        act_fn="silu",
        from_autotuning_cache=False,
    )

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_fn(x, w1, w2, gating):
      return op_pallas(
          x=x,
          w1=w1,
          w2=w2,
          gating=gating,
          topk=4,
          renormalize=True,
          act_fn="silu",
      )

    out = compiled_fn(x, w1, w2, gating)
    expected_out = op_pallas(
        x=x,
        w1=w1,
        w2=w2,
        gating=gating,
        topk=4,
        renormalize=True,
        act_fn="silu",
        config=expected_config,
    )
    torch.testing.assert_close(out, expected_out)

  def test_torch_compile_with_config(self):
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")

    x, w1, w2, gating = self._generate_inputs()
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe
    config = torch_pallas_mosaic_tpu.Config(
        capacity=128,
        block=128,
        ragged_stride=1280,
        sharded_plan=True,
    )

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_fn(x, w1, w2, gating):
      x = x + 1.0
      out = op_pallas(
          x=x,
          w1=w1,
          w2=w2,
          gating=gating,
          topk=4,
          renormalize=True,
          act_fn="silu",
          config=config,
      )
      return out + 2.0

    out_compiled = compiled_fn(x, w1, w2, gating)
    out_expected = (
        op_pallas(
            x=x + 1.0,
            w1=w1,
            w2=w2,
            gating=gating,
            topk=4,
            renormalize=True,
            act_fn="silu",
            config=config,
        )
        + 2.0
    )
    torch.testing.assert_close(out_compiled, out_expected)

  @parameterized.named_parameters(
      dict(testcase_name="sharded_plan", sharded_plan=True),
      dict(testcase_name="replicated_plan", sharded_plan=False),
  )
  def test_slab_scatter_sc_matches_default_config(self, sharded_plan):
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")

    x, w1, w2, gating = self._generate_inputs()
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe
    common = dict(capacity=128, block=128, ragged_stride=1280)
    scatter_config = torch_pallas_mosaic_tpu.Config(
        sharded_plan=sharded_plan, slab_scatter="scatter", **common
    )
    sc_config = torch_pallas_mosaic_tpu.Config(
        sharded_plan=sharded_plan, slab_scatter="sc", **common
    )
    kwargs = dict(
        x=x,
        w1=w1,
        w2=w2,
        gating=gating,
        topk=4,
        renormalize=True,
        act_fn="silu",
    )

    out_scatter = op_pallas(**kwargs, config=scatter_config)
    out_sc = op_pallas(**kwargs, config=sc_config)

    # The SparseCore path builds the same tables, so the output is
    # bit-identical, not merely close.
    torch.testing.assert_close(out_sc, out_scatter, atol=0, rtol=0)

  @parameterized.product(
      slab_scatter_case=((None, -1), ("scatter", 0), ("sc", 1)),
      combine_gather_case=((None, -1), (False, 0), (True, 1)),
  )
  def test_config_round_trips_through_int_tuple(
      self, slab_scatter_case, combine_gather_case
  ):
    slab_scatter, expected_scatter_code = slab_scatter_case
    sc_combine_gather, expected_combine_code = combine_gather_case
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe
    config = torch_pallas_mosaic_tpu.Config(
        capacity=256,
        block=64,
        ragged_stride=2560,
        rhs_qb=None,
        sharded_plan=True,
        slab_scatter=slab_scatter,
        sc_combine_gather=sc_combine_gather,
    )
    parts = op_pallas.deconstruct_config(config)
    assert parts is not None
    self.assertLen(parts, 7)
    self.assertTrue(all(isinstance(p, int) for p in parts))
    self.assertEqual(parts[5], expected_scatter_code)
    self.assertEqual(parts[6], expected_combine_code)
    self.assertEqual(op_pallas.reconstruct_config(parts), config)

  def test_five_and_six_field_tuple_compatibility(self):
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe
    parts5 = op_pallas.deconstruct_config((128, None, None, None, False))
    self.assertEqual(parts5, (128, -1, -1, -1, 0, -1, -1))
    self.assertEqual(
        op_pallas.reconstruct_config((128, -1, -1, -1, 0)),
        torch_pallas_mosaic_tpu.Config(
            capacity=128,
            block=None,
            ragged_stride=None,
            rhs_qb=None,
            sharded_plan=False,
            slab_scatter=None,
            sc_combine_gather=None,
        ),
    )
    parts6 = op_pallas.deconstruct_config((128, None, None, None, False, "sc"))
    self.assertEqual(parts6, (128, -1, -1, -1, 0, 1, -1))
    self.assertEqual(
        op_pallas.reconstruct_config((128, -1, -1, -1, 0, 1)),
        torch_pallas_mosaic_tpu.Config(
            capacity=128,
            block=None,
            ragged_stride=None,
            rhs_qb=None,
            sharded_plan=False,
            slab_scatter="sc",
            sc_combine_gather=None,
        ),
    )

  def test_deconstruct_config_rejects_unknown_slab_scatter(self):
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe
    with self.assertRaisesRegex(ValueError, "slab_scatter"):
      op_pallas.deconstruct_config(
          torch_pallas_mosaic_tpu.Config(slab_scatter="bogus")
      )

  def test_fake_impl_symbolic_shapes(self):
    op_pallas = torch_pallas_mosaic_tpu.PallasMosaicTpuFusedMoe

    class _Module(torch.nn.Module):

      def forward(
          self,
          x: torch.Tensor,
          w1: torch.Tensor,
          w2: torch.Tensor,
          gating: torch.Tensor,
      ) -> torch.Tensor:
        return op_pallas(x=x, w1=w1, w2=w2, gating=gating)

    num_tokens = torch.export.Dim("num_tokens", min=1, max=1024)
    x = torch.ones((256, 512), dtype=torch.bfloat16)
    w1 = torch.ones((32, 512, 512), dtype=torch.bfloat16)
    w2 = torch.ones((32, 256, 512), dtype=torch.bfloat16)
    gating = torch.ones((256, 32), dtype=torch.float32)
    exported = torch.export.export(
        _Module(),
        (x, w1, w2, gating),
        dynamic_shapes=({0: num_tokens}, None, None, {0: num_tokens}),
    )
    op_nodes = [
        node
        for node in exported.graph.nodes
        if node.op == "call_function"
        and op_pallas.jax_op_name in str(node.target)
    ]
    self.assertLen(op_nodes, 1)
    meta = op_nodes[0].meta["val"]
    self.assertIsInstance(meta.shape[0], torch.SymInt)
    self.assertEqual(meta.shape[1], 512)


if __name__ == "__main__":
  absltest.main()
