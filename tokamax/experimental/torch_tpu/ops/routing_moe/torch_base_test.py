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
"""Tests for Routing MoE base PyTorch TPU operator."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from tokamax._src.ops.experimental.routing_moe.adaptor import base as jax_base
from tokamax.experimental.torch_tpu.ops import torch_test_utils
from tokamax.experimental.torch_tpu.ops.routing_moe import torch_base
import torch
import torch_tpu  # pylint: disable=unused-import


def _make_inputs(
    *,
    device: str,
    tokens: int = 16,
    hidden: int = 64,
    inter: int = 32,
    experts: int = 4,
    topk: int = 2,
    with_bias: bool = False,
):
  torch.manual_seed(0)
  hidden_states = (
      torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) / 4
  )
  w1 = (
      torch.randn(
          (experts, hidden, 2 * inter), dtype=torch.bfloat16, device=device
      )
      / 4
  )
  w2 = (
      torch.randn((experts, inter, hidden), dtype=torch.bfloat16, device=device)
      / 4
  )
  logits = torch.randn((tokens, experts), dtype=torch.float32, device=device)
  scores = torch.softmax(logits, dim=-1)
  topk_weights, topk_indices = torch.topk(scores, k=topk, dim=-1)
  topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
  topk_indices = topk_indices.to(torch.int32)
  w1_bias = w2_bias = None
  if with_bias:
    w1_bias = (
        torch.randn(
            (experts, 1, 2 * inter), dtype=torch.bfloat16, device=device
        )
        / 4
    )
    w2_bias = (
        torch.randn((experts, 1, hidden), dtype=torch.bfloat16, device=device)
        / 4
    )
  return (
      hidden_states,
      topk_weights,
      topk_indices,
      w1,
      w2,
      w1_bias,
      w2_bias,
  )


class RoutingMoeBaseTest(parameterized.TestCase):

  @parameterized.product(
      activation=["silu", "gelu"],
      with_bias=[False, True],
  )
  def test_base_matches_reference(self, activation, with_bias):
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")
    device = "tpu"
    (
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_bias,
        w2_bias,
    ) = _make_inputs(device=device, with_bias=with_bias)
    ref_out, _ = jax_base.RoutingMoe()._fwd(
        hidden_states=torch_test_utils.torch_to_jax(hidden_states),
        topk_weights=torch_test_utils.torch_to_jax(topk_weights),
        topk_indices=torch_test_utils.torch_to_jax(topk_indices),
        w1=torch_test_utils.torch_to_jax(w1),
        w2=torch_test_utils.torch_to_jax(w2),
        w1_bias=(
            None if w1_bias is None else torch_test_utils.torch_to_jax(w1_bias)
        ),
        w2_bias=(
            None if w2_bias is None else torch_test_utils.torch_to_jax(w2_bias)
        ),
        activation=activation,
    )

    base_out = torch_base.RoutingMoe(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_indices=topk_indices,
        w1=w1,
        w2=w2,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        activation=activation,
    )

    self.assertEqual(ref_out.shape, base_out.shape)
    ref_as_torch = torch_test_utils.jax_to_torch(ref_out, device=device)
    torch.testing.assert_close(base_out, ref_as_torch, rtol=1e-2, atol=1e-2)

  def test_torch_compile(self):
    if jax.default_backend() != "tpu":
      self.skipTest("This op only works on TPU.")
    device = "tpu"
    hidden_states, topk_weights, topk_indices, w1, w2, _, _ = _make_inputs(
        device=device
    )

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_fn(x, tw, ti, w1_t, w2_t):
      return torch_base.RoutingMoe(
          hidden_states=x,
          topk_weights=tw,
          topk_indices=ti,
          w1=w1_t,
          w2=w2_t,
          activation="silu",
      )

    out_compiled = compiled_fn(
        hidden_states, topk_weights, topk_indices, w1, w2
    )
    out_eager = torch_base.RoutingMoe(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_indices=topk_indices,
        w1=w1,
        w2=w2,
        activation="silu",
    )
    torch.testing.assert_close(out_compiled, out_eager, rtol=1e-2, atol=1e-2)

  def test_fake_impl_symbolic_shapes(self):
    class _Module(torch.nn.Module):

      def forward(
          self,
          x: torch.Tensor,
          tw: torch.Tensor,
          ti: torch.Tensor,
          w1: torch.Tensor,
          w2: torch.Tensor,
      ) -> torch.Tensor:
        return torch_base.RoutingMoe(
            hidden_states=x,
            topk_weights=tw,
            topk_indices=ti,
            w1=w1,
            w2=w2,
        )

    num_tokens = torch.export.Dim("num_tokens", min=1, max=1024)
    x = torch.ones((16, 64), dtype=torch.bfloat16)
    tw = torch.ones((16, 2), dtype=torch.float32)
    ti = torch.zeros((16, 2), dtype=torch.int32)
    w1 = torch.ones((4, 64, 64), dtype=torch.bfloat16)
    w2 = torch.ones((4, 32, 64), dtype=torch.bfloat16)
    exported = torch.export.export(
        _Module(),
        (x, tw, ti, w1, w2),
        dynamic_shapes=(
            {0: num_tokens},
            {0: num_tokens},
            {0: num_tokens},
            None,
            None,
        ),
    )
    op_nodes = [
        node
        for node in exported.graph.nodes
        if node.op == "call_function"
        and torch_base.RoutingMoe.jax_op_name in str(node.target)
    ]
    self.assertLen(op_nodes, 1)
    meta = op_nodes[0].meta["val"]
    self.assertIsInstance(meta.shape[0], torch.SymInt)
    self.assertEqual(meta.shape[1], 64)


if __name__ == "__main__":
  absltest.main()
