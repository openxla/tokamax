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
"""CPU-only AOT compilation tests for the Pallas Mosaic TPU routing MoE op."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from tokamax._src import config as config_lib
from tokamax._src.ops.experimental.routing_moe.adaptor import api
from tokamax._src.ops.experimental.routing_moe.adaptor import pallas_mosaic_tpu
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_hlo
from tokamax._src.ops.experimental.routing_moe.test.helper import helper_inputs

jax.config.parse_flags_with_absl()


def _lower_mosaic_op(
    inputs,
    *,
    config: pallas_mosaic_tpu.Config | None = None,
    ep_shard_idx: jax.ShapeDtypeStruct | None = None,
):
  """Lowers `PallasMosaicTpuRoutingMoe` over `make_ep_aot_inputs` output."""
  (
      mesh,
      ep_sharding,
      hidden_states,
      topk_weights,
      topk_indices,
      w1,
      w2,
      w1_scale,
      w2_scale,
  ) = inputs
  mosaic_op = pallas_mosaic_tpu.PallasMosaicTpuRoutingMoe(config=config)
  if ep_shard_idx is None:
    fn = jax.jit(
        lambda x, tw, ti, w1_arg, w2_arg, w1s, w2s: mosaic_op(
            hidden_states=x,
            topk_weights=tw,
            topk_indices=ti,
            w1=w1_arg,
            w2=w2_arg,
            w1_scale=w1s,
            w2_scale=w2s,
            mesh=mesh,
            ep_axis="ep",
            use_sp=True,
        ),
        out_shardings=ep_sharding,
    )
    args = (
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
    )
  else:
    fn = jax.jit(
        lambda x, tw, ti, w1_arg, w2_arg, w1s, w2s, shard_idx: mosaic_op(
            hidden_states=x,
            topk_weights=tw,
            topk_indices=ti,
            w1=w1_arg,
            w2=w2_arg,
            w1_scale=w1s,
            w2_scale=w2s,
            mesh=mesh,
            ep_axis="ep",
            use_sp=True,
            ep_shard_idx=shard_idx,
        ),
        out_shardings=ep_sharding,
    )
    args = (
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
        ep_shard_idx,
    )
  with config_lib.cross_compile(True):
    return fn.lower(*args)


class PallasMosaicTpuRoutingMoeAotUnitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    helper_hlo.skip_unless_supported(self)
    backend = jax.default_backend()
    if backend not in ("cpu", "tpu"):
      self.skipTest(
          f"TPU AOT compilation is not supported on {backend} backend."
      )

  @parameterized.parameters(
      jnp.float8_e4m3fn,
      jnp.float8_e4m3b11fnuz,
      jnp.float8_e5m2,
  )
  def test_mosaic_tpu_fp8_compiles_v6e_mesh_aot(self, w_dtype):
    inputs = helper_inputs.make_ep_aot_inputs(
        topology_name="v6e=2x2", local_num_tokens=128, w_dtype=w_dtype
    )
    compiled = _lower_mosaic_op(inputs).compile()
    hlo_text = compiled.as_text()
    self.assertIsNotNone(hlo_text)
    self.assertIn("tpu_custom_call", hlo_text)

  def test_mosaic_tpu_fp4_rejects_v6e_mesh_aot(self):
    inputs = helper_inputs.make_ep_aot_inputs(
        topology_name="v6e=2x2",
        local_num_tokens=128,
        w_dtype=jnp.float4_e2m1fn,
    )
    with self.assertRaisesRegex(NotImplementedError, "not supported"):
      _lower_mosaic_op(inputs)

  def test_api_falls_back_to_xla_on_unsupported_fp4_v6e_aot(self):
    (
        mesh,
        ep_sharding,
        hidden_states,
        topk_weights,
        topk_indices,
        w1,
        w2,
        w1_scale,
        w2_scale,
    ) = helper_inputs.make_ep_aot_inputs(
        topology_name="v6e=2x2",
        local_num_tokens=128,
        w_dtype=jnp.float4_e2m1fn,
    )
    fn = jax.jit(
        lambda x, tw, ti, w1_arg, w2_arg, w1s, w2s: api.routing_moe(
            hidden_states=x,
            topk_weights=tw,
            topk_indices=ti,
            w1=w1_arg,
            w2=w2_arg,
            w1_scale=w1s,
            w2_scale=w2s,
            mesh=mesh,
            ep_axis="ep",
            use_sp=True,
            implementation=None,
        ),
        out_shardings=ep_sharding,
    )
    with config_lib.cross_compile(True):
      hlo_text = fn.lower(
          hidden_states,
          topk_weights,
          topk_indices,
          w1,
          w2,
          w1_scale,
          w2_scale,
      ).as_text("hlo")
    self.assertNotIn("tpu_custom_call", hlo_text)
    self.assertIn("ragged-dot", hlo_text)

  def test_mosaic_tpu_ep_shard_idx_and_config_aot(self):
    inputs = helper_inputs.make_ep_aot_inputs(
        topology_name="tpu7x=2x2x1", local_num_tokens=256, hidden=1024
    )
    mesh, ep_sharding = inputs[0], inputs[1]
    ep_shard_idx = jax.ShapeDtypeStruct(
        (mesh.shape["ep"],), jnp.int32, sharding=ep_sharding
    )
    # Explicit bf16 gather_dtype overrides auto FP8 gather for SP prefill.
    cfg_unfused = pallas_mosaic_tpu.Config(
        gather_dtype=jnp.bfloat16,
        fuse_up_and_down=False,
    )
    cfg_fused = pallas_mosaic_tpu.Config(
        gather_dtype=jnp.bfloat16,
        fuse_up_and_down=True,
    )
    hlo_unfused = _lower_mosaic_op(
        inputs, config=cfg_unfused, ep_shard_idx=ep_shard_idx
    ).as_text("hlo")
    hlo_fused = _lower_mosaic_op(
        inputs, config=cfg_fused, ep_shard_idx=ep_shard_idx
    ).as_text("hlo")
    hlo_no_idx = _lower_mosaic_op(
        inputs, config=cfg_unfused, ep_shard_idx=None
    ).as_text("hlo")

    all_gather_lines = [
        line for line in hlo_unfused.splitlines() if "all-gather(" in line
    ]
    self.assertTrue(
        any("bf16[" in line for line in all_gather_lines),
        msg="\n".join(all_gather_lines) or hlo_unfused,
    )
    self.assertGreater(
        hlo_unfused.count('custom_call_target="tpu_custom_call"'),
        hlo_fused.count('custom_call_target="tpu_custom_call"'),
    )
    self.assertNotEqual(hlo_unfused, hlo_no_idx)

  def test_mosaic_tpu_fp8_gather_scatter_config_aot(self):
    inputs = helper_inputs.make_ep_aot_inputs(
        topology_name="tpu7x=2x2x1", local_num_tokens=64, hidden=512
    )
    cfg = pallas_mosaic_tpu.Config(
        gather_dtype=jnp.float8_e4m3fn,
        scatter_dtype=jnp.float8_e4m3fn,
        remote_scatter=True,
    )
    lowered = _lower_mosaic_op(inputs, config=cfg)
    hlo_text = lowered.as_text("hlo")
    all_gather_lines = [
        line for line in hlo_text.splitlines() if "all-gather(" in line
    ]
    self.assertTrue(
        any("f8e4m3fn[" in line for line in all_gather_lines),
        msg="\n".join(all_gather_lines) or hlo_text,
    )
    compiled_text = lowered.compile().as_text()
    self.assertIsNotNone(compiled_text)
    self.assertIn("tpu_custom_call", compiled_text)


if __name__ == "__main__":
  absltest.main()
