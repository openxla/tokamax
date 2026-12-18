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
"""TPU export coverage independent of the numerical interpreter tests."""

import jax
import jax.numpy as jnp
from absl.testing import absltest, parameterized
from unittest import mock
from tokamax._src.ops.kda import inference
import numpy as np


class InferenceExportTest(parameterized.TestCase):

  def test_prepared_layout_reuses_compilation(self):
    rows = np.array([[2, 2, 1, 1], [2, 0, 2, 0]], np.int32)
    layout = inference.prepare_inference_segments(rows, 2)
    compiled = jax.jit(lambda x: x.ids).lower(layout).compile()
    np.testing.assert_array_equal(compiled(layout), rows)
    rows[0] = [1, 2, 2, 0]
    np.testing.assert_array_equal(compiled(inference.prepare_inference_segments(rows, 2)), rows)
    rows[1] = [2, 0, 1, 2]
    with self.assertRaisesRegex(ValueError, "contiguous run"):
      inference.prepare_inference_segments(rows, 2)

  @parameterized.named_parameters(
      ("plain", False, False, 2, 3, None),
      ("initial", True, False, 2, 3, None),
      ("final", False, True, 2, 3, None),
      ("both", True, True, 2, 3, None),
      ("manual_state_dma", True, True, 2, 7, None),
      ("grouped_output", False, False, 32, 6, 4),
  )
  def test_tpu_export(self, initial, final, heads, capacity, mb):
    # get_interpret() also checks the host backend. Export native TPU code
    # even when these abstract lowering tests run on a CPU host.
    from tokamax._src.ops.kda import pallas_mosaic_tpu_inference_kernel as kernel
    self.enter_context(mock.patch.object(kernel, "get_interpret", return_value=False))
    from jax import export

    q = jax.ShapeDtypeStruct((1, 128, heads, 128), jnp.bfloat16)
    beta = jax.ShapeDtypeStruct((1, 128, heads), jnp.bfloat16)
    ids = jax.ShapeDtypeStruct((1, 128), jnp.int32)
    h0 = jax.ShapeDtypeStruct((1, capacity, heads, 128, 128), jnp.float32) if initial else None

    def forward(q, beta, ids, h0):
        return inference.checked_kimi_delta_attention_inference(
            q,
            q,
            q,
            q,
            beta,
            segment_ids=ids,
            initial_state=h0,
            output_final_state=final,
            a_log=jnp.zeros(heads),
            delta_time_bias=jnp.zeros(heads * 128),
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            max_num_segments=capacity, mini_batch=mb,
        )

    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("device",),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 2, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        exported = export.export(jax.jit(forward), platforms=("tpu",))(q, beta, ids, h0)
    self.assertEqual(exported.mlir_module().count("stablehlo.custom_call @tpu_custom_call("), 1)


if __name__ == "__main__":
  absltest.main()
