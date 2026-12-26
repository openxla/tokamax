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
"""Unit tests for PallasMosaicTpuFusedMoe operator."""

import itertools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from tokamax._src import benchmarking
from tokamax._src.autotuning import api as autotuning_api
from tokamax._src.autotuning import autotuner
from tokamax._src.autotuning import cache as autotuning_cache
from tokamax._src.ops.experimental.fused_moe import pallas_mosaic_tpu
from tokamax._src.ops.experimental.fused_moe import reference
from tokamax._src.ops.experimental.fused_moe.kernel import AXIS


class PallasMosaicTpuTest(parameterized.TestCase):

  def test_op_with_mesh(self):
    if jax.device_count() < 8:
      self.skipTest("Requires 8 JAX devices for EP mesh test")

    mesh = Mesh(np.asarray(jax.devices()[:8]), axis_names=(AXIS,))
    tokens, hidden, inter, experts = 256, 512, 256, 32
    key = jax.random.PRNGKey(42)
    k_x, k_w1, k_w2, k_g = jax.random.split(key, 4)

    x = jax.random.normal(k_x, (tokens, hidden), dtype=jnp.bfloat16)
    w1 = jax.random.normal(
        k_w1, (experts, hidden, 2 * inter), dtype=jnp.bfloat16
    )
    w2 = jax.random.normal(k_w2, (experts, inter, hidden), dtype=jnp.bfloat16)
    gating = jax.random.normal(k_g, (tokens, experts), dtype=jnp.float32)

    op_wrapper = pallas_mosaic_tpu.PallasMosaicTpuFusedMoe()
    out, _ = op_wrapper._fwd(
        x=x,
        w1=w1,
        w2=w2,
        gating=gating,
        topk=4,
        renormalize=True,
        act_fn="silu",
        mesh=mesh,
    )

    ref_out = reference.fused_moe_reference(
        x=x,
        w1=w1,
        w2=w2,
        gating=gating,
        topk=4,
        renormalize=True,
        act_fn="silu",
    )

    np_out = np.asarray(out, dtype=np.float64)
    np_ref = np.asarray(ref_out, dtype=np.float64)
    rel_l2 = float(np.linalg.norm(np_out - np_ref) / np.linalg.norm(np_ref))
    self.assertLess(rel_l2, 0.01)

  def test_export_with_abstract_mesh(self):
    op_wrapper = pallas_mosaic_tpu.PallasMosaicTpuFusedMoe(
        config=pallas_mosaic_tpu.Config(
            capacity=128, block=128, ragged_stride=1280, sharded_plan=True
        )
    )
    abstract_device = jax.sharding.AbstractDevice("TPU7x", 1, "tpu")
    specs = (
        jax.ShapeDtypeStruct((256, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((32, 512, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((32, 256, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((256, 32), jnp.float32),
    )

    for axis_sizes, axis_names, axis_types in (
        ((1,), ("x",), (jax.sharding.AxisType.Auto,)),
        ((2,), ("my_ep",), (jax.sharding.AxisType.Explicit,)),
    ):
      abstract_mesh = jax.sharding.AbstractMesh(
          axis_sizes,
          axis_names,
          axis_types=axis_types,
          abstract_device=abstract_device,
      )
      fn = jax.jit(
          lambda x, w1, w2, gating, m=abstract_mesh: op_wrapper._fwd(
              x,
              w1,
              w2,
              gating,
              topk=4,
              renormalize=True,
              act_fn="silu",
              mesh=m,
          )[0]
      )
      with (
          jax.sharding.use_abstract_mesh(abstract_mesh),
          mock.patch.object(
              jax,
              "devices",
              side_effect=RuntimeError("jax.devices() should not be called"),
          ),
      ):
        exported = jax.export.export(fn, platforms=["tpu"])(*specs)
      self.assertEqual(exported.out_avals[0].shape, (256, 512))

    bad_mesh = jax.sharding.AbstractMesh(
        (1, 1), ("dp", "ep"), abstract_device=abstract_device
    )
    bad_fn = jax.jit(
        lambda x, w1, w2, gating: op_wrapper._fwd(
            x,
            w1,
            w2,
            gating,
            topk=4,
            renormalize=True,
            act_fn="silu",
            mesh=bad_mesh,
        )[0]
    )
    with jax.sharding.use_abstract_mesh(bad_mesh):
      with self.assertRaisesRegex(
          ValueError, "expects a single expert-parallel mesh axis"
      ):
        jax.export.export(bad_fn, platforms=["tpu"])(*specs)

  def test_autotuning_configs_and_mesh_cache_key(self):
    op_wrapper = pallas_mosaic_tpu.PallasMosaicTpuFusedMoe()
    mesh = Mesh(np.asarray(jax.devices()[:1]), axis_names=(AXIS,))
    x = jax.ShapeDtypeStruct((16, 512), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((4, 512, 512), jnp.bfloat16)
    w2 = jax.ShapeDtypeStruct((4, 256, 512), jnp.bfloat16)
    gating = jax.ShapeDtypeStruct((16, 4), jnp.float32)
    ba_concrete = op_wrapper.bind(
        x=x, w1=w1, w2=w2, gating=gating, topk=2, mesh=mesh
    )
    ba_abstract = op_wrapper.bind(
        x=x, w1=w1, w2=w2, gating=gating, topk=2, mesh=mesh.abstract_mesh
    )
    self.assertEqual(
        ba_concrete.autotuning_cache_key, ba_abstract.autotuning_cache_key
    )
    configs = ba_concrete.autotuning_configs
    self.assertEqual(
        configs,
        {
            pallas_mosaic_tpu.Config(
                capacity=capacity, sharded_plan=sharded_plan
            )
            for capacity, sharded_plan in itertools.product(
                (128, 256, 512), (False, True)
            )
        },
    )

    cfg = pallas_mosaic_tpu.Config(capacity=256, sharded_plan=True)
    eval_data = benchmarking.BenchmarkData(
        compile_time_ms=1.0,
        lower_time_ms=0.5,
        evaluation_times_ms=(0.2,),
        metadata={},
    )
    result = autotuning_api.AutotuningResult(
        device_kind="tpu7x",
        data=((ba_concrete, autotuner.AutotuningData({cfg: eval_data})),),
    )
    reloaded = autotuning_api.AutotuningResult.loads(result.dumps())
    cache_json = reloaded.dump_cache_str()
    parsed = autotuning_cache._get_cache_adapter(op_wrapper).validate_json(  # pylint: disable=protected-access
        cache_json
    )
    cached_keys = {
        op_wrapper.bind(**k).autotuning_cache_key: v for k, v in parsed.items()
    }
    self.assertIn(ba_concrete.autotuning_cache_key, cached_keys)
    self.assertEqual(
        cached_keys[ba_concrete.autotuning_cache_key].fastest_config, cfg
    )


if __name__ == "__main__":
  absltest.main()
